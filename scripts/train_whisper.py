"""Fine-tune openai/whisper-small.en on the prepared AMI clips (train.csv), select the best epoch by
VALIDATION WER (val.csv). test.csv / test WAVs are never read here (no leakage).

Kaggle (GPU T4/P100):  python scripts/train_whisper.py --root /kaggle/input/ami-dataset-prepared --out /kaggle/working/whisper-small-en-ami
Smoke test first:      python scripts/train_whisper.py --root ... --out /tmp/smoke --smoke
"""
import argparse, inspect, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meetingai.config import BASELINE_MODEL
from meetingai.data import AMIClipDataset, WhisperCollator, filter_training_rows, load_split
from meetingai.metrics import corpus_wer
from meetingai.paths import build_clip_index, find_dataset_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--out", default="checkpoints/whisper-small-en-ami")
    ap.add_argument("--model", default=BASELINE_MODEL)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 (full) / 1e-3 (LoRA)")
    ap.add_argument("--batch", type=int, default=None, help="default 16 (full) / 4 (LoRA)")
    ap.add_argument("--grad-accum", type=int, default=None, help="default 1 (full) / 4 (LoRA)")
    ap.add_argument("--eval-batch", type=int, default=None, help="default 16 (full) / 8 (LoRA)")
    ap.add_argument("--lora", action="store_true", help="parameter-efficient fine-tuning (fits a 4 GB GPU)")
    ap.add_argument("--lora-r", type=int, default=32); ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--warmup", type=int, default=50); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strip-fillers", action="store_true", help="remove um/uh/mm from TRAINING labels (default: keep verbatim)")
    ap.add_argument("--no-eval-before", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.lr = a.lr or (1e-3 if a.lora else 1e-5); a.batch = a.batch or (4 if a.lora else 16)
    a.grad_accum = a.grad_accum or (4 if a.lora else 1); a.eval_batch = a.eval_batch or (8 if a.lora else 16)

    import torch
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor, set_seed
    set_seed(a.seed)
    root = find_dataset_root(a.root); idx = build_clip_index(root)
    tr_df, tr_rep = filter_training_rows(load_split(root, "train"), idx, strip_fillers=a.strip_fillers)
    va_df, va_rep = filter_training_rows(load_split(root, "val"), idx, strip_fillers=a.strip_fillers)
    if a.smoke:
        tr_df, va_df = tr_df.sample(24, random_state=0), va_df.sample(16, random_state=0)
    print("train filter:", tr_rep, "| val filter:", va_rep, "| using", len(tr_df), len(va_df))

    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model)
    model.config.use_cache = False                              # required with gradient checkpointing
    dec_start = model.config.decoder_start_token_id
    if a.lora:
        from peft import LoraConfig, get_peft_model
        model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))   # grad checkpointing + frozen base
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
        model.print_trainable_parameters()
    train_ds, val_ds = AMIClipDataset(tr_df, proc), AMIClipDataset(va_df, proc)
    collator = WhisperCollator(decoder_start_token_id=dec_start)
    tok = proc.tokenizer

    def compute_metrics(pred):
        p, l = pred.predictions, pred.label_ids.copy()
        p = p.copy(); p[p == -100] = tok.pad_token_id; l[l == -100] = tok.pad_token_id
        r = corpus_wer(tok.batch_decode(l, skip_special_tokens=True), tok.batch_decode(p, skip_special_tokens=True))
        return {"wer": r["wer"]}

    sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    kw = dict(output_dir=a.out, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.eval_batch,
              gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, warmup_steps=a.warmup,
              num_train_epochs=1 if a.smoke else a.epochs, max_steps=3 if a.smoke else -1, weight_decay=0.01,
              lr_scheduler_type="linear", gradient_checkpointing=True, fp16=torch.cuda.is_available(),
              save_strategy="epoch" if not a.smoke else "steps", save_steps=3, logging_steps=10, predict_with_generate=True,
              generation_max_length=225, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="wer",
              greater_is_better=False, report_to="none", remove_unused_columns=False, label_names=["labels"],
              dataloader_num_workers=0, seed=a.seed)
    kw["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "epoch" if not a.smoke else "steps"
    if a.smoke:
        kw["eval_steps"] = 3
    if "gradient_checkpointing_kwargs" in sig:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    args = Seq2SeqTrainingArguments(**kw)
    tk = "processing_class" if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters else "tokenizer"
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator,
                             compute_metrics=compute_metrics, **{tk: proc.feature_extractor})

    summary = {"model": a.model, "args": vars(a), "train_filter": tr_rep, "val_filter": va_rep,
               "train_sessions": sorted(set(tr_df.meeting_id.str[:6])), "val_sessions": sorted(set(va_df.meeting_id.str[:6]))}
    if not a.no_eval_before and not a.smoke:
        summary["val_wer_before"] = trainer.evaluate()["eval_wer"]; print("VAL WER before fine-tuning:", summary["val_wer_before"])
    t0 = time.time(); trainer.train(resume_from_checkpoint=True if a.resume else None); summary["train_seconds"] = time.time() - t0
    ev = trainer.evaluate(); summary["val_wer_best"] = ev["eval_wer"]; print("VAL WER (best checkpoint):", ev["eval_wer"])
    best = os.path.join(a.out, "best")
    if a.lora:                                                  # keep adapter, then MERGE into a normal full checkpoint
        trainer.model.save_pretrained(os.path.join(a.out, "lora_adapter"))
        model = trainer.model.merge_and_unload(); model.config.use_cache = True
        model.save_pretrained(best)
    else:
        model.config.use_cache = True; trainer.save_model(best)
    proc.save_pretrained(best)
    summary["log_history"] = trainer.state.log_history; summary["best_checkpoint_step"] = trainer.state.best_model_checkpoint
    with open(os.path.join(a.out, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("saved:", best)


if __name__ == "__main__":
    main()