"""Held-out TEST evaluation of baseline vs fine-tuned Whisper + ECAPA diarization.
   python scripts/evaluate.py --root /kaggle/input/ami-dataset-prepared --finetuned /kaggle/working/whisper-small-en-ami/best --out results
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from meetingai.asr import WhisperTranscriber
from meetingai.config import BASELINE_MODEL, VADConfig
from meetingai.diarization import Diarizer, SpeechBrainEmbedder
from meetingai.evaluation import eval_clips, eval_meetings
from meetingai.paths import build_clip_index, find_audio_dir, find_dataset_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--finetuned", help="path to fine-tuned checkpoint; omit to evaluate the baseline only"); ap.add_argument("--out", default="results")
    ap.add_argument("--num-speakers", type=int, default=4, help="AMI meetings have 4 speakers")
    ap.add_argument("--limit-clips", type=int); ap.add_argument("--limit-meetings", type=int)
    ap.add_argument("--skip-clips", action="store_true"); ap.add_argument("--skip-meetings", action="store_true")
    ap.add_argument("--skip-diarization", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = find_dataset_root(a.root)
    trs = {"baseline": WhisperTranscriber(BASELINE_MODEL, label="baseline")}
    if a.finetuned:
        trs["finetuned"] = WhisperTranscriber(a.finetuned, label="finetuned")
    summary = {"vad": VADConfig().to_dict(), "num_speakers": a.num_speakers}
    if not a.skip_clips:
        idx = build_clip_index(root); df = pd.read_csv(os.path.join(root, "test.csv"))
        summary["clip_level"] = {}
        for n, t in trs.items():
            r = eval_clips(t, df, idx, a.limit_clips, os.path.join(a.out, f"clip_hyp_{n}.csv")); summary["clip_level"][n] = r
            print(f"[clips] {n}: WER={r['wer']:.4f}  asr={r['asr_seconds']:.1f}s  RTF={r['rtf']:.3f}")
    if not a.skip_meetings:
        ref = pd.read_csv(os.path.join(root, "test_reference_turns.csv"))
        meetings = sorted(ref.meeting_id.unique())[: a.limit_meetings] if a.limit_meetings else None
        diar = None if a.skip_diarization else Diarizer(SpeechBrainEmbedder())
        summary.update(eval_meetings(trs, ref, find_audio_dir(root), a.out, diarizer=diar, num_speakers=a.num_speakers, meetings=meetings))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("wrote", os.path.join(a.out, "summary.json"))


if __name__ == "__main__":
    main()
