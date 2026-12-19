"""Whisper wrapper (baseline / fine-tuned English, or multilingual with per-chunk language detection).

torch/transformers are imported lazily so the rest of the package is importable (and unit-testable)
without them. Baseline and fine-tuned models are decoded with IDENTICAL settings (greedy, same
max_new_tokens, same post-processing), as the PDF requires."""
import time
from typing import Callable, List, Optional, Sequence
import numpy as np
from .config import ASRConfig, SR
from .textproc import ChunkText, collapse_repeats, dedup_boundaries
from .vad import Chunk, slice_chunk


def language_name(code: Optional[str]) -> str:
    if not code:
        return ""
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
        return LANGUAGES.get(code, code).title()
    except Exception:
        return code


class WhisperTranscriber:
    def __init__(self, model_path: str, multilingual: bool = False, device: Optional[str] = None,
                 fp16: Optional[bool] = None, cfg: Optional[ASRConfig] = None, label: str = ""):
        self.model_path, self.multilingual = model_path, multilingual
        self.device, self.fp16, self.cfg, self.label = device, fp16, cfg or ASRConfig(), label or model_path
        self._model = self._proc = None
        self.last_seconds = 0.0

    # loading
    def load(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        use16 = (dev == "cuda") if self.fp16 is None else self.fp16
        self._proc = WhisperProcessor.from_pretrained(self.model_path)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16 if use16 else torch.float32).to(dev).eval()
        self.device, self._dtype = dev, (torch.float16 if use16 else torch.float32)
        return self

    def _ensure(self):
        if self._model is None:
            self.load()

    def _features(self, waves):
        import torch
        f = self._proc.feature_extractor(list(waves), sampling_rate=SR, return_tensors="pt").input_features
        return f.to(self.device, dtype=self._dtype)

    # language ID (bonus)
    def detect_languages(self, feats):
        """One decoder step after <|startoftranscript|>; argmax over the language tokens.
        Version-independent (does not rely on model.detect_language). Returns (codes, probs)."""
        import torch
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
        tok = self._proc.tokenizer
        codes = list(LANGUAGES.keys())
        ids = tok.convert_tokens_to_ids([f"<|{c}|>" for c in codes])
        keep = [(c, i) for c, i in zip(codes, ids) if i is not None and i != tok.unk_token_id]
        codes, ids = [c for c, _ in keep], [i for _, i in keep]
        sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        with torch.no_grad():
            dec = torch.full((feats.shape[0], 1), sot, dtype=torch.long, device=self.device)
            logits = self._model(input_features=feats, decoder_input_ids=dec).logits[:, 0, :]
            p = torch.softmax(logits[:, ids].float(), dim=-1)
        top = p.argmax(-1).cpu().numpy()
        return [codes[i] for i in top], [float(p[b, i]) for b, i in enumerate(top)]

    #  transcription
    def _generate(self, feats, **kw):
        import torch
        with torch.no_grad():
            ids = self._model.generate(input_features=feats, max_new_tokens=self.cfg.max_new_tokens,
                                       num_beams=self.cfg.num_beams, do_sample=False, **kw)
        return [t.strip() for t in self._proc.batch_decode(ids, skip_special_tokens=True)]

    def transcribe_waveforms(self, waves: Sequence[np.ndarray], progress: Optional[Callable[[float], None]] = None):
        """-> list of (text, language_code|None, lang_prob|None) in input order."""
        import torch
        self._ensure()
        order = sorted(range(len(waves)), key=lambda i: len(waves[i]))      # similar lengths per batch
        res = [None] * len(waves)
        bs = self.cfg.batch_size
        t0 = time.perf_counter()
        for bi in range(0, len(order), bs):
            idx = order[bi:bi + bs]
            feats = self._features([waves[i] for i in idx])
            if self.multilingual:
                langs, probs = self.detect_languages(feats)
                texts = [None] * len(idx)
                for code in sorted(set(langs)):                              # generate per detected language
                    sel = [k for k, l in enumerate(langs) if l == code]
                    out = self._generate(feats[sel], language=code, task="transcribe")
                    for k, t in zip(sel, out):
                        texts[k] = t
                for k, i in enumerate(idx):
                    res[i] = (collapse_repeats(texts[k]), langs[k], probs[k])
            else:
                for k, (i, t) in enumerate(zip(idx, self._generate(feats))):
                    res[i] = (collapse_repeats(t), None, None)
            if progress:
                progress(min(1.0, (bi + len(idx)) / max(1, len(order))))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.last_seconds = time.perf_counter() - t0
        return res

    def transcribe_chunks(self, y: np.ndarray, sr: int, chunks: Sequence[Chunk], progress=None) -> List[ChunkText]:
        """Transcribe VAD chunks; local->meeting timestamps are chunk.start/end (original timeline);
        repeated text at chunk seams is removed."""
        if not chunks:
            return []
        waves = [slice_chunk(y, sr, c.start, c.end) for c in chunks]
        out = self.transcribe_waveforms(waves, progress)
        cts = [ChunkText(c.start, c.end, t, lang, p) for c, (t, lang, p) in zip(chunks, out)]
        return dedup_boundaries(cts, self.cfg.dedup_max_gap_s, self.cfg.dedup_min_words, self.cfg.dedup_contiguous_min_words)
