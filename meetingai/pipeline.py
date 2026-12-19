"""End-to-end pipeline: load -> VAD/chunks -> Whisper -> ECAPA diarization -> alignment."""
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import numpy as np
from .align import Utterance, align_to_turns
from .asr import WhisperTranscriber
from .audio import AudioError, load_audio
from .config import (ASRConfig, BASELINE_MODEL, DEFAULT_FINETUNED_DIR, DiarConfig, MULTILINGUAL_MODEL, SR, VADConfig)
from .diarization import Diarizer, SpeechBrainEmbedder, Turn
from .vad import Chunk, vad_chunks

MODEL_KEYS = ("baseline", "finetuned", "multilingual")
MODEL_LABELS = {"baseline": "Whisper small.en (baseline)", "finetuned": "Whisper small.en (fine-tuned on AMI)",
                "multilingual": "Whisper small (multilingual, auto language)"}


@dataclass
class MeetingResult:
    file_name: str
    duration_s: float
    model_key: str
    model_label: str
    num_speakers: int
    speech_intervals: list
    chunks: List[Chunk]
    turns: List[Turn]
    utterances: List[Utterance]
    timings: Dict[str, float]
    vad_cfg: dict
    warnings: List[str] = field(default_factory=list)


class ModelRegistry:
    """Lazy, cached model loading (a 4 GB GPU holds whisper-small fp16 + ECAPA comfortably, but we only
    keep one Whisper resident at a time)."""

    def __init__(self, finetuned_path: Optional[str] = None, device: Optional[str] = None, asr_cfg: Optional[ASRConfig] = None):
        self.finetuned_path = finetuned_path or os.environ.get("MEETINGAI_FT_PATH", DEFAULT_FINETUNED_DIR)
        self.device, self.asr_cfg = device, asr_cfg or ASRConfig()
        self._asr: Dict[str, WhisperTranscriber] = {}
        self._embedder = None

    def asr(self, key: str):
        if key not in MODEL_KEYS:
            raise ValueError(f"unknown model {key!r}")
        if key == "finetuned" and not os.path.isdir(self.finetuned_path):
            raise FileNotFoundError(
                f"Fine-tuned checkpoint not found at '{self.finetuned_path}'. Download it from Kaggle and set "
                f"MEETINGAI_FT_PATH (see README, step L3).")
        if key not in self._asr:
            for k in [k for k in self._asr if k != key]:         # free GPU memory of other Whisper models
                del self._asr[k]
            try:
                import gc, torch
                gc.collect(); torch.cuda.empty_cache()
            except Exception:
                pass
            path = {"baseline": BASELINE_MODEL, "finetuned": self.finetuned_path, "multilingual": MULTILINGUAL_MODEL}[key]
            self._asr[key] = WhisperTranscriber(path, multilingual=(key == "multilingual"), device=self.device,
                                                cfg=self.asr_cfg, label=MODEL_LABELS[key])
        return self._asr[key]

    def embedder(self):
        if self._embedder is None:
            self._embedder = SpeechBrainEmbedder(device=self.device)
        return self._embedder


class MeetingPipeline:
    def __init__(self, registry=None, diar_cfg: Optional[DiarConfig] = None):
        self.registry, self.diar_cfg = registry or ModelRegistry(), diar_cfg or DiarConfig()

    def run(self, audio_path: str, model_key: str = "baseline", num_speakers: int = 2,
            vad_cfg: Optional[VADConfig] = None, progress: Optional[Callable[[float, str], None]] = None) -> MeetingResult:
        vad_cfg = vad_cfg or VADConfig()
        P = progress or (lambda f, m: None)
        if not 2 <= int(num_speakers) <= 4:
            raise ValueError("Number of speakers must be between 2 and 4.")
        timings: Dict[str, float] = {}
        warnings: List[str] = []

        t = time.perf_counter(); P(0.02, "Loading audio")
        y, info = load_audio(audio_path)
        timings["load"] = time.perf_counter() - t
        base = dict(file_name=os.path.basename(audio_path), duration_s=info.duration_s, model_key=model_key,
                    model_label=MODEL_LABELS.get(model_key, model_key), num_speakers=int(num_speakers), vad_cfg=vad_cfg.to_dict())

        t = time.perf_counter(); P(0.08, "Detecting speech (VAD)")
        intervals, chunks = vad_chunks(y, SR, vad_cfg)
        timings["vad"] = time.perf_counter() - t
        if not chunks:
            warnings.append("No speech detected. Try lowering the VAD margin or check that the file is not silent.")
            return MeetingResult(**base, speech_intervals=[], chunks=[], turns=[], utterances=[], timings=timings, warnings=warnings)

        P(0.12, "Loading Whisper")
        asr = self.registry.asr(model_key)
        t = time.perf_counter()
        cts = asr.transcribe_chunks(y, SR, chunks, lambda f: P(0.15 + 0.5 * f, f"Transcribing ({int(f * 100)}%)"))
        timings["asr"] = time.perf_counter() - t
        if not any(c.text.strip() for c in cts):
            warnings.append("Speech was detected but Whisper returned no text.")

        P(0.68, "Computing speaker embeddings")
        t = time.perf_counter()
        turns, dinfo = Diarizer(self.registry.embedder(), self.diar_cfg).run(y, SR, intervals, int(num_speakers))
        timings["diarization"] = time.perf_counter() - t
        if dinfo.get("k_used", int(num_speakers)) < int(num_speakers):
            warnings.append(f"Only {dinfo['k_used']} distinct speaker(s) could be separated (recording too short or too uniform).")

        P(0.95, "Aligning text to speakers")
        utts = align_to_turns(cts, turns)
        timings["total"] = sum(v for k, v in timings.items() if k != "total")
        P(1.0, "Done")
        return MeetingResult(**base, speech_intervals=intervals, chunks=chunks, turns=turns, utterances=utts, timings=timings, warnings=warnings)
