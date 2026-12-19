"""Central configuration. All tunable numbers live here so experiments are reproducible."""
from dataclasses import dataclass, asdict
from typing import Optional

SR = 16000
BASELINE_MODEL = "openai/whisper-small.en"          # required baseline (PDF section 4)
MULTILINGUAL_MODEL = "openai/whisper-small"          # bonus: language auto-detection
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"  # required, frozen
DEFAULT_FINETUNED_DIR = "checkpoints/whisper-small-en-ami/best"


@dataclass
class VADConfig:
    frame_ms: float = 30.0          # analysis frame length
    hop_ms: float = 10.0            # frame hop
    margin_db: float = 12.0         # speech threshold = noise floor + margin (adaptive)
    threshold_db: Optional[float] = None   # if set, ABSOLUTE threshold in dBFS (overrides margin_db)
    abs_floor_db: float = -55.0     # never call anything quieter than this speech
    min_dynamic_range_db: float = 6.0      # (speech level - noise floor) needed to believe there is speech
    noise_pct: float = 5.0          # percentile of frame energy taken as the noise floor
    level_pct: float = 99.0         # percentile taken as the speech level
    peak_guard_db: float = 6.0      # threshold never goes above (speech level - guard): keeps continuous speech detectable
    min_speech_s: float = 0.25      # drop speech islands shorter than this
    merge_gap_s: float = 0.40       # merge intervals separated by less than this
    pad_s: float = 0.10             # pad each interval (speech onsets/offsets are soft)
    max_chunk_s: float = 30.0       # Whisper limit
    split_search_s: float = 5.0     # look this far back from the 30 s limit for a quiet cut point

    def to_dict(self):
        return asdict(self)


@dataclass
class DiarConfig:
    win_s: float = 1.5              # embedding window (PDF: 1-2 s)
    hop_s: float = 0.75
    min_window_s: float = 0.40      # intervals shorter than this get the label of their nearest neighbour
    merge_gap_s: float = 0.50       # merge adjacent same-speaker turns closer than this
    min_turn_s: float = 0.50        # absorb turns shorter than this into a neighbour
    seed: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass
class ASRConfig:
    batch_size: int = 8
    max_new_tokens: int = 224
    num_beams: int = 1              # identical greedy decoding for baseline and fine-tuned
    dedup_max_gap_s: float = 1.0
    dedup_min_words: int = 3
    dedup_contiguous_min_words: int = 2

    def to_dict(self):
        return asdict(self)
