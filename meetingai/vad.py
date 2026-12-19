"""Energy-based voice activity detection with merging and <=30 s chunking.

Pipeline:  frame energy (dB)  ->  adaptive/absolute threshold  ->  speech mask  ->  intervals
           ->  merge nearby  ->  drop too-short  ->  pad  ->  split long at quiet points.
All times are seconds on the ORIGINAL timeline (sample_index / sr).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from .config import VADConfig, SR

Interval = Tuple[float, float]


@dataclass
class Chunk:
    index: int
    start: float
    end: float

    @property
    def duration(self):
        return self.end - self.start


def frame_energy_db(y: np.ndarray, sr: int = SR, frame_ms=30.0, hop_ms=10.0, block=20000):
    """Short-time RMS energy in dBFS, computed block-wise (constant memory for 1h+ recordings).
    Returns (energy_db[n_frames], hop_s, frame_s)."""
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n_frames = 1 + (len(y) - frame) // hop
    out = np.empty(n_frames, dtype=np.float32)
    for a in range(0, n_frames, block):
        b = min(n_frames, a + block)
        seg = y[a * hop: (b - 1) * hop + frame]
        win = np.lib.stride_tricks.sliding_window_view(seg, frame)[::hop][: b - a]
        out[a:b] = np.mean(win.astype(np.float32) ** 2, axis=1)
    return 10.0 * np.log10(out + 1e-10), hop / sr, frame / sr


def compute_threshold(e_db: np.ndarray, cfg: VADConfig) -> Optional[float]:
    """Return the dB threshold, or None if the recording has no believable speech."""
    if cfg.threshold_db is not None:
        return float(cfg.threshold_db)
    noise, level = np.percentile(e_db, [cfg.noise_pct, cfg.level_pct])
    if level - noise < cfg.min_dynamic_range_db:
        return None                                  # flat energy -> silence / constant noise
    return float(max(cfg.abs_floor_db, min(noise + cfg.margin_db, level - cfg.peak_guard_db)))


def _runs(mask: np.ndarray):
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))   # [start_idx, end_idx)


def merge_intervals(intervals: List[Interval], gap: float) -> List[Interval]:
    out: List[Interval] = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def detect_speech(y: np.ndarray, sr: int = SR, cfg: Optional[VADConfig] = None, return_energy=False):
    """Return merged speech intervals (seconds). Empty list for silent/empty audio."""
    cfg = cfg or VADConfig()
    dur = len(y) / sr
    if len(y) == 0 or float(np.max(np.abs(y))) < 1e-6:
        return ([], None, None, None) if return_energy else []
    e_db, hop_s, frame_s = frame_energy_db(y, sr, cfg.frame_ms, cfg.hop_ms)
    thr = compute_threshold(e_db, cfg)
    if thr is None:
        iv: List[Interval] = []
    else:
        raw = [(a * hop_s, b * hop_s + frame_s - hop_s) for a, b in _runs(e_db > thr)]
        iv = merge_intervals(raw, cfg.merge_gap_s)
        iv = [(s, e) for s, e in iv if e - s >= cfg.min_speech_s]
        iv = [(max(0.0, s - cfg.pad_s), min(dur, e + cfg.pad_s)) for s, e in iv]
        iv = merge_intervals(iv, 0.0)
    return (iv, e_db, hop_s, thr) if return_energy else iv


def split_long_interval(s: float, e: float, e_db: Optional[np.ndarray], hop_s: float,
                        max_len: float, search: float) -> List[Interval]:
    """Split [s,e] into pieces <= max_len, cutting at the quietest frame in the last `search` seconds
    before the limit (so words are not chopped in half whenever a pause exists)."""
    pieces, cur = [], s
    search = min(search, max_len / 2)
    while e - cur > max_len + 1e-9:
        target = cur + max_len
        cut = target
        if e_db is not None and len(e_db):
            i0 = max(0, int((target - search) / hop_s))
            i1 = min(len(e_db), int(target / hop_s))
            if i1 > i0:
                cut = (i0 + int(np.argmin(e_db[i0:i1]))) * hop_s
        cut = min(max(cut, cur + max_len / 2), target)
        pieces.append((cur, cut))
        cur = cut
    pieces.append((cur, e))
    return pieces


def vad_chunks(y: np.ndarray, sr: int = SR, cfg: Optional[VADConfig] = None):
    """Full VAD stage. Returns (speech_intervals, chunks). Chunks are <= cfg.max_chunk_s and keep
    their original start/end times; speech_intervals are the merged (unsplit) intervals."""
    cfg = cfg or VADConfig()
    iv, e_db, hop_s, _thr = detect_speech(y, sr, cfg, return_energy=True)
    chunks: List[Chunk] = []
    for s, e in iv:
        for a, b in split_long_interval(s, e, e_db, hop_s, cfg.max_chunk_s, cfg.split_search_s):
            chunks.append(Chunk(len(chunks), round(a, 4), round(b, 4)))
    return iv, chunks


def slice_chunk(y: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    return y[int(round(start * sr)): int(round(end * sr))]
