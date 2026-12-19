"""Speaker diarization: ECAPA-TDNN embeddings on short windows -> L2 norm -> K-means -> merged turns.
The embedding model is frozen (never trained). Overlapping speech is NOT separated: each instant is
assigned one speaker label (documented limitation)."""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from .config import DiarConfig, SPEAKER_MODEL, SR

Interval = Tuple[float, float]


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


class SpeechBrainEmbedder:
    """Frozen speechbrain/spkrec-ecapa-voxceleb. Lazy-loaded so importing this module needs no torch."""

    def __init__(self, source: str = SPEAKER_MODEL, device: Optional[str] = None, savedir: str = "pretrained_models/spkrec-ecapa"):
        self.source, self.device, self.savedir = source, device, savedir
        self._clf = None

    def _load(self):
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier      # speechbrain >= 1.0
        except ImportError:                                                  # pragma: no cover
            from speechbrain.pretrained import EncoderClassifier
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clf = EncoderClassifier.from_hparams(source=self.source, savedir=self.savedir, run_opts={"device": dev})
        self._clf.eval()
        self.device = dev

    def embed(self, waves: Sequence[np.ndarray], batch_size: int = 32) -> np.ndarray:
        import torch
        if self._clf is None:
            self._load()
        out = []
        with torch.no_grad():
            for i in range(0, len(waves), batch_size):
                b = waves[i:i + batch_size]
                lens = np.array([len(w) for w in b])
                x = np.zeros((len(b), lens.max()), dtype=np.float32)
                for j, w in enumerate(b):
                    x[j, :len(w)] = w
                e = self._clf.encode_batch(torch.from_numpy(x).to(self.device), torch.from_numpy(lens / lens.max()).float().to(self.device))
                out.append(e.squeeze(1).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 192), np.float32)


def make_windows(intervals: Sequence[Interval], win_s: float, hop_s: float, min_window_s: float):
    """Sliding windows inside each speech interval. Returns [(start, end, interval_idx)]."""
    wins = []
    for k, (s, e) in enumerate(intervals):
        L = e - s
        if L < min_window_s:
            continue
        if L <= win_s:
            wins.append((s, e, k))
            continue
        t = s
        while t + win_s < e - 1e-6:
            wins.append((t, t + win_s, k))
            t += hop_s
        if not wins or wins[-1][2] != k or abs((e - win_s) - wins[-1][0]) > 1e-6:
            wins.append((e - win_s, e, k))
    return wins


def cluster_embeddings(emb: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """L2-normalise then scikit-learn K-means (user supplies k)."""
    from sklearn.cluster import KMeans
    if len(emb) == 0:
        return np.zeros(0, int)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    k = max(1, min(k, len(emb)))
    if k == 1 or len(np.unique(np.round(emb, 6), axis=0)) < k:
        return np.zeros(len(emb), int)
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)


def _smooth(labels: List[int]) -> List[int]:
    """Remove isolated single-window flips (A B A -> A A A)."""
    l = list(labels)
    for i in range(1, len(l) - 1):
        if l[i - 1] == l[i + 1] != l[i]:
            l[i] = l[i - 1]
    return l


def _merge_segments(segs: List[List], gap: float) -> List[List]:
    out: List[List] = []
    for s, e, lab in sorted(segs, key=lambda x: x[0]):
        if out and out[-1][2] == lab and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e, lab])
    return out


def build_turns(intervals: Sequence[Interval], wins, labels: Sequence[int], cfg: DiarConfig) -> List[Turn]:
    """Window labels -> contiguous speaker turns clipped to speech intervals."""
    segs: List[List] = []
    covered = set()
    by_int = {}
    for (ws, we, k), lab in zip(wins, labels):
        by_int.setdefault(k, []).append((ws, we, int(lab)))
    for k, items in by_int.items():
        items.sort()
        labs = _smooth([l for _, _, l in items])
        s, e = intervals[k]
        centers = [(a + b) / 2 for a, b, _ in items]
        bounds = [s] + [(centers[j] + centers[j + 1]) / 2 for j in range(len(centers) - 1)] + [e]
        for j, lab in enumerate(labs):
            if bounds[j + 1] > bounds[j]:
                segs.append([bounds[j], bounds[j + 1], lab])
        covered.add(k)
    if not segs:
        return []
    for k, (s, e) in enumerate(intervals):                    # too-short intervals: nearest labelled neighbour
        if k in covered:
            continue
        mid = (s + e) / 2
        near = min(segs, key=lambda g: min(abs(mid - g[0]), abs(mid - g[1])) if not (g[0] <= mid <= g[1]) else 0.0)
        segs.append([s, e, near[2]])
    segs = _merge_segments(segs, cfg.merge_gap_s)
    for _ in range(len(segs) + 1):                            # absorb very short turns
        short = [i for i, g in enumerate(segs) if g[1] - g[0] < cfg.min_turn_s]
        if not short or len(segs) == 1:
            break
        i = short[0]
        prev_gap = segs[i][0] - segs[i - 1][1] if i > 0 else np.inf
        next_gap = segs[i + 1][0] - segs[i][1] if i + 1 < len(segs) else np.inf
        segs[i][2] = segs[i - 1][2] if prev_gap <= next_gap else segs[i + 1][2]
        segs = _merge_segments(segs, cfg.merge_gap_s)
    order, turns = {}, []
    for s, e, lab in segs:
        order.setdefault(lab, len(order) + 1)
        turns.append(Turn(round(s, 3), round(e, 3), f"SPEAKER_{order[lab]}"))
    return turns


class Diarizer:
    def __init__(self, embedder, cfg: Optional[DiarConfig] = None):
        self.embedder, self.cfg = embedder, cfg or DiarConfig()

    def run(self, y: np.ndarray, sr: int, intervals: Sequence[Interval], num_speakers: int, progress=None):
        """Returns (turns, info). `intervals` are VAD speech intervals (original timeline)."""
        cfg = self.cfg
        wins = make_windows(intervals, cfg.win_s, cfg.hop_s, cfg.min_window_s)
        if not wins:
            return [], {"windows": 0}
        waves = [y[int(a * sr): int(b * sr)] for a, b, _ in wins]
        emb = self.embedder.embed(waves)
        labels = cluster_embeddings(emb, num_speakers, cfg.seed)
        turns = build_turns(intervals, wins, labels, cfg)
        return turns, {"windows": len(wins), "k_used": int(len(set(labels.tolist())))}
