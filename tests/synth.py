"""Synthetic 'meeting' audio: each speaker has a distinct harmonic stack; silence = low noise."""
import numpy as np
SR = 16000
PITCH = {"A": 150.0, "B": 260.0, "C": 410.0}


def voice(f0, dur, sr=SR, rng=None):
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12))
    y *= 0.5 * (1 + 0.5 * np.sin(2 * np.pi * 3.5 * t))           # syllable-like modulation
    return (0.2 * y / np.max(np.abs(y))).astype(np.float32)


def make_meeting(plan, total, noise=0.002, seed=0, sr=SR):
    """plan: [(speaker, start, end)] -> (audio, plan)"""
    rng = np.random.default_rng(seed)
    y = (noise * rng.standard_normal(int(total * sr))).astype(np.float32)
    for spk, s, e in plan:
        v = voice(PITCH[spk], e - s)
        y[int(s * sr): int(s * sr) + len(v)] += v
    return y


class BandEmbedder:
    """Stand-in for ECAPA in unit tests: spectral band energies (distinct per synthetic speaker)."""
    edges = [0, 200, 330, 600, 1200, 3000]

    def embed(self, waves, batch_size=32):
        out = []
        for w in waves:
            S = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2
            f = np.fft.rfftfreq(len(w), 1 / SR)
            out.append([np.sqrt(S[(f >= a) & (f < b)].sum()) for a, b in zip(self.edges[:-1], self.edges[1:])])
        return np.array(out, dtype=np.float32)
