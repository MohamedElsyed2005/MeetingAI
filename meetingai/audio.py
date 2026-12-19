"""Audio loading (mono, 16 kHz, peak-normalised, timeline preserved) and visualisation."""
import os
from dataclasses import dataclass
import numpy as np
from .config import SR


class AudioError(Exception):
    """Raised for missing / undecodable / too-short audio; the GUI shows the message to the user."""


@dataclass
class AudioInfo:
    duration_s: float
    sr: int
    peak_before: float
    rms_before: float
    is_silent: bool


def normalize_peak(y: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale so max|y| == target_peak. Digital silence is returned untouched (no amplification of noise)."""
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-4:
        return y
    return (y * (target_peak / peak)).astype(np.float32)


def load_audio(path: str, sr: int = SR, normalize: bool = True, min_duration_s: float = 0.1):
    """Decode any WAV/MP3 to mono float32 at `sr`. Length and timeline are never altered
    (no trimming), so sample index / sr is always the original meeting time."""
    if not path or not os.path.isfile(path):
        raise AudioError(f"File not found: {path!r}")
    if os.path.getsize(path) == 0:
        raise AudioError("The file is empty (0 bytes).")
    try:
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=True)
    except Exception as e:  # decoder errors are many and varied
        raise AudioError(
            f"Could not decode '{os.path.basename(path)}'. Is it a valid WAV/MP3? (MP3 needs ffmpeg or libsndfile>=1.1) "
            f"[{type(e).__name__}: {e}]") from e
    if y.size == 0:
        raise AudioError("The file contains no audio samples.")
    y = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y.size < int(min_duration_s * sr):
        raise AudioError(f"Audio too short ({y.size / sr:.2f}s).")
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    info = AudioInfo(duration_s=y.size / sr, sr=sr, peak_before=peak, rms_before=rms, is_silent=peak < 1e-3)
    if normalize:
        y = normalize_peak(y)
    return y, info


# plots (matplotlib Figure API: thread-safe)
def _fig(w=10, h=2.6):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(w, h), dpi=100, layout="constrained")
    return fig, fig.subplots()


def _segment(y, sr, t_start, duration):
    a = max(0, int(t_start * sr))
    b = len(y) if duration is None else min(len(y), int((t_start + duration) * sr))
    return y[a:b], a / sr


def plot_waveform(y, sr=SR, intervals=None, max_points=4000):
    """Min/max envelope of the whole recording; optional VAD intervals shaded."""
    fig, ax = _fig()
    n = len(y)
    block = max(1, n // max_points)
    m = (n // block) * block
    yy = y[:m].reshape(-1, block)
    t = np.arange(yy.shape[0]) * block / sr
    ax.fill_between(t, yy.min(1), yy.max(1), lw=0, color="#2563eb")
    for s, e in (intervals or []):
        ax.axvspan(s, e, color="#16a34a", alpha=0.18, lw=0)
    ax.set(xlim=(0, n / sr), ylim=(-1.05, 1.05), xlabel="Time (s)", ylabel="Amplitude", title="Waveform (green = detected speech)")
    return fig


def plot_spectrogram(y, sr=SR, t_start=0.0, duration=30.0, n_fft=512, hop=160):
    import librosa
    seg, t0 = _segment(y, sr, t_start, duration)
    fig, ax = _fig()
    if len(seg) < n_fft:
        ax.set_title("Segment too short for a spectrogram")
        return fig
    S = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop)), ref=np.max)
    im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
                   extent=[t0, t0 + len(seg) / sr, 0, sr / 2000.0], vmin=-80, vmax=0)
    fig.colorbar(im, ax=ax, label="dB")
    ax.set(xlabel="Time (s)", ylabel="Frequency (kHz)", title="Spectrogram")
    return fig


def compute_mfcc(y, sr=SR, n_mfcc=13, n_fft=512, hop=160):
    import librosa
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop, n_mels=40)


def plot_mfcc(y, sr=SR, t_start=0.0, duration=30.0, n_mfcc=13):
    seg, t0 = _segment(y, sr, t_start, duration)
    fig, ax = _fig()
    if len(seg) < 512:
        ax.set_title("Segment too short for MFCCs")
        return fig
    M = compute_mfcc(seg, sr, n_mfcc)
    im = ax.imshow(M, origin="lower", aspect="auto", cmap="coolwarm", extent=[t0, t0 + len(seg) / sr, 0, n_mfcc])
    fig.colorbar(im, ax=ax)
    ax.set(xlabel="Time (s)", ylabel="MFCC coefficient", title=f"MFCC ({n_mfcc} coefficients)")
    return fig
