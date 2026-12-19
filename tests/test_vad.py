import numpy as np
from synth import make_meeting, SR
from meetingai.vad import detect_speech, vad_chunks, split_long_interval, merge_intervals, frame_energy_db
from meetingai.config import VADConfig
from meetingai.audio import normalize_peak

PLAN = [("A", 2.0, 5.0), ("B", 5.2, 8.0), ("A", 12.0, 14.0)]

def test_detects_intervals_with_correct_times():
    y = make_meeting(PLAN, 16.0)
    iv = detect_speech(y, SR)
    # 2.0-5.0 and 5.2-8.0 merge (gap 0.2 < 0.4); 12-14 separate
    assert len(iv) == 2
    assert abs(iv[0][0] - 2.0) < 0.25 and abs(iv[0][1] - 8.0) < 0.25
    assert abs(iv[1][0] - 12.0) < 0.25 and abs(iv[1][1] - 14.0) < 0.25

def test_threshold_configurable():
    y = make_meeting(PLAN, 16.0)
    assert detect_speech(y, SR, VADConfig(threshold_db=-5.0)) == []         # absurdly high absolute threshold
    assert len(detect_speech(y, SR, VADConfig(threshold_db=-40.0))) >= 1
    # larger merge gap joins everything into one interval
    assert len(detect_speech(y, SR, VADConfig(merge_gap_s=5.0))) == 1

def test_empty_and_silent_audio():
    assert detect_speech(np.zeros(SR * 5, np.float32), SR) == []
    assert detect_speech(np.zeros(0, np.float32), SR) == []
    noise = (0.003 * np.random.default_rng(0).standard_normal(SR * 5)).astype(np.float32)
    assert detect_speech(noise, SR) == []                                   # constant noise: no dynamic range
    iv, ch = vad_chunks(np.zeros(SR * 3, np.float32), SR)
    assert iv == [] and ch == []

def test_min_speech_drops_clicks():
    y = make_meeting([("A", 3.0, 3.1)], 6.0)
    assert detect_speech(y, SR, VADConfig(min_speech_s=0.3)) == []

def test_long_interval_split_max_30s_and_contiguous():
    y = make_meeting([("A", 1.0, 80.0)], 82.0)
    iv, ch = vad_chunks(y, SR)
    assert len(iv) == 1 and len(ch) >= 3
    assert all(c.duration <= 30.0 + 1e-6 for c in ch)
    for a, b in zip(ch, ch[1:]):
        assert abs(a.end - b.start) < 1e-6                                   # no gaps, original timeline kept
    assert abs(ch[0].start - iv[0][0]) < 1e-6 and abs(ch[-1].end - iv[0][1]) < 1e-3

def test_split_prefers_quiet_point():
    sr = SR
    y = make_meeting([("A", 0.0, 29.0), ("B", 29.6, 58.0)], 58.5, noise=0.0005)   # pause at 29.0-29.6
    iv, ch = vad_chunks(y, sr, VADConfig(merge_gap_s=1.0))
    assert len(ch) == 2 and 28.9 < ch[0].end < 29.7

def test_normalize_peak():
    y = np.array([0.1, -0.2, 0.05], np.float32)
    assert abs(np.max(np.abs(normalize_peak(y))) - 0.95) < 1e-6
    z = np.zeros(10, np.float32)
    assert np.all(normalize_peak(z) == 0)                                   # silence is not amplified

def test_energy_blockwise_matches_direct():
    y = np.random.default_rng(1).standard_normal(SR * 3).astype(np.float32)
    e, hop, fr = frame_energy_db(y, SR, block=37)
    i = 100
    direct = 10 * np.log10(np.mean(y[i * 160: i * 160 + 480] ** 2) + 1e-10)
    assert abs(e[i] - direct) < 1e-3
