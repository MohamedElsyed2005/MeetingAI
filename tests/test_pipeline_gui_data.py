"""Integration tests with a fake ASR + stand-in embedder (no model downloads needed)."""
import json, os
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from synth import make_meeting, BandEmbedder, SR
from meetingai.audio import AudioError, load_audio
from meetingai.pipeline import MeetingPipeline
from meetingai.textproc import ChunkText, dedup_boundaries
from meetingai.config import VADConfig

PLAN = [("A", 1, 5), ("B", 5.3, 9), ("A", 12, 16), ("C", 17, 21)]


class FakeASR:
    last_seconds = 0.01
    def transcribe_chunks(self, y, sr, chunks, progress=None):
        out = [ChunkText(c.start, c.end, " ".join(f"w{c.index}_{i}" for i in range(int(c.duration * 2))), None) for c in chunks]
        if progress: progress(1.0)
        return dedup_boundaries(out)


class FakeRegistry:
    def asr(self, key): return FakeASR()
    def embedder(self): return BandEmbedder()


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "meeting.wav"
    sf.write(p, make_meeting(PLAN, 23.0), SR)
    return str(p)


def test_pipeline_end_to_end(wav):
    res = MeetingPipeline(FakeRegistry()).run(wav, "baseline", 3)
    assert res.utterances and res.turns and res.chunks
    assert {u.speaker for u in res.utterances} == {"SPEAKER_1", "SPEAKER_2", "SPEAKER_3"}
    starts = [u.start for u in res.utterances]
    assert starts == sorted(starts)                                      # chronological
    assert all(0 <= u.start < u.end <= res.duration_s + 0.5 for u in res.utterances)
    assert set(res.timings) >= {"load", "vad", "asr", "diarization", "total"}


def test_pipeline_silence_and_bad_inputs(tmp_path):
    p = tmp_path / "silence.wav"; sf.write(p, np.zeros(SR * 4, np.float32), SR)
    res = MeetingPipeline(FakeRegistry()).run(str(p), "baseline", 2)
    assert res.utterances == [] and "No speech" in res.warnings[0]
    with pytest.raises(AudioError): MeetingPipeline(FakeRegistry()).run(str(tmp_path / "missing.wav"), "baseline", 2)
    bad = tmp_path / "bad.wav"; bad.write_bytes(b"this is not audio")
    with pytest.raises(AudioError): load_audio(str(bad))
    empty = tmp_path / "empty.wav"; empty.write_bytes(b"")
    with pytest.raises(AudioError): load_audio(str(empty))
    with pytest.raises(ValueError): MeetingPipeline(FakeRegistry()).run(str(p), "baseline", 7)


def test_load_audio_resamples_to_mono_16k_and_normalises(tmp_path):
    p = tmp_path / "st.wav"
    t = np.arange(44100 * 2) / 44100
    st = np.stack([0.1 * np.sin(2 * np.pi * 440 * t), 0.05 * np.sin(2 * np.pi * 880 * t)], 1).astype(np.float32)
    sf.write(p, st, 44100)
    y, info = load_audio(str(p))
    assert y.ndim == 1 and abs(len(y) - 2 * SR) <= 2 and abs(np.max(np.abs(y)) - 0.95) < 1e-3 and abs(info.duration_s - 2.0) < 1e-3


def test_export_and_gui_handlers(wav, tmp_path):
    from meetingai.gui import MeetingAIApp, render_transcript
    app = MeetingAIApp(MeetingPipeline(FakeRegistry()))
    status, html_, f_txt, f_json, res, details = app.analyze(wav, "baseline", 3, 12, 0.4, 0.25)
    assert status.startswith("✅") and os.path.isfile(f_txt) and os.path.isfile(f_json)
    d = json.load(open(f_json, encoding="utf-8"))
    assert d["utterances"] and {"start", "end", "speaker", "language", "text"} <= set(d["utterances"][0])
    assert "SPEAKER_1" in open(f_txt, encoding="utf-8").read()
    # search: highlight + filter
    word = res.utterances[0].text.split()[0]
    assert "<mark>" in render_transcript(res, word)
    assert "No lines match" in render_transcript(res, "zzzzqqq", only_matches=True)
    # error handling in the UI layer
    assert "Please upload" in app.analyze(None, "baseline", 2, 12, .4, .25)[0]
    assert "Invalid audio" in app.analyze(str(tmp_path / "nope.wav"), "baseline", 2, 12, .4, .25)[0]
    fw, fs, fm, msg = app.plots(wav, 0, 20)
    assert fw is not None and fs is not None and fm is not None and "16 kHz" in msg
    app.build()                                                          # layout constructs without error


def test_registry_reports_missing_finetuned_checkpoint(tmp_path):
    from meetingai.pipeline import ModelRegistry
    with pytest.raises(FileNotFoundError, match="Fine-tuned checkpoint"):
        ModelRegistry(finetuned_path=str(tmp_path / "nope")).asr("finetuned")


# ------------------------------------------------------------------ data / training utilities on the REAL csv files
CSV = os.path.join(os.path.dirname(__file__), "..", "data", "csv")


def _fake_index(df):
    return {os.path.basename(p): "/x/" + os.path.basename(p) for p in df.clip_path}


def test_training_filter_on_real_train_csv():
    from meetingai.data import filter_training_rows
    df = pd.read_csv(os.path.join(CSV, "train.csv"))
    out, rep = filter_training_rows(df, _fake_index(df))
    assert rep["rows"] == 3109 and rep["missing_file"] == 0 and rep["kept"] == len(out)
    assert out.duration.max() <= 30 and out.duration.min() > 0.2
    assert not out.label.str.contains("_").any() and out.label.str.len().min() > 0
    idx = _fake_index(df); idx.pop(next(iter(idx)))
    assert filter_training_rows(df, idx)[1]["missing_file"] == 1


def test_splits_have_no_session_leakage():
    s = {k: set(pd.read_csv(os.path.join(CSV, f"{k}.csv")).meeting_id.str[:6]) for k in ("train", "val", "test")}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    assert len(s["train"]) == 11 and s["val"] == {"ES2003", "ES2011"} and s["test"] == {"ES2004", "ES2014"}


def test_collator_masks_padding_and_strips_start_token():
    from meetingai.data import WhisperCollator
    c = WhisperCollator(decoder_start_token_id=50257, return_tensors="np")
    feats = [{"input_features": np.zeros((80, 3000)), "labels": [50257, 50362, 11, 12, 13, 50256]},
             {"input_features": np.zeros((80, 3000)), "labels": [50257, 50362, 21, 50256]}]
    b = c(feats)
    assert b["input_features"].shape == (2, 80, 3000)
    assert b["labels"].tolist() == [[50362, 11, 12, 13, 50256], [50362, 21, 50256, -100, -100]]


def test_evaluation_plumbing_with_fake_transcriber(tmp_path):
    from meetingai.evaluation import eval_meetings, reference_text
    from meetingai.diarization import Diarizer
    sf.write(tmp_path / "MTG1.Mix-Headset.wav", make_meeting(PLAN, 23.0), SR)
    ref = pd.DataFrame([dict(meeting_id="MTG1", speaker=s, start_time=a, end_time=b, duration=b - a, text="hello world", is_overlapping=False) for s, a, b in PLAN])

    class Echo:
        last_seconds = 0.5
        def transcribe_chunks(self, y, sr, chunks, progress=None):
            return [ChunkText(c.start, c.end, "hello world hello world", None) for c in chunks]
    s = eval_meetings({"a": Echo()}, ref, str(tmp_path), str(tmp_path / "out"), diarizer=Diarizer(BandEmbedder()), num_speakers=3, log=lambda *_: None)
    assert reference_text(ref) == "hello world hello world hello world hello world"
    assert s["meeting_level"]["a"]["overall"]["ref_words"] == 8
    assert 0.0 <= s["meeting_level"]["a"]["overall"]["wer"] <= 1.5
    assert s["diarization"]["overall_weighted"]["label_agreement"] > 0.85
    assert os.path.isfile(tmp_path / "out" / "example_transcript_MTG1.txt")
