import numpy as np
from synth import make_meeting, BandEmbedder, SR
from meetingai.vad import vad_chunks
from meetingai.diarization import Diarizer, make_windows, cluster_embeddings, Turn
from meetingai.align import align_to_turns
from meetingai.textproc import ChunkText
from meetingai.metrics import diarization_scores, corpus_wer

PLAN = [("A", 1, 5), ("B", 6, 10), ("A", 11, 14), ("B", 15, 19), ("C", 20, 24), ("A", 25, 28)]

def test_make_windows_cover_and_bounds():
    w = make_windows([(0, 10)], 1.5, 0.75, 0.4)
    assert w[0][0] == 0 and abs(w[-1][1] - 10) < 1e-6 and all(b - a <= 1.5 + 1e-9 for a, b, _ in w)
    assert make_windows([(0, 0.2)], 1.5, 0.75, 0.4) == []
    assert make_windows([(0, 1.0)], 1.5, 0.75, 0.4) == [(0, 1.0, 0)]

def test_cluster_edge_cases():
    assert len(cluster_embeddings(np.zeros((0, 4)), 3)) == 0
    assert set(cluster_embeddings(np.random.rand(1, 4), 3)) == {0}
    e = np.vstack([np.tile([1, 0, 0.0], (5, 1)), np.tile([0, 1, 0.0], (5, 1))]) + 0.01
    lab = cluster_embeddings(e, 2)
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[9]

def test_diarization_end_to_end_synthetic_three_speakers():
    y = make_meeting(PLAN, 30.0)
    iv, _ = vad_chunks(y, SR)
    turns, info = Diarizer(BandEmbedder()).run(y, SR, iv, 3)
    ref = [(s, e, spk) for spk, s, e in PLAN]
    sc = diarization_scores(ref, [(t.start, t.end, t.speaker) for t in turns], 30.0)
    assert sc["label_agreement"] > 0.9, sc
    assert sc["der_nonoverlap"] < 0.15, sc
    assert {t.speaker for t in turns} == {"SPEAKER_1", "SPEAKER_2", "SPEAKER_3"}
    assert turns[0].speaker == "SPEAKER_1"                                   # labels numbered by first appearance
    assert all(a.end <= b.start + 1e-6 for a, b in zip(turns, turns[1:]))

def test_diarization_empty_and_k_larger_than_windows():
    d = Diarizer(BandEmbedder())
    assert d.run(np.zeros(SR, np.float32), SR, [], 3)[0] == []
    y = make_meeting([("A", 0.5, 1.2)], 2.0)
    turns, _ = d.run(y, SR, [(0.5, 1.2)], 4)
    assert len(turns) == 1

def test_alignment_splits_chunk_across_speakers_in_order():
    turns = [Turn(0, 4, "SPEAKER_1"), Turn(4, 8, "SPEAKER_2")]
    ch = [ChunkText(0, 8, "one two three four five six seven eight", "en")]
    u = align_to_turns(ch, turns)
    assert [(x.speaker, x.text) for x in u] == [("SPEAKER_1", "one two three four"), ("SPEAKER_2", "five six seven eight")]

def test_alignment_whole_chunk_merge_and_gaps_and_no_turns():
    turns = [Turn(0, 20, "SPEAKER_1")]
    ch = [ChunkText(0, 3, "hello there"), ChunkText(3.5, 6, "general kenobi"), ChunkText(30, 31, "late")]
    u = align_to_turns(ch, turns)
    assert u[0].text == "hello there general kenobi" and u[1].text == "late" and u[1].speaker == "SPEAKER_1"
    assert align_to_turns([ChunkText(0, 1, "x")], [])[0].speaker == "SPEAKER_1"
    assert align_to_turns([ChunkText(0, 1, "   ")], turns) == []

def test_alignment_lone_word_flip_absorbed():
    turns = [Turn(0, 2.1, "SPEAKER_1"), Turn(2.1, 2.5, "SPEAKER_2"), Turn(2.5, 5, "SPEAKER_1")]
    u = align_to_turns([ChunkText(0, 5, "a b c d e f g h i j")], turns)
    assert len(u) == 1 and u[0].speaker == "SPEAKER_1"

def test_diar_scores_perfect_swapped_labels_and_overlap():
    ref = [(0, 5, "A"), (5, 10, "B")]
    hyp = [(0, 5, "SPEAKER_2"), (5, 10, "SPEAKER_1")]                        # arbitrary IDs
    s = diarization_scores(ref, hyp, 10)
    assert s["label_agreement"] > 0.999 and s["der_all"] < 0.01
    ref_ov = [(0, 10, "A"), (5, 10, "B")]                                   # B overlaps A for 5 s
    hyp1 = [(0, 10, "X")]
    s2 = diarization_scores(ref_ov, hyp1, 10)
    assert abs(s2["overlap_fraction_of_ref_speech"] - 0.5) < 0.01
    assert abs(s2["miss_all"] - 5 / 15) < 0.01                               # 5 s of the second speaker is missed
    assert s2["der_nonoverlap"] < 0.01                                        # overlap excluded -> perfect

def test_diar_scores_miss_and_false_alarm():
    s = diarization_scores([(0, 10, "A")], [(5, 15, "X")], 15)
    assert abs(s["miss_all"] - 0.5) < 0.02 and abs(s["fa_all"] - 0.5) < 0.02

def test_wer():
    r = corpus_wer(["The cat sat on the mat", "Um hello world"], ["the cat sat on a mat", "hello world"])
    assert r["ref_words"] == 8 and r["sub"] == 1 and abs(r["wer"] - 1 / 8) < 1e-9
    assert corpus_wer(["Um"], ["anything"])["skipped_empty_ref"] == 1            # empty ref after normalisation skipped
    assert corpus_wer(["hello world"], [""])["wer"] == 1.0                        # empty hypothesis handled
