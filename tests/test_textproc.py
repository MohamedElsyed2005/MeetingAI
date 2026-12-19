from meetingai.textproc import ChunkText, dedup_boundaries, collapse_repeats

def test_dedup_contiguous_seam():
    cs = [ChunkText(0, 30, "we should make the remote control simple and"),
          ChunkText(30, 40, "simple and friendly for the user")]
    out = dedup_boundaries(cs)
    assert out[1].text == "friendly for the user" and out[0].text.startswith("we should")

def test_dedup_case_and_punct_insensitive():
    cs = [ChunkText(0, 10, "so the buttons, are Big."), ChunkText(10, 12, "are big. And red.")]
    assert dedup_boundaries(cs)[1].text == "And red."

def test_no_dedup_for_short_genuine_repeat_across_pause():
    cs = [ChunkText(0, 5, "yeah the"), ChunkText(5.5, 8, "the colour is nice")]       # 1-word repeat, gap 0.5
    assert dedup_boundaries(cs)[1].text == "the colour is nice"

def test_no_dedup_when_far_apart():
    cs = [ChunkText(0, 5, "i think we should do it"), ChunkText(20, 25, "we should do it later")]
    assert dedup_boundaries(cs)[1].text == "we should do it later"

def test_collapse_repeats():
    assert collapse_repeats("thank you " * 10).split() == ["thank", "you", "thank", "you"]
    assert collapse_repeats("the the the cat") == "the the the cat"                    # genuine disfluency untouched
