from meetingai.text_norm import normalize_text, clean_label, int_to_words

def test_basic_case_punct():
    assert normalize_text("Okay, so it's Fine.") == "ok so it's fine"

def test_fillers_and_backchannels_removed():
    assert normalize_text("Um I think uh yes. Mm-hmm.") == "i think yes"
    assert normalize_text("Uh-huh") == ""

def test_spelled_letters():
    assert normalize_text("the L_C_D_ and T_V_") == "the lcd and tv"
    assert normalize_text("F_ eight?") == "f eight"

def test_numbers_and_money():
    assert normalize_text("25 euros") == "twenty five euros"
    assert normalize_text("€25") == "twenty five euros"
    assert normalize_text("2.5 percent") == "two point five percent"
    assert normalize_text("50%") == "fifty percent"
    assert int_to_words(1234) == "one thousand two hundred thirty four"

def test_british_spelling_and_hyphen():
    assert normalize_text("Colour stand-by") == "color stand by"

def test_none_and_empty():
    assert normalize_text(None) == "" and normalize_text("  ") == ""

def test_clean_label():
    assert clean_label("F_ eight?") == "F eight?"
    assert clean_label("Um, so what?", strip_fillers=True) == "so what?"
    assert clean_label("Um, so what?") == "Um, so what?"
