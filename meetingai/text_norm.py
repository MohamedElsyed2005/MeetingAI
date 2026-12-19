"""Text normalisation.

ONE normaliser is used for the reference text AND for every model's output (baseline, fine-tuned,
multilingual) so WER comparisons are fair (PDF section 5: identical text normalisation).

`normalize_text`  -> used for scoring only.
`clean_label`     -> light cleaning of AMI training labels (keeps case/punctuation so Whisper keeps its
                     natural output style).
"""
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_to_words(n % 100))
    if n < 10 ** 6:
        return int_to_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + int_to_words(n % 1000))
    return " ".join(_ONES[int(d)] for d in str(n))


# Disfluencies / backchannels that Whisper-en often omits and AMI transcribes verbatim.
FILLERS = {"um", "uh", "uhm", "umm", "er", "erm", "mm", "mmm", "hmm", "hm", "mhm", "mmhmm", "hmmm"}

# Small British->American map: AMI references use British spelling, Whisper-en mostly American.
SPELLING = {
    "colour": "color", "colours": "color", "coloured": "colored", "colourful": "colorful",
    "favour": "favor", "favourite": "favorite", "favourites": "favorites", "behaviour": "behavior",
    "centre": "center", "centres": "centers", "metre": "meter", "metres": "meters",
    "programme": "program", "programmes": "programs", "organise": "organize", "organised": "organized",
    "realise": "realize", "realised": "realized", "recognise": "recognize", "analyse": "analyze",
    "grey": "gray", "labour": "labor", "neighbour": "neighbor", "honour": "honor", "licence": "license",
    "catalogue": "catalog", "defence": "defense", "practise": "practice", "whilst": "while",
    "cheque": "check", "tyre": "tire", "aluminium": "aluminum", "sceptical": "skeptical",
    "customise": "customize", "customised": "customized", "minimise": "minimize", "maximise": "maximize",
    "prioritise": "prioritize", "specialised": "specialized", "summarise": "summarize",
    "okay": "ok", "alright": "all right",
}


def _num_repl(m):
    return " " + int_to_words(int(m.group(0))) + " "


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    t = str(text).lower()
    t = t.replace("_", "")                                    # spelled letters: L_C_D_ -> lcd
    t = re.sub(r"\b(?:uh|mm|mhm|um|hm)[\s\-]+(?:huh|hmm|hm|mm|mhm|uh|um)\b", " ", t)   # "uh-huh", "mm-hmm"
    t = re.sub(r"([$€£])\s?(\d[\d,]*(?:\.\d+)?)", lambda m: m.group(2) + {"$": " dollars ", "€": " euros ", "£": " pounds "}[m.group(1)], t)
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)                   # 1,000 -> 1000
    t = re.sub(r"(\d)\s?%", r"\1 percent ", t)
    t = t.replace("&", " and ")
    t = re.sub(r"(\d)\.(\d)", r"\1 point \2", t)              # 2.5 -> 2 point 5
    t = re.sub(r"[-\u2010-\u2015]", " ", t)                    # hyphens / dashes split words
    t = re.sub(r"[^a-z0-9' ]", " ", t)                        # drop punctuation, keep apostrophes
    t = re.sub(r"\d+", _num_repl, t)                          # digits -> words
    toks = []
    for w in t.split():
        w = w.strip("'")
        if not w or w in FILLERS:
            continue
        toks.append(SPELLING.get(w, w))
    return " ".join(" ".join(toks).split())


_FILLER_RE = re.compile(r"\b(?:um+|uh+m?|erm?|mm+|hmm+|mhm)\b[,.]?\s*", re.I)


def clean_label(text: str, strip_fillers: bool = False) -> str:
    """Light cleaning of AMI reference text for training labels."""
    t = str(text).replace("_", "")
    if strip_fillers:
        t = _FILLER_RE.sub("", t)
    return " ".join(t.split()).strip()
