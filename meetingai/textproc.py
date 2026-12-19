"""Post-processing of recognised text: hallucination-loop collapse and chunk-boundary de-duplication."""
import re
from dataclasses import dataclass, replace
from typing import List, Optional


@dataclass
class ChunkText:
    start: float
    end: float
    text: str
    language: Optional[str] = None
    lang_prob: Optional[float] = None


def _key(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def collapse_repeats(text: str, min_repeats: int = 4, keep: int = 2, max_n: int = 6) -> str:
    """Whisper sometimes loops ("thank you thank you thank you ..."). Collapse an n-gram that repeats
    >= min_repeats times in a row down to `keep` copies. Applied identically to every model."""
    toks = text.split()
    if len(toks) < min_repeats:
        return text
    keys = [_key(t) for t in toks]
    for n in range(1, max_n + 1):
        i, out_t, out_k = 0, [], []
        while i < len(toks):
            j = i
            while j + n <= len(toks) and keys[j:j + n] == keys[i:i + n] and any(keys[i:i + n]):
                j += n
            reps = (j - i) // n
            if reps >= min_repeats:
                out_t += toks[i:i + n * keep]
                out_k += keys[i:i + n * keep]
                i = j
            else:
                out_t.append(toks[i]); out_k.append(keys[i]); i += 1
        toks, keys = out_t, out_k
    return " ".join(toks)


def dedup_boundaries(chunks: List[ChunkText], max_gap_s: float = 1.0, min_words: int = 3,
                     contiguous_min_words: int = 2, max_words: int = 12) -> List[ChunkText]:
    """Remove text repeated at the seam of two consecutive chunks: if the last k words of chunk i equal
    the first k words of chunk i+1 (case/punctuation-insensitive), drop them from chunk i+1.
    Seams where the chunks touch (forced 30 s split, gap ~ 0) need only `contiguous_min_words`; other
    close seams need `min_words`, because natural meeting speech contains short genuine repeats
    ("the the", "I I")."""
    out: List[ChunkText] = []
    for c in chunks:
        words = c.text.split()
        if out and words:
            prev = out[-1]
            gap = c.start - prev.end
            if gap <= max_gap_s:
                need = contiguous_min_words if gap <= 0.05 else min_words
                pw = prev.text.split()
                pk, ck = [_key(w) for w in pw], [_key(w) for w in words]
                for k in range(min(max_words, len(pk), len(ck)), need - 1, -1):
                    if k >= need and pk[-k:] == ck[:k] and any(ck[:k]):
                        words = words[k:]
                        break
        out.append(replace(c, text=" ".join(words)))
    return out
