"""Align recognised text (per VAD chunk) to speaker turns by timestamp overlap; chronological output.

Whisper gives text per chunk, not per word. Inside a chunk, words are assumed to be spread uniformly
over the chunk's duration; each word takes the speaker whose turn covers its estimated time (nearest
turn if none does). A chunk lying inside one turn is assigned whole. This is an approximation and is
documented in the README (it is exact when chunk boundaries coincide with speaker changes).
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence
from .textproc import ChunkText
from .diarization import Turn


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    language: Optional[str] = None


def _speaker_at(t: float, turns: Sequence[Turn]) -> str:
    best, bd = turns[0], float("inf")
    for tr in turns:
        d = 0.0 if tr.start <= t <= tr.end else min(abs(t - tr.start), abs(t - tr.end))
        if d < bd:
            best, bd = tr, d
            if d == 0.0:
                break
    return best.speaker


def align_to_turns(chunks: Sequence[ChunkText], turns: Sequence[Turn], merge_gap_s: float = 1.0,
                   default_speaker: str = "SPEAKER_1") -> List[Utterance]:
    pieces: List[Utterance] = []
    for c in sorted(chunks, key=lambda c: c.start):
        words = c.text.split()
        if not words:
            continue
        if not turns:
            pieces.append(Utterance(c.start, c.end, default_speaker, c.text, c.language))
            continue
        n, dur = len(words), max(c.end - c.start, 1e-6)
        spk = [_speaker_at(c.start + (i + 0.5) / n * dur, turns) for i in range(n)]
        # absorb a lone word flipped inside a run (A A B A A -> all A): avoids 1-word fragments
        for i in range(1, n - 1):
            if spk[i - 1] == spk[i + 1] != spk[i]:
                spk[i] = spk[i - 1]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and spk[j + 1] == spk[i]:
                j += 1
            pieces.append(Utterance(round(c.start + i / n * dur, 3), round(c.start + (j + 1) / n * dur, 3),
                                    spk[i], " ".join(words[i:j + 1]), c.language))
            i = j + 1
    merged: List[Utterance] = []
    for p in pieces:
        m = merged[-1] if merged else None
        if m and m.speaker == p.speaker and m.language == p.language and p.start - m.end <= merge_gap_s:
            m.end, m.text = max(m.end, p.end), m.text + " " + p.text
        else:
            merged.append(Utterance(p.start, p.end, p.speaker, p.text, p.language))
    return sorted(merged, key=lambda u: (u.start, u.end))
