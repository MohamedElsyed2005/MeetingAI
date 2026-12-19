"""WER and diarization metrics (label-matched, overlap-aware)."""
from typing import Dict, List, Sequence
import numpy as np
from .text_norm import normalize_text


def corpus_wer(refs: Sequence[str], hyps: Sequence[str], normalize: bool = True) -> Dict:
    """Corpus-level WER = total errors / total reference words, with the shared normaliser.
    Pairs whose reference is empty after normalisation are skipped and counted."""
    import jiwer
    R, H, skipped = [], [], 0
    for r, h in zip(refs, hyps):
        rn, hn = (normalize_text(r), normalize_text(h)) if normalize else (r, h)
        if not rn.strip():
            skipped += 1
            continue
        R.append(rn); H.append(hn)
    if not R:
        return {"wer": float("nan"), "n": 0, "ref_words": 0, "sub": 0, "del": 0, "ins": 0, "skipped_empty_ref": skipped}
    o = jiwer.process_words(R, H)
    ref_words = o.hits + o.substitutions + o.deletions
    return {"wer": float(o.wer), "n": len(R), "ref_words": int(ref_words), "sub": int(o.substitutions),
            "del": int(o.deletions), "ins": int(o.insertions), "skipped_empty_ref": skipped}


# diarization
def _frames(turns, n_frames: int, step: float, labels: List[str]):
    m = np.zeros((n_frames, len(labels)), dtype=bool)
    idx = {l: i for i, l in enumerate(labels)}
    for s, e, l in turns:
        a, b = int(round(s / step)), int(round(e / step))
        m[max(0, a):min(n_frames, b), idx[l]] = True
    return m


def diarization_scores(ref_turns, hyp_turns, duration_s: float, step: float = 0.01) -> Dict:
    """ref_turns / hyp_turns: iterables of (start, end, speaker). Speaker IDs are arbitrary, so
    hypothesis labels are mapped to reference speakers by the optimal one-to-one (Hungarian) match.

    Overlapping reference speech (>=2 simultaneous speakers) is handled in two ways, both reported:
      * `*_all`      : every frame counts; our single-label output can only ever get one of the
                       simultaneous speakers right (the rest is 'missed').
      * `*_nonoverlap`: frames with >=2 reference speakers are excluded from scoring.
    label_agreement = among frames with exactly one reference speaker AND a hypothesis speaker, the
    fraction whose mapped hypothesis label equals the reference speaker.
    """
    from scipy.optimize import linear_sum_assignment
    ref_turns, hyp_turns = list(ref_turns), list(hyp_turns)
    n = int(np.ceil(duration_s / step)) + 1
    rl = sorted({t[2] for t in ref_turns}); hl = sorted({t[2] for t in hyp_turns})
    R = _frames(ref_turns, n, step, rl) if rl else np.zeros((n, 0), bool)
    H = _frames(hyp_turns, n, step, hl) if hl else np.zeros((n, 0), bool)
    nr, nh = R.sum(1), H.sum(1)

    def score(mask):
        r, h = R[mask], H[mask]
        if r.shape[1] == 0 or h.shape[1] == 0:
            correct = np.zeros(mask.sum(), int); mapping = {}
        else:
            C = r.T.astype(np.int64) @ h.astype(np.int64)
            ri, hi = linear_sum_assignment(-C)
            mapping = {hl[j]: rl[i] for i, j in zip(ri, hi)}
            correct = sum((r[:, i] & h[:, j]).astype(int) for i, j in zip(ri, hi))
        a, b = r.sum(1), h.sum(1)
        tot = max(int(a.sum()), 1)
        miss = np.maximum(0, a - b).sum(); fa = np.maximum(0, b - a).sum()
        conf = (np.minimum(a, b) - correct).sum()
        return mapping, {"der": float((miss + fa + conf) / tot), "miss": float(miss / tot), "false_alarm": float(fa / tot),
                         "confusion": float(conf / tot), "ref_speech_s": float(a.sum() * step)}

    _, s_all = score(np.ones(n, bool))
    map_no, s_no = score(nr <= 1)
    # label agreement on single-speaker reference frames with hypothesis speech
    single = (nr == 1) & (nh >= 1)
    if single.any() and R.shape[1] and H.shape[1]:
        ref_lab = np.array(rl)[R[single].argmax(1)]
        hyp_lab = np.array([map_no.get(hl[j], None) for j in H[single].argmax(1)], dtype=object)
        agree = float(np.mean(ref_lab == hyp_lab))
    else:
        agree = float("nan")
    ref_speech = int((nr >= 1).sum())
    return {"label_agreement": agree,
            "der_all": s_all["der"], "miss_all": s_all["miss"], "fa_all": s_all["false_alarm"], "conf_all": s_all["confusion"],
            "der_nonoverlap": s_no["der"], "miss_nonoverlap": s_no["miss"], "fa_nonoverlap": s_no["false_alarm"], "conf_nonoverlap": s_no["confusion"],
            "overlap_fraction_of_ref_speech": float((nr >= 2).sum() / max(ref_speech, 1)),
            "ref_speech_s": ref_speech * step, "speaker_map": map_no}
