"""Held-out evaluation: clip-level WER, meeting-level WER (full pipeline segmentation), processing time,
and speaker-turn evaluation. Baseline and fine-tuned models see IDENTICAL audio, VAD chunks, decoding
settings and text normalisation. Reference annotations are used ONLY for scoring, never as model input."""
import json
import os
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from .align import align_to_turns
from .audio import load_audio
from .config import SR, VADConfig
from .diarization import Diarizer
from .export import fmt_time
from .metrics import corpus_wer, diarization_scores
from .vad import vad_chunks


def reference_text(turns_df: pd.DataFrame) -> str:
    """All reference words of a meeting in chronological order (overlapping speech included)."""
    d = turns_df.sort_values(["start_time", "end_time"])
    return " ".join(d.text.fillna("").astype(str))


def eval_clips(transcriber, df: pd.DataFrame, clip_index: Dict[str, str], limit: Optional[int] = None, hyp_path: Optional[str] = None):
    """Clip-level WER on test.csv (each clip = one reference segment, <=30 s)."""
    import soundfile as sf
    d = df.head(limit) if limit else df
    waves = [sf.read(clip_index[os.path.basename(p)], dtype="float32")[0] for p in d.clip_path]
    out = transcriber.transcribe_waveforms(waves)
    hyps = [t for t, _, _ in out]
    res = corpus_wer(d.text.tolist(), hyps)
    audio_s = float(d.duration.sum())
    res.update({"asr_seconds": transcriber.last_seconds, "audio_seconds": audio_s, "rtf": transcriber.last_seconds / max(audio_s, 1e-9), "n_clips": len(d)})
    if hyp_path:
        pd.DataFrame({"clip_path": d.clip_path, "reference": d.text, "hypothesis": hyps}).to_csv(hyp_path, index=False)
    return res


def eval_meetings(transcribers: Dict[str, object], ref_turns: pd.DataFrame, audio_dir: str, out_dir: str,
                  vad_cfg: Optional[VADConfig] = None, diarizer: Optional[Diarizer] = None, num_speakers: int = 4,
                  meetings: Optional[List[str]] = None, example_model: Optional[str] = None, log=print):
    vad_cfg = vad_cfg or VADConfig()
    os.makedirs(out_dir, exist_ok=True)
    meetings = meetings or sorted(ref_turns.meeting_id.unique())
    per = {name: {} for name in transcribers}
    diar_rows = []
    refs, hyps = {n: [] for n in transcribers}, {n: [] for n in transcribers}
    asr_time = {n: 0.0 for n in transcribers}
    total_audio = 0.0
    example_model = example_model or list(transcribers)[-1]
    for m in meetings:
        wav = os.path.join(audio_dir, f"{m}.Mix-Headset.wav")
        y, info = load_audio(wav)
        total_audio += info.duration_s
        iv, chunks = vad_chunks(y, SR, vad_cfg)                       # ONE segmentation shared by all models
        rd = ref_turns[ref_turns.meeting_id == m]
        ref_txt = reference_text(rd)
        log(f"[{m}] {info.duration_s / 60:.1f} min, {len(chunks)} chunks")
        cts_by_model = {}
        for name, tr in transcribers.items():
            cts = tr.transcribe_chunks(y, SR, chunks)
            cts_by_model[name] = cts
            hyp_txt = " ".join(c.text for c in cts)
            r = corpus_wer([ref_txt], [hyp_txt])
            r.update({"asr_seconds": tr.last_seconds, "audio_seconds": info.duration_s, "chunks": len(chunks)})
            per[name][m] = r
            refs[name].append(ref_txt); hyps[name].append(hyp_txt); asr_time[name] += tr.last_seconds
            with open(os.path.join(out_dir, f"hyp_{name}_{m}.txt"), "w", encoding="utf-8") as f:
                f.write(hyp_txt + "\n")
            log(f"    {name:10s} WER={r['wer']:.3f} asr={tr.last_seconds:.1f}s")
        if diarizer is not None:
            t0 = time.perf_counter()
            turns, dinfo = diarizer.run(y, SR, iv, num_speakers)
            dt = time.perf_counter() - t0
            sc = diarization_scores([(r.start_time, r.end_time, r.speaker) for r in rd.itertuples()],
                                    [(t.start, t.end, t.speaker) for t in turns], info.duration_s)
            sc.update({"meeting_id": m, "diar_seconds": dt, "n_turns": len(turns), "k_used": dinfo.get("k_used")})
            diar_rows.append(sc)
            log(f"    diarization agreement={sc['label_agreement']:.3f} DER(all)={sc['der_all']:.3f} DER(non-overlap)={sc['der_nonoverlap']:.3f}")
            if m == meetings[0]:                                      # example transcript (first test meeting)
                utts = align_to_turns(cts_by_model[example_model], turns)
                with open(os.path.join(out_dir, f"example_transcript_{m}.txt"), "w", encoding="utf-8") as f:
                    for u in utts:
                        f.write(f"[{fmt_time(u.start)} - {fmt_time(u.end)}] {u.speaker}: {u.text}\n")
                with open(os.path.join(out_dir, f"example_transcript_{m}.json"), "w", encoding="utf-8") as f:
                    json.dump([{"start": u.start, "end": u.end, "speaker": u.speaker, "text": u.text} for u in utts], f, indent=1)
    summary = {"meeting_level": {}, "diarization": {}}
    for n in transcribers:
        tot = corpus_wer(refs[n], hyps[n])
        tot.update({"asr_seconds": asr_time[n], "audio_seconds": total_audio, "rtf": asr_time[n] / max(total_audio, 1e-9)})
        summary["meeting_level"][n] = {"overall": tot, "per_meeting": per[n]}
    if diar_rows:
        w = np.array([r["ref_speech_s"] for r in diar_rows]); w = w / w.sum()
        keys = ["label_agreement", "der_all", "der_nonoverlap", "miss_all", "fa_all", "conf_all", "overlap_fraction_of_ref_speech"]
        summary["diarization"] = {"overall_weighted": {k: float(np.nansum([r[k] * wi for r, wi in zip(diar_rows, w)])) for k in keys},
                                  "per_meeting": [{k: v for k, v in r.items() if k != "speaker_map"} for r in diar_rows]}
    return summary
