"""TXT / JSON export of a MeetingResult."""
import json
import os
import tempfile


def fmt_time(t: float) -> str:
    t = max(0.0, float(t)); h, r = divmod(int(t), 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{int(round((t - int(t)) * 1000)) % 1000:03d}"


def to_txt(result) -> str:
    lines = [f"# MeetingAI transcript - {result.file_name}", f"# model: {result.model_label} | speakers: {result.num_speakers} | duration: {fmt_time(result.duration_s)}"]
    for u in result.utterances:
        lang = f" [{u.language}]" if u.language else ""
        lines.append(f"[{fmt_time(u.start)} - {fmt_time(u.end)}] {u.speaker}{lang}: {u.text}")
    if not result.utterances:
        lines.append("(no speech detected)")
    return "\n".join(lines) + "\n"


def to_json(result) -> str:
    d = {"file": result.file_name, "duration_s": round(result.duration_s, 3), "model": result.model_label,
         "num_speakers_requested": result.num_speakers, "timings_s": {k: round(v, 3) for k, v in result.timings.items()},
         "vad": result.vad_cfg, "warnings": result.warnings,
         "utterances": [{"start": round(u.start, 3), "end": round(u.end, 3), "speaker": u.speaker,
                         "language": u.language, "text": u.text} for u in result.utterances]}
    return json.dumps(d, indent=2, ensure_ascii=False)


def write_exports(result, out_dir=None):
    out_dir = out_dir or tempfile.mkdtemp(prefix="meetingai_")
    stem = os.path.splitext(result.file_name)[0] or "transcript"
    p_txt, p_json = os.path.join(out_dir, stem + ".txt"), os.path.join(out_dir, stem + ".json")
    with open(p_txt, "w", encoding="utf-8") as f:
        f.write(to_txt(result))
    with open(p_json, "w", encoding="utf-8") as f:
        f.write(to_json(result))
    return p_txt, p_json
