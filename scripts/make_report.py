"""Turn results/summary.json (produced by scripts/evaluate.py) into results/RESULTS.md. Numbers are copied, never invented."""
import json, os, sys

def pct(x): return f"{100 * x:.2f}%"

def main(path="results/summary.json"):
    s = json.load(open(path)); L = ["# MeetingAI - test results (auto-generated from summary.json)\n"]
    if "clip_level" in s:
        L += ["## Clip-level WER (test.csv: isolated, non-overlapping segments)\n", "| Model | WER | S | D | I | ref words | ASR time (s) | RTF |", "|---|---|---|---|---|---|---|---|"]
        for n, r in s["clip_level"].items():
            L.append(f"| {n} | {pct(r['wer'])} | {r['sub']} | {r['del']} | {r['ins']} | {r['ref_words']} | {r['asr_seconds']:.1f} | {r['rtf']:.3f} |")
    if "meeting_level" in s:
        L += ["\n## Meeting-level WER (full recordings: VAD -> chunks -> Whisper; reference = ALL reference words incl. overlapped speech)\n", "| Model | WER | S | D | I | ref words | ASR time (s) | RTF |", "|---|---|---|---|---|---|---|---|"]
        for n, d in s["meeting_level"].items():
            r = d["overall"]; L.append(f"| {n} | {pct(r['wer'])} | {r['sub']} | {r['del']} | {r['ins']} | {r['ref_words']} | {r['asr_seconds']:.1f} | {r['rtf']:.3f} |")
        L += ["\n### Per meeting\n", "| Meeting | " + " | ".join(s["meeting_level"]) + " |", "|---|" + "---|" * len(s["meeting_level"])]
        meetings = sorted(next(iter(s["meeting_level"].values()))["per_meeting"])
        for m in meetings:
            L.append(f"| {m} | " + " | ".join(pct(d["per_meeting"][m]["wer"]) for d in s["meeting_level"].values()) + " |")
    if s.get("diarization"):
        o = s["diarization"]["overall_weighted"]
        L += ["\n## Speaker diarization (ECAPA-TDNN + K-means, k=%s; speaker IDs mapped to reference by optimal assignment)\n" % s.get("num_speakers"),
              f"- label-matched agreement (single-speaker reference frames): **{pct(o['label_agreement'])}**",
              f"- DER excluding overlapped reference frames: **{pct(o['der_nonoverlap'])}**",
              f"- DER counting overlapped frames (single-label system must miss some): **{pct(o['der_all'])}** (miss {pct(o['miss_all'])}, false alarm {pct(o['fa_all'])}, confusion {pct(o['conf_all'])})",
              f"- fraction of reference speech that is overlapped: {pct(o['overlap_fraction_of_ref_speech'])}", "",
              "| Meeting | agreement | DER (non-overlap) | DER (all) |", "|---|---|---|---|"]
        for r in s["diarization"]["per_meeting"]:
            L.append(f"| {r['meeting_id']} | {pct(r['label_agreement'])} | {pct(r['der_nonoverlap'])} | {pct(r['der_all'])} |")
    out = os.path.join(os.path.dirname(path), "RESULTS.md"); open(out, "w").write("\n".join(L) + "\n"); print("wrote", out)

if __name__ == "__main__":
    main(*sys.argv[1:])
