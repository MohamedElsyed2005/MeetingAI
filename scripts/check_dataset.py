"""Audit the prepared AMI dataset against the university PDF. Run on Kaggle or locally.
   python scripts/check_dataset.py --root /kaggle/input/ami-dataset-prepared
Exit code 1 if any check fails."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from meetingai.paths import build_clip_index, find_audio_dir, find_dataset_root

SPLITS = {"train": ["ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009", "ES2010", "ES2012", "ES2013", "ES2015", "ES2016"],
          "val": ["ES2003", "ES2011"], "test": ["ES2004", "ES2014"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root"); a = ap.parse_args()
    root = find_dataset_root(a.root); ok = True
    print("ROOT:", root)

    def check(cond, msg):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + msg); ok &= bool(cond)

    try:
        import soundfile as sf
    except ImportError:
        sf = None
    idx = build_clip_index(root); print("clips indexed:", len(idx))
    dfs = {s: pd.read_csv(os.path.join(root, f"{s}.csv")) for s in SPLITS}
    for s, df in dfs.items():
        miss = sum(os.path.basename(p) not in idx for p in df.clip_path)
        check(miss == 0, f"{s}: all {len(df)} clips exist (missing={miss})")
        check(df.duration.max() <= 30.0 and df.duration.min() > 0.2, f"{s}: durations in (0.2, 30] s  (min={df.duration.min():.2f}, max={df.duration.max():.2f})")
        check(df.text.fillna("").str.contains("[A-Za-z0-9]").all(), f"{s}: no empty transcripts")
        check(set(df.meeting_id.str[:6]) == set(SPLITS[s]) and df.meeting_id.nunique() == 4 * len(SPLITS[s]),
              f"{s}: sessions match the official split ({df.meeting_id.nunique()} meetings)")
        if sf:
            sample = df.clip_path.iloc[0]; i = sf.info(idx[os.path.basename(sample)])
            check(i.samplerate == 16000 and i.channels == 1, f"{s}: sample clip is 16 kHz mono")
        print(f"      {s}: {len(df)} clips, {df.duration.sum() / 3600:.2f} h")
    check(not (set(dfs['train'].meeting_id.str[:6]) & set(dfs['test'].meeting_id.str[:6])) and
          not (set(dfs['val'].meeting_id.str[:6]) & set(dfs['test'].meeting_id.str[:6])) and
          not (set(dfs['train'].meeting_id.str[:6]) & set(dfs['val'].meeting_id.str[:6])), "no session leakage between splits")
    ref = pd.read_csv(os.path.join(root, "test_reference_turns.csv"))
    check(ref.meeting_id.nunique() == 8, "test_reference_turns.csv covers 8 test meetings")
    print(f"      reference turns: {len(ref)}, flagged overlapping: {ref.is_overlapping.mean():.1%}")
    ad = find_audio_dir(root)
    wavs = sorted(f for f in os.listdir(ad)) if ad else []
    check(len(wavs) == 8, f"8 full test WAVs present ({len(wavs)} found in {ad})")
    if wavs and sf:
        i = sf.info(os.path.join(ad, wavs[0])); check(i.samplerate == 16000, f"test WAV sample rate = {i.samplerate}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
