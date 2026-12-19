"""Locate the prepared AMI dataset regardless of Kaggle's auto-extraction nesting
(e.g. clips/clips/train/..., annotations/annotations/...)."""
import os
from typing import Dict, Optional


def find_dataset_root(hint: Optional[str] = None) -> str:
    """Directory that contains train.csv / val.csv / test.csv."""
    candidates = []
    if hint:
        candidates.append(hint)
    candidates += ["/kaggle/input/ami-dataset-prepared", "/kaggle/working/ami_prepared", "data/ami_prepared", "."]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "train.csv")):
            return c
    for base in ([hint] if hint else []) + ["/kaggle/input", "data", "."]:
        if base and os.path.isdir(base):
            for dp, _dn, fn in os.walk(base):
                if "train.csv" in fn and "val.csv" in fn:
                    return dp
    raise FileNotFoundError(
        "Could not find train.csv. Pass --root pointing at the folder that contains train.csv/val.csv/test.csv.")


def build_clip_index(root: str) -> Dict[str, str]:
    """Map clip basename -> absolute path. Clip basenames (ES2002a_B_0000.wav) are unique, so indexing by
    basename is immune to any folder nesting. One os.walk, a few thousand files."""
    idx: Dict[str, str] = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            if f.endswith(".wav") and "_" in f and "Mix-Headset" not in f:
                idx[f] = os.path.join(dp, f)
    if not idx:
        zips = [f for f in os.listdir(root) if f.endswith(".zip")]
        hint = f" Found zips {zips}: extract clips.zip first." if zips else ""
        raise FileNotFoundError(f"No clip WAVs under {root}.{hint}")
    return idx


def resolve_clip(index: Dict[str, str], clip_path: str) -> Optional[str]:
    return index.get(os.path.basename(clip_path))


def find_audio_dir(root: str) -> Optional[str]:
    for dp, _dn, fn in os.walk(root):
        if any(f.endswith(".Mix-Headset.wav") for f in fn):
            return dp
    return None
