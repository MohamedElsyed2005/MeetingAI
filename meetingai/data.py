"""Training data utilities for Whisper fine-tuning (torch-free until the Trainer asks for tensors)."""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from .config import SR
from .text_norm import clean_label


def load_split(root: str, split: str) -> pd.DataFrame:
    import os
    return pd.read_csv(os.path.join(root, f"{split}.csv"))


def filter_training_rows(df: pd.DataFrame, clip_index: Dict[str, str], min_dur=0.2, max_dur=30.0,
                         strip_fillers=False):
    """Keep only valid clips: file exists, 0.2 < duration <= 30 s, non-empty cleaned text, not overlapping.
    Returns (filtered_df_with_abs_path_and_label, report_dict)."""
    import os
    d = df.copy()
    n0 = len(d)
    d["path"] = d.clip_path.map(lambda p: clip_index.get(os.path.basename(p)))
    d["label"] = d.text.fillna("").map(lambda t: clean_label(t, strip_fillers))
    rep = {"rows": n0}
    m = d.path.notna(); rep["missing_file"] = int((~m).sum()); d = d[m]
    m = (d.duration > min_dur) & (d.duration <= max_dur); rep["bad_duration"] = int((~m).sum()); d = d[m]
    m = d.label.str.contains(r"[A-Za-z0-9]"); rep["empty_text"] = int((~m).sum()); d = d[m]
    rep["kept"] = len(d)
    return d.reset_index(drop=True), rep


class AMIClipDataset:
    """Map-style dataset: audio -> log-Mel input_features (Whisper processor), text -> label token ids."""

    def __init__(self, df: pd.DataFrame, processor, preload: bool = True):
        import soundfile as sf
        self.df, self.proc, self._sf = df.reset_index(drop=True), processor, sf
        self.audio: List[Optional[np.ndarray]] = [None] * len(self.df)
        if preload:
            for i in range(len(self.df)):
                self.audio[i] = self._read(i)

    def _read(self, i):
        y, sr = self._sf.read(self.df.path[i], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        assert sr == SR, f"expected {SR} Hz, got {sr} for {self.df.path[i]}"
        return y

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        y = self.audio[i] if self.audio[i] is not None else self._read(i)
        feats = self.proc.feature_extractor(y, sampling_rate=SR).input_features[0]
        labels = self.proc.tokenizer(self.df.label[i]).input_ids          # <|sot|><|notimestamps|> text <|eot|>
        return {"input_features": feats, "labels": labels}


@dataclass
class WhisperCollator:
    """Pads inputs and labels. Label padding = -100 so it is ignored by the cross-entropy loss.
    The leading decoder-start token is stripped because the model prepends it when shifting labels."""
    decoder_start_token_id: int
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict]):
        x = np.stack([np.asarray(f["input_features"], dtype=np.float32) for f in features])
        labs = [list(f["labels"]) for f in features]
        L = max(len(l) for l in labs)
        arr = np.full((len(labs), L), -100, dtype=np.int64)
        for i, l in enumerate(labs):
            arr[i, :len(l)] = l
        if (arr[:, 0] == self.decoder_start_token_id).all():
            arr = arr[:, 1:]
        if self.return_tensors == "pt":
            import torch
            return {"input_features": torch.from_numpy(x), "labels": torch.from_numpy(arr)}
        return {"input_features": x, "labels": arr}
