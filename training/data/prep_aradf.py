#!/usr/bin/env python3
"""Build the DeepFense parquets for ArA-DF 2026: aradf_train.parquet (train) and aradf_val.parquet (dev).

  python prep_aradf.py --aradf_root ArA-DF-2026 --out data/parquets

Needs the FLAC files from extract_shards.py. Labels are written as strings ("bonafide"/"spoof") and
mapped by the config's label_map {bonafide: 1, spoof: 0}: fairseq pins omegaconf 2.0.6, which rejects
integer keys in a YAML label_map.
"""
import argparse
from pathlib import Path

import pandas as pd

LABEL_STR = {1: "bonafide", 0: "spoof"}


def build_split(root: Path, extract: Path, split: str) -> pd.DataFrame:
    df = pd.read_parquet(root / "metadata" / f"{split}.parquet")
    df["path"] = df["id"].map(lambda i: str((extract / split / f"{i}.flac").resolve()))
    df["label"] = df["label"].map(LABEL_STR)
    df["dataset_name"] = "ArADF"
    df = df.rename(columns={"id": "ID"})[["ID", "path", "label", "dataset_name"]]
    missing = [p for p in df["path"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)}/{len(df)} FLAC missing for {split} (e.g. {missing[0]}); "
                                f"run extract_shards.py --split {split}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aradf_root", required=True)
    ap.add_argument("--extract_root", default=None, help="default: <aradf_root>/data_extracted")
    ap.add_argument("--out", default="data/parquets")
    args = ap.parse_args()
    root = Path(args.aradf_root)
    extract = Path(args.extract_root or root / "data_extracted")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "aradf_train"), ("dev", "aradf_val")):
        df = build_split(root, extract, split)
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{split:5s} -> {out / (name + '.parquet')}: {len(df)} rows {df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
