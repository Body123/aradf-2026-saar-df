#!/usr/bin/env python3
"""Unpack ArA-DF 2026 WebDataset shards into a flat folder of FLAC files.

  python extract_shards.py --aradf_root ArA-DF-2026 --split train
  python extract_shards.py --aradf_root ArA-DF-2026 --split dev

Reads <aradf_root>/data/<split>/<split>-*.tar, writes <out_root>/<split>/<id>.flac
(default out_root: <aradf_root>/data_extracted) and checks the count against the split's metadata.
"""
import argparse
import tarfile
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aradf_root", required=True, help="local copy of the ArabicSpeech/ArA-DF-2026 dataset repo")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out_root", default=None)
    args = ap.parse_args()

    root = Path(args.aradf_root)
    out_dir = Path(args.out_root or root / "data_extracted") / args.split
    tars = sorted((root / "data" / args.split).glob(f"{args.split}-*.tar"))
    if not tars:
        raise FileNotFoundError(f"no shards in {root / 'data' / args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    for tar in tars:
        with tarfile.open(tar) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".flac"):
                    m.name = Path(m.name).name  # flatten
                    tf.extract(m, out_dir)
                    n += 1
        print(f"  {tar.name}: {n} files so far")

    meta = root / "metadata" / f"{args.split}.parquet"
    if meta.is_file():
        expected = len(pd.read_parquet(meta, columns=["id"]))
        print(f"extracted {n} FLAC to {out_dir}: {'OK' if n == expected else f'MISMATCH (expected {expected})'}")
    else:
        print(f"extracted {n} FLAC to {out_dir}")


if __name__ == "__main__":
    main()
