#!/usr/bin/env python3
"""EER of a prediction CSV against labels.

  python evaluate.py --pred predictions.csv --labels ArA-DF-2026/metadata/dev.parquet

--labels may be CSV or parquet with an id column (audio_id / id / ID) and a label column
(1 or "bonafide" = bona fide, 0 or "spoof" = spoof). Only ids present in both are scored.
"""
import argparse

import pandas as pd

from saardf.eer import compute_eer

LABELS = {1: 1, 0: 0, "1": 1, "0": 0, "bonafide": 1, "bona-fide": 1, "spoof": 0}


def _read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def _col(df, options, what):
    for c in options:
        if c in df.columns:
            return c
    raise SystemExit(f"no {what} column among {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()

    pred = _read(args.pred)
    lab = _read(args.labels)
    pid = _col(pred, ["audio_id", "id", "ID"], "id")
    lid = _col(lab, ["audio_id", "id", "ID"], "id")
    lcol = _col(lab, ["label", "labels", "target"], "label")
    lab = lab[[lid, lcol]].rename(columns={lid: "audio_id", lcol: "y"})
    lab["y"] = lab["y"].map(lambda v: LABELS.get(v, LABELS.get(str(v).lower())))
    df = pred.rename(columns={pid: "audio_id"}).merge(lab, on="audio_id", how="inner")
    if df["y"].isna().any():
        raise SystemExit("some labels could not be mapped to bonafide/spoof")
    eer, thr = compute_eer(df["logit"].to_numpy(), df["y"].astype(int).to_numpy())
    print(f"scored {len(df)} of {len(pred)} predictions "
          f"(bona fide {int(df['y'].sum())}, spoof {int((df['y'] == 0).sum())})")
    print(f"EER = {100 * eer:.4f} %   threshold at EER = {thr:.6f}")


if __name__ == "__main__":
    main()
