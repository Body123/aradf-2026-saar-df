"""Score audio files with SaAr-DF and write a CSV (the `saardf-predict` command).

Examples
--------
  # a few files, full system (downloads ~28 GB of weights once)
  saardf-predict clip1.wav clip2.mp3

  # light single-model version (~1.3 GB)
  saardf-predict clip1.wav --members lite

  # ArA-DF 2026 Track-1 submission (CodaBench format: audio_id,logit)
  saardf-predict data/track-1_test --ext flac --output track1_preds.csv
  zip submission.zip track1_preds.csv

The score (column ``logit``) is the weighted mean of the members' bona-fide logits: higher means
more likely real speech. It is a raw logit, not a probability, and 0 is not a decision boundary.
The system was built to rank clips (EER), so it ships without a fixed cut-off: pass
``--threshold T`` to add a bonafide/spoof column (evaluate.py reports the EER threshold on your own
labelled data).
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

from .audio import list_audio
from .ensemble import DEFAULT_REPO, SaArDF


def _write_csv(path: Path, ids, scores, decisions=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_id", "logit"] + (["decision"] if decisions is not None else []))
        for i, uid in enumerate(ids):
            row = [uid, repr(float(scores[i]))]
            if decisions is not None:
                row.append(decisions[i])
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="audio files and/or folders (searched recursively)")
    ap.add_argument("--output", default="predictions.csv", help="output CSV (default: predictions.csv)")
    ap.add_argument("--model", default=DEFAULT_REPO,
                    help=f"Hugging Face repo id or local release folder (default: {DEFAULT_REPO})")
    ap.add_argument("--members", default="full",
                    help="preset (full, lite) or comma-separated member names (default: full)")
    ap.add_argument("--revision", default=None, help="Hugging Face revision (branch, tag or commit)")
    ap.add_argument("--ext", default=None, help="only this extension inside folders, e.g. flac")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda if available)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="add a decision column: bonafide if score >= threshold, else spoof")
    ap.add_argument("--per_member_dir", default=None,
                    help="also write one CSV per member into this folder")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    files = list_audio(args.inputs, args.ext)
    if not files:
        sys.exit("no audio files found")
    ids = [f.stem for f in files]
    if len(set(ids)) != len(ids):
        sys.exit("two input files share a file name (stem); audio_id would be ambiguous")

    det = SaArDF(args.model, args.members, args.device, args.revision)
    logging.info("%d files | members: %s | device: %s", len(files),
                 ", ".join(f"{n} x{w:g}" for n, w in det.weights.items()), det.device)

    out = det.predict(files, batch_size=args.batch_size, num_workers=args.num_workers)
    decisions = None
    if args.threshold is not None:
        decisions = ["bonafide" if s >= args.threshold else "spoof" for s in out["score"]]
    _write_csv(Path(args.output), out["audio_id"], out["score"], decisions)
    if args.per_member_dir:
        for name, s in out["members"].items():
            _write_csv(Path(args.per_member_dir) / f"{name}.csv", out["audio_id"], s)
    skipped = len(files) - len(out["audio_id"])
    logging.info("wrote %d rows to %s%s", len(out["audio_id"]), args.output,
                 f" ({skipped} unreadable files skipped)" if skipped else "")

    if len(out["audio_id"]) <= 20:
        for i, uid in enumerate(out["audio_id"]):
            verdict = f"  -> {decisions[i]}" if decisions is not None else ""
            print(f"{uid}\t{out['score'][i]:.4f}{verdict}")


if __name__ == "__main__":
    main()
