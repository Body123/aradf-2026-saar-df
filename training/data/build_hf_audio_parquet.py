"""Convert a downloaded Hugging Face audio dataset (parquet) -> DeepFense parquet (path + label).

Used for ASVspoof 2019 LA (Bisher/ASVspoof_2019_LA) and Arabic-DF
(AhmedAshrafMarzouk/arabic-deepfake-audio-spoofed and -bonafide).

HF audio datasets embed audio as an 'audio' column ({'bytes':..., 'path':...}) plus a label.
DeepFense needs on-disk files + a parquet with columns [path, label]. This extracts the audio
to .flac files and writes the DeepFense parquet, with string labels ("bonafide"/"spoof").

Schema-robust: auto-detects the audio column and the label column, and maps label values.
DOSS-style balancing: --max_per_class caps clips per label to avoid domination.

Usage:
    python build_hf_audio_parquet.py \
        --hf_dir external/asvspoof2019_la \
        --audio_out external/asvspoof2019_la/audio \
        --out data/parquets/asvspoof2019_la_train.parquet \
        --splits train [--max_per_class 0]
"""
import argparse, io, os
from pathlib import Path
import pandas as pd

LABEL_TO_STR = {
    0: "spoof", 1: "bonafide",           # common int encodings (varies! see note)
    "spoof": "spoof", "bonafide": "bonafide", "bona-fide": "bonafide", "genuine": "bonafide",
    "fake": "spoof", "real": "bonafide",
}


def find_cols(df):
    audio_col = next((c for c in df.columns if c.lower() in ("audio", "wav", "speech")), None)
    if audio_col is None:  # fall back: a column whose first value is a dict with 'bytes'
        for c in df.columns:
            v = df.iloc[0][c]
            if isinstance(v, dict) and ("bytes" in v or "array" in v):
                audio_col = c; break
    label_col = next((c for c in df.columns
                      if c.lower() in ("label", "key", "target", "is_spoof", "class", "attack_type_label")), None)
    return audio_col, label_col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_dir", required=True)
    ap.add_argument("--audio_out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--max_per_class", type=int, default=0)
    ap.add_argument("--dataset_name", default="ASVspoof2019LA",
                    help="value of the dataset_name column (DeepFense names datasets from the config, so it is informational)")
    args = ap.parse_args()

    import soundfile as sf
    hf = Path(args.hf_dir); aout = Path(args.audio_out); aout.mkdir(parents=True, exist_ok=True)
    files = []
    for sp in args.splits:
        files += list((hf / "data").glob(f"{sp}*.parquet")) or list(hf.glob(f"**/{sp}*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet for splits {args.splits} under {hf} (download still running?)")

    rows, per_class = [], {}
    for pf in files:
        df = pd.read_parquet(pf)
        acol, lcol = find_cols(df)
        # ASVspoof: derive label UNAMBIGUOUSLY from system_id ("-"/"" = bonafide, else spoof)
        use_sysid = "system_id" in df.columns
        print(f"[{pf.name}] rows={len(df)} cols={list(df.columns)} audio_col={acol} "
              f"label_col={'system_id' if use_sysid else lcol}")
        if acol is None or (lcol is None and not use_sysid):
            raise ValueError(f"could not detect audio/label columns in {pf.name}: {list(df.columns)}")
        for i, r in df.iterrows():
            if use_sysid:
                lab = "bonafide" if str(r["system_id"]).strip() in ("-", "", "bonafide") else "spoof"
            else:
                lab = LABEL_TO_STR.get(r[lcol], LABEL_TO_STR.get(str(r[lcol]).lower()))
            if lab is None:
                continue
            if args.max_per_class:
                per_class[lab] = per_class.get(lab, 0) + 1
                if per_class[lab] > args.max_per_class:
                    continue
            a = r[acol]
            data = a.get("bytes") if isinstance(a, dict) else None
            uid = f"asv19_{pf.stem}_{i}"
            outp = aout / f"{uid}.flac"
            if data:
                wav, sr = sf.read(io.BytesIO(data))
                sf.write(outp, wav, sr, format="FLAC")
            elif isinstance(a, dict) and a.get("path") and os.path.isfile(a["path"]):
                outp = Path(a["path"])
            else:
                continue
            rows.append({"ID": uid, "path": str(outp.resolve()), "label": lab, "dataset_name": args.dataset_name})

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"\nWROTE {args.out}: {len(out)} clips  labels={out['label'].value_counts().to_dict()}")
    print("NOTE: verify the int->label mapping (0=spoof,1=bonafide) matches this dataset's convention!")


if __name__ == "__main__":
    main()
