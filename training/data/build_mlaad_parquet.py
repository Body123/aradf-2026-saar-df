"""Build a DeepFense parquet from downloaded MLAAD audio (external SPOOF data).

MLAAD is entirely synthetic → every clip is label "spoof". We just glob the WAVs.
Adds out-of-domain TTS attack diversity (our KEY FINDING: unseen attacks are the bottleneck).

Prereq: MLAAD downloaded (gated — accept terms + huggingface-cli login first), e.g.:
    huggingface-cli download mueller91/MLAAD --repo-type dataset \
        --include "fake/ar/*" --local-dir external/MLAAD

Usage:
    python build_mlaad_parquet.py --mlaad_root external/MLAAD \
        --out data/parquets/mlaad_spoof.parquet [--max_per_model 0]
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlaad_root", required=True, help="dir containing fake/<lang>/<model>/*.wav")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_per_model", type=int, default=0,
                    help="cap clips per TTS model (0 = all). Use to balance training size.")
    args = ap.parse_args()

    root = Path(args.mlaad_root)
    wavs = sorted(root.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"no .wav under {root} (did the gated download run + authenticate?)")

    rows = []
    per_model = {}
    for w in wavs:
        model = w.parent.name           # TTS model dir
        if args.max_per_model:
            per_model[model] = per_model.get(model, 0) + 1
            if per_model[model] > args.max_per_model:
                continue
        rows.append({
            "ID": f"mlaad_{w.parent.parent.name}_{model}_{w.stem}",   # lang_model_stem
            "path": str(w.resolve()),
            "label": "spoof",
            "dataset_name": "MLAAD",
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"MLAAD -> {args.out}: {len(df)} spoof clips "
          f"across {df['ID'].str.split('_').str[1].nunique()} lang(s), "
          f"{len(per_model) or df['path'].map(lambda p: Path(p).parent.name).nunique()} TTS models")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
