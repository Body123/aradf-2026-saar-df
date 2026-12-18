# Training the SaAr-DF models

All twelve models were trained with [DeepFense](https://github.com/Yaselley/deepfense-framework)
(master branch, June 2026). `configs/` holds the exact configuration of each model; only file paths
were made relative. GPU training isn't bit-reproducible, so a retrained model will be close to the
released one, not identical.

## 1. Environment

```bash
conda create -n deepfense python=3.10 -y && conda activate deepfense
git clone https://github.com/Yaselley/deepfense-framework && pip install -e deepfense-framework
# The AntiDeepfake frontends are loaded with fairseq. Install it from source (the PyPI sdist is broken),
# without its dependencies, with the versions it needs pinned:
pip install "pip<24.1" omegaconf==2.0.6 hydra-core==1.0.7
git clone https://github.com/facebookresearch/fairseq && pip install --no-deps -e fairseq
bash training/deepfense_patches/apply_patches.sh deepfense-framework
```

`apply_patches.sh` adds two things to DeepFense:
- the `antideepfake` frontend, which loads `nii-yamagishilab/*-anti-deepfake` into fairseq wav2vec2 and
  layer-normalises each input waveform as the AntiDeepfake authors do;
- the `rand_crop_pad` augmentation (used by `ad-mms300m-pool-allext-crop`).

## 2. Data

Commands run from the folder you train in. The configs expect `data/parquets/*.parquet` there.

**ArA-DF 2026** ([ArabicSpeech/ArA-DF-2026](https://huggingface.co/datasets/ArabicSpeech/ArA-DF-2026)).
The train split (22,500 clips) is used for training and the dev split (21,000) for checkpoint selection.

```bash
hf download ArabicSpeech/ArA-DF-2026 --repo-type dataset --local-dir ArA-DF-2026 \
    --include "metadata/*" "data/train/*" "data/dev/*"
python training/data/extract_shards.py --aradf_root ArA-DF-2026 --split train
python training/data/extract_shards.py --aradf_root ArA-DF-2026 --split dev
python training/data/prep_aradf.py --aradf_root ArA-DF-2026 --out data/parquets
```

**External data** (used by the models whose names contain `asvspoof`, `ext` or `allext`):

| Parquet | Source | Clips |
|---|---|---:|
| `asvspoof2019_la_train` | [Bisher/ASVspoof_2019_LA](https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA), train split | 25,380 (2,580 bona fide) |
| `mlaad_spoof` | [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) (gated), Arabic subset `fake/ar/*`, as of July 2026 | 1,396 spoof |
| `arabicdf_spoof` | [AhmedAshrafMarzouk/arabic-deepfake-audio-spoofed](https://huggingface.co/datasets/AhmedAshrafMarzouk/arabic-deepfake-audio-spoofed), train split | 21,772 spoof |
| `arabicdf_bona` | [AhmedAshrafMarzouk/arabic-deepfake-audio-bonafide](https://huggingface.co/datasets/AhmedAshrafMarzouk/arabic-deepfake-audio-bonafide), train split | 9,530 bona fide |

```bash
hf download Bisher/ASVspoof_2019_LA --repo-type dataset --local-dir external/asvspoof2019_la
python training/data/build_hf_audio_parquet.py --hf_dir external/asvspoof2019_la \
    --audio_out external/asvspoof2019_la/audio --out data/parquets/asvspoof2019_la_train.parquet --splits train

hf download mueller91/MLAAD --repo-type dataset --include "fake/ar/*" --local-dir external/MLAAD
python training/data/build_mlaad_parquet.py --mlaad_root external/MLAAD --out data/parquets/mlaad_spoof.parquet

for kind in spoofed bonafide; do
  hf download AhmedAshrafMarzouk/arabic-deepfake-audio-$kind --repo-type dataset --local-dir external/arabic_df_$kind
done
python training/data/build_hf_audio_parquet.py --hf_dir external/arabic_df_spoofed --audio_out external/arabic_df_spoofed/audio \
    --out data/parquets/arabicdf_spoof.parquet --splits train --dataset_name ArabicDF_spoof
python training/data/build_hf_audio_parquet.py --hf_dir external/arabic_df_bonafide --audio_out external/arabic_df_bonafide/audio \
    --out data/parquets/arabicdf_bona.parquet --splits train --dataset_name ArabicDF_bona
```

**XLS-R 300M checkpoint** (for the three `xlsr300m-*` models):

```bash
hf download ArabicSpeech/ArA-DF-Baseline xlsr2_300m.pt --local-dir models/ArA-DF-Baseline
```

## 3. Train

```bash
python deepfense-framework/train.py --config training/configs/ad-mms300m-pool-ext.yaml
```

- **Outputs.** Each run writes `experiments/<name>_<timestamp>/` with `best_model.pth`, the
  checkpoint with the lowest EER on the dev split.
- **Hardware.** We trained on single NVIDIA A100 GPUs.
- **Batch size.** The XLS-R-1B models use batch size 16; all others use 32.
- **`ad-mms300m-pool-allext`.** The release uses the epoch-6 checkpoint of this run.

## 4. Package a trained model

```bash
python scripts/convert_deepfense_checkpoint.py --config experiments/<run>/config.yaml \
    --ckpt experiments/<run>/best_model.pth --out my_release/<name>
```

The output loads with `saardf.Member.from_pretrained("my_release", "<name>")`, so it runs with the
inference code in this repository. That code needs neither DeepFense nor fairseq.
