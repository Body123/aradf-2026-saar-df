# Third-party code and models

## Code in this repository

| File(s) | Source | Licence |
|---|---|---|
| `saardf/wav2vec2.py` | [DeepFense](https://github.com/Yaselley/deepfense-framework) `models/modules/fairseq_local/models.py`, a reimplementation of [fairseq](https://github.com/facebookresearch/fairseq) wav2vec2 | Apache-2.0 (Copyright 2025 DeepFense Team); fairseq is MIT (Copyright (c) Facebook, Inc. and its affiliates) |
| `saardf/aasist.py` | DeepFense `models/backends/aasist.py`, adapted from [AASIST](https://github.com/clovaai/aasist) | Apache-2.0 (DeepFense); AASIST is MIT (Copyright (c) 2021-present NAVER Corp.) |
| `saardf/tcm.py`, `saardf/conformer.py` | DeepFense `models/backends/tcm.py` and `models/modules/conformer/conformer.py`, adapted from [tcm_add](https://github.com/ductuantruong/tcm_add) | Apache-2.0 (DeepFense); tcm_add is MIT (Copyright (c) 2024 Truong Duc Tuan) |
| `training/deepfense_patches/antideepfake_w2v_configs.py` | [AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake) | BSD-3-Clause (Copyright (c) 2025, Yamagishi Lab, National Institute of Informatics) |

The vendored files are unchanged except for the import lines noted at the top of each file.
Everything else is Apache-2.0 (see `LICENSE`).

## Model weights (published separately on Hugging Face)

The weights are **CC BY-NC-SA 4.0**:
- Nine of the twelve models fine-tune the [AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake)
  checkpoints (`nii-yamagishilab/mms-300m-anti-deepfake`, `xls-r-1b-anti-deepfake`,
  `xls-r-2b-anti-deepfake`), which are CC BY-NC-SA 4.0.
- Three models fine-tune the XLS-R 300M checkpoint distributed with the
  [ArA-DF 2026 baseline](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline) (Apache-2.0).
- Training data includes [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) (CC BY-NC 4.0).
