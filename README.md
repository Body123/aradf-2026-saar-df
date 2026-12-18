# SaAr-DF: Arabic speech deepfake detection

Code and models for **SaAr-DF at ArA-DF 2026: When More Data Hurts — Diversity-Driven Ensembling for
Arabic Speech Deepfake Detection** (Abdelrahman Sakr and Amr Elzahaby, ArabicNLP 2026 shared tasks,
[paper](https://aclanthology.org/2026.arabicnlp-sharedtasks.193/)).

SaAr-DF tells you whether an Arabic speech clip is **real (bona fide) or machine-generated (spoofed)**.
It's an ensemble of 12 detectors, each a self-supervised speech encoder (wav2vec2 family) with a
small classifier on top. Their scores are averaged.

| ArA-DF 2026, Track 1 | Development test | Blind test (144,210 clips) |
|---|---:|---:|
| Organizers' baseline (XLS-R + AASIST) | 14.65 % EER | — |
| **SaAr-DF** | **2.34 % EER** | **2.42 % EER** |

- **Weights:** [huggingface.co/asakr-ai/aradf-2026-saar-df](https://huggingface.co/asakr-ai/aradf-2026-saar-df).
  They download automatically on first use.
- **Requirements:** inference needs only PyTorch. It does **not** need fairseq or DeepFense.

## Install

```bash
pip install "git+https://github.com/Body123/aradf-2026-saar-df"
```

Python 3.9+ and PyTorch 2.1+. A GPU is optional. Models run one at a time; the largest needs about 10 GB of memory. On a CPU-only machine `--members lite` is the practical choice.

## Use

```bash
saardf-predict my_clip.wav                     # full system: downloads ~28 GB of weights once
saardf-predict my_clip.wav --members lite      # one model, ~1.3 GB
saardf-predict recordings/ --output scores.csv # every audio file in a folder (searched recursively)
```

```python
from saardf import SaArDF

detector = SaArDF(members="full")              # or "lite"
result = detector.predict(["clip1.wav", "clip2.flac"])
for audio_id, score in zip(result["audio_id"], result["score"]):
    print(audio_id, score)                     # higher score = more likely real speech
```

**Reading the score.**
- The score is the average of the models' bona-fide logits. Higher means more likely real.
- It's a raw logit, not a probability, and 0 isn't a decision boundary.
- The system was built to rank clips (that's what EER measures), so it ships without a fixed cut-off.
  For a real/fake decision, pick a threshold on labelled clips from your own setting:
  `python evaluate.py --pred scores.csv --labels labels.csv` prints the equal-error threshold. Then use
  `saardf-predict ... --threshold T`.

**Input.**
- Any sample rate is converted to 16 kHz mono.
- Only the **first 4.04 seconds** are scored. Shorter clips are repeated until they fill 4.04 s.
  This is how the challenge data was scored, and how every model was trained. To check a long
  recording, cut it into segments.
- WAV, FLAC and OGG work out of the box. MP3, M4A, AAC and WebM need ffmpeg.

**ArA-DF 2026 submission.** The output CSV (`audio_id,logit`) is the CodaBench format:

```bash
saardf-predict ArA-DF-2026/data_extracted/track-1_test --ext flac --output track1_preds.csv
zip submission.zip track1_preds.csv
```

## The system

| Model | Speech encoder | Classifier | Extra training data | Weight |
|---|---|---|---|---:|
| `xlsr300m-aasist` | XLS-R 300M (organizers' checkpoint) | AASIST | none | 1 |
| `xlsr300m-tcm` | XLS-R 300M (organizers' checkpoint) | TCM | none | 1 |
| `xlsr300m-aasist-asvspoof` | XLS-R 300M (organizers' checkpoint) | AASIST | ASVspoof 2019 LA | 1 |
| `ad-mms300m-aasist` | AntiDeepfake MMS-300M | AASIST | none | 1 |
| `ad-xlsr1b-aasist` | AntiDeepfake XLS-R-1B | AASIST | none | 1 |
| `ad-mms300m-pool` | AntiDeepfake MMS-300M | mean pooling | none | 1 |
| `ad-mms300m-pool-ext` | AntiDeepfake MMS-300M | mean pooling | ASVspoof 2019 LA, MLAAD (ar) | 2 |
| `ad-xlsr1b-pool-ext` | AntiDeepfake XLS-R-1B | mean pooling | ASVspoof 2019 LA, MLAAD (ar) | 1 |
| `ad-mms300m-pool-ext-b` | AntiDeepfake MMS-300M | mean pooling | ASVspoof 2019 LA, MLAAD (ar) | 1 |
| `ad-mms300m-pool-allext-crop` | AntiDeepfake MMS-300M | mean pooling | + Arabic-DF; short-crop augmentation | 1 |
| `ad-mms300m-pool-allext` | AntiDeepfake MMS-300M | mean pooling | + Arabic-DF | 1 |
| `ad-xlsr2b-pool-allext` | AntiDeepfake XLS-R-2B | mean pooling | + Arabic-DF | 1 |

- **Shared training.** All models are trained on the ArA-DF 2026 train split with RawBoost
  augmentation. The kept checkpoint is the one with the lowest EER on the dev split.
- **Ensembling.** The final score is the weighted mean of the models' bona-fide logits. The weights
  sum to 13, as in the paper.
- **Presets.** `full` is the whole system. `lite` is `ad-mms300m-pool-ext` alone.
- **More detail.** The [model card](https://huggingface.co/asakr-ai/aradf-2026-saar-df) has per-model
  details and limitations.

## Repository layout

```
saardf/                 inference package: model definition, audio loading, ensemble, CLI
predict.py, evaluate.py command-line scoring and EER
scripts/convert_deepfense_checkpoint.py   DeepFense checkpoint -> release format
training/               configs of the 12 models, data preparation, DeepFense patches (training/README.md)
```

## Licence

- **Code:** Apache-2.0. Some files are adapted from DeepFense, fairseq, AASIST, tcm_add and
  AntiDeepfake; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Model weights:** CC BY-NC-SA 4.0, because most models fine-tune the NII AntiDeepfake checkpoints,
  which carry that licence. Anyone may use them for non-commercial purposes, with attribution.

## Acknowledgements

We thank:
- the ArA-DF 2026 organizers, for the data, baseline and evaluation;
- NII Yamagishi Lab, for the AntiDeepfake models;
- the DeepFense authors, for the training framework.

## Citation

```bibtex
@inproceedings{sakr-elzahaby-2026-saar,
    title = "{S}a{A}r-{DF} at {A}r{A}-{DF} 2026: When More Data Hurts {---} Diversity-Driven Ensembling for {A}rabic Speech Deepfake Detection",
    author = "Sakr, Abdelrahman  and
      Elzahaby, Amr",
    editor = "Abdul-Mageed, Muhammad  and
      Elsayed, Tamer  and
      Bouamor, Houda  and
      El-Beltagy, Samhaa  and
      Al-Khalifa, Hend  and
      Abdelali, Ahmed  and
      Elmadany, AbdelRahim  and
      El Mekki, Abdellah  and
      Darwish, Kareem  and
      Alkhereyf, Sakhar  and
      Luqman, Hamzah  and
      Khalifa, Salam  and
      Magdy, Samar  and
      Alyafeai, Zaid  and
      Hamed, Injy  and
      Zaghouani, Wajdi  and
      Zitouni, Imed",
    booktitle = "Proceedings of The Fourth {A}rabic Natural Language Processing Conference: Shared Tasks",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.arabicnlp-sharedtasks.193/",
    doi = "10.18653/2026.arabicnlp-sharedtasks.193",
    pages = "1501--1506",
    ISBN = "979-8-89176-497-2"
}
```
