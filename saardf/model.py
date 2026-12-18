"""One ensemble member: SSL frontend -> backend -> linear head.

This is the inference path of a DeepFense ``StandardDetector`` with nothing else attached:

    frontend   fairseq wav2vec2 (XLS-R 300M, AntiDeepfake MMS-300M / XLS-R-1B / XLS-R-2B)
    backend    Pool (mean over time), AASIST, or TCM
    head       Linear(embedding_dim, 2); the score is the bona-fide logit, logits[:, 1]

The score is exactly what DeepFense's ``CrossEntropy.get_score`` returns and what the ArA-DF
baseline's ``run_inference.py`` writes to the submission CSV: higher means more likely bona fide.
It is a raw logit, not a probability, and it is not centred on 0.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wav2vec2 import Wav2Vec2Model

# fairseq architecture of each frontend. Only fields that change the network are listed;
# everything else (dropouts, layerdrop, masking) is inactive at inference.
_CONV = "[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512,2,2)] + [(512,2,2)]"
_COMMON = dict(extractor_mode="layer_norm", conv_bias=True, layer_norm_first=True,
               conv_feature_layers=_CONV, conv_pos=128, conv_pos_groups=16)
ARCHS = {
    # organizers' XLS-R 300M (ArabicSpeech/ArA-DF-Baseline, xlsr2_300m.pt)
    "xlsr_300m": dict(_COMMON, encoder_embed_dim=1024, encoder_layers=24,
                      encoder_ffn_embed_dim=4096, encoder_attention_heads=16),
    # AntiDeepfake post-trained frontends (nii-yamagishilab/*-anti-deepfake)
    "mms_300m": dict(_COMMON, encoder_embed_dim=1024, encoder_layers=24,
                     encoder_ffn_embed_dim=4096, encoder_attention_heads=16),
    "xlsr_1b": dict(_COMMON, encoder_embed_dim=1280, encoder_layers=48,
                    encoder_ffn_embed_dim=5120, encoder_attention_heads=16),
    "xlsr_2b": dict(_COMMON, encoder_embed_dim=1920, encoder_layers=48,
                    encoder_ffn_embed_dim=7680, encoder_attention_heads=16),
}


class MeanPool(nn.Module):
    """DeepFense ``Pool`` backend with its default pooling (temporal average). No parameters."""

    def forward(self, x):  # [B, T, D] -> [B, D]
        return x.transpose(1, 2).mean(dim=-1)


def _build_backend(cfg: dict) -> nn.Module:
    kind, args = cfg["type"], dict(cfg.get("args", {}))
    if kind == "Pool":
        return MeanPool()
    if kind == "AASIST":
        from .aasist import AASIST
        return AASIST(args)
    if kind == "TCM":
        from .tcm import TCM_Conformer
        return TCM_Conformer(args)
    raise ValueError(f"unknown backend type: {kind}")


class Member(nn.Module):
    """A single detector. ``forward`` takes 16 kHz mono waveforms ``[B, T]`` and returns logits ``[B, 2]``."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        fe = config["frontend"]
        if fe["arch"] not in ARCHS:
            raise ValueError(f"unknown frontend arch: {fe['arch']}")
        # AntiDeepfake frontends were trained on per-utterance normalised input (F.layer_norm over
        # time); the organizers' XLS-R 300M takes the raw waveform.
        self.input_norm = fe.get("input_norm", "none")
        self.frontend = Wav2Vec2Model(**ARCHS[fe["arch"]])
        self.backend = _build_backend(config["backend"])
        self.head = nn.Linear(config["embedding_dim"], 2)
        self.eval()

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav
        if self.input_norm == "layer_norm":
            x = F.layer_norm(x, x.shape[-1:])
        feats = self.frontend(x, mask=False, features_only=True)["x"]
        return self.head(self.backend(feats))

    @torch.no_grad()
    def score(self, wav: torch.Tensor) -> torch.Tensor:
        """Bona-fide logit per clip, ``[B]``. Higher = more likely bona fide."""
        return self.forward(wav)[:, 1]

    @classmethod
    def from_pretrained(cls, source: str | os.PathLike, name: str, device="cpu",
                        revision: str | None = None) -> "Member":
        """Load member ``name`` from a local release folder or a Hugging Face repo id."""
        from safetensors.torch import load_file
        cfg_path = _fetch(source, f"{name}/config.json", revision)
        weights_path = _fetch(source, f"{name}/model.safetensors", revision)
        with open(cfg_path) as f:
            config = json.load(f)
        model = cls(config)
        model.load_state_dict(load_file(weights_path), strict=True)
        return model.to(device).eval()


def _fetch(source, filename: str, revision: str | None = None) -> str:
    """Path to ``filename`` inside a local folder, or downloaded from a Hugging Face repo."""
    local = Path(source) / filename
    if local.is_file():
        return str(local)
    if Path(source).exists():
        raise FileNotFoundError(f"{local} not found")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=str(source), filename=filename, revision=revision)
