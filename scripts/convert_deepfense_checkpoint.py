#!/usr/bin/env python3
"""Convert a DeepFense checkpoint into a SaAr-DF member folder (config.json + model.safetensors).

  python scripts/convert_deepfense_checkpoint.py \
      --config  runs/my_run/config.yaml \
      --ckpt    runs/my_run/best_model.pth \
      --out     my_release/my-member

What changes: the optimizer state is dropped, fairseq pre-training heads that inference never uses
(quantizer, project_q, final_proj, ...) are dropped, and the classifier is renamed
``losses.0.fc`` -> ``head``. Every remaining tensor is written as stored, with no casting and no edits.
The result is checked against the SaAr-DF model definition (same keys, same shapes) before it is written.

Supported: StandardDetector with a ``wav2vec2`` (fairseq source) or ``antideepfake`` frontend, a
``Pool`` (mean), ``AASIST`` or ``TCM`` backend, and a 2-class ``CrossEntropy`` loss.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saardf.model import ARCHS, Member  # noqa: E402

PRETRAIN_ONLY = ("quantizer.", "project_q.", "final_proj.", "target_glu.", "label_embs_concat",
                 "input_quantizer.", "project_inp.")


def member_config(model_cfg: dict, state: dict, arch: str | None = None) -> dict:
    """SaAr-DF member config from the ``model:`` section of a DeepFense config."""
    if model_cfg.get("type", "StandardDetector") != "StandardDetector":
        raise ValueError(f"unsupported detector {model_cfg.get('type')}")
    fe = model_cfg["frontend"]
    if fe["type"] == "antideepfake":
        frontend = {"arch": fe["args"]["model_name"], "input_norm": "layer_norm",
                    "init": fe["args"]["ckpt_path"]}
    elif fe["type"] == "wav2vec2" and fe["args"].get("source", "fairseq") == "fairseq":
        if arch is None:  # recognise the architecture from the weights
            dim = state["frontend.model.encoder.layer_norm.weight"].shape[0]
            layers = 1 + max(int(k.split(".")[4]) for k in state if k.startswith("frontend.model.encoder.layers."))
            arch = {(1024, 24): "xlsr_300m"}.get((dim, layers))
            if arch is None:
                raise ValueError(f"unknown fairseq wav2vec2 ({dim} dims, {layers} layers): pass --arch")
        frontend = {"arch": arch, "input_norm": "none", "init": Path(fe["args"]["ckpt_path"]).name}
    else:
        raise ValueError(f"unsupported frontend {fe['type']} {fe.get('args', {}).get('source', '')}")
    if frontend["arch"] not in ARCHS:
        raise ValueError(f"unknown arch {frontend['arch']}")

    be = model_cfg["backend"]
    args = dict(be.get("args", {}))
    if be["type"] == "Pool":
        if args.get("pooling_type", "mean").lower() not in ("mean", "tap"):
            raise ValueError("only mean pooling is supported for the Pool backend")
        backend = {"type": "Pool"}
    elif be["type"] in ("AASIST", "TCM"):
        backend = {"type": be["type"], "args": args}
    else:
        raise ValueError(f"unsupported backend {be['type']}")

    loss = model_cfg["loss"]
    loss = loss[0] if isinstance(loss, list) else loss
    if loss["type"] != "CrossEntropy" or int(loss.get("n_classes", 2)) != 2:
        raise ValueError("only a 2-class CrossEntropy head is supported")
    if int(loss.get("bonafide_label", 1)) != 1:
        raise ValueError("bonafide_label must be 1 (score = logits[:, 1])")
    return {"frontend": frontend, "backend": backend, "embedding_dim": int(loss["embedding_dim"]),
            "sample_rate": 16000, "max_len": 64600, "score": "bona-fide logit, logits[:, 1]"}


def convert_state(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if k.startswith("frontend.model."):
            sub = k[len("frontend.model."):]
            if sub.startswith(PRETRAIN_ONLY):
                continue
            out["frontend." + sub] = v
        elif k.startswith("backend."):
            out[k] = v
        elif k in ("losses.0.fc.weight", "losses.0.fc.bias"):
            out["head." + k.rsplit(".", 1)[1]] = v
        elif k.startswith("losses.0.criterion."):  # class-weight buffer of the training loss
            continue
        else:
            raise KeyError(f"unexpected key in checkpoint: {k}")
    return out


def check_against_model(config: dict, tensors: dict) -> None:
    """Same parameter/buffer names and shapes as saardf.Member (built on the meta device, no memory)."""
    try:
        with torch.device("meta"):
            ref = Member(config).state_dict()
    except Exception:
        ref = Member(config).state_dict()
    missing, unexpected = sorted(set(ref) - set(tensors)), sorted(set(tensors) - set(ref))
    if missing or unexpected:
        raise RuntimeError(f"key mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
    bad = [k for k in ref if tuple(ref[k].shape) != tuple(tensors[k].shape)]
    if bad:
        raise RuntimeError(f"shape mismatch: {bad[:10]}")


def convert(config_yaml, ckpt, out_dir, extra: dict | None = None, arch: str | None = None) -> dict:
    from safetensors.torch import save_file
    cfg = yaml.safe_load(open(config_yaml))
    raw = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    state = raw["model_state"] if isinstance(raw, dict) and "model_state" in raw else raw
    config = member_config(cfg["model"], state, arch)
    if extra:
        config = {**extra, **config}
    tensors = {k: v.contiguous() for k, v in convert_state(state).items()}
    check_against_model(config, tensors)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    n = sum(t.numel() for t in tensors.values())
    print(f"{out_dir.name}: {len(tensors)} tensors, {n / 1e6:.1f} M values -> {out_dir}")
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="DeepFense config.yaml of the run")
    ap.add_argument("--ckpt", required=True, help="DeepFense checkpoint (.pth)")
    ap.add_argument("--out", required=True, help="output member folder")
    ap.add_argument("--arch", default=None, choices=sorted(ARCHS),
                    help="frontend architecture, if it can't be recognised from the weights")
    args = ap.parse_args()
    convert(args.config, args.ckpt, args.out, {"name": Path(args.out).name}, args.arch)


if __name__ == "__main__":
    main()
