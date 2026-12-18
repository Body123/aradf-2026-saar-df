"""The SaAr-DF ensemble: a weighted mean of the members' bona-fide logits.

Members are run one after another, so only one model is ever in memory (the largest, XLS-R-2B,
needs about 9 GB in float32). ``ensemble.json`` in the release lists the members and the presets
(``full`` = the paper's system, ``lite`` = its strongest single member).
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .audio import MAX_LEN, SAMPLE_RATE, load_audio, pad_or_trim
from .model import Member, _fetch

DEFAULT_REPO = "asakr-ai/aradf-2026-saar-df"
log = logging.getLogger("saardf")


class _Clips(Dataset):
    def __init__(self, files, max_len=MAX_LEN):
        self.files, self.max_len = files, max_len

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            x = pad_or_trim(load_audio(self.files[i], SAMPLE_RATE), self.max_len)
            return torch.from_numpy(np.ascontiguousarray(x)), i, True
        except Exception as e:  # unreadable or empty file: skipped, like the baseline does
            log.warning("skipping %s: %s", self.files[i], e)
            return torch.zeros(self.max_len), i, False


class SaArDF:
    """Load the ensemble (or a preset / subset of it) and score audio files.

    >>> det = SaArDF()                      # full system, weights from the Hugging Face Hub
    >>> out = det.predict(["clip.wav"])
    >>> out["score"][0]                     # higher = more likely bona fide
    """

    def __init__(self, source: str = DEFAULT_REPO, members="full", device: str | None = None,
                 revision: str | None = None):
        self.source, self.revision = str(source), revision
        with open(_fetch(source, "ensemble.json", revision)) as f:
            self.spec = json.load(f)
        presets = self.spec["presets"]
        if isinstance(members, str) and members in presets:
            self.preset = members
            self.weights = dict(presets[members]["weights"])
        else:
            names = members.split(",") if isinstance(members, str) else list(members)
            known = {m["name"] for m in self.spec["members"]}
            unknown = [n for n in names if n not in known]
            if unknown:
                raise ValueError(f"unknown member(s) {unknown}; presets: {list(presets)}; "
                                 f"members: {sorted(known)}")
            self.preset, self.weights = None, {n: 1.0 for n in names}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @torch.no_grad()
    def predict(self, files, batch_size: int = 16, num_workers: int = 4, progress: bool = True,
                max_len: int = MAX_LEN) -> dict:
        """Score audio files. Returns a dict of parallel lists/arrays:

        ``audio_id`` (file stem), ``path``, ``score`` (weighted mean of member logits, float64)
        and ``members`` ({name: float32 scores}). Files that can't be read are left out.
        """
        files = [Path(f) for f in files]
        loader = DataLoader(_Clips(files, max_len), batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=self.device.type == "cuda")
        per_member, ok = {}, np.ones(len(files), dtype=bool)
        for k, name in enumerate(self.weights, 1):
            if progress:
                log.info("[%d/%d] %s", k, len(self.weights), name)
            model = Member.from_pretrained(self.source, name, self.device, self.revision)
            scores = np.full(len(files), np.nan, dtype=np.float32)
            batches = _progress(loader, name) if progress else loader
            for wav, idx, good in batches:
                s = model.score(wav.to(self.device, non_blocking=True)).float().cpu().numpy()
                scores[idx.numpy()] = s
                ok[idx.numpy()[~good.numpy()]] = False
            per_member[name] = scores
            del model
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        total = sum(self.weights.values())
        ens = sum(self.weights[n] * per_member[n].astype(np.float64) for n in self.weights) / total
        keep = ok & np.isfinite(ens)
        out = {
            "audio_id": [f.stem for f, k in zip(files, keep) if k],
            "path": [str(f) for f, k in zip(files, keep) if k],
            "score": ens[keep],
            "members": {n: s[keep] for n, s in per_member.items()},
        }
        return out


def _progress(it, desc):
    try:
        from tqdm import tqdm
        return tqdm(it, desc=desc, leave=False)
    except ImportError:
        return it
