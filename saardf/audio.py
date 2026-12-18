"""Audio input, done the way the ArA-DF 2026 baseline's run_inference.py does it.

Every clip becomes exactly 64,600 samples (4.04 s at 16 kHz): longer clips are cut to their
first 4.04 s, shorter clips are repeated until they fill 4.04 s. All members were trained and
scored on clips prepared this way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MAX_LEN = 64600
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".webm")


def load_audio(path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 waveform at ``target_sr``.

    16 kHz FLAC/WAV (the challenge data) is read with soundfile and needs no resampling, which
    gives the same samples as ``librosa.load(path, sr=16000)`` in the baseline. Other rates are
    resampled with librosa's default (soxr_hq), as the baseline would. Formats soundfile can't read
    fall back to librosa (which needs ffmpeg for m4a/aac/webm).
    """
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
        if sr != target_sr:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=target_sr)
        return np.ascontiguousarray(x, dtype=np.float32)
    except Exception:
        import librosa
        x, _ = librosa.load(str(path), sr=target_sr, mono=True)
        return x.astype(np.float32)


def pad_or_trim(x: np.ndarray, max_len: int = MAX_LEN) -> np.ndarray:
    """Repeat-pad or trim a waveform to exactly ``max_len`` samples (baseline behaviour)."""
    if len(x) == 0:
        raise ValueError("empty audio")
    if len(x) >= max_len:
        return x[:max_len]
    reps = (max_len // len(x)) + 1
    return np.tile(x, reps)[:max_len]


def list_audio(inputs, ext: str | None = None) -> list[Path]:
    """Expand files and folders (searched recursively, sorted) into a list of audio files."""
    exts = (("." + ext.lstrip(".")).lower(),) if ext else AUDIO_EXTS
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files
