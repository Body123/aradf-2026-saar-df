"""SaAr-DF: Arabic speech deepfake detection (ArA-DF 2026, Track 1)."""
from .audio import MAX_LEN, SAMPLE_RATE, load_audio, pad_or_trim
from .ensemble import DEFAULT_REPO, SaArDF
from .model import ARCHS, Member

__all__ = ["SaArDF", "Member", "ARCHS", "DEFAULT_REPO", "load_audio", "pad_or_trim",
           "SAMPLE_RATE", "MAX_LEN"]
__version__ = "1.0.0"
