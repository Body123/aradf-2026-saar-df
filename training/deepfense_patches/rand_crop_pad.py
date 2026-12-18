

# ---- SaAr-DF addition: rand_crop_pad (used by ad-mms300m-pool-allext-crop) ----
@register_transform("rand_crop_pad")
class RandCropPad:
    """Short-clip robustness aug (targets the <2s false-accept failure from error analysis).

    With prob `p`, crop the waveform to a random shorter segment (min_len..max_len samples),
    then REPEAT-pad it back to the original length. This mirrors exactly how short test clips
    are handled at inference (pad_or_trim repeat-pads <4s clips to 64600), so the model learns
    to classify from short, repeat-padded content.
    """
    def __init__(self, prob: float = 0.5, min_len: int = 16000, max_len: int = 64600, **kwargs):
        self.prob = prob
        self.min_len = int(min_len)
        self.max_len = int(max_len)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if np.random.random() > self.prob:
            return x
        L = len(x)
        hi = min(L, self.max_len)
        if hi <= self.min_len:
            return x
        crop = np.random.randint(self.min_len, hi + 1)
        start = np.random.randint(0, max(1, L - crop + 1))
        seg = x[start:start + crop]
        if len(seg) < L:                       # repeat-pad back to original length
            reps = (L // len(seg)) + 1
            seg = np.tile(seg, reps)[:L]
        return seg.astype(x.dtype, copy=False)
