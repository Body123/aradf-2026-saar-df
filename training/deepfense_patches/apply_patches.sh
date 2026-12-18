#!/bin/bash
# Adds what SaAr-DF training needs to a DeepFense checkout:
#   - the `antideepfake` frontend (NII AntiDeepfake post-trained wav2vec2 models, loaded with fairseq)
#   - the `rand_crop_pad` augmentation (used by one member)
# Usage:  bash training/deepfense_patches/apply_patches.sh /path/to/deepfense-framework
# Safe to run twice.
set -euo pipefail
DF="${1:?usage: apply_patches.sh /path/to/deepfense-framework}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FE="$DF/deepfense/models/frontends"
AUG="$DF/deepfense/data/transforms/augmentations.py"
[ -d "$FE" ] && [ -f "$AUG" ] || { echo "not a DeepFense checkout: $DF" >&2; exit 1; }

cp "$HERE/antideepfake.py" "$HERE/antideepfake_w2v_configs.py" "$FE/"
grep -q "from .antideepfake import AntiDeepfakeWrapper" "$FE/__init__.py" || \
  echo "from .antideepfake import AntiDeepfakeWrapper" >> "$FE/__init__.py"
grep -q 'register_transform("rand_crop_pad")' "$AUG" || cat "$HERE/rand_crop_pad.py" >> "$AUG"
echo "DeepFense patched: frontend 'antideepfake', transform 'rand_crop_pad'."
