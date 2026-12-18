"""AntiDeepfake post-trained SSL frontend (Ge et al., arXiv 2506.21090).

The nii-yamagishilab HF checkpoints are FAIRSEQ wav2vec2 models (not HF transformers) whose
weights sit under the `m_ssl.model.*` prefix of a safetensors file, alongside a `proj_fc.*`
head we discard (we use our own AASIST backend). Loading them via HF Wav2Vec2Model gives NaN;
we must rebuild the fairseq architecture from the authors' config and load those weights.

Config args:
    model_name : one of w2v_small/w2v_large/mms_300m/mms_1b/xlsr_1b/xlsr_2b  (picks the fairseq cfg)
    ckpt_path  : HF repo id, e.g. "nii-yamagishilab/xls-r-1b-anti-deepfake"
Frontend out_dim (must match the backend input_dim):
    w2v_small=768, w2v_large=1024, mms_300m=1024, mms_1b=1280, xlsr_1b=1280, xlsr_2b=1920
"""
import torch
import torch.nn.functional as F
import logging
from deepfense.utils.registry import register_frontend
from deepfense.models.base_model import BaseFrontend

from .antideepfake_w2v_configs import global_configs, global_input_dims

logger = logging.getLogger(__name__)


@register_frontend("antideepfake")
class AntiDeepfakeWrapper(BaseFrontend):
    def __init__(self, config):
        super().__init__(config)
        from fairseq.models.wav2vec import Wav2Vec2Model, Wav2Vec2Config
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        model_name = config["model_name"]
        repo = config["ckpt_path"]
        self.out_dim = global_input_dims[model_name]

        cfg = Wav2Vec2Config(**global_configs[model_name])
        self.model = Wav2Vec2Model(cfg)

        sf_path = hf_hub_download(repo_id=repo, filename="model.safetensors", repo_type="model")
        state = load_file(sf_path)
        ssl_state = {k[len("m_ssl.model."):]: v for k, v in state.items()
                     if k.startswith("m_ssl.model.")}
        missing, unexpected = self.model.load_state_dict(ssl_state, strict=False)
        logger.info(f"[antideepfake:{model_name}] loaded {len(ssl_state)} SSL tensors "
                    f"(missing={len(missing)}, unexpected={len(unexpected)}); out_dim={self.out_dim}")

        if config.get("freeze", False):
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, input_data, mask=None):
        if input_data.ndim == 3:
            input_data = input_data[:, :, 0]
        # authors' preprocessing: per-utterance instance normalization over time
        input_data = F.layer_norm(input_data, input_data.shape[-1:])
        return self.model(input_data, mask=False, features_only=True)["x"]
