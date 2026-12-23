"""Experimental Table 2 text substitutions. No fitted projection is published."""

from __future__ import annotations

import warnings

import numpy as np

from vlfm_efficient.config import VLM
from vlfm_efficient.serving.protocol import count_params
from vlfm_efficient.vlm.openclip_itm import OpenCLIPITM


def projection_weights(path: str = "", seed: int = 2024) -> np.ndarray:
    if path:
        matrix = np.load(path, allow_pickle=False)
    else:
        matrix = np.random.default_rng(seed).standard_normal(
            (512, 768), dtype=np.float32
        ) / np.sqrt(768.0)
    if matrix.shape != (512, 768) or not np.isfinite(matrix).all():
        raise ValueError("Projection must be a finite [512,768] matrix")
    return matrix.astype(np.float32)


def project_text(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    projected = features @ weights.T
    return projected / np.maximum(np.linalg.norm(projected, axis=-1, keepdims=True), 1e-12)


class HybridTextITM(OpenCLIPITM):
    def __init__(self, config: VLM):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Hybrid text encoding requires pip install '.[gpu]'") from exc
        super().__init__(config)
        self.name += "+" + config.text_encoder
        self.visual = self.model.visual
        del self.model  # Release the unused CLIP text tower.
        self.encoder = AutoModel.from_pretrained(config.text_encoder).to(self.device).eval()
        self.tokenize = AutoTokenizer.from_pretrained(config.text_encoder)
        if not config.projection:
            warnings.warn("Using seeded untrained projection for the hybrid ablation", stacklevel=2)
        self.weights = projection_weights(config.projection)
        self.params_m = count_params(self.visual, self.encoder) + self.weights.size / 1e6

    def _encode_image(self, tensor):
        return self.torch.nn.functional.normalize(self.visual(tensor), dim=-1)

    def _encode_text(self, txt):
        tokens = self.tokenize([txt], return_tensors="pt", truncation=True).to(self.device)
        cls = self.encoder(**tokens).last_hidden_state[:, 0].float().cpu().numpy()
        return self.torch.from_numpy(project_text(cls, self.weights)).to(self.device)


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("vlm", "ablations/clip_distilbert_e6e")
