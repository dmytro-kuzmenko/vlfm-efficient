"""OpenCLIP image/text cosine service."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from vlfm_efficient.config import VLM
from vlfm_efficient.serving.protocol import Client, count_params


class OpenCLIPClient(Client):
    service = "vlm"
    default_port = 12182

    def cosine(self, image: np.ndarray, txt: str) -> float:
        return float(self.post(image, txt=txt)["response"])


BLIP2ITMClient = OpenCLIPClient


class OpenCLIPITM:
    def __init__(self, config: VLM = VLM()):
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise ImportError("OpenCLIP requires pip install '.[gpu]'") from exc
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = config.fp16 and self.device == "cuda"
        self.name = config.model
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            config.model,
            pretrained=config.pretrained,
            device=self.device,
            precision="fp16" if self.half else "fp32",
        )
        self.model.eval()
        self.params_m = count_params(self.model)
        self.tokenize = open_clip.get_tokenizer(config.model)
        self.text_embedding = lru_cache(maxsize=256)(self._encode_text)

    def _encode_text(self, txt):
        tokens = self.tokenize([txt]).to(self.device)
        return self.model.encode_text(tokens, normalize=True)

    def _encode_image(self, tensor):
        return self.model.encode_image(tensor, normalize=True)

    def cosine(self, image: np.ndarray, txt: str) -> float:
        with self.torch.inference_mode():
            tensor = self.transform(Image.fromarray(image)).unsqueeze(0).to(self.device)
            visual = self._encode_image(tensor.half() if self.half else tensor)
            return (visual.float() @ self.text_embedding(txt).float().T).item()


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("vlm", "default_clip_w6")
