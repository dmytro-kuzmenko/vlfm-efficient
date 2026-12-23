"""LAVIS BLIP-2 adapter using the upstream ITC head."""

from PIL import Image

from vlfm_efficient.config import VLM
from vlfm_efficient.serving.protocol import count_params


class BLIP2ITM:
    def __init__(self, config: VLM):
        try:
            import torch
            from lavis.models import load_model_and_preprocess
        except ImportError as exc:
            raise ImportError("Use a separate environment with pip install '.[blip2]'") from exc
        self.torch = torch
        self.name = config.model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.visual, self.text = load_model_and_preprocess(
            name=config.model, model_type=config.pretrained, is_eval=True, device=self.device
        )
        self.params_m = count_params(self.model)

    def cosine(self, image, txt):
        with self.torch.inference_mode():
            x = self.visual["eval"](Image.fromarray(image)).unsqueeze(0).to(self.device)
            sample = {"image": x, "text_input": self.text["eval"](txt)}
            return self.model(sample, match_head="itc").item()


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("vlm", "blip2_baseline")
