"""Contour confirmation with nanoLLaVA and VLFM's BLIP2 protocol."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

from vlfm_efficient.config import VQA
from vlfm_efficient.serving.protocol import Client, count_params, optional_cv2


class NanoLLaVAClient(Client):
    service = "vqa"
    default_port = 12185

    def ask(self, image: np.ndarray, prompt: Optional[str] = None) -> str:
        return self.post(image, prompt=prompt or "")["response"]


BLIP2Client = NanoLLaVAClient


def draw_contours(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.shape != image.shape[:2]:
        raise ValueError("Mask shape must match the image")
    annotated = image.copy()
    binary = (mask > 0).astype(np.uint8)
    cv = optional_cv2()
    if cv is not None:
        contours, _ = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
        return cv.drawContours(annotated, contours, -1, (255, 0, 0), 2)
    # Approximate the OpenCV stroke by expanding the inner boundary one pixel.
    padded = Image.fromarray(np.pad(binary, 1))
    interior = np.asarray(padded.filter(ImageFilter.MinFilter(3)))[1:-1, 1:-1]
    outline = Image.fromarray(binary - interior).filter(ImageFilter.MaxFilter(3))
    annotated[np.asarray(outline) > 0] = (255, 0, 0)
    return annotated


def verify_contour(vqa, image, mask, label: str) -> bool:
    article = "" if label.endswith("ing") else "a "
    question = f"Question: Is this {article}{label}? Answer:"
    answer = vqa.ask(draw_contours(image, mask), question)
    return answer.strip().lower().startswith("yes")


class MockVQA:
    name = "mock-nanollava"

    def __init__(self, answer="Yes"):
        self.answer = answer

    def ask(self, image, prompt=None):
        return self.answer


class NanoLLaVA:
    def __init__(self, config: VQA = VQA()):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("nanoLLaVA requires pip install '.[vqa]'") from exc
        self.name = config.model
        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        options = dict(trust_remote_code=True, revision=config.revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.name, **options)
        self.model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype, **options)
        # Materialize the delayed SigLIP weights before moving and measuring the model.
        tower = self.model.get_vision_tower()
        if not tower.is_loaded:
            tower.load_model()
        self.model.to(device=device, dtype=dtype).eval()
        self.params_m = count_params(self.model)

    def ask(self, image, prompt=None):
        messages = [{"role": "user", "content": "<image>\n" + (prompt or "Describe the image.")}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        before, after = chat.split("<image>", 1)
        ids = self.tokenizer(before).input_ids + [-200] + self.tokenizer(after).input_ids
        tokens = self.torch.tensor([ids], device=self.model.device)
        with self.torch.inference_mode():
            pixels = self.model.process_images([Image.fromarray(image)], self.model.config)
            output = self.model.generate(
                tokens,
                images=pixels.to(self.model.device, dtype=self.model.dtype),
                max_new_tokens=32,
                do_sample=False,
                use_cache=True,
            )[0]
        # Some custom generation implementations return only the continuation.
        if self.torch.equal(output[: len(ids)], tokens[0]):
            output = output[len(ids) :]
        return self.tokenizer.decode(output, skip_special_tokens=True).strip()


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("vqa", "clip_w6_vqa")
