"""Model registry. Backend imports are inexpensive until instantiated."""

from vlfm_efficient.config import VLM
from vlfm_efficient.vlm.blip2_baseline import BLIP2ITM
from vlfm_efficient.vlm.hybrid_text_itm import HybridTextITM
from vlfm_efficient.vlm.openclip_itm import OpenCLIPITM


class MockITM:
    name = "mock"

    def __init__(self, config=None):
        pass

    def cosine(self, image, txt):
        return float(image.mean() / 255)


REGISTRY = {"openclip": OpenCLIPITM, "hybrid": HybridTextITM, "blip2": BLIP2ITM, "mock": MockITM}


def create_vlm(config: VLM):
    return REGISTRY[config.backend](config)
