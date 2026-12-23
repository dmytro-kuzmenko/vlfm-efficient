"""Full-resolution uint8 masks from MobileSAM."""

from __future__ import annotations

import numpy as np

from vlfm_efficient.config import Segmentation
from vlfm_efficient.serving.protocol import Client, count_params, str_to_bool_arr


class MobileSAMClient(Client):
    service = "segmentation"
    default_port = 12183

    def segment_bbox(self, image: np.ndarray, bbox: list[float | int]) -> np.ndarray:
        result = self.post(image, bbox=np.asarray(bbox).tolist())
        return str_to_bool_arr(result["cropped_mask"], image.shape[:2])


class MockMobileSAM:
    name = "mock-mobile-sam"

    def segment_bbox(self, image, bbox):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = np.clip(np.rint(bbox).astype(int), 0, [w, h, w, h])
        mask = np.zeros((h, w), np.uint8)
        mask[y1:y2, x1:x2] = 1
        return mask


class MobileSAM:
    name = "mobile_sam"

    def __init__(self, config: Segmentation = Segmentation()):
        try:
            import torch
            from mobile_sam import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise ImportError("MobileSAM requires pip install '.[gpu]'") from exc
        self.torch = torch
        model = sam_model_registry["vit_t"](checkpoint=config.checkpoint)
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.params_m = count_params(model)
        self.predictor = SamPredictor(model)

    def segment_bbox(self, image, bbox):
        with self.torch.inference_mode():
            self.predictor.set_image(image)
            masks, _, _ = self.predictor.predict(box=np.asarray(bbox), multimask_output=False)
            return masks[0].astype(np.uint8)


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("segmentation", "default_clip_w6")
