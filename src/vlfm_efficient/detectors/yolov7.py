"""YOLOv7 family inference using the official source checkout."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from vlfm_efficient.config import Detector
from vlfm_efficient.serving.protocol import COCO_CLASSES, Client, ObjectDetections, count_params


class YOLOv7Client(Client):
    service = "detector"
    default_port = 12184

    def predict(self, image_numpy: np.ndarray) -> ObjectDetections:
        return ObjectDetections.from_json(self.post(image_numpy), image_numpy)


class MockDetector:
    name = "mock-yolov7"

    def __init__(self, label="chair"):
        self.label = label

    def predict(self, image_numpy):
        if image_numpy.max() == 0:
            return ObjectDetections([], [], [], image_numpy)
        return ObjectDetections([[0.25, 0.25, 0.75, 0.75]], [0.95], [self.label], image_numpy)


class YOLOv7:
    def __init__(self, config: Detector = Detector()):
        if config.grounding_dino:
            raise ValueError("GroundingDINO is disabled")
        root = Path(os.environ.get("YOLOV7_ROOT", "yolov7")).resolve()
        if not (root / "models/experimental.py").is_file():
            raise ImportError("Clone WongKinYiu/yolov7 and set YOLOV7_ROOT to its directory")
        if not config.weights.is_file():
            raise FileNotFoundError(f"Missing {config.weights}. Run scripts/download_weights.py")
        sys.path.insert(0, str(root))
        try:
            import torch
            from models.experimental import attempt_load
            from utils.datasets import letterbox
            from utils.general import non_max_suppression, scale_coords

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = attempt_load(str(config.weights), map_location=self.device).eval()
        except ImportError as exc:
            raise ImportError(
                "YOLOv7 requires the official source and pip install '.[gpu]'"
            ) from exc
        finally:
            sys.path.pop(0)
        self.torch = torch
        self.name = config.model
        self.letterbox = letterbox
        self.nms = non_max_suppression
        self.scale_coords = scale_coords
        self.half = self.device.type == "cuda"
        if self.half:
            self.model.half()
        self.params_m = count_params(self.model)

    def predict(self, image_numpy: np.ndarray) -> ObjectDetections:
        stride = int(self.model.stride.max())
        frame = self.letterbox(image_numpy, new_shape=640, stride=stride)[0]
        x = self.torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).to(self.device)
        x = (x.half() if self.half else x.float()).unsqueeze(0) / 255
        with self.torch.inference_mode():
            pred = self.nms(self.model(x)[0], conf_thres=0.25, iou_thres=0.45)[0]
            boxes = self.scale_coords(x.shape[2:], pred[:, :4], image_numpy.shape).round()
            h, w = image_numpy.shape[:2]
            normalized = boxes.float().cpu().numpy() / [w, h, w, h]
            phrases = [COCO_CLASSES[int(i)] for i in pred[:, 5].tolist()]
            return ObjectDetections(
                normalized.clip(0, 1), pred[:, 4].float().cpu().numpy(), phrases, image_numpy
            )


if __name__ == "__main__":
    from vlfm_efficient.serving.runtime import serve_cli

    serve_cli("detector", "default_clip_w6")
