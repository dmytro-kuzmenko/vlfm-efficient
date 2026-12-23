"""Sparse RGB-D waypoint pipeline and lazy Habitat policy registration."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vlfm_efficient.config import Config
from vlfm_efficient.detectors.yolov7 import YOLOv7Client
from vlfm_efficient.profiling.profiler import Profiler
from vlfm_efficient.segmentation.mobile_sam import MobileSAMClient
from vlfm_efficient.serving.protocol import COCO_CLASSES
from vlfm_efficient.vlm.openclip_itm import OpenCLIPClient
from vlfm_efficient.vqa.nanollava import NanoLLaVAClient, verify_contour

HM3D_ID_TO_NAME = ["chair", "bed", "potted plant", "toilet", "tv", "couch"]
MP3D_ID_TO_NAME = [
    "chair",
    "table|dining table|coffee table|side table|desk",
    "framed photograph",
    "cabinet",
    "pillow",
    "couch",
    "bed",
    "nightstand",
    "potted plant",
    "sink",
    "toilet",
    "stool",
    "towel",
    "tv",
    "shower",
    "bathtub",
    "counter",
    "fireplace",
    "gym equipment",
    "seating",
    "clothes",
]


def coco_targets(label: str) -> list[str]:
    return [word for word in label.split("|") if word in COCO_CLASSES]


@dataclass(frozen=True)
class Decision:
    action: str
    waypoint: tuple[float, float] | None
    source: str
    cosine: float


class EfficientObjectNavPipeline:
    """Stage I binds services and resets one map per goal. Poses are (x, y, yaw radians)."""

    def __init__(
        self,
        config: Config = Config(),
        *,
        vlm=None,
        detector=None,
        segmentation=None,
        vqa=None,
        profiler=None,
        hfov=90.0,
        resolution=0.25,
        stop_radius=0.9,
    ):
        self.config = config.validate()
        self.vlm = vlm or OpenCLIPClient(config.vlm.port)
        self.detector = detector or YOLOv7Client(config.detector.port)
        self.sam = segmentation or MobileSAMClient(config.segmentation.port)
        self.vqa = (vqa or NanoLLaVAClient(config.vqa.port)) if config.vqa.enabled else None
        self.profiler = profiler or Profiler()
        if not (0 < hfov < 180 and resolution > 0 and stop_radius > 0):
            raise ValueError("Invalid camera or map geometry")
        self.hfov = math.radians(hfov)
        self.resolution = resolution
        self.stop_radius = stop_radius
        self.reset()

    def reset(self):
        self.goal = None
        self.value_map = {}
        self.frontiers = set()
        self.object_map = {}

    def _explore(self, depth, score, project, position):
        """Stage II integrates visible free space and scores its unexplored boundary."""
        h, w = depth.shape
        updated = set()
        for col in np.linspace(0, w - 1, min(w, 81), dtype=int):
            ray = depth[h // 4 : 3 * h // 4 + 1, col]
            valid = ray[np.isfinite(ray) & (ray > 0)]
            if not valid.size:
                continue
            reach = min(float(valid.min()), 10.0)
            distances = np.arange(0, reach, self.resolution / 2)
            cells = np.rint(project(col, distances) / self.resolution).astype(int)
            updated.update(map(tuple, cells))
        for cell in updated:
            total, count = self.value_map.get(cell, (0.0, 0))
            self.value_map[cell] = (total + score, count + 1)
        candidates = self.frontiers | updated
        self.frontiers = {
            (x, y)
            for x, y in candidates
            if any(
                (x + dx, y + dy) not in self.value_map
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
        }

        def rank(cell):
            total, count = self.value_map[cell]
            distance = math.dist(position, np.multiply(cell, self.resolution))
            return total / count, distance, cell

        targets = [
            cell
            for cell in self.frontiers
            if math.dist(position, np.multiply(cell, self.resolution)) > self.resolution
        ]
        if targets:
            return np.multiply(max(targets, key=rank), self.resolution)
        return None

    def _detect(self, rgb, depth, project, position):
        """Stage III projects the nearest valid mask point into the episodic frame."""
        labels = coco_targets(self.goal)
        if not labels:
            return None
        with self.profiler.measure("detector"):
            detections = self.detector.predict(rgb)
        detections.filter_by_class(labels)
        detections.filter_by_conf(self.config.detector.threshold)
        h, w = depth.shape
        for box, label in zip(detections.boxes, detections.phrases):
            with self.profiler.measure("segmentation"):
                mask = self.sam.segment_bbox(rgb, (box * [w, h, w, h]).tolist())
            rows, cols = np.nonzero((mask > 0) & np.isfinite(depth) & (depth > 0))
            if not rows.size:
                continue
            if self.vqa is not None:
                with self.profiler.measure("vqa"):
                    if not verify_contour(self.vqa, rgb, mask, label):
                        continue
            points = project(cols, depth[rows, cols])
            nearest = points[np.linalg.norm(points - position, axis=1).argmin()]
            self.object_map[tuple(np.rint(nearest / self.resolution).astype(int))] = nearest
        return min(self.object_map.values(), key=lambda pt: math.dist(position, pt), default=None)

    def step(
        self, rgb: np.ndarray, depth: np.ndarray, target: str, pose=(0.0, 0.0, 0.0)
    ) -> Decision:
        if depth.ndim != 2 or depth.shape != rgb.shape[:2] or not depth.size:
            raise ValueError("Provide aligned RGB and H×W depth in metres")
        if self.goal != target:
            self.reset()
            self.goal = target
        position = np.array(pose[:2], dtype=float)
        yaw = pose[2]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        center = (depth.shape[1] - 1) / 2
        focal = depth.shape[1] / (2 * math.tan(self.hfov / 2))

        def project(col, z):
            lateral = (center - col) * z / focal
            return position + np.outer(z, forward) + np.outer(lateral, left)

        with self.profiler.measure("vlm"):
            score = self.vlm.cosine(rgb, f"Seems like there is a {target.replace('|', '/')} ahead.")
        frontier = self._explore(depth, score, project, position)
        obj = self._detect(rgb, depth, project, position)
        waypoint = obj if obj is not None else frontier
        if waypoint is None:
            return Decision("turn_left", None, "search", score)
        dx, dy = waypoint - position
        angle = math.remainder(math.atan2(dy, dx) - yaw, 2 * math.pi)
        if obj is not None and math.hypot(dx, dy) <= self.stop_radius:
            action = "stop"
        elif abs(angle) > math.radians(15):
            action = "turn_left" if angle > 0 else "turn_right"
        else:
            action = "move_forward"
        return Decision(
            action, tuple(map(float, waypoint)), "object" if obj is not None else "frontier", score
        )


class _TrimmedVQA(NanoLLaVAClient):
    def ask(self, image, prompt=None):
        return super().ask(image, prompt).strip()


@lru_cache(maxsize=1)
def create_habitat_policy_class():
    """Keep VLFM's trained PointNav, mapping, detection tensors and visualization."""
    try:
        from habitat_baselines.common.baseline_registry import baseline_registry
        from vlfm.policy.habitat_policies import HabitatITMPolicyV2
        from vlfm.vlm.detections import ObjectDetections
    except ImportError as exc:
        raise ImportError(
            "Install the upstream VLFM Habitat environment described in README.md"
        ) from exc

    @baseline_registry.register_policy
    class EfficientHabitatPolicy(HabitatITMPolicyV2):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._object_detector = None
            if self._use_vqa:
                self._vqa = _TrimmedVQA(int(os.getenv("BLIP2_PORT", "12185")))
                self._vqa_prompt = "Is this "

        def _get_object_detections(self, img):
            labels = coco_targets(self._target_object)
            if not labels:
                return ObjectDetections.from_json(
                    dict(boxes=[], logits=[], phrases=[]), image_source=img
                )
            detections = self._coco_object_detector.predict(img)
            detections.filter_by_class(labels)
            detections.filter_by_conf(self._coco_threshold)
            return detections

    return EfficientHabitatPolicy
