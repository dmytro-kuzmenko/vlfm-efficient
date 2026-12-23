"""Strict model presets and separately selectable evaluation splits."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import get_type_hints

import yaml

YOLO_MODELS = ("yolov7", "yolov7-w6", "yolov7-e6", "yolov7-e6e")
CLIP_MODELS = ("ViT-B-32", "ViT-B-16", "convnext_xxlarge")
NANO_REVISION = "13d60cec183a86755afed64da495fcc2c382ea80"


@dataclass(frozen=True)
class VLM:
    backend: str = "openclip"
    model: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    fp16: bool = True
    text_encoder: str = "distilbert-base-uncased"
    projection: str = ""
    port: int = 12182


@dataclass(frozen=True)
class Detector:
    model: str = "yolov7-w6"
    threshold: float = 0.8
    grounding_dino: bool = False
    port: int = 12184

    @property
    def weights(self) -> Path:
        return Path("data") / (self.model + ".pt")


@dataclass(frozen=True)
class Segmentation:
    checkpoint: str = "data/mobile_sam.pt"
    port: int = 12183


@dataclass(frozen=True)
class VQA:
    enabled: bool = False
    model: str = "qnguyen3/nanoLLaVA"
    revision: str = NANO_REVISION
    port: int = 12185


@dataclass(frozen=True)
class Split:
    dataset: str = "hm3d"
    split: str = "val"
    episodes: int = 2000
    scenes: int = 0  # 0 means use all available scenes
    experimental: bool = False


@dataclass(frozen=True)
class Config:
    name: str = "default_clip_w6"
    vlm: VLM = VLM()
    detector: Detector = Detector()
    segmentation: Segmentation = Segmentation()
    vqa: VQA = VQA()
    split: Split = Split()

    @property
    def services(self) -> dict[str, int]:
        names = ["vlm", "detector", "segmentation"]
        if self.vqa.enabled:
            names.append("vqa")
        return {key: getattr(self, key).port for key in names}

    def validate(self) -> Config:
        if self.detector.grounding_dino:
            raise ValueError("GroundingDINO is disabled. Use COCO targets only.")
        if self.detector.model not in YOLO_MODELS or not 0 <= self.detector.threshold <= 1:
            raise ValueError("Invalid YOLOv7 model or confidence threshold")
        if self.vlm.backend not in ("openclip", "hybrid", "blip2", "mock"):
            raise ValueError("Unknown VLM backend")
        if self.vlm.backend in ("openclip", "hybrid"):
            if self.vlm.model not in CLIP_MODELS or not self.vlm.pretrained:
                raise ValueError("Expected a supported OpenCLIP model and weights")
        if self.vlm.backend == "hybrid" and (
            self.vlm.model != "ViT-B-32"
            or self.vlm.text_encoder not in ("distilbert-base-uncased", "roberta-base")
        ):
            raise ValueError("Hybrid requires ViT-B-32 with DistilBERT or RoBERTa")
        if self.vlm.backend == "blip2" and self.vlm.model != "blip2_image_text_matching":
            raise ValueError("BLIP-2 requires blip2_image_text_matching")
        ports = list(self.services.values())
        if len(set(ports)) != len(ports) or not all(
            0 < p <= 65535 for p in [*ports, self.vqa.port]
        ):
            raise ValueError("Enabled services need distinct valid ports")
        if (
            not self.name
            or not self.segmentation.checkpoint
            or not self.vqa.model
            or not self.vqa.revision
        ):
            raise ValueError("Missing preset name, checkpoint, VQA model or revision")
        s = self.split
        if (
            s.dataset not in ("hm3d", "mp3d")
            or s.split not in ("val", "val_mini")
            or s.episodes <= 0
            or s.scenes < 0
        ):
            raise ValueError("Invalid dataset, split or episode/scene count")
        if s.dataset == "mp3d" and not s.experimental:
            raise ValueError("MP3D must be marked experimental")
        return self


def _read(path):
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def _merge(instance, data):
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping for {type(instance).__name__}")
    unknown = set(data) - {f.name for f in fields(instance)}
    if unknown:
        raise ValueError(f"Unknown settings {unknown}")
    types = get_type_hints(type(instance))
    updates = {}
    for key, value in data.items():
        expected = types[key]
        if expected in (str, int, float, bool):
            if expected is float and type(value) is int:
                value = float(value)
            if type(value) is not expected:
                raise ValueError(f"{key} must be {expected.__name__}")
            updates[key] = value
        else:
            updates[key] = _merge(getattr(instance, key), value)
    return replace(instance, **updates)


def load_config(path: str | Path, split: str | Path | None = None) -> Config:
    config = _merge(Config(), _read(path))
    if split is not None:
        config = replace(config, split=_merge(config.split, _read(split)))
    return config.validate()
