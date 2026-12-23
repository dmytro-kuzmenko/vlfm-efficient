from pathlib import Path

import pytest
import yaml

from vlfm_efficient.config import Config, load_config

PRESETS = {
    "default_clip_w6": ("openclip", "ViT-B-32", "yolov7-w6", False),
    "clip_w6_vqa": ("openclip", "ViT-B-32", "yolov7-w6", True),
    "blip2_baseline": ("blip2", "blip2_image_text_matching", "yolov7-e6e", False),
    "clip_b16_e6_vqa": ("openclip", "ViT-B-16", "yolov7-e6", True),
    "convnext_xxl_e6e": ("openclip", "convnext_xxlarge", "yolov7-e6e", False),
    "clip_distilbert_e6e": ("hybrid", "ViT-B-32", "yolov7-e6e", False),
    "clip_roberta_e6e": ("hybrid", "ViT-B-32", "yolov7-e6e", False),
    "clip_yolov7_vqa": ("openclip", "ViT-B-32", "yolov7", True),
    "clip_e6e_vqa": ("openclip", "ViT-B-32", "yolov7-e6e", True),
    "clip_e6e": ("openclip", "ViT-B-32", "yolov7-e6e", False),
}


@pytest.mark.parametrize("name", PRESETS)
def test_presets(name):
    config = load_config(next(Path("configs").rglob(name + ".yaml")))
    assert config.name == name
    assert (
        config.vlm.backend,
        config.vlm.model,
        config.detector.model,
        config.vqa.enabled,
    ) == PRESETS[name]
    assert not config.detector.grounding_dino
    assert ("vqa" in config.services) == config.vqa.enabled
    if config.vlm.backend == "hybrid":
        assert config.vlm.text_encoder.split("-")[0] in name


def test_inventory_and_hydra():
    files = list(Path("configs").rglob("*.yaml"))
    assert len(files) == len(PRESETS) + 4
    assert load_config("configs/default_clip_w6.yaml") == Config()
    hydra = yaml.safe_load(Path("configs/habitat/vlfm_efficient_hm3d.yaml").read_text())
    assert "/experiments/vlfm_objectnav_hm3d" in hydra["defaults"]
    assert hydra["habitat_baselines"]["rl"]["policy"]["name"] == "EfficientHabitatPolicy"


@pytest.mark.parametrize(
    "file,episodes,scenes",
    [("hm3d_val_mini", 30, 2), ("hm3d_val", 2000, 0), ("mp3d_template", 10, 0)],
)
def test_splits(file, episodes, scenes):
    cfg = load_config("configs/clip_w6_vqa.yaml", f"configs/splits/{file}.yaml")
    assert cfg.vqa.enabled
    assert (cfg.split.episodes, cfg.split.scenes) == (episodes, scenes)
    assert cfg.split.experimental == file.startswith("mp3d")


@pytest.mark.parametrize(
    "bad",
    [
        "vlm: {port: 12183}",
        "detector: {grounding_dino: true}",
        "vqa: {enabled: 'false'}",
        "split: {episodes: -1}",
        "vlm: {backend: missing}",
        "typo: true",
        "split: {dataset: mp3d}",
    ],
)
def test_invalid_config(tmp_path, bad):
    path = tmp_path / "invalid.yaml"
    path.write_text(bad)
    with pytest.raises(ValueError):
        load_config(path)
