import json
import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vlfm_efficient.config import VQA, Config, Detector
from vlfm_efficient.detectors.yolov7 import MockDetector
from vlfm_efficient.policy.efficient_policy import (
    EfficientObjectNavPipeline,
    create_habitat_policy_class,
)
from vlfm_efficient.profiling.profiler import PeakVRAM, Profiler, spl
from vlfm_efficient.segmentation.mobile_sam import MockMobileSAM
from vlfm_efficient.vlm.factory import MockITM
from vlfm_efficient.vqa.nanollava import MockVQA

RGB = np.full((24, 33, 3), 90, np.uint8)
DEPTH = np.ones((24, 33))


def pipeline(enabled=False, answer="no"):
    return EfficientObjectNavPipeline(
        Config(vqa=VQA(enabled=enabled)),
        vlm=MockITM(),
        detector=MockDetector(),
        segmentation=MockMobileSAM(),
        vqa=MockVQA(answer),
    )


@pytest.mark.parametrize(
    "enabled,answer,source",
    [(False, "no", "object"), (True, "no", "frontier"), (True, " yes", "object")],
)
def test_decisions(enabled, answer, source):
    agent = pipeline(enabled, answer)
    decision = agent.step(RGB, DEPTH * 0.6, "chair", (1, 2, np.pi / 2))
    assert agent.value_map and agent.frontiers and decision.source == source
    assert agent.profiler.calls["vqa"] == int(enabled)
    if source == "object":
        assert decision.waypoint == pytest.approx([1, 2.6]) and decision.action == "stop"
        assert agent.step(np.zeros_like(RGB), DEPTH, "chair").source == "object"
    else:
        assert not agent.object_map
    agent.reset()
    assert not agent.value_map and not agent.object_map and not agent.frontiers


def test_grounding_off_and_invalid_depth():
    with pytest.raises(ValueError, match="GroundingDINO"):
        EfficientObjectNavPipeline(Config(detector=Detector(grounding_dino=True)))
    agent = pipeline()
    assert agent.step(RGB, DEPTH, "fireplace").source == "frontier"
    assert "detector" not in agent.profiler.calls
    assert agent.step(RGB, DEPTH * np.nan, "chair").source == "search"
    assert not agent.object_map


def test_habitat_adapter_avoids_fallback(monkeypatch):
    class Base:
        def __init__(self):
            self._use_vqa = False
            self._coco_threshold = 0.8
            self._coco_object_detector = MockDetector()

    from vlfm_efficient.serving.protocol import ObjectDetections

    modules = {
        "habitat_baselines.common.baseline_registry": SimpleNamespace(
            baseline_registry=SimpleNamespace(register_policy=lambda cls: cls)
        ),
        "vlfm.policy.habitat_policies": SimpleNamespace(HabitatITMPolicyV2=Base),
        "vlfm.vlm.detections": SimpleNamespace(ObjectDetections=ObjectDetections),
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    try:
        cls = create_habitat_policy_class()
        assert issubclass(cls, Base)
        policy = cls()
        for label, n in [("chair", 1), ("fireplace", 0), ("table|dining table", 0)]:
            policy._target_object = label
            assert policy._get_object_detections(RGB).num_detections == n
    finally:
        create_habitat_policy_class.cache_clear()


def test_profiler(tmp_path):
    p = Profiler()
    with p.measure("vlm"):
        p.add_episode(True, 2, 4, 10, 3.0)
        p.add_episode(False, 2, 3, 6, 1.0)
    assert spl(True, 0, 0) == 1 and spl(False, 0, 0) == 0
    assert spl(True, 2, 1) == 1
    with pytest.raises(ValueError):
        spl(True, -1, 1)
    result = p.write(tmp_path, name="test", mode="smoke", split="synthetic", services={})
    assert result["sr"] == 50 and result["spl"] == 25
    assert result["avg_steps"] == 8 and result["avg_reward"] == 2
    assert result["modules"]["vlm"]["mean_ms"] == 1000 * result["modules"]["vlm"]["total_s"]
    assert json.loads((tmp_path / "summary.json").read_text()) == result
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert all(f"Table {i}" in md for i in range(1, 6))


def test_smoke_subprocess(tmp_path):
    process = subprocess.run(
        [
            sys.executable,
            "scripts/run_eval.py",
            "--mode",
            "smoke",
            "--config",
            "configs/clip_w6_vqa.yaml",
            "--split",
            "configs/splits/hm3d_val_mini.yaml",
            "--episodes",
            "2",
            "--output",
            str(tmp_path),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert "synthetic" in process.stdout and not process.stderr
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["episodes"] == 2 and report["sr"] == 100
    assert report["modules"]["vqa"]["calls"] == report["modules"]["segmentation"]["calls"] > 0
    assert set(report["modules"]) == {"vlm", "detector", "segmentation", "vqa"}
    assert (tmp_path / "summary.md").is_file()


def test_dry_run_no_imports_or_downloads(tmp_path):
    root = Path.cwd()
    result = subprocess.run(
        [
            sys.executable,
            root / "scripts/download_weights.py",
            "--config",
            root / "configs/clip_w6_vqa.yaml",
            "--dry-run",
            "--prefetch",
            "--all-yolo",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.count("Would download") == 5 and "nanoLLaVA" in result.stdout
    assert not list(tmp_path.iterdir())


def test_peak_vram(monkeypatch):
    reset = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: reset.append(True),
        max_memory_allocated=lambda: 3 * 2**20,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with PeakVRAM() as tracker:
        assert reset
    assert tracker.peak_mib == 3 and tracker.source == "torch process"
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr("shutil.which", lambda _: "nvidia-smi")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "10\n12\n")
    with PeakVRAM() as fallback:
        pass
    assert fallback.peak_mib == 22 and "all GPUs" in fallback.source


def test_habitat_preflight_and_dispatch(tmp_path, monkeypatch):
    # Exercise run_eval's wiring without importing Habitat or starting a simulator.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runner = runpy.run_path("scripts/run_eval.py")
    monkeypatch.chdir(tmp_path)
    for path in [
        "config/experiments/vlfm_objectnav_hm3d.yaml",
        "data/pointnav_weights.pth",
        "data/dummy_policy.pth",
    ]:
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    cfg = Config(vqa=VQA(enabled=True, port=14321))
    names = {
        "vlm": cfg.vlm.model,
        "detector": "yolov7-e6e",
        "segmentation": "mobile_sam",
        "vqa": cfg.vqa.model,
    }
    for service, client in runner["CLIENTS"].items():
        monkeypatch.setenv(runner["PORTS"][service], "0")
        monkeypatch.setattr(
            client, "health", lambda self: dict(service=self.service, model=names[self.service])
        )
    with pytest.raises(SystemExit, match="yolov7-w6"):
        runner["habitat"](cfg, 3, tmp_path)
    names["detector"] = cfg.detector.model
    calls = []
    agent = SimpleNamespace(sim_sensors={"semantic_sensor": True})
    simulator = SimpleNamespace(agents=SimpleNamespace(main_agent=agent))
    config = SimpleNamespace(habitat=SimpleNamespace(simulator=simulator))

    def compose(path, overrides):
        assert Path(path).is_file()
        assert "habitat_baselines.test_episode_count=3" in overrides
        assert "habitat_baselines.rl.policy.use_vqa=true" in overrides
        return config

    run = SimpleNamespace(
        get_config=compose, execute_exp=lambda cfg, mode: calls.append((cfg, mode))
    )
    monkeypatch.setitem(sys.modules, "vlfm", SimpleNamespace(run=run))
    monkeypatch.setitem(sys.modules, "habitat.config", SimpleNamespace(read_write=nullcontext))
    monkeypatch.setitem(runner["habitat"].__globals__, "create_habitat_policy_class", lambda: None)
    runner["habitat"](cfg, 3, tmp_path)
    assert calls == [(config, "eval")] and not agent.sim_sensors
    assert os.environ["BLIP2_PORT"] == "14321"
