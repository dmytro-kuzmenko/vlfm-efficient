"""Run a synthetic localhost check or evaluate with upstream VLFM and Habitat."""

from __future__ import annotations

import argparse
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vlfm_efficient.config import load_config
from vlfm_efficient.detectors.yolov7 import YOLOv7Client
from vlfm_efficient.policy.efficient_policy import (
    EfficientObjectNavPipeline,
    create_habitat_policy_class,
)
from vlfm_efficient.profiling.profiler import Profiler
from vlfm_efficient.segmentation.mobile_sam import MobileSAMClient
from vlfm_efficient.serving.protocol import running_server
from vlfm_efficient.serving.runtime import backend_for
from vlfm_efficient.vlm.openclip_itm import OpenCLIPClient
from vlfm_efficient.vqa.nanollava import NanoLLaVAClient

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {
    "vlm": OpenCLIPClient,
    "detector": YOLOv7Client,
    "segmentation": MobileSAMClient,
    "vqa": NanoLLaVAClient,
}
PORTS = {
    "vlm": "BLIP2ITM_PORT",
    "detector": "YOLOV7_PORT",
    "segmentation": "SAM_PORT",
    "vqa": "BLIP2_PORT",
}


def synthetic_episode(pipeline, index):
    """A forward corridor with an initially occluded target and a 0.9 m stop radius."""
    pipeline.reset()
    rgb = np.zeros((48, 65, 3), np.uint8)
    distance = 1.35 + 0.25 * (index % 4)
    goal = np.array([distance, 0.0])
    position = np.zeros(2)
    yaw = length = 0.0
    success = False
    for step in range(1, 21):
        remaining = math.dist(position, goal)
        if step > 1:
            rgb[:] = (120, 160, 80)
        depth = np.full(rgb.shape[:2], remaining, dtype=np.float32)
        if step == 1:
            # A narrow opening at the corridor entrance constrains the first frontier.
            depth[:, :30] = depth[:, 35:] = 0.25
        decision = pipeline.step(rgb, depth, "chair", (*position, yaw))
        if decision.action == "stop":
            success = remaining <= pipeline.stop_radius + 1e-6
            break
        if decision.action == "move_forward":
            position += 0.25 * np.array([math.cos(yaw), math.sin(yaw)])
            length += 0.25
        else:
            yaw += math.radians(30 if decision.action == "turn_left" else -30)
    pipeline.profiler.add_episode(success, distance - pipeline.stop_radius, length, step)


def smoke(cfg, episodes, output):
    with ExitStack() as stack:
        clients = {}
        for name in cfg.services:
            port = stack.enter_context(running_server(name, backend_for(cfg, name, mock=True)))
            clients[name] = CLIENTS[name](port)
        health = {key: client.health() for key, client in clients.items()}
        profiler = Profiler()
        pipeline = EfficientObjectNavPipeline(cfg, profiler=profiler, **clients)
        for i in range(episodes):
            synthetic_episode(pipeline, i)
        stats = profiler.write(
            output,
            name=cfg.name,
            mode="smoke",
            split=f"{cfg.split.dataset}/{cfg.split.split} preset",
            services=health,
        )
    print(f"Smoke only (synthetic RGB-D) | {cfg.name} | {episodes} episodes")
    print(
        "Mock HTTP calls | "
        + " | ".join(f"{key} {m['calls']}" for key, m in stats["modules"].items())
    )
    print(f"SR {stats['sr']:.2f}% | SPL {stats['spl']:.2f}% | mean steps {stats['avg_steps']:.2f}")
    print(f"Reports: {output.as_posix()}/summary.json and {output.as_posix()}/summary.md")


def habitat(cfg, episodes, root):
    if cfg.split.dataset != "hm3d":
        raise SystemExit(
            "MP3D is a template only. Supply an MP3D Habitat config and non-COCO detector first."
        )
    root = root.resolve()
    for path in [
        "config/experiments/vlfm_objectnav_hm3d.yaml",
        "data/pointnav_weights.pth",
        "data/dummy_policy.pth",
    ]:
        if not (root / path).is_file():
            raise SystemExit(f"Missing {root / path}. See README for --vlfm-root and data setup.")
    os.chdir(root)
    sys.path.insert(0, str(root))
    expected = {
        "vlm": cfg.vlm.model + ("+" + cfg.vlm.text_encoder if cfg.vlm.backend == "hybrid" else ""),
        "detector": cfg.detector.model,
        "segmentation": "mobile_sam",
        "vqa": cfg.vqa.model,
    }
    for name, port in cfg.services.items():
        os.environ[PORTS[name]] = str(port)
        try:
            status = CLIENTS[name](port, timeout=5).health()
        except OSError as exc:
            raise SystemExit(f"Start {name} on port {port} with scripts/launch_servers.py") from exc
        if (
            status["service"] != name
            or status["model"] != expected[name]
            or cfg.vlm.backend == "mock"
        ):
            raise SystemExit(
                f"Expected a real {expected[name]} on port {port}, got {status['model']}"
            )
    try:
        from habitat.config import read_write
        from vlfm import run  # Registers VLFM's Hydra search path, trainers and sensors.
    except ImportError as exc:
        raise SystemExit(f"Install upstream VLFM with Habitat support ({exc})") from exc
    create_habitat_policy_class()
    overrides = [
        f"habitat_baselines.eval.split={cfg.split.split}",
        f"habitat_baselines.test_episode_count={episodes}",
        f"habitat_baselines.rl.policy.use_vqa={str(cfg.vqa.enabled).lower()}",
        f"habitat_baselines.rl.policy.coco_threshold={cfg.detector.threshold}",
    ]
    config = run.get_config(
        str(ROOT / "configs/habitat/vlfm_efficient_hm3d.yaml"), overrides=overrides
    )
    with read_write(config):
        config.habitat.simulator.agents.main_agent.sim_sensors.pop("semantic_sensor", None)
    run.execute_exp(config, "eval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_clip_w6.yaml")
    parser.add_argument("--split", help="Split YAML, defaults to HM3D val")
    parser.add_argument("--mode", choices=("smoke", "habitat"), default="smoke")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", type=Path, default=Path("reports/smoke"))
    parser.add_argument(
        "--vlfm-root", type=Path, default=Path(os.environ.get("VLFM_ROOT", "../vlfm"))
    )
    args = parser.parse_args()
    cfg = load_config(args.config, args.split)
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.mode == "smoke":
        smoke(cfg, args.episodes or 3, args.output)
    else:
        habitat(cfg, args.episodes or cfg.split.episodes, args.vlfm_root)


if __name__ == "__main__":
    main()
