"""Shared service construction for individual CLIs, launcher and smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vlfm_efficient.config import Config, load_config
from vlfm_efficient.detectors.yolov7 import MockDetector, YOLOv7
from vlfm_efficient.segmentation.mobile_sam import MobileSAM, MockMobileSAM
from vlfm_efficient.serving.protocol import make_server
from vlfm_efficient.vlm.factory import MockITM, create_vlm
from vlfm_efficient.vqa.nanollava import MockVQA, NanoLLaVA

MOCKS = {"vlm": MockITM, "detector": MockDetector, "segmentation": MockMobileSAM, "vqa": MockVQA}
BACKENDS = {"vlm": create_vlm, "detector": YOLOv7, "segmentation": MobileSAM, "vqa": NanoLLaVA}


def backend_for(config: Config, service: str, mock: bool = False):
    if mock:
        return MOCKS[service]()
    return BACKENDS[service](getattr(config, service))


def serve_cli(service=None, preset="default_clip_w6"):
    parser = argparse.ArgumentParser(description="Serve one VLFM perception backend")
    if service is None:
        parser.add_argument("service", choices=BACKENDS)
    default = Path("configs") / (preset + ".yaml")
    if not default.is_file():
        default = Path(sys.prefix) / "share/vlfm-efficient" / default
    parser.add_argument("--config", default=default)
    parser.add_argument("--port", type=int)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    service = service or args.service
    cfg = load_config(args.config)
    port = getattr(cfg, service).port if args.port is None else args.port
    backend = backend_for(cfg, service, args.mock)
    with make_server(service, backend, port) as server:
        print(f"{service} listening on 127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    serve_cli()
