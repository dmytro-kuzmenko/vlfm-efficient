"""Supervise only enabled services, one model per worker process."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vlfm_efficient.config import load_config
from vlfm_efficient.serving.protocol import request_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_clip_w6.yaml")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--check", action="store_true", help="Stop after all health checks succeed")
    args = parser.parse_args()
    cfg = load_config(args.config)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    processes = {}

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for name, port in cfg.services.items():
            python = sys.executable
            if name == "vlm" and cfg.vlm.backend == "blip2" and not args.mock:
                python = env.get("BLIP2_PYTHON", python)
            command = [
                python,
                "-m",
                "vlfm_efficient.serving.runtime",
                name,
                "--config",
                args.config,
            ]
            if args.mock:
                command.append("--mock")
            processes[name] = subprocess.Popen(command, env=env)
        pending = set(processes)
        deadline = time.monotonic() + args.timeout
        while True:
            for name, worker in processes.items():
                if worker.poll() is not None:
                    raise SystemExit(f"{name} exited with code {worker.returncode}")
                if name not in pending:
                    continue
                port = cfg.services[name]
                try:
                    h = request_json(f"http://127.0.0.1:{port}/health", timeout=1)
                except (URLError, TimeoutError, ConnectionError):
                    continue
                if h["status"] != "ok" or h["service"] != name:
                    raise SystemExit(f"Unexpected service at port {port}")
                pending.remove(name)
                print(
                    f"{name:14} {port}  {h['model']}  {h['params_m']} M  {h['vram_mib']} MiB",
                    flush=True,
                )
            if not pending and args.check:
                return
            if pending and time.monotonic() > deadline:
                raise SystemExit(f"Timed out waiting for {sorted(pending)}")
            time.sleep(0.2 if pending else 1)
    except KeyboardInterrupt:
        pass
    finally:
        for worker in processes.values():
            if worker.poll() is None:
                worker.terminate()
        for worker in processes.values():
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    main()
