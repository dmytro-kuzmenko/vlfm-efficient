"""Episode metrics and wall-clock measurements, independent of Habitat."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean


def spl(success: bool, shortest_path: float, path_length: float) -> float:
    if any(not math.isfinite(x) or x < 0 for x in (shortest_path, path_length)):
        raise ValueError("Path lengths must be finite and nonnegative")
    denominator = max(shortest_path, path_length)
    return float(success) * (shortest_path / denominator if denominator else 1.0)


class PeakVRAM:
    """Track local torch allocations or sample GPU-wide use with nvidia-smi."""

    def __init__(self):
        self.peak_mib = None
        self.source = "unavailable"
        self.stop = threading.Event()
        self.thread = None

    def _sample(self):
        try:
            result = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                timeout=3,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            self.peak_mib = max(self.peak_mib or 0, sum(int(x) for x in result.splitlines()))
        except (ValueError, OSError, subprocess.SubprocessError):
            self.stop.set()

    def _poll(self):
        while not self.stop.wait(0.5):
            self._sample()

    def __enter__(self):
        try:
            import torch
        except (ImportError, OSError):
            torch = None
        if torch is not None and torch.cuda.is_available():
            self.cuda = torch.cuda
            self.cuda.reset_peak_memory_stats()
            self.source = "torch process"
        elif shutil.which("nvidia-smi"):
            self.source = "nvidia-smi all GPUs"
            self._sample()
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        if self.thread:
            self.stop.set()
            self.thread.join()
            self._sample()
        elif self.source == "torch process":
            self.peak_mib = self.cuda.max_memory_allocated() / 2**20


class Profiler:
    def __init__(self):
        self.started = time.perf_counter()
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.episodes = []

    @contextmanager
    def measure(self, module):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[module] += time.perf_counter() - start
            self.calls[module] += 1

    def add_episode(self, success, shortest_path, path_length, steps, reward=None):
        self.episodes.append(
            dict(
                success=bool(success),
                shortest_path=shortest_path,
                path_length=path_length,
                steps=steps,
                reward=reward,
                spl=spl(success, shortest_path, path_length),
            )
        )

    def summary(self):
        if not self.episodes:
            raise ValueError("No episodes recorded")

        def average(key):
            return fmean(row[key] for row in self.episodes)

        return dict(
            episodes=len(self.episodes),
            sr=100 * average("success"),
            spl=100 * average("spl"),
            avg_steps=average("steps"),
            avg_reward=average("reward")
            if all(row["reward"] is not None for row in self.episodes)
            else None,
            elapsed_s=time.perf_counter() - self.started,
            modules={
                name: dict(
                    calls=count,
                    total_s=self.seconds[name],
                    mean_ms=1000 * self.seconds[name] / count,
                )
                for name, count in self.calls.items()
            },
        )

    def write(self, directory, *, name, mode, split, services, peak=None):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        stats = self.summary()
        data = dict(
            name=name,
            mode=mode,
            split=split,
            services=services,
            **stats,
            episode_details=self.episodes,
            peak_vram_mib=peak.peak_mib if peak else None,
            peak_source=peak.source if peak else "unmeasured",
        )
        (path / "summary.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        lines = [
            f"# {name} · {mode}",
            "",
            f"{split} · {stats['episodes']} episodes. SR and SPL are percentages.",
        ]
        if mode == "smoke":
            lines += [
                "",
                "Synthetic mock observations and HTTP timings only. No Habitat benchmark was run.",
            ]

        def table(title, headers, rows):
            lines.extend(
                [
                    "",
                    "## " + title,
                    "",
                    "| " + " | ".join(headers) + " |",
                    "|" + "---|" * len(headers),
                ]
            )
            for row in rows:
                lines.append("| " + " | ".join(str(x) for x in row) + " |")

        table(
            "Table 1 · Service telemetry",
            ["Service", "Model", "Parameters (M)", "Allocated MiB"],
            [(key, s["model"], s["params_m"], s["vram_mib"]) for key, s in services.items()],
        )
        lines += [
            "",
            f"Peak VRAM ({data['peak_source']}) {data['peak_vram_mib']} MiB"
            if data["peak_vram_mib"] is not None
            else "Peak VRAM unavailable.",
        ]
        scores = [round(stats["spl"], 2), round(stats["sr"], 2)]
        table(
            "Table 2 · Episode results",
            ["Preset", "Mean reward", "SPL", "SR", "Minutes"],
            [
                [
                    name,
                    stats["avg_reward"] if stats["avg_reward"] is not None else "n/a",
                    *scores,
                    round(stats["elapsed_s"] / 60, 5),
                ]
            ],
        )
        modules = stats["modules"]
        table(
            "Table 3 · Latency",
            ["Mean steps", *[f"{m} (ms)" for m in modules], "SPL", "SR"],
            [[stats["avg_steps"], *[round(m["mean_ms"], 3) for m in modules.values()], *scores]],
        )
        table(
            "Table 4 · Component totals",
            ["Module", "Calls", "Seconds"],
            [(key, m["calls"], round(m["total_s"], 6)) for key, m in modules.items()],
        )
        table(
            "Table 5 · Run summary",
            ["Preset", "Parameters (M)", "SPL", "SR"],
            [[name, round(sum(s["params_m"] for s in services.values()), 3), *scores]],
        )
        (path / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return data
