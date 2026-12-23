# vlfm-efficient

[Website](https://dmytro-kuzmenko.github.io/vlfm-efficient/) · [Paper (arXiv:2406.03015)](https://arxiv.org/abs/2406.03015) · [Upstream VLFM](https://github.com/bdaiinstitute/vlfm)

Clean, modular re-implementation of *Balancing Performance and Efficiency in Zero-shot Robotic Navigation* (Dmytro Kuzmenko & Nadiya Shvai, NaUKMA, ICTERI 2024). It plugs directly into upstream [VLFM](https://github.com/bdaiinstitute/vlfm) via its existing HTTP model-server interfaces—no upstream source edits required.

Replacing BLIP-2 with `open_clip` **CLIP-ViT-B/32** (`laion2b_s34b_b79k`) and YOLOv7-E6E with **YOLOv7-W6** (keeping MobileSAM, disabling GroundingDINO and VQA) reaches **54.05% SR** (+1.55 pp over VLFM) and **29.42% SPL** (−0.98 pp) on HM3D `val` at **2,774 MiB VRAM** (2.3× less than VLFM's 6,494 MiB).

## Published reference results

Reference numbers from Kuzmenko & Shvai (ICTERI 2024, Tables 1–5). No new HM3D runs are claimed here.

### HM3D `val` (2,000 episodes, Table 5)

| Approach | Params | VRAM (MiB) | SPL (%) ↑ | SR (%) ↑ |
|---|---:|---:|---:|---:|
| VLFM (BLIP-2 + YOLOv7-E6E) | 1.56B | 6,494 | **30.40** | 52.50 |
| VLFM + CLIP + nanoLLaVA VQA (ours) | 1.33B | ~8,776 | 27.24 | 53.35 |
| **VLFM + CLIP + YOLOv7-W6 (ours, final)** | **231.5M** | **2,774** | 29.42 | **54.05** |

<details>
<summary>Model breakdown (Table 1) and HM3D <code>val-mini</code> ablations (Tables 2–4)</summary>

**Table 1 · Per-model resources** (underlined/bold = final lightweight setup):

| Model | Params | VRAM (MiB) |
|---|---:|---:|
| BLIP-2 | 1.4B | 2,976 |
| **CLIP-ViT-B/32** | **151.3M** | **806** |
| YOLOv7-E6E | 151.7M | 3,032 |
| **YOLOv7-W6** | **70.4M** | **1,482** |
| **MobileSAM** | **9.8M** | **486** |
| nanoLLaVA (optional VQA) | 1.1B | 6,002 |

**Table 2 · HM3D `val-mini` (2 scenes, 30 episodes):**

| VLM | Detector | VQA | Avg. reward | SPL (%) ↑ | SR (%) ↑ | Time (min) |
|---|---|:---:|---:|---:|---:|---:|
| BLIP-2 | YOLOv7-E6E | — | 3.45 | 32.46 | 53.33 | 24.12 |
| CLIP-ViT-B/32 | YOLOv7-E6E | — | 3.50 | 28.20 | 56.67 | 20.71 |
| CLIP-ViT-B/32 + DistilBERT | YOLOv7-E6E | — | 3.87 | 27.74 | 53.33 | 27.53 |
| CLIP-ViT-B/32 + RoBERTa | YOLOv7-E6E | — | 3.80 | 27.85 | 50.00 | 28.21 |
| ConvNeXt-XXL | YOLOv7-E6E | — | 3.00 | 25.75 | 43.33 | 28.59 |
| CLIP-ViT-B/16 | YOLOv7-E6 | ✓ | 3.55 | 25.91 | 56.67 | 29.66 |
| CLIP-ViT-B/32 | YOLOv7-E6E | ✓ | 4.54 | 28.37 | 63.33 | 26.47 |
| CLIP-ViT-B/32 | YOLOv7 | ✓ | 3.94 | 28.70 | 63.33 | 29.11 |
| CLIP-ViT-B/32 | YOLOv7-E6E | ✓ | 4.51 | 30.35 | 70.00 | 28.82 |
| CLIP-ViT-B/32 | YOLOv7-W6 | ✓ | 4.68 | 29.42 | 70.00 | 24.98 |

*(Both `CLIP-ViT-B/32 + YOLOv7-E6E + VQA` rows are retained as published in the paper.)*

</details>

## Quickstart

### 1. Offline smoke test & unit tests (no GPU or Habitat required)

Requires Python 3.9+ with `numpy`, `Pillow`, and `PyYAML`.

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
python scripts/run_eval.py --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val_mini.yaml --mode smoke --episodes 3
```

### 2. GPU perception servers (12 GB VRAM friendly)

On Linux with CUDA 11.8 (see `Dockerfile` for a reference container image):

```bash
python -m pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[gpu,vqa]"
git clone https://github.com/WongKinYiu/yolov7.git yolov7 && git -C yolov7 checkout a207844b1ce82d204ab36d87d496728d3d2348e7
python scripts/download_weights.py --config configs/default_clip_w6.yaml --prefetch
python scripts/launch_servers.py --config configs/default_clip_w6.yaml
```

Default drop-in VLFM server ports: VLM `12182` (`/blip2itm`), MobileSAM `12183` (`/mobile_sam`), YOLOv7 `12184` (`/yolov7`), optional nanoLLaVA VQA `12185` (`/blip2`). GroundingDINO (`12181`) is disabled by default.

### 3. Habitat HM3D evaluation

In a separate Habitat-Sim / upstream VLFM environment (same host while the perception servers run):

```bash
git clone https://github.com/bdaiinstitute/vlfm.git ../vlfm && git -C ../vlfm checkout 584ed56008754fde7997d904983607def8328322
python -m pip install -e .
(cd ../vlfm && python -m vlfm.utils.generate_dummy_policy)
python scripts/run_eval.py --mode habitat --vlfm-root ../vlfm --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val.yaml
```

## Configs & dataset notes

| Config | VLM | Detector | VQA |
|---|---|---|---|
| `configs/default_clip_w6.yaml` | CLIP-ViT-B/32 (`laion2b_s34b_b79k`) | YOLOv7-W6 | Off |
| `configs/clip_w6_vqa.yaml` | CLIP-ViT-B/32 (`laion2b_s34b_b79k`) | YOLOv7-W6 | nanoLLaVA |
| `configs/blip2_baseline.yaml` | BLIP-2 (LAVIS, separate `.[blip2]` env) | YOLOv7-E6E | Off |
| `configs/ablations/*.yaml` | CLIP-ViT-B/16, ConvNeXt-XXL, DistilBERT/RoBERTa hybrids | YOLOv7 / W6 / E6 / E6E | Per Table 2 |

- **DistilBERT / RoBERTa hybrids:** pass trained projection weights via `vlm.projection` (`.npy`, shape `512 × 768`); the default seeded fallback is untrained.
- **HM3D vs. MP3D:** the paper evaluates **HM3D only** (all 6 HM3D goals are in COCO-80). `configs/splits/mp3d_template.yaml` and MP3D category mappings are provided as a starting point, but non-COCO MP3D categories (e.g., `fireplace`, `towel`) require enabling an open-vocabulary detector.
- Full HTTP contract, profiler details, and Docker notes live in the [documentation site](https://dmytro-kuzmenko.github.io/vlfm-efficient/) (`website/docs/`).

## Citation

```bibtex
@inproceedings{kuzmenko2024balancing,
  title={Balancing Performance and Efficiency in Zero-shot Robotic Navigation},
  author={Kuzmenko, Dmytro and Shvai, Nadiya},
  booktitle={ICTERI},
  year={2024},
  eprint={2406.03015},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

MIT licensed ([LICENSE](LICENSE)). Upstream VLFM, model code, checkpoints, and datasets retain their respective licenses.
