# vlfm-efficient

A clean, modular re-implementation of [Balancing Performance and Efficiency in Zero-shot Robotic Navigation](https://arxiv.org/abs/2406.03015) by Dmytro Kuzmenko and Nadiya Shvai (NaUKMA, ICTERI 2024). It extends [VLFM](https://github.com/bdaiinstitute/vlfm/tree/584ed56008754fde7997d904983607def8328322) through its existing HTTP interfaces. No upstream source edits are required.

The final system replaces BLIP-2 with CLIP ViT-B/32 and YOLOv7-E6E with W6, retains MobileSAM and disables GroundingDINO and VQA. On HM3D validation, the authors reported **54.05% success, 29.42% SPL and 2,774 MiB**. Relative to VLFM, success rose 1.55 percentage points, SPL fell 0.98 points and VRAM use fell by a factor of about 2.3. The paper’s small-split VQA gain did not generalize to full validation.

## Quick start without a GPU

Run commands from this repository root. Python 3.9+ with NumPy, Pillow and PyYAML is sufficient for smoke evaluation. The scripts and pytest resolve the local `src` tree directly. Skip the install command if these packages, pytest and Ruff are already available.

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src scripts tests
python scripts/run_eval.py --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val_mini.yaml --mode smoke --episodes 3
python scripts/download_weights.py --config configs/default_clip_w6.yaml --dry-run
python scripts/launch_servers.py --config configs/clip_w6_vqa.yaml --mock --check
```

Smoke mode starts real loopback servers on ephemeral ports, feeds synthetic RGB-D corridor observations through the clients and shuts the servers down. It uses a mock chair detection and a geometric stop condition. The split selects metadata only. No Habitat scenes or weights are loaded. The default is three synthetic episodes. Use `--output PATH` to change the report directory from `reports/smoke`. Repeated runs replace `summary.json` and `summary.md` there.

## Architecture

1. **Initialize.** Bind the configured clients, reset per-episode maps and establish the RGB-D camera and odometry frame. Habitat loads upstream PointNav.
2. **Explore.** Score the frame against the goal prompt, accumulate spatial values and choose a frontier. OpenCLIP caches up to 256 prompt embeddings and uses FP16 on CUDA by default.
3. **Approach.** Match COCO labels, filter by confidence, denormalize each box, segment it and optionally confirm the contour. Project valid mask depth into the episode frame and navigate toward the nearest goal point.

`EfficientObjectNavPipeline.step(rgb, depth, target, pose)` takes uint8 RGB, aligned optical depth in metres and an `(x, y, yaw)` pose in metres and radians. Call `reset()` between episodes. This standalone implementation uses a sparse free-space grid, mean cell values and a geometric turn/forward controller. It is intended for integration tests and experimentation. The Habitat adapter subclasses `HabitatITMPolicyV2` and uses VLFM’s own exploration, mapping, object memory, PointNav and trainer for benchmark evaluation.

### HTTP contract

Each POST takes JSON with `image` encoded as base64 JPEG. The [upstream wrapper](https://github.com/bdaiinstitute/vlfm/blob/584ed56008754fde7997d904983607def8328322/vlfm/vlm/server_wrapper.py) passes RGB arrays directly to OpenCV. The Pillow fallback swaps red and blue on both encode and decode to preserve that convention. JPEG quality defaults to 90.

| Service | Port | POST routes | Extra input | Result |
|---|---:|---|---|---|
| ITM | 12182 | `/blip2itm`, `/clip_itm` | `txt` | `response` float cosine |
| Detector | 12184 | `/yolov7` | none | `boxes` normalized xyxy, `logits` scores, `phrases` COCO labels |
| MobileSAM | 12183 | `/mobile_sam` | `bbox` pixel xyxy | `cropped_mask` base64, exactly H × W raw uint8 bytes |
| VQA | 12185 | `/blip2`, `/vqa` | `prompt` with `txt` fallback | `response` string |

Every service exposes `GET /health` with `status`, `service`, `model`, `params_m` and `vram_mib`. The latter measures current process-local CUDA tensor allocations. Mocks report zero. Servers bind to loopback and serialize model access per process.

Contour verification draws red RGB (255, 0, 0) contours on a copy using OpenCV thickness 2 or a Pillow boundary approximation. It asks `Question: Is this a chair? Answer:`, omitting the article for labels ending in `ing`. A trimmed, case-insensitive prefix of `yes` confirms the candidate.

## GPU perception services

Use a separate Linux Python 3.9 or 3.10 environment with a compatible NVIDIA driver. The following pins match the perception stack in the Dockerfile.

```bash
python -m pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[gpu,vqa]"
git clone https://github.com/WongKinYiu/yolov7.git yolov7
git -C yolov7 checkout a207844b1ce82d204ab36d87d496728d3d2348e7
python scripts/download_weights.py --config configs/default_clip_w6.yaml --prefetch
python scripts/launch_servers.py --config configs/default_clip_w6.yaml
```

Set `YOLOV7_ROOT` to use an existing checkout. The downloader places public YOLOv7 and MobileSAM checkpoints in `data/`, checks their release sizes and preserves existing files. `--all-yolo` selects all four variants. `--prefetch` also caches the selected OpenCLIP weights and, when enabled, nanoLLaVA and its vision tower. First model use can still download dependencies. Use trusted sources for serialized checkpoints. [nanoLLaVA](https://huggingface.co/qnguyen3/nanoLLaVA) executes repository model code with `trust_remote_code=True` at a pinned revision.

The supervisor prints readiness, ports, parameter counts and VRAM. Ctrl-C stops the workers. On Linux, `bash scripts/launch_servers.sh --config configs/clip_w6_vqa.yaml` runs the supervisor under tmux. A 12 GB workstation has more headroom with the default three services. Allow additional memory for the simulator and CUDA contexts. To run one installed service, use `vlfm-serve vlm --config configs/default_clip_w6.yaml --port 12182`. The other service names are `detector`, `segmentation` and `vqa`.

### Presets and assumptions

- `default_clip_w6.yaml` selects ViT-B-32 with `laion2b_s34b_b79k`. `clip_w6_vqa.yaml` adds nanoLLaVA. The detector passes proposals through NMS at 0.25 confidence and 0.45 IoU. The policy threshold defaults to 0.8. The YOLO backend uses aspect-preserving letterboxing to a stride-aligned input up to 640 pixels.
- `blip2_baseline.yaml` selects LAVIS BLIP-2 ITC and E6E. In a separate environment install `python -m pip install -e ".[blip2]"`. Set `BLIP2_PYTHON` to that interpreter’s absolute path in the GPU launcher environment. LAVIS requires older Transformers and timm. All supplied presets disable GroundingDINO.
- `configs/ablations/` covers the remaining unique Table 2 combinations. ViT-B/16 and ConvNeXt-XXL checkpoint tags are implementation choices. The two hybrid presets use a 768-dimensional first-token embedding from DistilBERT or RoBERTa, a bias-free 768 → 512 projection, and L2 normalization. The paper does not supply projection weights. Set `vlm.projection` to a float `.npy` matrix of shape (512, 768). The seeded fallback is **untrained** and cannot establish the published hybrid scores.

## Habitat evaluation

Use the [upstream Habitat setup and dataset instructions](https://github.com/bdaiinstitute/vlfm/blob/584ed56008754fde7997d904983607def8328322/README.md) at the pinned revision below. Install this package without extras in that environment. Keep the perception supervisor running in its own environment on the same host.

```bash
git clone https://github.com/bdaiinstitute/vlfm.git ../vlfm
git -C ../vlfm checkout 584ed56008754fde7997d904983607def8328322
# After installing VLFM with Habitat and preparing the licensed data
python -m pip install -e .
(cd ../vlfm && python -m vlfm.utils.generate_dummy_policy)
python scripts/run_eval.py --mode habitat --vlfm-root ../vlfm --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val_mini.yaml
```

The runner switches to the upstream checkout, uses its `data/pointnav_weights.pth` and `data/dummy_policy.pth`, checks enabled services and registers `EfficientHabitatPolicy`. It composes the upstream HM3D experiment through Hydra, forwarding the selected ports, VQA flag, threshold, split and episode limit. Habitat metrics and logs come from the upstream trainer. Use `--episodes N` to limit a run. For full validation select `configs/splits/hm3d_val.yaml`.

### HM3D and MP3D

The paper evaluated **HM3D only**. Obtain the licensed scenes and HM3D ObjectNav v1 episodes separately. Under upstream `data/`, Habitat expects `scene_datasets/` and `datasets/objectnav/hm3d/v1/{split}/{split}.json.gz` with the associated content files. The mini preset uses `val_mini` (two scenes, 30 episodes). Confirm that the mini data is present and named accordingly. Taking the first 30 full-validation episodes does not recreate that split.

`configs/splits/mp3d_template.yaml` is an experimental starting point. The package includes upstream’s 21 MP3D category mappings. COCO-80 covers all six HM3D goals but misses MP3D targets such as fireplaces and towels. The policy ignores unsupported labels and never falls back to GroundingDINO. The HM3D evaluation command rejects the MP3D template until a suitable experiment and detector are supplied.

### Docker reference

The Linux image separates CUDA 11.8 perception workers from Habitat-Sim 0.2.4 and VLFM’s older PyTorch environment. It includes the upstream checkout and its PointNav data. It excludes local weights, caches and datasets from the build context. The image is a reference recipe and has not been validated on GPU hardware here.

```bash
docker build -t vlfm-efficient .
docker run --rm vlfm-efficient
docker run --rm -it --gpus all --shm-size=4g -v "$HM3D_SCENES:/opt/vlfm/data/scene_datasets:ro" -v "$OBJECTNAV_DATASETS:/opt/vlfm/data/datasets:ro" vlfm-efficient bash
```

Inside the GPU container run the download command and tmux launcher above, generate the dummy policy from `/opt/vlfm` with `/opt/habitat/bin/python`, then use that same interpreter for `scripts/run_eval.py --mode habitat`. The default `VLFM_ROOT` is already set. The optional LAVIS environment is separate.

## Measurements

`Profiler.measure()` records module calls and wall times. Client timings include JPEG, transport and decoding. `Profiler.add_episode()` records success, shortest distance, traveled distance, steps and optional reward. SR is the mean success indicator. SPL averages success times shortest distance divided by the greater of shortest and traveled distance. Reports express both as percentages. `PeakVRAM` tracks local PyTorch CUDA peak allocation or samples GPU-wide memory with `nvidia-smi` every 0.5 seconds. These scopes differ. Smoke runs leave peak VRAM unmeasured.

## Published reference results

All numbers below are from [Kuzmenko and Shvai, Tables 1–5](https://arxiv.org/pdf/2406.03015). They are reference values only. No new benchmark results are claimed.

### Table 1 · Model resources

| Model | Parameters | VRAM (MiB) |
|---|---:|---:|
| BLIP-2 | 1.4B | 2,976 |
| CLIP ViT-B/32 | 151.3M | 806 |
| YOLOv7-E6E | 151.7M | 3,032 |
| YOLOv7-W6 | 70.4M | 1,482 |
| MobileSAM | 9.8M | 486 |
| nanoLLaVA | 1.1B | 6,002 |
| **VLFM baseline** | **1.56B** | **6,494** |
| **Final system** | **231.5M** | **2,774** |

### Table 2 · HM3D val-mini, 2 scenes and 30 episodes

Times cover all modules for all 30 episodes. B/32 and B/16 denote CLIP ViT variants. All detectors belong to the YOLOv7 family. Two B/32 + E6E + VQA rows appear in the paper with different results and no distinguishing settings. Both are retained in publication order.

| VLM | Detector | VQA | Mean reward | SPL (%) | SR (%) | Minutes |
|---|---|:---:|---:|---:|---:|---:|
| BLIP-2 | E6E | No | 3.45 | 32.46 | 53.33 | 24.12 |
| B/32 | E6E | No | 3.5 | 28.2 | 56.67 | 20.71 |
| B/32 + DistilBERT | E6E | No | 3.87 | 27.74 | 53.33 | 27.53 |
| B/32 + RoBERTa | E6E | No | 3.8 | 27.85 | 50 | 28.21 |
| ConvNeXt-XXL | E6E | No | 3.00 | 25.75 | 43.33 | 28.59 |
| B/16 | E6 | Yes | 3.55 | 25.91 | 56.67 | 29.66 |
| B/32 | E6E | Yes | 4.54 | 28.37 | 63.33 | 26.47 |
| B/32 | Base | Yes | 3.94 | 28.7 | 63.33 | 29.11 |
| B/32 | E6E | Yes | 4.51 | 30.35 | 70 | 28.82 |
| B/32 | W6 | Yes | 4.68 | 29.42 | 70 | 24.98 |

### Table 3 · HM3D val-mini, 2 scenes and 30 episodes

| VLM | Detector | VQA | Mean steps | VLM (ms) | Detector (ms) | SPL (%) | SR (%) |
|---|---|:---:|---:|---:|---:|---:|---:|
| BLIP-2 | E6E | No | 141 | 123.6 | 206.2 | 32.46 | 53.33 |
| CLIP | E6E | Yes | 179 | 75 | 206.2 | 30.35 | 70 |
| CLIP | W6 | Yes | 186 | 75 | 167.6 | 29.42 | 70 |
| CLIP | Base | Yes | 209 | 75 | 168.2 | 28.7 | 63.33 |

### Table 4 · HM3D val-mini, component totals

| Component | BLIP-2 setup (s) | CLIP setup (s) |
|---|---:|---:|
| VLM | 521.0 | 419.3 |
| Detector | 850.4 | 937.7 |
| Segmentation | 57.3 | 36.6 |
| VQA | — | 105.2 |

### Table 5 · HM3D validation, 2,000 episodes

| Approach | Semantic navigation training | Parameters | SPL (%) | SR (%) |
|---|---|---:|---:|---:|
| PIRLNav | ObjectNav | ~23M | 27.1 | 64.1 |
| ZSON | ImageNav | ~85M | 12.6 | 25.5 |
| ESC | None | ~65M | 22.3 | 39.2 |
| VLFM (BLIP-2) | None | 1.56B | 30.4 | 52.5 |
| VLFM + CLIP & VQA | None | 1.33B | 27.24 | 53.35 |
| **VLFM + CLIP (final)** | None | **231.5M** | **29.42** | **54.05** |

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

This extension is [MIT licensed](LICENSE). Upstream VLFM, model code, checkpoints and datasets retain their respective licenses.
