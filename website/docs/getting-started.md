---
description: Test the pipeline offline, start CUDA perception services and run HM3D ObjectNav in Habitat.
---

# Getting started

Run commands from the [repository root](https://github.com/dmytro-kuzmenko/vlfm-efficient). Start with a synthetic check, then use separate Python environments for GPU perception and Habitat on the same host.

## Offline smoke run

Use Python 3.9 or newer. The first command installs NumPy, Pillow, PyYAML and the development tools. Skip it if those dependencies are already available.

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
python scripts/run_eval.py --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val_mini.yaml --mode smoke --episodes 3
```

Smoke mode starts local HTTP servers with mock models and moves through synthetic RGB-D corridors toward a chair. The split supplies metadata only. The run needs no GPU, weights or Habitat scenes.

Check `reports/smoke/summary.json` and `summary.md` for calls and episode metrics. Use `--output PATH` to keep a previous report.

## GPU perception

Use Linux, Python 3.9 or 3.10 and a driver compatible with CUDA 11.8. The GPU extra installs OpenCLIP and a pinned MobileSAM checkout. The VQA extra supports the optional nanoLLaVA service.

```bash
python -m pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
python -m pip install -e ".[gpu,vqa]"
git clone https://github.com/WongKinYiu/yolov7.git yolov7
git -C yolov7 checkout a207844b1ce82d204ab36d87d496728d3d2348e7
python scripts/download_weights.py --config configs/default_clip_w6.yaml --prefetch
python scripts/launch_servers.py --config configs/default_clip_w6.yaml
```

Set `YOLOV7_ROOT` to reuse an existing checkout. The downloader puts YOLOv7 and MobileSAM checkpoints in `data/`. Use `--dry-run` to inspect downloads or `--all-yolo` for all detector variants. The `--prefetch` flag also caches OpenCLIP and any enabled VQA weights.

Leave the supervisor running once the [services](./architecture.md#http-contract) are ready. Stop the workers with Ctrl+C. Allow GPU memory for CUDA contexts and the simulator in addition to the model allocations.

## Habitat-Lab evaluation

In a second terminal, prepare a separate environment for upstream VLFM, Habitat-Lab and Habitat-Sim.

```bash
git clone https://github.com/bdaiinstitute/vlfm.git ../vlfm
git -C ../vlfm checkout 584ed56008754fde7997d904983607def8328322
```

Follow [VLFM’s setup instructions](https://github.com/bdaiinstitute/vlfm/blob/584ed56008754fde7997d904983607def8328322/README.md) at that revision. Obtain the licensed scenes and HM3D ObjectNav v1 episodes separately. Check these paths under `../vlfm/data/` before running evaluation.

- `pointnav_weights.pth` contains the upstream navigation weights.
- `scene_datasets/` contains HM3D scenes.
- `datasets/objectnav/hm3d/v1/val/val.json.gz` and its content files provide full validation.

Install this project without extras in the Habitat environment and generate the dummy policy.

```bash
python -m pip install -e .
(cd ../vlfm && python -m vlfm.utils.generate_dummy_policy)
python scripts/run_eval.py --mode habitat --vlfm-root ../vlfm --config configs/default_clip_w6.yaml --split configs/splits/hm3d_val.yaml
```

The runner verifies each service and passes the experiment to the upstream trainer. Use `--episodes N` to cap the run. The separate [val-mini split](./configs-and-ablations.md#hm3d-and-mp3d) requires its own data.

## Docker reference

The [Dockerfile](https://github.com/dmytro-kuzmenko/vlfm-efficient/blob/main/Dockerfile) keeps CUDA 11.8 perception in `/opt/perception` and Habitat-Sim 0.2.4 in `/opt/habitat`. The default container command runs the smoke check.

```bash
docker build -t vlfm-efficient .
docker run --rm vlfm-efficient
```

For GPU evaluation set `HM3D_SCENES` and `OBJECTNAV_DATASETS` to the corresponding host directories, then mount them read-only.

```bash
docker run --rm -it --gpus all --shm-size=4g \
  -v "$HM3D_SCENES:/opt/vlfm/data/scene_datasets:ro" \
  -v "$OBJECTNAV_DATASETS:/opt/vlfm/data/datasets:ro" \
  vlfm-efficient bash
```

Inside the container, download the weights as above and start perception with `bash scripts/launch_servers.sh --config configs/default_clip_w6.yaml`. The launcher uses tmux. Generate the dummy policy in `/opt/vlfm` and run evaluation from `/opt/vlfm-efficient` with `/opt/habitat/bin/python`. The image sets `VLFM_ROOT` to `/opt/vlfm`, so omit `--vlfm-root`. This recipe requires separate validation on your GPU.
