---
description: Choose a perception preset, supply hybrid projections and check dataset coverage.
---

# Configs and ablations

Pass the same YAML path to `download_weights.py`, `launch_servers.py` and `run_eval.py` using `--config`. All ten presets keep MobileSAM, disable GroundingDINO and use a policy threshold of 0.8. B/32 and B/16 refer to CLIP ViT backbones.

## Main presets

Paths are relative to `configs/`. Start with the first row for the final lightweight system.

| File | Vision-language model | Detector | VQA |
|---|---|---|---|
| `default_clip_w6.yaml` | B/32 | YOLOv7-W6 | Off |
| `clip_w6_vqa.yaml` | B/32 | YOLOv7-W6 | nanoLLaVA |
| `blip2_baseline.yaml` | BLIP-2 | YOLOv7-E6E | Off |

B/32 uses `laion2b_s34b_b79k`. VQA loads [nanoLLaVA](https://huggingface.co/qnguyen3/nanoLLaVA) at a pinned revision with `trust_remote_code=True`. For BLIP-2, install `python -m pip install -e ".[blip2]"` in a separate environment because LAVIS uses older dependencies. Set `BLIP2_PYTHON` to that interpreter’s absolute path in the launcher environment.

## Ablation presets

The remaining files live in `configs/ablations/`. Each row selects a unique combination from [Table 2](./benchmarks.md#table-2). The B/16 and ConvNeXt checkpoint tags are implementation choices.

| File | Vision-language model | Detector | VQA |
|---|---|---|---|
| `clip_e6e.yaml` | B/32 | YOLOv7-E6E | Off |
| `clip_distilbert_e6e.yaml` | B/32 + DistilBERT | YOLOv7-E6E | Off |
| `clip_roberta_e6e.yaml` | B/32 + RoBERTa | YOLOv7-E6E | Off |
| `convnext_xxl_e6e.yaml` | ConvNeXt-XXL | YOLOv7-E6E | Off |
| `clip_b16_e6_vqa.yaml` | B/16 | YOLOv7-E6 | nanoLLaVA |
| `clip_e6e_vqa.yaml` | B/32 | YOLOv7-E6E | nanoLLaVA |
| `clip_yolov7_vqa.yaml` | B/32 | YOLOv7 | nanoLLaVA |

:::caution[Hybrid projection weights]
DistilBERT and RoBERTa produce a 768-dimensional first-token embedding. Set `vlm.projection` to a trained floating-point `.npy` matrix of shape `(512, 768)`. The model projects without bias and applies L2 normalization. The paper supplies no projection weights. The seeded fallback is untrained and cannot reproduce the published hybrid scores.
:::

## HM3D and MP3D

The paper evaluated **HM3D only**. The two split files under `configs/splits/` select `hm3d_val.yaml` (2,000 episodes) or `hm3d_val_mini.yaml` (30 episodes across two scenes). The latter needs `val_mini/val_mini.json.gz` and its own content files. Limiting full validation to 30 episodes samples different data.

- **HM3D** has six goals in COCO-80. They are chair, bed, potted plant, toilet, TV and couch.
- **MP3D** shares those six goals and adds sink and a table goal that can match the COCO alias “dining table”.
- **Outside COCO-80** are framed photograph, cabinet, pillow, nightstand, stool, towel, shower, bathtub, counter, fireplace, gym equipment, seating and clothes.

`mp3d_template.yaml` is experimental. The policy ignores unmatched labels. The runner rejects this template until you supply an MP3D Habitat experiment and a detector that can recognize the extra classes, such as an open-vocabulary detector.
