---
description: Understand the HTTP model services, navigation policies and profiler.
---

# Architecture

The [upstream VLFM policy](https://github.com/bdaiinstitute/vlfm/tree/584ed56008754fde7997d904983607def8328322) can use the replacement services without source edits. Each worker loads one model, listens on loopback and serializes inference requests.

## HTTP contract

Every POST accepts JSON with an `image` field containing a base64 JPEG. The default JPEG quality is 90. Coordinates follow `xyxy` order, from the top left to the bottom right.

| Route | Port | Extra fields | Result |
|---|---:|---|---|
| POST `/blip2itm` | 12182 | `txt` | `response` cosine score |
| POST `/yolov7` | 12184 | — | Normalized `boxes`, `logits` scores and `phrases` labels |
| POST `/mobile_sam` | 12183 | `bbox` in pixels | `cropped_mask`, base64 of H × W raw uint8 bytes |
| POST `/blip2` | 12185 | `prompt` or `txt` | `response` answer text |
| GET `/health` | Each | — | `status`, `service`, `model`, `params_m`, `vram_mib` |

The matching and VQA routes also accept `/clip_itm` and `/vqa` respectively. GroundingDINO on port 12181 is disabled across the supplied presets.

:::note[OpenCV channel order]
The [upstream wrapper](https://github.com/bdaiinstitute/vlfm/blob/584ed56008754fde7997d904983607def8328322/vlfm/vlm/server_wrapper.py) passes RGB arrays directly to OpenCV. The Pillow fallback swaps the first and third channels during both encoding and decoding. Keep client images in RGB order to avoid a second swap.
:::

## From observation to waypoint

1. **Initialize.** Bind clients, establish the camera and odometry frame, then clear the episode maps.
2. **Explore.** CLIP scores the current view against the goal text. Combine those scores with free space from depth to rank the frontiers between explored and unseen space.
3. **Approach.** Match a COCO label, apply the policy confidence threshold and convert its box to pixels. MobileSAM isolates the object. Project valid mask depths into the episode frame to select the closest goal point.

### Optional contour confirmation

Enable `vqa.enabled` with the [VQA preset](./configs-and-ablations.md). Before projection, the client traces the mask in red on a copy of the image and asks nanoLLaVA, `Question: Is this a chair? Answer:`. For labels ending in `ing` it omits the article. Only a trimmed answer starting with `yes`, ignoring case, confirms the candidate.

## Policy integration

**Standalone.** Call `EfficientObjectNavPipeline.step(rgb, depth, target, pose)` with uint8 RGB, aligned optical depth in metres and `(x, y, yaw)` in metres and radians. Call `reset()` between episodes. This path uses a sparse grid and geometric turning and forward actions for integration tests.

**Habitat.** The adapter registers `EfficientHabitatPolicy`, a subclass of `HabitatITMPolicyV2`. It retains upstream exploration, object memory, mapping, PointNav and the trainer. The runner passes the ports, threshold, VQA toggle, split and episode limit into the evaluation environment.

## Profiler and VRAM

`Profiler.measure()` records call counts and wall time. Client measurements include JPEG encoding, HTTP transport and decoding. `Profiler.add_episode()` records success, shortest and travelled distances, steps and optional reward.

- **SR** averages the success indicator.
- **SPL** weights success by the shortest distance divided by the greater of shortest and travelled distance.

Both appear as percentages. Each `/health` response reports current process-local CUDA tensor allocations in MiB. Mocks report zero. `PeakVRAM` tracks either the local PyTorch peak or GPU-wide usage sampled with `nvidia-smi` every 0.5 seconds. Compare measurements only within the same scope. Smoke runs leave peak VRAM unmeasured.
