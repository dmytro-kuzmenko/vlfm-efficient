---
description: Published model resources, HM3D val-mini ablations and full validation results from ICTERI 2024.
---

import Resources from './_table1.md';
import Ablations from './_table2.md';
import Latency from './_table3.md';
import Timings from './_table4.md';
import Validation from './_table5.md';

# Benchmarks

All five tables report published reference results from [Kuzmenko & Shvai, ICTERI 2024](https://arxiv.org/pdf/2406.03015). The authors evaluated HM3D ObjectNav in simulation. These figures predate this reimplementation. Synthetic smoke metrics measure a different task.

**SR** measures success rate. **SPL** weights each success by path efficiency. Higher values are better for both percentages.

## Table 1 · Model resources {#table-1}

Bold models form the final system. VRAM is measured in MiB.

<Resources />

Adding the listed allocations gives 6,494 MiB for BLIP-2, E6E and MobileSAM, 2,774 MiB for CLIP, W6 and MobileSAM, and 8,776 MiB for the latter with nanoLLaVA.

## Table 2 · Val-mini ablations {#table-2}

Times cover all modules across 30 episodes in two scenes. B/32 and B/16 denote CLIP ViT variants. All detectors belong to the YOLOv7 family. Base denotes YOLOv7 without a suffix. The first row is the VLFM baseline.

<Ablations />

The paper lists B/32 + E6E + VQA twice with different scores. Both rows appear in publication order. The authors give no additional settings to distinguish them.

## Table 3 · Steps and latency {#table-3}

The step count is the episode mean on val-mini. VLM and detector timings are per inference call.

<Latency />

With VQA, the base detector took 168.2 ms per call compared with 206.2 ms for E6E, but the robot averaged 209 steps instead of 179. Extra steps can erase a per-call speedup.

## Table 4 · Component totals {#table-4}

The authors measured cumulative time in seconds on val-mini. The CLIP run here includes VQA.

<Timings />

## Table 5 · HM3D validation {#table-5}

Full validation covers 2,000 episodes. Nav training describes the semantic navigation training task for each method.

<Validation />

On full validation, dropping VQA gained 0.70 percentage points of SR and 2.18 points of SPL. Compared with VLFM, the final system gained 1.55 points of SR and lost 0.98 points of SPL.
