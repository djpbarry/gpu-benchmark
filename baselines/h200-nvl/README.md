# Baseline: NVIDIA H200 NVL

Full scaling ladder on S-BIAD1026 volume 420, run as a Grid Engine array job on Eddie,
the University of Edinburgh's HPC cluster. Setup and job scripts are in `../../eddie/`.

- GPU: NVIDIA H200 NVL, one per task
- Node: all 90 tasks ran on the same node, 8 slots each; `torch_threads` 8
- torch 2.15.0+cu132, CUDA 13.2, bfloat16 on
- cellpose 4.2.1.1 (cpsam), instanseg-torch 0.1.2
- Date: 2026-12-09

| file | contents |
|---|---|
| `ladder_results.csv` | `ladder_tasks.py collect` output: 90 `done`, 10 `skipped` |
| `scaling_fit.csv` | `fit_scaling.py` output |

90 done, 10 skipped by `NATIVE_3D_CAP`, no failures. Peak host memory 91.2 GB
(Cellpose 2D+stitch, full volume, `both`).

## GPU-h per TB of acquired data

`all` ladder, `both` channels. A100 column is this repository's published fit.

| method | A100 | H200 | ratio |
|---|---|---|---|
| cellpose 2d | 71.4 | 41.9 | 1.71x |
| cellpose 3d-stitch | 64.2 | 41.9 | 1.53x |
| cellpose 3d (native) | 543 | 341 | 1.59x |
| instanseg 2d | 0.44 | 0.47 | 0.94x |
| instanseg 3d-stitch | 5.0 | 4.65 | 1.07x |

Stage split on the full volume, InstanSeg 3d-stitch: `stitch_s` 100.2 s of 125.5 s total.

## Checks against the published run

Full-volume object counts, against this repository's A100 results:

| | published | here | difference |
|---|---|---|---|
| Cellpose 3d-stitch nuclei | 5,178 | 5,173 | 0.10% |
| InstanSeg `both` | 3,890 | 3,854 | 0.93% |
| InstanSeg single_channel_nuclei, 256² crop | 455 | 447 | 1.8% |

InstanSeg `single_channel_nuclei` is excluded from the fits, as upstream does. The same
behaviour appears here: 0 objects on every 2D crop above 256 px, and in 3d-stitch the
counts do not increase with volume — 447, 16, 1, 9, 12, 20, 1, 20, then 2 on the full
volume.

## Measurement caveat

These are shared nodes: other jobs run on other GPUs of the same chassis, so host CPU and
memory bandwidth are contended. Stitch-heavy stages are the ones exposed to this.
