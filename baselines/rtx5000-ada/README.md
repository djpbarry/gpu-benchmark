# Baseline: NVIDIA RTX 5000 Ada Generation

Full scaling ladder on S-BIAD1026 volume 420, run locally with `run_ladder.ps1`.

- GPU: NVIDIA RTX 5000 Ada Generation, 32 GB (sm_89)
- CPU: Intel Xeon w5-2545; `torch_threads` 12
- RAM: 256 GB
- OS: Windows 11
- torch 2.14.1+cu126, CUDA 12.6, bfloat16 on
- cellpose 4.2.1.1 (cpsam), instanseg-torch 0.1.2
- Date: 2026-12-09 to 2026-12-10, about 15.3 h wall clock

| file | contents |
|---|---|
| `ladder_results.csv` | `ladder_tasks.py collect` output: 90 `done`, 10 `skipped` |
| `scaling_fit.csv` | `fit_scaling.py` output |

90 done, 10 skipped by `NATIVE_3D_CAP`, no failures. Peak host memory 90.6 GB.

No thermal throttling during the run. NVML was sampled every 30 s (1,831 samples): max
79 °C, and every clock-limit sample was the power cap (1,254) or idle (294), none thermal.
The raw samples are not included here.

## GPU-h per TB of acquired data

`all` ladder, `both` channels. A100 and RTX 4070 are this repository's published fits.

| method | H200 | A100 | RTX 5000 Ada | RTX 4070 |
|---|---|---|---|---|
| cellpose 3d (native) | 341 | 543 | 1,106 | 1,391 |
| cellpose 3d-stitch | 41.9 | 64.2 | 119 | 142 |
| instanseg 3d-stitch | 4.65 | 5.0 | 7.15 | 4.6 |

## Against the H200 ladder, by stage

`compare_runs.py` over all 90 matched cases; output in `../compare_h200_vs_ada5000.csv`.
Geometric mean of the per-case ratio, H200 as base.

| | total | net | stitch |
|---|---|---|---|
| cellpose 3d-stitch | 2.83x | 3.26x | 1.57x |
| instanseg 3d-stitch | 1.69x | 2.32x | 1.52x |

`stitch_s` as a share of total runtime, InstanSeg 3d-stitch on the full volume: 148.0 s of
194.8 s here (76%), 100.2 s of 125.5 s on the H200 (80%), 109 s of 136 s in the published
A100 run (81%).

## Per-slice InstanSeg network time, `both`

| slice | 0.07 Mpx | 0.26 | 1.05 | 3.10 | 4.69 |
|---|---|---|---|---|---|
| H200 | 17.0 ms | 18.8 | 25.3 | 39.7 | 63.8 |
| RTX 5000 Ada | 42.4 ms | 47.5 | 61.3 | 101.9 | 117.2 |

A 67x increase in slice area costs 3.7x (H200) and 2.8x (RTX 5000 Ada) in time.
