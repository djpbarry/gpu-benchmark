# Baselines

One folder per machine, so runs are never confused with one another. `results/` is
gitignored and is where new runs land; move each finished run in here with a README
naming the GPU, CPU, RAM, driver and torch version.

| folder | GPU | what was run |
|---|---|---|
| `h200-nvl/` | NVIDIA H200 NVL | full ladder, 90 tasks |
| `rtx5000-ada/` | NVIDIA RTX 5000 Ada, Xeon w5-2545 | full ladder, 90 tasks |

`compare_h200_vs_ada5000.csv` is `compare_runs.py` over the two ladders, 90 cases matched.

## GPU-h per TB of acquired data

`all` ladder, `both` channels. A100 and RTX 4070 are this repository's published fits.

| method | H200 | A100 | RTX 5000 Ada | RTX 4070 |
|---|---|---|---|---|
| cellpose 3d (native) | 341 | 543 | 1,106 | 1,391 |
| cellpose 3d-stitch | 41.9 | 64.2 | 119 | 142 |
| instanseg 3d-stitch | 4.65 | 5.0 | 7.15 | 4.6 |

`python plot_four_systems.py` draws this as `docs/cost_per_tb_four_systems.png`.

The Cellpose rows order by GPU; the InstanSeg row does not. Stage timings for the two
ladders measured here are in `rtx5000-ada/README.md`.

Native 3D is capped at 0.13 Gvox per crop by `NATIVE_3D_CAP`, so its row is a slope over
four crops, the largest about 15x smaller than the full volume. The 2D+stitch rows are
fitted over nine sizes up to the full 1.86 Gvox.
