# GPU Benchmarking for Image Analysis

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Cellpose 4](https://img.shields.io/badge/cellpose-4.x-orange.svg)](https://github.com/MouseLand/cellpose)
[![InstanSeg](https://img.shields.io/badge/instanseg--torch-0.1-orange.svg)](https://github.com/instanseg/instanseg)
![Commit activity](https://img.shields.io/github/commit-activity/y/djpbarry/gpu-benchmark?style=plastic)
![GitHub](https://img.shields.io/github/license/djpbarry/gpu-benchmark?color=green&style=plastic)

How much GPU time does deep-learning segmentation of 3D fluorescence microscopy need? This repo
times nucleus and whole-cell segmentation with **[Cellpose](https://github.com/MouseLand/cellpose) v4
(cpsam)** and **[InstanSeg](https://github.com/instanseg/instanseg)**, in 2D and 3D, and turns the
times into **GPU-hours per terabyte of raw data**.

## Example results

> **These are results for one dataset:** segmenting nuclei and cells in volume 420 of
> [S-BIAD1026](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1026) (two channels,
> uint16, 0.063 µm XY, 0.229 µm Z). The main run is on an NVIDIA A100-SXM4-80GB; four GPUs are
> compared further down. Costs will differ with pixel size and image content, so measure your own
> (step 4 below). Accuracy has not been compared yet.

![GPU-hours per TB for each method](docs/cost_per_tb.png)

![Wall time against data size](docs/scaling.png)

- On this data, InstanSeg was about 13× cheaper than Cellpose. Part of that is because InstanSeg
  downsamples images this finely sampled. About 80% of its time is CPU stitching, with the GPU
  mostly idle.
- Cellpose's native 3D cost about 9× its slice-by-slice mode. It was only run on crops up to
  0.5 GB.
- GPU memory was never the limit (at most 8 GB), but host memory was. Cellpose 2D + stitch used
  93 GB of RAM for the 7.5 GB full volume.

### A100 vs a desktop GPU

The same ladder on a workstation with an NVIDIA GeForce RTX 4070 (12 GB, Windows, 128 GB RAM):

![Speed-up of the A100 over the RTX 4070](docs/speedup_a100_vs_rtx4070.png)

- Per GPU, the A100 was about 2–2.6× faster for Cellpose, whose time is mostly network inference.
- For InstanSeg it was only about 1.2–1.4× faster. InstanSeg's network is small, so per-slice
  overhead and CPU stitching dominate, and the workstation's CPU was slightly faster at stitching.
- The bigger practical gain from an HPC is running many GPUs at once: the whole ladder took about
  17 hours on the workstation, while the HPC ran its 90 tasks in parallel across 12 nodes.
- On Windows, set *CUDA – Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* for the
  environment's `python.exe` (NVIDIA Control Panel). Otherwise a full 12 GB card silently spills
  into system RAM and runs many times slower instead of reporting out-of-memory.

### Four GPUs

The same ladder on an NVIDIA H200 NVL (University of Edinburgh's Eddie cluster) and an RTX 5000
Ada workstation, alongside the A100 and RTX 4070. The two new runs are in
[`baselines/`](baselines/README.md).

![GPU-hours per TB on four GPUs](docs/cost_per_tb_four_systems.png)

- **Cellpose's cost follows the GPU:** the H200 needed 35–37% fewer GPU-hours than the A100,
  and the workstation cards about 1.9–2.6× more.
- **InstanSeg's barely changes (4.6–7.2 GPU-h/TB),** because most of its time is CPU stitching,
  which a faster GPU doesn't speed up. For stitch-bound methods, a better GPU helps far less than
  its specifications suggest.

## Tutorial

### 1. Install

You need [pixi](https://pixi.sh) and an NVIDIA GPU. The code runs on CPU too, but slowly.

```bash
git clone https://github.com/djpbarry/gpu-benchmark.git
cd gpu-benchmark
pixi install
```

Model weights download on first use (Cellpose's are about 1.15 GB). If your HPC compute nodes have
no internet access, do step 2 on a login node first to cache them.

### 2. Run the test image

```bash
pixi run python benchmark.py --modes 2d --warmup 0 --repeats 1
```

This segments one slice of the bundled test image with both models. It prints a table of times,
memory and object counts, and writes `results/benchmark_<stamp>.csv`.

### 3. Benchmark your own image

```bash
pixi run python benchmark.py --image my_stack.tif --xy-size 0.2 --z-step 1.0 \
    --channels 2 0 --task both --modes 2d 3d 3d-stitch --save-masks
```

- **`--xy-size` and `--z-step`:** the pixel size and Z step in µm. Always give them; many files
  don't store them correctly.
- **`--channels`:** one number is a nuclear channel. Two are `<membrane> <nuclear>`, in that order.
- **`--task`:** `nuclei` (default), `cells` or `both`. `cells` and `both` need two channels.
- **`--modes`:**
  - `2d` is the middle slice;
  - `3d` is Cellpose's native 3D (InstanSeg has none);
  - `3d-stitch` segments slice by slice and links the slices.
- **`--save-masks`:** writes the label images, so you can check the segmentation is sensible
  before trusting a time.

`pixi run python benchmark.py --help` lists every option, including warm-up, repeats, batch size
and GPU logging (`--log-gpu`).

### 4. Measure how cost scales with size

One image gives one time. For a cost per TB, run crops of increasing size and fit a line. You need
one large volume, with the nuclear and membrane channels as two single-channel ZYX TIFFs.

```bash
# a. Cut a ladder of crops (use --dry-run first to list them)
pixi run python make_ladder.py --nuclear nuclei.tif --membrane membrane.tif \
    --xy-um 0.0632 --z-um 0.2289 --outdir ladder/

# b. Build the task list and run it: as a SLURM array (prints the sbatch command), or here with --loop
./run_ladder.sh ladder/ results/ladder/
./run_ladder.sh ladder/ results/ladder/ --loop
# (on Windows: powershell -ExecutionPolicy Bypass -File run_ladder.ps1 ladder results\ladder)

# c. Check progress, then collect and fit
pixi run python ladder_tasks.py status results/ladder/
pixi run python ladder_tasks.py collect results/ladder/
pixi run python fit_scaling.py results/ladder/ladder_results.csv
```

- **The default ladder:** a range of XY sizes at fixed Z, a range of Z sizes at fixed XY, and the
  full volume. Every case runs in its own process, so a crash or an out-of-memory kill loses only
  that case.
- **SLURM:** edit `run_ladder.slurm` (partition, GPU, memory, time) before submitting.
- **Grid Engine:** use the scripts in `eddie/`, and read
  [`eddie/EDDIE_RUNBOOK.md`](eddie/EDDIE_RUNBOOK.md) first. It is written for Edinburgh's Eddie,
  but its scheduler rules (memory per slot, option order, requesting the GPU queue) apply to any
  Grid Engine site.
- **CPU comparison:** build a separate task list with
  `EXTRA="--device cpu --warmup 0 --repeats 1"` and submit it with `run_ladder_cpu.slurm` (or
  `eddie/run_ladder_cpu.sge`). The header of the script lists which tasks are too slow on CPU.
- **Re-running a task adds a second result row** for that case, which `collect` keeps and the fit
  then counts twice. If you retry tasks, delete the older `benchmark_*.csv` in each re-run case
  directory before collecting (`run_ladder.ps1` skips finished tasks, so it avoids this).
- **Keeping a run:** `results/` is not tracked by git. Copy a finished run's `ladder_results.csv`
  and `scaling_fit.csv` into `baselines/<machine>/` with a README describing the machine.

### 5. Read the results

- **`benchmark_<stamp>.csv`**, one row per model and mode:
  - `median_s`: wall-clock time per run, excluding model loading and file reading;
  - `net_s`, `masks_s` and `stitch_s`: where that time goes;
  - `gpuh_per_TB_raw`: the time scaled to GPU-hours per TB;
  - `peak_gpu_mem_mb`: peak GPU memory;
  - `error`: set if the case failed. Other cases still run.
- **`scaling_fit.csv`**, one row per method and ladder:
  - `gpuh_per_TB_raw` and `gpuh_per_teravoxel`: the slope of the fit, i.e. the cost per unit of
    data;
  - `fixed_cost_s`: the cost per job;
  - `r2`;
  - `loglog_exponent`: about 1 means time grows linearly with size;
  - the largest size that ran.

  There is also one log–log plot per method.

## Things to know

- **A GPU-hour means wall-clock time with the GPU allocated,** whether or not the GPU is busy,
  because that is what an allocation costs.
- **Native Cellpose 3D gets more expensive with anisotropy.** It resamples Z to make voxels
  isotropic, so its cost grows with z-step / xy-size, not just with voxels.
- **InstanSeg rescales images to its training resolution.** On finely sampled data it processes
  far fewer pixels than were acquired. At 0.063 µm/px its single-channel nuclei model found nothing,
  though the two-channel model worked. Check the masks.
- **Object counts aren't a quality measure.** Native 3D can produce many small artefacts.
- **Times vary by a few percent between runs and nodes.** Use medians, and compare on the same
  hardware. On shared nodes, the CPU-side stages (stitching) are the most affected.
- **3D object counts can differ by one or two between GPUs;** 2D counts match exactly.

## Data

- **Bundled test image** `test_data/18.06.10_Experiment.lif_7.ome.tiff`: 60 × 3 × 512 × 512,
  uint8, 0.1924 µm/px. Channel 0 is nuclear and channel 2 is membrane, so use `--channels 2 0`. The
  Z step isn't stored; we use `--z-step 1`.
- **Scaling ladder:** volume `3-I/420` of BioImage Archive
  [S-BIAD1026](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1026) (GoNuclear,
  Arabidopsis ovules, CC0).
  - It is in `Figure_4_Cell_nuclei_linking_Analysis.zip`, which has `420_n_stain_TO-PRO-3.tif`
    (nuclear) and `420_cellwall.tif` (membrane).
  - Each is 397 × 1761 × 2664, uint16, at 0.0632 µm XY and 0.2289 µm Z.
  - `inspect_tiff.py` prints the shape and pixel size of any TIFF.

## Files

| file | purpose |
|---|---|
| `benchmark.py` | times the models on one image |
| `make_ladder.py` | cuts the crop ladder |
| `ladder_tasks.py`, `run_ladder.sh`, `run_ladder.slurm` | runs one task per crop, model and mode; collects results |
| `fit_scaling.py` | fits time against size |
| `run_ladder_cpu.slurm` | the same ladder tasks on CPU-only nodes, for a GPU vs CPU comparison |
| `run_ladder.ps1` | runs a ladder on a Windows machine, one task at a time |
| `eddie/` | Grid Engine versions of the ladder jobs (GPU and CPU), probe scripts and a runbook |
| `plot_results.py` | draws `docs/cost_per_tb.png` and `docs/scaling.png` from a ladder run |
| `compare_runs.py` | compares two ladder runs, e.g. two GPUs (`--plot` draws a speed-up figure) |
| `plot_four_systems.py` | draws `docs/cost_per_tb_four_systems.png` from `baselines/` and the published A100 and RTX 4070 fits |
| `baselines/` | finished ladder runs from other machines, one folder each |
| `inspect_tiff.py` | describes TIFF files |
| `CLAUDE.md`, `gpu_benchmark_change_brief.md` | design notes, results so far, decision log |

## Licence and citation

GNU GPL v3 (see `LICENSE`). If you use this, please also cite:

- Cellpose: Stringer et al., *Nature Methods* (2021), and the Cellpose-SAM paper for v4.
- InstanSeg: Goldsborough et al., *InstanSeg: an embedding-based instance segmentation algorithm
  optimized for accurate, efficient and portable cell segmentation* (2024).
- S-BIAD1026 (GoNuclear): Vijayan et al., *Development* (2024).
