# GPU Benchmarking for Image Analysis

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Cellpose 4](https://img.shields.io/badge/cellpose-4.x-orange.svg)](https://github.com/MouseLand/cellpose)
[![InstanSeg](https://img.shields.io/badge/instanseg--torch-0.1-orange.svg)](https://github.com/instanseg/instanseg)
![Commit activity](https://img.shields.io/github/commit-activity/y/djpbarry/gpu-benchmark?style=plastic)
![GitHub](https://img.shields.io/github/license/djpbarry/gpu-benchmark?color=green&style=plastic)

How much GPU time does deep-learning segmentation of 3D fluorescence microscopy need? This repo
measures it for nucleus and whole-cell segmentation with **[Cellpose](https://github.com/MouseLand/cellpose)
v4 (cpsam)** and **[InstanSeg](https://github.com/instanseg/instanseg)**. The headline result is
**GPU-hours per terabyte of raw data**, which can feed estimates of GPU demand for bioimage
analysis.

It does two things:

1. **`benchmark.py`** times both models on one image in 2D, native 3D and slice-by-slice 3D
   ("3d-stitch"). It records where the time goes (network, mask building, stitching), GPU and
   host memory, GPU utilisation, and the metadata needed to convert times into GPU-h/TB.
2. **The scaling ladder** cuts crops of increasing size from one large volume, runs every case in
   its own process (locally or as a SLURM array), and fits time against data size. The result is
   a cost per voxel and a fixed cost per job, for each method.

The measurements so far were made on an NVIDIA A100-SXM4-80GB. The code runs on any CUDA GPU, and
on CPU too, slowly.

## Installation

You need [pixi](https://pixi.sh) and, for meaningful timings, an NVIDIA GPU with a recent driver.

```bash
git clone https://github.com/djpbarry/gpu-benchmark.git
cd gpu-benchmark
pixi install
```

- **Linux:** torch comes from PyPI with CUDA included.
- **Windows:** torch is pinned to the PyTorch `cu126` build (`torch==2.14.1`). Plain PyPI torch is
  CPU-only on Windows.
- **Model weights** download on first use: Cellpose's cpsam is about 1.15 GB, and InstanSeg's come
  from GitHub. If your HPC compute nodes have no internet access, run a quick test on a login
  node first to cache them.

Check the install with a quick 2D run on the bundled test image:

```bash
pixi run python benchmark.py --modes 2d --warmup 0 --repeats 1
```

## Benchmarking your own image

```bash
pixi run python benchmark.py --image my_stack.tif --xy-size 0.2 --z-step 1.0 \
    --channels 2 0 --task both --modes 2d 3d-stitch --log-gpu --save-masks
```

- **Input:** any 3D image that [bioio](https://github.com/bioio-devs/bioio) can read through
  `bioio-tifffile`, i.e. TIFF, ImageJ hyperstacks and OME-TIFF written by tifffile.
- **Channels:** `--channels N` is a single nuclear channel. `--channels M N` is
  `<membrane> <nuclear>`, always in that order.
- **Task:**
  - `--task nuclei` (default) segments nuclei from the nuclear channel only.
  - `--task cells` and `--task both` need two channels.
  - Cellpose makes one call per output. InstanSeg's `fluorescence_nuclei_and_cells` model
    produces both outputs in one call.
- **Pixel size: always pass `--xy-size` and `--z-step` in µm.**
  - `--z-step` is the physical step, not a ratio. Native Cellpose 3D needs it to set the
    anisotropy.
  - InstanSeg uses `--xy-size` to rescale to its training resolution.
  - The XY size is otherwise read from the TIFF resolution tags, which many files don't set
    correctly.
- **Modes:**
  - `2d` uses the middle Z slice.
  - `3d` is Cellpose's native 3D. InstanSeg has no 3D model.
  - `3d-stitch` segments every slice in 2D and links labels across Z by IoU.
- **Timing:**
  - `--warmup N` untimed runs come first, then `--repeats N` timed runs; times are medians.
  - On large volumes, `--warmup-z N` warms 3D modes up on the N central slices only.
  - InstanSeg always gets at least 20 warm-up model calls, because its TorchScript model needs
    them to reach steady speed.
- **Batch size:** `--cellpose-batch` defaults to 8. Our runs use 64, which helps little because
  native 3D is limited by the network.
- **Precision:** Cellpose runs in bfloat16 automatically on Ampere or newer GPUs.

`pixi run python benchmark.py --help` lists every option.

### Outputs

Everything goes to `--outdir` (default `results/`):

- `benchmark_<stamp>.csv`, one row per (model, mode). The row is written as soon as the case
  finishes, so a crash loses only the case that was running.
- `<stamp>_<model>_<mode>_<nuclei|cells>_labels.tif` with `--save-masks` (uint32 labels).
- `<stamp>_<model>_<mode>_gpu.csv` with `--log-gpu`: raw NVML samples at 4 Hz.

Key columns:

| column | meaning |
|---|---|
| `median_s` | median wall-clock time per run, excluding model loading and file reading |
| `net_s`, `masks_s`, `stitch_s`, `other_s` | where the time goes: network, mask building, Z stitching, and the rest (normalisation, conversion) |
| `gpuh_per_teravoxel`, `gpuh_per_TB_raw` | `median_s` scaled to GPU-hours per 10¹² voxels (per channel) and per TB of uncompressed raw data (all channels) |
| `model_load_s`, `read_s` | one-off costs per job, kept separate |
| `peak_gpu_mem_mb`, `peak_host_mem_mb` | peak memory during the timed runs |
| `gpu_util_mean`, `gpu_busy_s` | NVML utilisation (with `--log-gpu`); informational only |
| `n_nuclei`, `n_cells` | object counts. A sanity check, not a quality measure |
| `error` | the exception, if the case failed (e.g. CUDA out of memory). Other cases still run |

## Measuring how cost scales with data size

One image gives one time. To turn that into a cost per TB, run a ladder of sizes and fit a line.
The ladder needs **one large volume** with a **nuclear and a membrane channel as two
single-channel ZYX TIFFs** on the same voxel grid.

```bash
# 1. Cut the crops: ZCYX OME-TIFF, channel 0 = nuclear, 1 = membrane, plus ladder.csv
pixi run python make_ladder.py --nuclear nuclei.tif --membrane membrane.tif \
    --xy-um 0.0632 --z-um 0.2289 --outdir ladder/ --dry-run   # list the crops first
pixi run python make_ladder.py --nuclear nuclei.tif --membrane membrane.tif \
    --xy-um 0.0632 --z-um 0.2289 --outdir ladder/

# 2. Build the task list: one task per crop x configuration x model x mode
./run_ladder.sh ladder/ results/ladder/           # prints the sbatch command
./run_ladder.sh ladder/ results/ladder/ --loop    # or: run every task here, in turn

# 3. After the runs
pixi run python ladder_tasks.py status results/ladder/
pixi run python ladder_tasks.py collect results/ladder/   # -> ladder_results.csv
pixi run python fit_scaling.py results/ladder/ladder_results.csv
```

- **Default ladder:**
  - XY ladder at Z = 120: 256², 512², 1024², the largest square, and the full XY;
  - Z ladder at 1024²: 30, 60, 120, 240 and all slices;
  - the full volume.

  Sizes are clipped to the volume. `--size Z Y X` (repeatable) sets your own.
- **Configurations:**
  - `nuclei`: `--channels 0 --task nuclei`;
  - `both`: `--channels 1 0 --task both`.

  Every task runs `2d`, `3d-stitch` and, for Cellpose, native `3d`.
- **Limits and repeats:**
  - Native `3d` is skipped above 0.13 G voxels per crop (`NATIVE_3D_CAP` in `ladder_tasks.py`),
    because its Z resampling makes large crops very slow and memory-hungry.
  - Cases of 0.3 G voxels or more use 2 repeats and a 30-slice warm-up; smaller cases use 3
    repeats.
- **Failure tracking:**
  - Each case runs in its own process and directory.
  - A case killed for exceeding memory (exit 137) gets a failed row with its exit code.
  - A case killed by a time limit shows as `started-no-result`.
  - `collect` keeps failed and skipped cases in the results, so the largest size that ran is
    known.
- **SLURM:** edit `run_ladder.slurm` (partition, GPU type, memory, time) before submitting.
  Large tasks can go in a second array with more memory and time; `run_ladder.sh` prints the
  ranges.
- **The fit:**
  - `fit_scaling.py` fits `median_s = a + b × voxels` for each method on each ladder, and on all
    crops together.
  - It writes `scaling_fit.csv` with GPU-h per teravoxel and per TB raw, the intercept `a`, R²,
    the log–log exponent (about 1 means linear) and the largest size that ran.
  - It also writes one log–log plot per method.
  - Per-job fixed cost = `model_load_s` + `a`; reading is reported separately as throughput.

## Reading the results

- **A GPU-hour here is wall-clock time with the GPU allocated,** whether or not the GPU is busy.
  This is what an allocation costs. NVML utilisation is shown for interest, but it overstates how
  fully the GPU is used: it counts the fraction of time *any* kernel runs.
- **Native Cellpose 3D is limited by the network** (98% of its time on the test image). It also
  resamples Z to make voxels isotropic, so its cost grows with anisotropy (z-step / xy-size), not
  just with voxels acquired.
- **In `3d-stitch`, mask building is a large share of Cellpose's time,** and stitching runs on
  the CPU. For small XY, time follows the number of slices more than the number of voxels.
- **InstanSeg rescales to its training resolution.** On finely sampled data it processes far fewer
  pixels than were acquired, which is part of why it is fast. At 0.063 µm/px its
  `single_channel_nuclei` model found no nuclei, while the two-channel model worked. Check the
  masks (`--save-masks`) before trusting a time.
- **Object counts aren't a quality measure.** Native 3D can produce many small artefact objects.
  Compare against ground truth instead.
- Times vary by a few percent between nodes and runs. Use medians, and repeat the baseline on
  your own hardware before comparing.

## Data

- **`test_data/18.06.10_Experiment.lif_7.ome.tiff`** (bundled): ZCYX 60 × 3 × 512 × 512, uint8,
  0.1924 µm/px.
  - It's an ImageJ hyperstack, despite the name.
  - Channel 0 is nuclear and channel 2 is membrane, so use `--channels 2 0` for two-channel
    runs.
  - The Z step isn't stored; our baseline uses `--z-step 1`.
- **Scaling ladder: BioImage Archive [S-BIAD1026](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1026)**
  (GoNuclear, Arabidopsis ovules, confocal, CC0).
  - Volume `3-I/420` in `Figure_4_Cell_nuclei_linking_Analysis.zip` has `420_n_stain_TO-PRO-3.tif`
    (nuclear) and `420_cellwall.tif` (membrane), each 397 × 1761 × 2664 uint16.
  - Voxel size: 0.0632 µm XY, 0.2289 µm Z.
  - Download from
    `https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/026/S-BIAD1026/Files/Nuclei_training_segmentation/`.
  - `inspect_tiff.py` prints the shape, dtype and pixel size of downloaded files.

## Repository layout

| file | purpose |
|---|---|
| `benchmark.py` | times the models on one image |
| `make_ladder.py` | cuts the crop ladder from a two-channel volume |
| `ladder_tasks.py`, `run_ladder.sh`, `run_ladder.slurm` | build, run and track one task per case; collect results |
| `fit_scaling.py` | fits time against size; writes `scaling_fit.csv` and plots |
| `inspect_tiff.py`, `inspect_h5.py` | print the structure and value range of TIFF / HDF5 files |
| `diagnose_instanseg_warmup.py` | times InstanSeg's first model calls (warm-up behaviour) |
| `fetch_osf_lateral_root.py` | lists and downloads the PlantSeg lateral-root data from OSF (not used for the current ladder) |
| `CLAUDE.md`, `gpu_benchmark_change_brief.md` | detailed design notes, results so far, and the decision log |

There are no automated tests. `pixi run python -m py_compile <file>` is the minimal check.

## Licence and citation

This code is released under the GNU GPL v3 (see `LICENSE`). If you use it, please also cite the
tools and data it relies on:

- Cellpose: Stringer et al., *Nature Methods* (2021), and the Cellpose-SAM (cpsam) paper for v4.
- InstanSeg: Goldsborough et al., *InstanSeg: an embedding-based instance segmentation algorithm
  optimized for accurate, efficient and portable cell segmentation* (2024).
- The S-BIAD1026 dataset (GoNuclear): Vijayan et al., *Development* (2024).
