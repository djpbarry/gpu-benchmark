# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

GPU benchmark of deep-learning nuclear segmentation (**Cellpose** v4 / cpsam and **InstanSeg**) on 3D fluorescence microscopy, in 2D and 3D. The main target is a **Linux HPC**. The Windows machine (GTX 1050 Ti, 4 GB) is only used for development, so don't spend effort on problems that only happen locally (e.g. model downloads failing on the VPN).

## Running

- `pixi install` installs the environment. `pixi run python benchmark.py [options]` runs the benchmark.
- Quick smoke test: `pixi run python benchmark.py --modes 2d --warmup 0 --repeats 1`
- Useful flags: `--models cellpose instanseg`, `--modes 2d 3d 3d-stitch`, `--z-step <um>` (needed for correct Cellpose 3D anisotropy), `--device cpu`, `--save-masks`.
- Outputs go to `results/`: `benchmark_<timestamp>.csv`, plus label TIFFs if `--save-masks` is set.
- There are no tests or lint configuration.

## benchmark.py design

- Each model function (`cellpose_cases` / `instanseg_cases`) loads its model once and returns a dict mapping each mode to `(input_shape, zero-arg callable returning labels)`. `run_case` does the untimed warm-up runs, then the timed repeats with `torch.cuda.synchronize`, records peak `torch.cuda.max_memory_allocated`, and catches exceptions (e.g. OOM) so that one failing case doesn't stop the rest.
- Modes: `2d` (middle Z slice), `3d` (Cellpose native `do_3D=True`), `3d-stitch` (segment each slice in 2D, then link labels across Z by IoU). **InstanSeg has no native 3D model**, so it only supports `2d` and `3d-stitch`. Its slices go through `eval_small_image` (`(B,1,Y,X)` input) and are stitched with `cellpose.utils.stitch3D`. `--instanseg-batch` defaults to 1 because B>1 raised a TorchScript RuntimeError on the A100. The cause hasn't been diagnosed yet.
- Cellpose bfloat16 is turned on automatically only for compute capability ≥ 8 (Ampere or newer). On older GPUs bfloat16 is emulated and very slow.
- Model loading is timed separately and is not included in the inference times.

## Environment (pixi) gotchas

- The PyPI package `instanseg` is an **unrelated** plane-segmentation metrics library. The real package is `instanseg-torch` (imported as `from instanseg import InstanSeg`). Its models are `single_channel_nuclei`, `fluorescence_nuclei_and_cells` and `brightfield_nuclei`. Weights download from GitHub on first use.
- torch is set per platform. On Linux it comes from default PyPI, whose wheels include CUDA. On Windows it is pinned to the PyTorch `cu126` index (`torch==2.14.1`), the newest build with Pascal sm_61 kernels; plain PyPI torch on Windows is CPU-only.
- Cellpose's cpsam weights are about 1.15 GB and download on first run.

## Test data

`test_data/18.06.10_Experiment.lif_7.ome.tiff` is **not** a real OME-TIFF. It is an ImageJ hyperstack (ZCYX = 60×3×512×512, uint8) that was exported from a Leica `.lif` file. It is read through bioio with the `bioio-tifffile` plugin. bioio can't parse its pixel size, so `read_xy_pixel_size` reads the TIFF resolution tags instead (≈0.1924 µm/px). The Z step is not stored in the file. Channel 0 is the nuclear stain and channel 2 is a membrane marker.
