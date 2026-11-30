# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early stage: no source code yet. The repository holds only the pixi environment definition and sample data. The project is a GPU benchmark for deep-learning cell/nucleus segmentation on microscopy images. The dependencies indicate it will compare **Cellpose** (v4) and **InstanSeg**, with images loaded through **bioio** (`bioio-ome-tiff` reader).

## Environment (pixi)

Dependencies are managed with [pixi](https://pixi.sh) (`pixi.toml` / `pixi.lock`), using the conda-forge channel and targeting `win-64` and `linux-64`.

- Install the environment: `pixi install`
- Run a script in the environment: `pixi run python <script.py>`
- Open a shell: `pixi shell`
- Add a PyPI dependency: `pixi add --pypi <pkg>` (most runtime deps live under `[pypi-dependencies]`)

Version constraints that matter:
- `python < 3.13` and `numpy < 2.0`. Keep these pins; the segmentation libraries depend on them.
- `[tasks]` is empty. If you add build, test or benchmark commands, define them there so they can be run with `pixi run <task>`.
- `pixi-pycharm` is included for PyCharm interpreter integration (`.idea/` is present).

## Test data

`test_data/` contains a multi-dimensional OME-TIFF (`18.06.10_Experiment.lif_7.ome.tiff`, about 33 MB) that was exported from a Leica `.lif` file. Load it with `bioio.BioImage(path)`; inspect `.dims` / `.shape` before choosing channels or Z-slices to pass to the segmentation models.
