# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

GPU benchmark of deep-learning nucleus and cell segmentation (**Cellpose** v4 / cpsam and **InstanSeg**) on 3D fluorescence microscopy, in 2D and 3D. It feeds an estimate of GPU demand, measured in GPU-hours per TB of raw data. The main target is a **Linux HPC**. The Windows machine (RTX 4070, 12 GB; 128 GB RAM) is mainly used for development, plus a local ladder run for comparison with the A100, so don't spend effort on problems that only happen locally (e.g. model downloads failing on the VPN). How we work together is set out in `WORKING_AGREEMENT.md`. `README.md` is the user-facing overview (install, running on your own data, the ladder workflow, how to read results): update it when flags, scripts or user-visible behaviour change. The plan for upcoming changes, and the decisions taken on it, are in `gpu_benchmark_change_brief.md` (§7 has the decisions, §7.9 the stages). Phase 1 (stages 1–3) is done. A draft phase 2 brief, `gpu_benchmark_phase2_brief.md` (fine-tuning cost, mask accuracy, deconvolution, more datasets, cryo-EM), is untracked and hasn't been reviewed yet. Ladder results from other machines are in `baselines/`, one folder per machine; `eddie/` is a Grid Engine port of the ladder workflow (see "Other systems" under Status).

## Running

- `pixi install` installs the environment. `pixi run python benchmark.py [options]` runs the benchmark.
- Quick smoke test: `pixi run python benchmark.py --modes 2d --warmup 0 --repeats 1`
- **Baseline command**, which reproduces the A100 table below: `pixi run python benchmark.py --z-step 1 --warmup 2 --repeats 5 --cellpose-batch 64`. The defaults are different (batch 8, 1 warm-up run, 3 repeats). Object counts don't depend on batch size.
- Flags:
  - `--models cellpose instanseg`, `--modes 2d 3d 3d-stitch`
  - `--channels C [C]`: one nuclear channel (default `0`), or `<membrane> <nuclear>`, e.g. `--channels 2 0` for the test file.
  - `--task nuclei|cells|both` (default `nuclei`). `cells` and `both` need two channels. See "Tasks and channels" below.
  - `--cellpose-cells-input membrane+nuclear|membrane` (default `membrane+nuclear`): the input for Cellpose's cells pass.
  - `--z-step <um>`: the physical Z step, **not** a ratio; anisotropy = z_step / xy_um. Needed for correct Cellpose 3D.
  - `--xy-size <um>`: overrides the size read from the TIFF tags.
  - `--warmup N`, `--warmup-z N`: warm 3D modes up on the N central Z slices at full XY, to save time on big volumes; `2d` always warms up on the full plane. Only Z is cropped so the warm-up uses the same per-slice input shape as the timed runs.
  - **InstanSeg gets at least 20 warm-up model calls** (`INSTANSEG_MIN_WARMUP_CALLS`). Its TorchScript model re-optimises over its first calls. On the A100 (`diagnose_instanseg_warmup.py`, 2026-12-01; the script was removed on 2026-12-03 and is in git history), calls 1–6 were erratic (seconds, including CUDA start-up in a fresh process), calls 7–16 took about 21 ms, and from about call 20 they were steady at about 14 ms. `run_case` therefore extends `--warmup` until the warm-up reaches 20 model calls: 20 runs for `2d` (one call each), usually just 1 run for `3d-stitch` (one call per slice). It prints a line when it does this, and the CSV's `warmup` column records the runs actually done. `--warmup` is a minimum, so even `--warmup 0` warms InstanSeg up. Cellpose has no minimum; it showed no slow first repeats. Before this, InstanSeg 2D's first timed repeat took up to 1.9 s instead of about 0.015 s.
  - Occasional single slow repeats still happen (e.g. one InstanSeg 3d-stitch repeat at 1.61 s against about 1.20 s for the rest, with higher CPU time). They aren't warm-up effects, so use the median.
  - `--repeats N`
  - `--cellpose-batch N`, `--cellpose-bf16 auto|on|off`
  - `--instanseg-model` (default: chosen from `--task`), `--instanseg-batch`
  - `--log-gpu`: NVML sampling at 4 Hz during the timed repeats.
  - `--save-masks`: uint32 label TIFFs.
  - `--outdir`, `--device`.
- Outputs go to `--outdir` (default `results/`):
  - `benchmark_<stamp>.csv`, one row per case;
  - `<stamp>_<model>_<mode>_<nuclei|cells>_labels.tif` with `--save-masks`, one file per output;
  - `<stamp>_<model>_<mode>_gpu.csv` (raw samples) with `--log-gpu`.
- There are no tests or lint configuration. For local checks: `pixi run --no-install python -m py_compile benchmark.py`.

## Baseline results (A100-SXM4-80GB, baseline command)

| model | mode | median s | peak GPU MB | objects |
|---|---|---|---|---|
| cellpose | 2d | 0.19 | 1610 | 7 |
| instanseg | 2d | 0.016 | 40 | 9 |
| cellpose | 3d | 111.8 | 7773 | 53 |
| cellpose | 3d-stitch | 10.9 | 7773 | 38 |
| instanseg | 3d-stitch | 1.14 | 41 | 57 |

With batch 8, Cellpose `3d` took 135.7 s and `3d-stitch` 12.8 s. The 3D object counts are well above the ~20–25 nuclei visible because of small artefact objects (see the stage 2 results), so they aren't a quality measure. 3D counts also differ by about ±1 between GPUs (the H200 run found 54 and 39), because different kernels treat borderline objects differently; 2D counts matched exactly.

## Tasks and channels (stage 2; decisions 3 and 12 in the brief)

- **Channel roles:** two channels are always `<membrane> <nuclear>`. A single channel is nuclear. The input array is `(Z, Y, X)` for one channel, exactly as before stage 2, or `(Z, C, Y, X)` for two. The 2D plane is `(Y, X)` or `(C, Y, X)`. `Channels` picks the nuclear or membrane channel out of either layout.
- **`--task nuclei`:** both models get the **nuclear channel only**, even when two channels are given (InstanSeg uses `single_channel_nuclei`). With default arguments, results are identical to the stage 1 baseline.
- **`--task cells` / `both`, Cellpose:** cpsam returns one set of masks per call, so `both` makes **two calls**:
  - nuclei pass: the nuclear channel alone;
  - cells pass: `--cellpose-cells-input`, which is either both channels (`channel_axis` 0 for 2D, 1 for ZCYX) or the membrane channel alone.

  `median_s` is the total of both. `nuclei_pass_s` and `cells_pass_s` are the median time of each pass (filled only for Cellpose `both`).
- **`--task cells` / `both`, InstanSeg:** `fluorescence_nuclei_and_cells` gets all channels in one call (`target` = `cells` or `all_outputs`). With two outputs, channel 0 is nuclei and channel 1 is cells. In `3d-stitch`, each output is stitched separately; `stitch_s` is the total. An explicit `--instanseg-model single_channel_nuclei` with `cells`/`both` gives a "setup failed" row.
- **Cells-input and channel-order tests** (local, 2D middle slice, cpsam, 2026-12-01):
  - With either input, the cells pass segments **whole cells, not nuclei**: median area 8,405 px against 2,790 px for nuclei.
  - Membrane alone vs membrane + nuclear: all 14 cells match at IoU ≥ 0.9; membrane alone found one extra cell.
  - Channel order (`2 0` vs `0 2`): 13 of 14 cells match at IoU ≥ 0.9, so cpsam is close to order-invariant here.
  - The default stays `membrane+nuclear`; it needs confirming in 3D on the HPC.

### Stage 2 results (A100, 2026-12-01; `--task both --channels 2 0 --z-step 1 --warmup 2 --repeats 3 --cellpose-batch 64`)

| model | mode | median s | nuclei-only s | nuclei | cells |
|---|---|---|---|---|---|
| cellpose | 2d | 0.445 | 0.194 | 7 | 14 |
| cellpose | 3d | 229.7 | 114.5 | 53 | **334** |
| cellpose | 3d-stitch | 25.2 | 11.1 | 38 | 27 |
| instanseg | 2d | 0.040 | 0.014 | 11 | 13 |
| instanseg | 3d-stitch | 2.94 | 1.15 | 49 | 83 |

- **Cellpose's nuclei pass gives the same counts as nuclei-only** (7, 53, 38), as it should. `both` costs about 2–2.3× nuclei-only. In `3d-stitch`, the cells pass spends more time building masks than the nuclei pass (`masks_s` 10.1 s in total, against 3.7 s for nuclei alone).
- **InstanSeg `both` is one call**, about 2.6× the time of `single_channel_nuclei`, and still about 8.6× faster than Cellpose `both` in `3d-stitch`. Its nuclei counts (11, 49) differ from `single_channel_nuclei` (9, 57) because it's a different model fed both channels. `--task cells` alone took 0.031 s in 2D.
- **Cells input `membrane` vs `membrane+nuclear`** (Cellpose): 15 vs 14 cells in 2D, 28 vs 27 in `3d-stitch`, and about 3% faster. No reason to change the default.
- **Native Cellpose 3D finds 334 cells**, against 27 stitched and 14 in one 2D plane. Dave inspected the masks (2026-12-01): the segmentation looks fine overall, and the large count comes from **small artefact objects**. Not perfect, but fine for benchmarking. **Raw object counts are therefore a poor measure of quality**; use the stage 4 F1 metrics instead. Cells counts in `3d-stitch` also differ a lot between models (27 vs 83).

## benchmark.py design

- **Cases.** `cellpose_cases` and `instanseg_cases` load the model once and return `{mode: Case}`. A `Case` holds an input array, `fn(input) -> {"nuclei": labels, "cells": labels}` (only the outputs the task needs), `is_3d`, and `row_extra` (per-case CSV values such as `instanseg_model` and `channels_segmented`). `run_case`:
  - warms up on the input, or on its central Z slices with `--warmup-z`;
  - runs the timed repeats with `torch.cuda.synchronize`;
  - records peak allocated/reserved GPU memory;
  - catches exceptions (e.g. CUDA OOM), so one failing case doesn't stop the rest.

  Model-load failures are caught too, and recorded as failed rows.
- **Rows are written as each case finishes** (`CsvWriter`, flush and fsync), so a process killed for exceeding its host memory limit loses only the case that was running. Such a SIGKILL can't be caught in-process; the ladder runner (stage 3) is meant to run each case in its own process and record the exit code.
- **Modes:**
  - `2d`: middle Z slice.
  - `3d`: Cellpose native `do_3D=True`.
  - `3d-stitch`: segment each slice in 2D, then link labels across Z by IoU with `cellpose.utils.stitch3D`.

  **InstanSeg has no native 3D model**, so it only supports `2d` and `3d-stitch`. Its slices go through `eval_small_image` with `(B,1,Y,X)` input. `--instanseg-batch` defaults to 1 because B>1 raised a TorchScript RuntimeError on the A100; the cause hasn't been diagnosed.
- **Stage timing (`StageTimer`).** Wrappers record time only during timed repeats, with CUDA synchronize before and after:
  - Cellpose: the instance methods `_run_net` (→ `net_s`) and `_compute_masks` (→ `masks_s`). These are private v4 methods; if they're missing, the columns stay blank and a warning is printed.
  - `cellpose.utils.stitch3D` (→ `stitch_s`) is patched at module level, so it times stitching for both models. For Cellpose, stitching happens *inside* `_compute_masks`, so `stitch_s` is nested in `masks_s`.
  - InstanSeg: `net_s` is the whole model call, including its internal post-processing. `masks_s` is blank.
  - `other_s` = total − wrapped stages: normalisation and format conversion.
- **Sampling (`Sampler`).** A background thread runs during the timed repeats only:
  - host RSS (psutil) → `peak_host_mem_mb`, always on;
  - with `--log-gpu`, NVML utilisation and memory. The GPU is found **by UUID** from `torch.cuda.get_device_properties(dev).uuid`, because indices differ under `CUDA_VISIBLE_DEVICES`. If NVML is unavailable (e.g. on a MIG instance), it warns and GPU sampling is disabled.
- Cellpose bfloat16 is turned on automatically only for compute capability ≥ 8 (Ampere or newer). On older GPUs bfloat16 is emulated and very slow.
- **Cellpose stage wrappers are installed on the class, never on the instance.** A wrapper stored on the instance holds a bound method, so the model refers to itself and isn't freed when its cases are dropped. Its weights (about 600 MB in bf16) then inflate the next model's peak memory: InstanSeg read 624 MB instead of about 40 MB, and even `gc.collect()` didn't help, because the loop variable `case` still held the model. Class-level wrapping avoids the problem; `main()` also deletes `cases` and `case` and calls `gc.collect()` before the next model. Because the wrappers live on the class or module, every set-up call re-wraps from the original function (`unwrap`). Otherwise a second `StageTimer` in the same process would get blank stage columns.

## Where the time goes (A100, baseline command, stage 1 run 2026-12-01)

| case | median s | net_s | masks_s (stitch_s) | GPU util |
|---|---|---|---|---|
| Cellpose 2d | 0.193 | 0.122 | 0.055 | 56% |
| Cellpose 3d | 115.0 | 113.0 | 0.68 | 86% |
| Cellpose 3d-stitch | 11.3 | 6.70 | 3.73 (0.34) | 62% |
| InstanSeg 2d | 0.0185 | 0.0185 | n/a | (case too short to sample) |
| InstanSeg 3d-stitch | 1.16 | 0.84 | n/a (0.32) | 30% |

- **Native Cellpose 3D is network-bound, not CPU-bound:** the network is 98% of the time, the GPU is busy 86% of the time, and mask building runs on the GPU. Most of the cost comes from Z resampling (311 resampled slices, plus 512 XZ and 512 YZ planes). This is why batch 8 → 64 barely helped.
- In `3d-stitch`, building masks slice by slice is about a third of Cellpose's time. The CPU-side `stitch3D` is about 0.33 s for both models, which is 28% of InstanSeg's time.
- Times were about 3% slower than the earlier baseline (3d 115.0 vs 111.8 s). The cause is not established: it could be the instrumentation, or a different node. Object counts matched exactly.
- **Utilisation is only meaningful for cases lasting several seconds.** Sampling is at 4 Hz, and NVML averages over its own window, so sub-second cases (e.g. InstanSeg 2D at about 90 ms in total) give meaningless figures.

## Results CSV columns (non-obvious ones)

- **Times are medians over the repeats.** `median_s` is wall-clock time, and **a GPU-hour means wall-clock time with the GPU allocated**. Excluded: model loading (`model_load_s`) and file reading (`read_s`, measured once per run). Per-job fixed cost = `model_load_s + read_s` + the fit's intercept.
- `task`. `n_nuclei` and `n_cells` count objects per output; blank when the output isn't produced. `n_objects` is the count for a single-output task (`nuclei` or `cells`) and blank for `both`.
- `channel_indices`: the `--channels` given, `;`-separated (e.g. `2;0`). `channels_segmented`: how many channels the model actually received for this task, set per case. For example, Cellpose `nuclei` = 1, Cellpose `cells` with `membrane` = 1, `both` = 2, InstanSeg `single_channel_nuclei` = 1.
- `instanseg_model` and `cellpose_cells_input`: set per row for the model they apply to.
- `shape_zyx`: the acquired region processed, without the channel axis (`1×Y×X` for `2d`). `voxels_acquired_per_channel` is its product. `bytes_acquired_all_channels` = voxels × `channels_acquired` × `bytes_per_voxel`, uncompressed. `file_bytes_on_disk` is for reference only.
- `s_per_megavoxel`, `gpuh_per_teravoxel` and `gpuh_per_TB_raw` are derived from `median_s` and the columns above.
- `resampled_shape_zyx` applies to Cellpose `3d` only: `(int(Z × anisotropy), Y, X)`, Cellpose's own formula.
- `gpu_busy_s` = median wall time × mean NVML utilisation. It is informational and never used for the headline figure. **NVML utilisation is the fraction of time any kernel was running**, not how busy the GPU's cores were, so it overstates how fully the GPU is used.
- `cpu_s_median` (`time.process_time`, all threads) is secondary and **can't show whether a case is CPU-bound**. Threads add up, and `torch.cuda.synchronize` keeps a CPU thread spinning while the GPU works. Locally, a network-bound Cellpose 2D run showed CPU time ≈ wall time. Use the stage columns instead. `cpu_affinity`, `slurm_cpus_per_task` and `torch_threads` are recorded to help interpret it.
- `peak_host_mem_mb`: sampled RSS during the timed repeats; brief spikes between samples can be missed. `peak_host_mem_mb_process`: `ru_maxrss`, the peak over the whole process (Linux only). It equals the per-case peak only when the process runs one case.
- `device` duplicates `gpu_name`, and `torch` duplicates `torch_version`. The older names are kept for compatibility.

## Library facts checked in the installed versions

- **Cellpose 4.2.1.1:**
  - `eval` calls `_run_net` and then `_compute_masks`. Normalisation (`transforms.normalize_img`, per channel) happens before them.
  - Native 3D resizes the input to `(int(Lz·anisotropy), Ly, Lx)` and runs the network on it. With `resample=True` (the default), the flows are resized back to the acquired shape, so masks are built at the original size.
  - `_compute_masks` runs on the model's device, so mask building happens **on the GPU**.
  - cpsam tile size (`bsize`) is 256.
  - `channel_axis=0` is rejected for 4D input; use 1 for ZCYX.
  - `metrics.average_precision` works on 3D labels.
- **instanseg-torch 0.1.2:**
  - `eval_small_image(image (B,C,Y,X), pixel_size, target=...)`, where `target` is `"all_outputs"`, `"nuclei"` or `"cells"`.
  - `percentile_normalize` normalises each channel separately.
  - Its own tiled inference does batch tiles (`batch_size`).

## Environment (pixi) gotchas

- The PyPI package `instanseg` is an **unrelated** plane-segmentation metrics library. The real package is `instanseg-torch` (imported as `from instanseg import InstanSeg`). Its models are `single_channel_nuclei`, `fluorescence_nuclei_and_cells` and `brightfield_nuclei`. Weights download from GitHub on first use.
- torch is set per platform. On Linux it comes from default PyPI, whose wheels include CUDA (torch 2.15.0+cu132 on the A100 and H200 runs). On Windows it is pinned to the PyTorch `cu126` index (`torch==2.14.1`), because plain PyPI torch on Windows is CPU-only. The pin was chosen as the newest build with Pascal sm_61 kernels for the original GTX 1050 Ti; it also runs the RTX 4070 and RTX 5000 Ada (sm_89).
- `--log-gpu` needs `nvidia-ml-py` (imported as `pynvml`), and host memory sampling needs `psutil`. Both are declared in `pixi.toml`.
- Cellpose's cpsam weights are about 1.15 GB and download on first run. HPC compute nodes may have no internet, so run once on a login node first to cache the weights.

## Status

- Stages 1 and 2 of the brief are done and verified on the A100.
- Stage 3 (ladder) was **on hold** from 2026-12-01 until the new dataset was chosen (below). The published PlantSeg lateral-root data is only crops (≤124 MiB, probably single-channel uint8) with cell-instance labels and binary nuclei masks. There is no full two-channel time point and no nuclei instance ground truth, so it doesn't match brief §4.1. Findings and options are in brief §7 decision 13.
- **Stage 3 resumed with a new dataset (decision 14, 2026-12-02): BioImage Archive S-BIAD1026** (GoNuclear, Arabidopsis ovules, confocal). It has separate cell-wall (SR2200) and nuclear (TO-PRO-3) TIFFs per stack, voxel 0.126 × 0.126 × 0.33 µm, and is CC0. Volume 420 (Figure 4 zip) is the ladder source. The training stacks (`*_goldGT.tif`) give nuclei ground truth.
  - Volume 420 is **397 × 1761 × 2664 uint16** per channel (big-endian ImageJ TIFFs), XY 0.0632 µm (not the 0.126 µm in the study metadata), Z 0.2289 µm. The training stacks are uint8 at 0.127 µm. `read_xy_pixel_size` can't read these files (`ResolutionUnit=NONE`), so always pass `--xy-size` and `--z-step`. Details and the 2D check are in decision 14.
  - `make_ladder.py --nuclear N.tif --membrane M.tif --outdir DIR` cuts the default ladder (decision 14; `--size Z Y X` overrides, `--dry-run` lists the crops) and writes `ladder.csv` with each crop's origin, pixel sizes and ladders.
    - Crops are ZCYX OME-TIFF, written plane by plane (no full-volume RAM). They are native-endian uint16 with **channel 0 = nuclear, 1 = membrane**: use `--channels 0 --task nuclei` or `--channels 1 0 --task both`.
    - Pixel sizes come from the ImageJ tags unless `--xy-um`/`--z-um` are given.
    - It stops if the two channels' shapes differ. Training stack 1135 has 264 vs 263 slices, and which end differs is unknown.
    - Checked locally: a crop matches the source voxel for voxel and reads back through `benchmark.load_channels`.
  - **Ladder runs (decision 15):** `run_ladder.sh LADDER_DIR OUTDIR [--loop]` calls `ladder_tasks.py list`, then either runs every task here (`--loop`) or prints `sbatch --array=1-N run_ladder.slurm OUTDIR/tasks.tsv`. `EXTRA="--save-masks"` passes extra `benchmark.py` arguments to every task.
    - **One task per case:** crop × configuration (`nuclei` = `--channels 0 --task nuclei`, `both` = `--channels 1 0 --task both`) × model × mode. Each runs `benchmark.py` in its own process and its own `OUTDIR/cases/NNN_*` directory. Tasks are numbered from 1, smallest first.
    - **Every task passes** the crop's `--xy-size`/`--z-step` from `ladder.csv`, `--cellpose-batch 64` and `--log-gpu`. Below 0.3 G voxels processed it uses 3 repeats; at or above, 2 repeats and `--warmup-z 30`.
    - **Native `3d` is capped at 0.13 G voxels per crop** (`NATIVE_3D_CAP`); cases above it go straight to `OUTDIR/skipped.csv`.
    - **Failure tracking:** `run` writes `started.txt` and `exit_code.txt`. A non-zero exit with no result row gives `failed.csv` (exit code; 137 or -9 = SIGKILL, e.g. out of memory). A SLURM time limit kills the runner too, so such a task is only visible as `started.txt` without a result.
    - `ladder_tasks.py status OUTDIR` lists tasks as done / failed / started-no-result / not-started. `collect OUTDIR` writes `OUTDIR/ladder_results.csv`: every result row, plus failure rows for tasks without a result and the skipped rows, each tagged with `task_id`, `crop`, `ladders`, `config` and `status`. This is the input for `fit_scaling.py`.
    - `run_ladder.slurm` is the array-job example: `CHANGE_ME` placeholders, suggested memory and time, and how to submit the large tasks separately. Submit from the repo directory.
    - Checked locally (2026-12-02) on tiny crops of the test file: listing, skipping, a finished case, a setup-failed row, a failed exit code, a faked `started-no-result`, and `collect`. Since then the full ladder has run through `run_ladder.slurm` (A100), the Grid Engine port (H200) and `run_ladder.ps1` (RTX 4070, RTX 5000 Ada).
    - **Re-running a task duplicates its result rows.** `benchmark.py` writes a new timestamped `benchmark_<stamp>.csv` on every run, and `collect` reads every one in the case directory. A retried task (or a test run followed by the full array) therefore gives two rows for one case, which double-weights it in `fit_scaling.py`, without a warning. Until this is fixed in `collect`, check before collecting: `find OUTDIR/cases -name 'benchmark_*.csv' | sed 's|/[^/]*$||' | sort | uniq -c | awk '$1>1'`, and keep only the newest CSV in each listed directory (`eddie/EDDIE_RUNBOOK.md`, "Re-running a task duplicates its result rows", has a one-line clean-up). `run_ladder.ps1` avoids it by skipping tasks that already have a result.
  - **`fit_scaling.py OUTDIR/ladder_results.csv [more.csv] [--outdir DIR]`** (brief §3.3):
    - For each method (model, mode, task) and ladder (`xy`, `z`, `all` = every valid crop including the full volume), it fits `median_s = a + b × voxels_acquired_per_channel` by OLS.
    - It reports `gpuh_per_teravoxel`, `gpuh_per_TB_raw` (using the rows' bytes per voxel, all channels), `a_s`, R², the log–log exponent, and the largest size that ran and smallest that didn't (with status and error).
    - Output is `scaling_fit.csv` plus one log–log plot per method, `scaling_<model>_<mode>_<task>.png`: points per ladder, fitted lines, and failed or skipped sizes as grey crosses.
    - It excludes rows that aren't `done` and InstanSeg `nuclei` rows (decision 15; `--include-instanseg-nuclei` keeps them), with counts in the `excluded` column. It warns about fitted rows with 0 objects.
    - `2d` on the Z ladder has one plane size, so it gets no fit, with a note. A negative intercept is noted too.
    - Fixed cost: `fixed_cost_s` = `model_load_s_median` + `a`. `read_s` grows with the file, so it is reported as throughput, `read_gb_per_s` (file size on disk / `read_s`, approximate), not added to the fixed cost.
    - matplotlib is only an indirect dependency in `pixi.lock`; plots are skipped with a warning if it is missing.
    - Checked locally (2026-12-03) on the 20 real `2d` rows plus synthetic 3D rows, including failed, killed and skipped cases. Run on the full ladder (below) the same day.
  - **First HPC run** (tasks 1–20, all `2d`, 2026-12-02): every task finished. **InstanSeg `single_channel_nuclei` finds 0 nuclei** on the 512² and 1024² crops of volume 420. A local probe showed this is pixel noise surviving InstanSeg's ~8× internal downsampling; a σ = 2 px Gaussian pre-smooth fixes it. Dave decided (2026-12-03) **not to fix it**: it is reported as a finding, the InstanSeg `nuclei` rows are excluded from the fit, and the models are compared on the two-channel `both` configuration. Details are in decision 15.
  - **Full ladder run** (all 90 tasks `done`, 2026-12-03; A100-SXM4-80GB on 12 `ga` nodes). `collect` and `fit_scaling.py` were run locally on a copy. `tasks.tsv` stores absolute Linux `case_dir` paths, so `status` and `collect` only work from another mount after the paths are rewritten.

    GPU-h per TB of raw data (2 channels, uint16), slope of the `all` fit, with the measured full-volume rate (397 × 1761 × 2664, 7.45 GB) in brackets:

    | model | mode | nuclei | both |
    |---|---|---|---|
    | cellpose | 3d-stitch | 29.4 (29.6) | 64.2 (64.7) |
    | cellpose | 3d (≤ 126 M voxels) | 265 (294 at 126 M) | 543 (594 at 126 M) |
    | instanseg | 3d-stitch | excluded | 5.0 (5.05) |
    | cellpose | 2d (per plane) | 30.5 | 71.4 |
    | instanseg | 2d (per plane) | excluded | 0.44 (0.97 at the full plane) |

    - **Fits are good** (R² ≥ 0.95 for 3D; 0.84 for InstanSeg 2D, whose cases take 30–66 ms). Low log–log exponents on the XY ladder (0.55–0.8) come from the intercept, not from sublinear cost. The 3d-stitch `all` slopes agree with the measured full-volume rates within about 1%. The 2D slopes are below the full-plane rates (Cellpose 71 vs 76, InstanSeg 0.44 vs 0.97), because per-call overhead goes into the intercept, and in 2D that overhead is paid on every plane.
    - **For stitch modes the per-slice overhead is in the XY intercept** (InstanSeg `a` = 2.7 s ≈ 120 slices × ~25 ms) but in the slope on the Z ladder, which is why the Z-ladder slopes are higher (InstanSeg 23 vs 18 GPU-h/Tvox). Use the `all` slope or the full-volume rate as the headline.
    - **Ratios:** native 3D costs about 9× Cellpose stitching; Cellpose `both` about 2.2× `nuclei`; InstanSeg `both` (nuclei and cells) is about 13× cheaper than Cellpose `both` and about 6× cheaper than Cellpose `nuclei` alone.
    - **InstanSeg 3d-stitch is mostly CPU stitching:** on the full volume `stitch_s` is 109 of 136 s (81%) and mean GPU utilisation is 7%. `stitch_s` is about linear in Z and slightly superlinear in XY (it grows with object count). A faster stitch, or stitching off the GPU allocation, would cut InstanSeg's cost several-fold. Cellpose 3d-stitch (full volume, `both`): net 66%, masks 25%, stitch 5%; GPU utilisation 64–72%.
    - **Native 3D does not scale smoothly in Z:** Z = 30 → 60 at 1024² cost only 1.27×, 60 → 120 cost 2.55×. Probably cpsam's 256-px tiles: resampled Z (×3.62) is 108 and 217 planes, which both fit in one tile row of the XZ/YZ passes, while 434 needs two. Not verified. The full volume was skipped (cap); extrapolating the fit 15× beyond the largest crop gives about 2 h (`nuclei`) and 4 h (`both`) on an A100.
    - **GPU memory is not the limit:** peak ≤ 7.9 GB for Cellpose (bounded by batch 64) and ≤ 60 MB for InstanSeg (`single_channel_nuclei` 115 MB on the full volume). **Host memory is:** Cellpose 3d-stitch on the full volume peaked at 93 GB RSS (`both`; 79 GB `nuclei`), about 12× the raw data; InstanSeg 52 GB. Native 3D used 21 GB at 126 M voxels; if linear, the full volume would need about 300 GB.
    - Fixed cost per job (`all` fit): model loading 0.7–1 s for InstanSeg and 3–8 s for Cellpose. Reading ran at about 0.35–0.95 GB/s from the HPC file system.
    - Object counts: Cellpose 3d-stitch found 5,178 nuclei in the full volume, InstanSeg `both` 3,890. Native 3D cells counts are erratic (2,936 cells at Z = 30, 1,823 at Z = 120; nuclei 199 and 1,310), the artefact problem seen in stage 2. InstanSeg `single_channel_nuclei` found 0–14 nuclei on most crops (455 on the 256² crop), as in the first run.
  - **Local RTX 4070 ladder (started 2026-12-03)**, to compare against the A100. The local machine is an RTX 4070 (12 GB, compute capability 8.9, so bf16 is on) with 128 GB of RAM, not the GTX 1050 Ti mentioned above. Crops are in `plantseg_data\ladder_420` and outputs in `results\ladder_420_rtx4070`; task numbers match the HPC run.
    - `run_ladder.ps1 LADDER_DIR OUTDIR [-Tasks "1,2"] [-Extra ...]` is the Windows runner. It skips tasks that already have a result, keeps the PC awake while running, logs each task to `OUTDIR\logs\NNN.log`, and logs nvidia-smi temperature, power, clocks and throttle reasons every 30 s to `OUTDIR\gpu_monitor.csv`. Pitfalls found: with `-File`, `-Tasks 1,2` arrives as the number 12 (hence the string parameter); nvidia-smi's own `-l -f` logging loses its samples when stopped; and PowerShell 5.1 turns a child's redirected stderr into errors, so cmd does the redirection.
    - Quick check (tasks 1, 2, 5, 6, 17, 18, 41–43, 47–49, 53–55: `both`, the three smallest crops): the A100 was about 2.1× faster for Cellpose 2D and 2D + stitch, 1.5× for InstanSeg 2D and 2.75× for InstanSeg 2D + stitch. The network ran 2.4–3.1× faster on the A100; CPU stitching was about 10% faster on the workstation. Under load the 4070 runs at its 200 W power limit (throttle flag 0x4), about 75 °C.
    - **Full local ladder** (all 90 tasks `done`, 2026-12-03 15:59 → 2026-12-04 08:39, about 16.7 h). A100 speed-up (ratio of total time over matched crops, `both`; `nuclei` within 0.1): Cellpose 2D 2.1×, 2D + stitch 2.2×, native 3D 2.6×; InstanSeg 2D 1.35×, 2D + stitch 1.25×. Network stage: 2.5–2.7× for Cellpose. CPU stitching: about the same speed on both machines (0.94–0.99×).
    - **InstanSeg on the 4070 is overhead-bound, not GPU-bound:** its network time is about 70–100 ms per slice whatever the slice size (256² and 1024² slices take about the same), against about 25 ms on the A100. On the largest crops the A100 was barely faster (0.95–0.98× in total, net 1.2–1.3×), because stitching dominates. The local InstanSeg fits are therefore poor (Z-ladder slope 40 vs XY 12.6 GPU-h/Tvox, `all` R² 0.94, negative Z intercept). The likely cause is per-call launch overhead (Windows WDDM driver, TorchScript, CPU), but this is not verified. The InstanSeg comparison measures the platform more than the GPU.
    - **Native 3D at 1024² fits in 12 GB** once the Windows driver's *CUDA – Sysmem Fallback Policy* is set to *Prefer No Sysmem Fallback* for the env's `python.exe`, which Dave did on 2026-12-03. Before that, task 53 spilled 2.1 GB into shared system memory and ran many times slower without an error, so it was stopped. Afterwards: allocated 7.4 GB, reserved 9.9 GB (13.8 GB on the A100, where nothing forces the cache to shrink).
    - Host memory matched the A100 run (Cellpose 3d-stitch full volume 92.7 GB, InstanSeg 50 GB), so it fits in 128 GB.
    - `gpu_monitor.csv`: 1,996 samples, max 77 °C (mean 72 °C). Throttle reasons were only the power cap (0x4), none or idle; there was **no thermal throttling**.
    - Local fits (`results\ladder_420_rtx4070\fit`), GPU-h per TB, `all` slope, `both`: Cellpose 3d-stitch 142, native 3D 1,391, InstanSeg 3d-stitch 4.6. The README figure is `docs/speedup_a100_vs_rtx4070.png` (`compare_runs.py ... --plot ... --config both`).
    - `compare_runs.py BASE.csv OTHER.csv [--out] [--plot] [--config]` matches cases on (crop, config, model, mode) and reports OTHER/BASE time per case and per method (geometric mean, range, ratio of totals) plus net and stitch stage ratios.
  - **Other systems** (pull request #1 from a collaborator, merged 2026-12-17). Same ladder, same 90 tasks and cap, same package versions (cellpose 4.2.1.1, instanseg-torch 0.1.2).
    - **`baselines/`** holds one folder per machine, each with `ladder_results.csv` (from `collect`), `scaling_fit.csv` and a README naming the GPU, CPU, RAM, driver and torch version. Move finished runs there from the gitignored `results/`.
      - `h200-nvl/`: NVIDIA H200 NVL on Eddie (University of Edinburgh, Grid Engine), all 90 tasks on one node, 8 slots, 2026-12-09. Full-volume counts are within 0.1% (Cellpose) and 0.9% (InstanSeg `both`) of the A100 run. The nodes are shared, so CPU-side stages are exposed to contention.
      - `rtx5000-ada/`: RTX 5000 Ada (32 GB, Xeon w5-2545, 256 GB RAM, Windows 11, torch 2.14.1+cu126) via `run_ladder.ps1`, about 15.3 h, no thermal throttling.
      - `compare_h200_vs_ada5000.csv`: `compare_runs.py` over the two, 90 cases matched.
    - **GPU-h per TB, `both`, `all` slope:**

      | method | H200 NVL | A100 | RTX 5000 Ada | RTX 4070 |
      |---|---|---|---|---|
      | Cellpose native 3D | 341 | 543 | 1,106 | 1,391 |
      | Cellpose 2D + stitch | 41.9 | 64.2 | 119 | 142 |
      | InstanSeg 2D + stitch | 4.65 | 5.0 | 7.15 | 4.6 |

      Cellpose's costs follow the GPU; InstanSeg's don't, because CPU stitching (76–81% of its full-volume time on the A100, H200 and RTX 5000 Ada) doesn't speed up with a faster GPU. On the test image the H200 ran the GPU stages about 1.7× faster than the A100 but `stitch_s` only 1.05–1.1× faster (`eddie/EDDIE_RUNBOOK.md`).
    - **`plot_four_systems.py [--baselines baselines] [--out docs/cost_per_tb_four_systems.png]`** draws the figure above. It reads the H200 and RTX 5000 Ada slopes from `baselines/*/scaling_fit.csv`, but **the A100 and RTX 4070 values are hard-coded** in its `PUBLISHED` dict (their ladder CSVs aren't in the repo). Update them there if those fits change.
    - **`eddie/`** is the Grid Engine port: `run_ladder.sge` (GPU array, aborts if `CUDA_VISIBLE_DEVICES` is unset), `run_ladder_cpu.sge`, `probe_eddie.sh` (login-node checks), `probe_gpu_node.sge` (driver version) and `EDDIE_RUNBOOK.md`. The runbook is Eddie-specific (queues, memory as `-l h_rss` per slot at most 24G, storage, staging, model-weight caching) but its scheduler rules apply to any Grid Engine site.
    - `.gitattributes` forces LF endings on `*.sh`, `*.sge` and `*.slurm`, because a CRLF shebang fails with "bad interpreter" on the cluster after a Windows checkout.
  - **CPU comparison (planned 2026-12-07).** A local probe on the i7-14700K (20 cores; 2D, `both`, 256² crop) gave Cellpose 12.7 s against 0.55 s on the 4070 and 0.26 s on the A100 (about 48×), and InstanSeg 0.03 s on all three (overhead-bound at this size). Scaled by the A100 times, the full ladder would take about 410 CPU-node-hours (full-volume Cellpose stitch about 23 h per run; native 3D 1024²×120 about 14 h). Plan: run it on HPC CPU nodes with `run_ladder_cpu.slurm` (sets `OMP_NUM_THREADS`/`MKL_NUM_THREADS` from `SLURM_CPUS_PER_TASK`; the partition is a `CHANGE_ME`). The task list is built with `EXTRA="--device cpu --warmup 0 --repeats 1"`, and 82 of 90 tasks are submitted, leaving out native 3D on the 1024² crops (53, 56, 59, 62, 65, 68) and Cellpose stitch on the full volume (87, 89). `benchmark.py` already handles `--device cpu` (bf16 off, `--log-gpu` warns and is skipped). On Grid Engine, `eddie/run_ladder_cpu.sge` does the same. No CPU results have been recorded yet. `run_ladder.ps1` now passes `--extra=VALUE`, like `run_ladder.sh`; before, a value starting with `--` would have been read as an option.
  - `plot_results.py LADDER_RESULTS.csv SCALING_FIT.csv [--outdir docs] [--config both]` draws the README figures, `docs/cost_per_tb.png` (slope of the `all` fit for each 3D method) and `docs/scaling.png` (measured times and fitted lines against GB of raw data). The subtitle names the GPU(s) from the rows and the dataset (`--dataset`). Regenerate them, and update the README's "Example results", after a new ladder run. The README's other figures are `docs/speedup_a100_vs_rtx4070.png` (`compare_runs.py --plot`) and `docs/cost_per_tb_four_systems.png` (`plot_four_systems.py`).
  - `inspect_tiff.py PATH ...` (files or directories) prints each file's shape, axes, dtype, compression, ImageJ metadata and pixel size from the TIFF tags. It summarises values from 16 evenly spaced planes (memmap when uncompressed, which covers ImageJ files over 4 GB), and says whether `uint16` data fits in 12 bits. For files named like labels it gives the number of labels; `--full` reads everything.
- The lateral-root data check (option 1 of decision 13) was abandoned because OSF downloads failed with HTTP 500. Its scripts, `fetch_osf_lateral_root.py` and `inspect_h5.py`, were **removed on 2026-12-03** and are in git history. `2rszy`'s own storage is empty: `train` (`9x3g2`), `val` (`vs6gb`), `test` (`tn4xj`) and `nuclei` (`thxzn`) are **child components**, each with its files at the root of its `osfstorage`. `h5py` is no longer used but is still in `pixi.toml`; it can come out.
- `.gitignore` covers `results/`, `plantseg_data/` and the SLURM logs (`ladder_*.out`), because on the HPC these sit inside the repo directory. Finished runs worth keeping go in `baselines/` instead.

## Test data

`test_data/18.06.10_Experiment.lif_7.ome.tiff` is **not** a real OME-TIFF. It is an ImageJ hyperstack (ZCYX = 60×3×512×512, uint8, about 31.3 MiB on disk) that was exported from a Leica `.lif` file. It is read through bioio with the `bioio-tifffile` plugin. bioio can't parse its pixel size, so `read_xy_pixel_size` reads the TIFF resolution tags instead (≈0.1924 µm/px). The Z step is not stored in the file. Channel 0 is the nuclear stain and channel 2 is a membrane marker.
