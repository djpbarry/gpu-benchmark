# gpu-benchmark: changes for multi-channel and scaling runs

Brief for a coding agent working in `https://github.com/djpbarry/gpu-benchmark`.
Read the repo's own `CLAUDE.md` and `WORKING_AGREEMENT.md` first and follow their conventions.

---

## 1. Why these changes are needed

The benchmark feeds a national estimate of GPU demand for bioimage analysis. That model needs
one number per method: **GPU-hours per terabyte of raw acquired data**. The current
benchmark can't give it reliably, for four reasons:

1. **Only one channel is segmented.** `load_stack` returns a single channel as (Z, Y, X).
   Real experiments acquire 2–4 channels, and the usual task is nuclei plus whole cells
   (nuclear stain + membrane marker).
2. **There is only one data size.** The test file is 60 × 512 × 512, so we can't tell how
   time scales with volume. We need a size ladder and a fit of time against voxels.
3. **GPU utilisation isn't measured.** Going from Cellpose batch 8 to 64 barely changed the
   times, and peak memory was at most 7.8 of 80 GB on an A100. That suggests the GPU is
   partly idle and CPU-side post-processing dominates, but this is unconfirmed.
4. **Run metadata is incomplete.** The output CSV doesn't record voxels segmented, channels,
   dtype, z-step, anisotropy, or the shape after any resampling. These are needed to convert
   times into GPU-h/TB.

### Facts about the current code, verified by reading it
- The test file `test_data/18.06.10_Experiment.lif_7.ome.tiff` is an ImageJ hyperstack,
  ZCYX = 60×3×512×512, uint8, LZW-compressed: 31.3 MiB on disk, 47.2 MB uncompressed.
  Channel 0 is the nuclear stain and channel 2 a membrane marker. XY pixel size is
  0.1924 µm; the Z step isn't stored.
- `2d` segments one middle Z plane. `3d` and `3d-stitch` segment the whole channel-0 stack
  (15,728,640 voxels).
- Timings exclude model loading and file reading. They include host↔GPU transfer, inference
  and CPU-side mask building and stitching: 1 warm-up run, then the median of `--repeats`
  timed runs.
- Cellpose is v4 (cpsam), in bfloat16 on compute capability ≥ 8. When `--z-step` is given,
  `anisotropy = z_step / xy_um` and native `do_3D` resamples Z, so it processes more voxels
  than were acquired.
- InstanSeg (`single_channel_nuclei`) gets `pixel_size=xy_um` and rescales internally to its
  training resolution, so it may process fewer pixels than Cellpose. `--instanseg-batch`
  above 1 raised a TorchScript error on the A100; the cause isn't known.

### Baseline results to reproduce: A100-SXM4-80GB, channel 0, `--z-step` set
| model | mode | median s | peak GPU MB | objects |
|---|---|---|---|---|
| Cellpose | 2d | 0.19 | 1610 | 7 |
| InstanSeg | 2d | 0.016 | 40 | 9 |
| Cellpose | 3d | 111.8 | 7773 | 53 |
| Cellpose | 3d-stitch | 10.9 | 7773 | 38 |
| InstanSeg | 3d-stitch | 1.14 | 41 | 57 |

**Requirement: with default arguments, the modified `benchmark.py` must behave as it does
now** (channel 0 only, same modes, same models), so these numbers stay comparable.

---

## 2. Changes to `benchmark.py`

### 2.1 Multi-channel input
- Add `--channels INT [INT ...]` (default `0`). With one channel, keep the current (Z, Y, X)
  path exactly. With several, load (Z, C, Y, X) in the order given.
- Add `--task {nuclei,cells,both}` (default `nuclei`).
- **Cellpose (v4 / cpsam):** pass the multi-channel array with the channel axis declared
  (`channel_axis=1` for ZCYX in 3D; for the 2D plane, the axis of the (C, Y, X) array). Order
  the channels **membrane first, then nuclear**. cpsam takes up to 3 input channels and pads
  or truncates beyond that.
  *Verify the v4 `eval` signature (`channel_axis`, `z_axis`, and whether the old `channels=`
  argument is ignored) against the installed version before coding. Don't rely on Cellpose
  ≤3 documentation.*
- **InstanSeg:** add `--instanseg-model fluorescence_nuclei_and_cells` as a supported option.
  Feed (B, C, Y, X) to `eval_small_image`. Check the installed `instanseg-torch` source for
  the valid `target` values (likely `"nuclei"`, `"cells"`, `"all_outputs"`) and the output
  shape when both are returned. In `3d-stitch`, stitch each output (nuclei, cells) separately
  with `cellpose.utils.stitch3D`.
- Report object counts per output: `n_nuclei` and `n_cells` (blank when not produced).
- Normalise each channel independently. Check whether each library already does this.

### 2.2 Record what is needed for unit conversion
Add these columns to the results CSV. Keep the existing columns.

| column | meaning |
|---|---|
| `channels_acquired` | channels in the source file |
| `channels_segmented` | number of channels passed to the model |
| `channel_indices` | e.g. `2;0` |
| `task` | nuclei / cells / both |
| `dtype`, `bytes_per_voxel` | of the source data |
| `shape_zyx` | acquired shape of the region processed (one plane for `2d`) |
| `voxels_acquired_per_channel` | product of `shape_zyx` |
| `bytes_acquired_all_channels` | voxels × channels_acquired × bytes_per_voxel (uncompressed) |
| `file_bytes_on_disk` | for reference only; never use it for normalisation |
| `xy_um`, `z_step_um`, `anisotropy` | as used |
| `resampled_shape_zyx` | shape after Cellpose's Z resampling in `3d`, when it can be determined; else blank |
| `cellpose_batch`, `instanseg_batch`, `bf16` | settings |
| `cellpose_version`, `instanseg_version`, `torch_version`, `cuda_version`, `gpu_name` | environment |
| `s_per_megavoxel` | median_s / voxels_acquired_per_channel × 1e6 |
| `gpuh_per_teravoxel` | median_s / voxels_acquired_per_channel × 1e12 / 3600 |
| `gpuh_per_TB_raw` | median_s / bytes_acquired_all_channels × 1e12 / 3600 |
| `peak_gpu_mem_mb_reserved` | `torch.cuda.max_memory_reserved` alongside the existing allocated figure |

### 2.3 GPU and CPU utilisation
- Add `--log-gpu`. During the **timed repeats only**, sample GPU utilisation and memory at
  ≥ 2 Hz: `pynvml` in a background thread, or an `nvidia-smi dmon -s um -d 1` subprocess.
  Stop sampling between cases.
- Record `gpu_util_mean`, `gpu_util_max` and `gpu_mem_util_mean` per case, and write the raw
  samples to `results/<stamp>_<model>_<mode>_gpu.csv`.
- Record CPU time per repeat (`time.process_time()` delta) beside wall time, and report
  `cpu_s_median`. If CPU time is close to wall time while GPU utilisation is low, the case is
  CPU-bound. That is the hypothesis being tested.

### 2.4 Warm-up on large volumes
A warm-up run on a ~1 Gvoxel volume costs as much as a timed run. Add
`--warmup-crop Z,Y,X`: when set, warm up on a centre crop of that size instead of the full
input. Default: unset, which keeps current behaviour.

### 2.5 Optional
- **InstanSeg batch > 1:** reproduce the TorchScript error and record the traceback in
  `CLAUDE.md`. Fix it only if the fix is straightforward. Batching may matter for throughput.
- **Cellpose 3 comparison:** add a second pixi environment with `cellpose>=3,<4` and its
  `nuclei` model, to price the lighter model. Keep it separate from the v4 environment.

---

## 3. New scripts

### 3.1 `make_ladder.py`: crops at controlled sizes
- Input: one large multi-channel volume (see §4) and a list of crop sizes.
- Output: one OME-TIFF per size, **at the source dtype (keep 16-bit)**, with physical pixel
  sizes in the OME metadata. Also write a sidecar `ladder.csv` (file, shape, xy_um,
  z_step_um, channels).
- Crops are centred on the same point (for the lateral-root data, the primordium / the
  ground-truth cut-out), so image content stays comparable across sizes.
- Default ladder: two axes varied separately, plus the full volume.
  - XY ladder at fixed Z = 120: 256², 512², 1024², 2048×1050
  - Z ladder at fixed XY = 1024²: 30, 60, 120, 240, 486
- `benchmark.py` reads pixel size from TIFF resolution tags because bioio can't parse it from
  ImageJ hyperstacks. Either make sure the crops carry sizes that the existing path reads, or
  have the run script always pass `--xy-size` and `--z-step` explicitly. The second option is
  preferred.

### 3.2 `run_ladder.sh` (+ an example SLURM script)
- Loops over `ladder.csv` and calls `benchmark.py` for each crop with the same flags. Writes
  every result CSV to one output directory.
- Two configurations per crop: `--channels 0 --task nuclei` (baseline) and
  `--channels 2 0 --task both` (realistic). For InstanSeg, use `single_channel_nuclei` and
  `fluorescence_nuclei_and_cells` respectively.
- On large crops, allow `--repeats 2` and use `--warmup-crop`.
- Out-of-memory errors are expected for native Cellpose `3d` on large crops. `run_case`
  already catches them; the run must continue and record the error.
- Write outputs only inside the repo's `results/` directory or a path given on the command
  line.

### 3.3 `fit_scaling.py`: the number the demand model needs
- Concatenate all result CSVs. For each (model, mode, task, channels_segmented), fit
  `median_s = a + b × voxels_acquired_per_channel` by ordinary least squares, separately for
  the XY and Z ladders.
- Report `a` (fixed cost, s), `b` converted to `gpuh_per_teravoxel`, R², number of points, and
  the largest size that ran without out-of-memory errors.
- Flag non-linearity: fit log(time) against log(voxels) and report the exponent; ~1 means
  linear.
- Outputs: `scaling_fit.csv` and one plot of time against voxels per method (log–log, points
  plus fitted line).

### 3.4 `evaluate_masks.py`: is the cheap method good enough?
- Inputs: label TIFFs from `--save-masks`, plus ground truth (lateral-root nuclei and cells,
  NIS3D or BlastoSPIM nuclei).
- Metrics: precision, recall and F1 at IoU 0.5 and 0.75, matching 3D instances by IoU.
  `cellpose.metrics.average_precision` or a small Hungarian-matching implementation are both
  fine; check that the chosen function handles 3D label arrays.
- Evaluate only inside the ground-truth cut-out.
- Output: `accuracy.csv` with one row per (model, mode, task, dataset).

---

## 4. Datasets

Check licence, file format and bit depth for each before writing loaders. Items marked
*(check)* were not confirmed when this brief was written.

1. **Arabidopsis lateral root, light-sheet (PlantSeg). Main dataset for the ladder and the
   multi-channel runs.**
   - Two channels (membrane, nuclei). Time-lapse; each time point is ~2048 × 1050 × 486
     voxels at 0.1625 × 0.1625 × 0.25 µm.
   - Dense ground truth for nuclei and cells on a ~1000 × 450 × 200 cut-out.
   - Download via the PlantSeg OSF project linked from the PlantSeg GitHub README.
   - File format is probably HDF5 with `raw` / `label` datasets *(check)*; bit depth *(check)*.
   - One time point is enough for the ladder; use a second for a repeat.
   - Z anisotropy is only ~1.5, so native 3D's Z resampling is modest here.
2. **Allen Cell WTC-11 hiPSC fields of view. Realistic many-file confocal workload.**
   - Spinning-disk, 16-bit OME-TIFF, 624 × 924 pixels at 0.108 µm, ~65 Z planes at 0.29 µm
     *(check)*. Channels: DNA, membrane, tagged structure, brightfield.
   - Source: `open.quiltdata.com/b/allencell/tree/aics/hipsc_single_cell_image_dataset`. The
     full set is ~8 TB, so download **20–50 fields of view only**.
   - Its nucleus and cell masks are pipeline output, not manual ground truth.
   - Run each field of view through the `--channels <membrane> <DNA> --task both`
     configuration and report total time per field of view.
3. **BlastoSPIM. Anisotropy stress test, with nuclear ground truth.**
   - Light-sheet mouse embryos, 0.208 µm XY × 2.0 µm Z (anisotropy ~9.6). Single channel.
   - Run native Cellpose `3d` with and without `--z-step` to isolate the cost of Z resampling.
   - Source: `blastospim.flatironinstitute.org` (figshare). Sources disagree on total size and
     licence *(check)*.
4. **NIS3D. Accuracy check on dense nuclei.**
   - 6 large embryo volumes (zebrafish, Drosophila, mouse), fully annotated, single channel.
   - Source: Zenodo 10.5281/zenodo.11456029, or `github.com/yu-lab-vt/NIS3D`.

---

## 5. Acceptance criteria

1. With default arguments, `benchmark.py` on the bundled test file gives the same cases and
   the same object counts as before, with times within run-to-run noise. The CSV has the new
   columns added.
2. `--channels 2 0 --task both` runs for Cellpose (2d, 3d, 3d-stitch) and InstanSeg
   (`fluorescence_nuclei_and_cells`; 2d, 3d-stitch) on the bundled test file, and reports
   `n_nuclei` and `n_cells` where produced.
3. `--log-gpu` produces per-case utilisation summaries and raw sample files.
4. `make_ladder.py` → `run_ladder.sh` → `fit_scaling.py` runs end to end on the lateral-root
   time point. It produces `scaling_fit.csv` with `gpuh_per_teravoxel`, fixed cost, R² and the
   log–log exponent per method.
5. `evaluate_masks.py` produces F1 at IoU 0.5 for every method on at least one dataset with
   ground truth.
6. `CLAUDE.md` is updated: new flags, new scripts, the results CSV schema, and any API facts
   checked in the installed Cellpose v4 / instanseg-torch versions.
7. No results are hard-coded or estimated. If a case fails, the error is recorded in the CSV
   and the run continues.

## 6. Out of scope
- Converting GPU-h/TB into national demand figures. That happens downstream, from
  `scaling_fit.csv`.
- Deconvolution, registration, stitching of tiles or tracking. Segmentation only, for now.

---

## 7. Decisions from review (2026-12-01)

1. **Host out-of-memory errors must not lose results.**
   - `benchmark.py` appends each case's row to the CSV as soon as the case finishes, not at
     the end of the run.
   - `run_ladder.sh` runs each (crop, model, mode) in its own process. If a process dies
     (e.g. killed by SLURM for exceeding its memory limit, exit 137), the script writes a
     failed row recording the exit code.
   - New column `peak_host_mem_mb`: per-case peak RSS. In one-case-per-process runs this is
     `ru_maxrss`. When several cases share a process, `ru_maxrss` can't be reset between
     cases, so sample RSS in a background thread instead (the same thread as `--log-gpu`).
2. **The baseline is tied to an exact command; the defaults are unchanged.** The §1 table came
   from `benchmark.py --z-step 1 --warmup 2 --repeats 5 --cellpose-batch 64`, not from the
   defaults (batch 8, 1 warm-up run, 3 repeats). At batch 8, Cellpose `3d` took 135.7 s and
   `3d-stitch` 12.8 s. Acceptance criterion 1 therefore means:
   - that exact command reproduces the §1 table, with times within run-to-run noise and the
     same object counts;
   - the default command gives the same cases and object counts as before (7, 53, 38, 9, 57;
     the counts don't depend on batch size).
   Ignore the "1 warm-up run" in §1's "Facts"; the baseline used 2.
3. **Cellpose `--task both` is two calls, reported as one row.** cpsam returns a single set of
   masks per call, so `both` runs:
   - the nuclear channel alone → nuclei
   - the cells input → cells

   `median_s` is the median of the summed per-repeat times. New columns `nuclei_pass_s` and
   `cells_pass_s` hold each call's median time, and `n_nuclei` / `n_cells` come from their
   respective calls. InstanSeg `fluorescence_nuclei_and_cells` produces both from one call,
   so its pass columns are blank.
   **Open:** the cells input may be membrane + nuclear or membrane alone. During
   implementation, test both on the bundled test file, inspect the masks to see whether
   membrane + nuclear makes cpsam segment nuclei instead of cells, record the outcome in
   `CLAUDE.md`, and pick the input accordingly.
4. **A GPU-hour is wall-clock time with the GPU allocated.** All `gpuh_per_*` columns use
   median wall time.
   - With `--log-gpu`, add `gpu_busy_s` (median wall time × mean GPU utilisation) to show how
     much of the allocated time the GPU was working. It is informational only and never used
     for the headline figure.
   - Add `read_s`: the time to read the input file, measured once per run, next to the
     existing `model_load_s`.
   - `fit_scaling.py` reports the per-job fixed cost as `model_load_s + read_s + a`. Its
     output notes that `a` alone excludes model loading and file reading. This matters when
     the data comes as many small files (e.g. Allen Cell).
5. **Test the CPU-bound hypothesis by timing stages; CPU time is secondary.**
   `process_time()` adds up all threads, so comparing it with wall time can't show whether a
   case is CPU-bound.
   - **Cellpose:** on the loaded model instance, wrap `_run_net` and `_compute_masks` (the two
     calls `CellposeModel.eval` makes in v4) with timers that call CUDA synchronize. Report
     `net_s` and `masks_s` (medians) from the same timed repeats, at no extra cost. If either
     method is missing (renamed in a later release), leave the columns blank and warn.
   - **Both models, `3d-stitch`:** report `stitch_s` for the `stitch3D` call. For Cellpose,
     stitching happens inside `_compute_masks`, so wrap or derive it if possible; otherwise
     leave it blank. InstanSeg post-processing happens inside the TorchScript model and can't
     be split.
   - Keep `cpu_s_median` as a secondary column. Record `cpu_threads` (`SLURM_CPUS_PER_TASK`
     if set, plus `torch.get_num_threads()`) so it can be interpreted.
   - Don't assume the hypothesis is true: v4 may build some masks on the GPU.
6. **GPU and host memory sampling uses a pynvml thread at 4 Hz.** `nvidia-smi dmon` can't
   sample faster than once a second.
   - Find the GPU through NVML by the UUID torch reports
     (`torch.cuda.get_device_properties(dev).uuid`; NVML expects the `GPU-` prefix), not by
     index. Under SLURM, `CUDA_VISIBLE_DEVICES` renumbers the devices.
   - Each sample records the timestamp, GPU utilisation %, GPU memory used, and host RSS
     (psutil). Sample only during timed repeats.
   - The same thread supplies `peak_host_mem_mb` (decision 1).
   - Dependencies: `nvidia-ml-py` and `psutil` (added to `pixi.toml` 2026-12-01).
   - Document in `CLAUDE.md` that NVML utilisation is the fraction of time any kernel was
     running, not how busy the GPU's cores were.
7. **Crops record their position; evaluation ignores edge objects, but full scores are kept
   too.**
   - `ladder.csv` adds `source_file`, `timepoint`, and `origin_z`, `origin_y`, `origin_x` (the
     crop's start in the source volume, in voxels).
   - `evaluate_masks.py` takes the ground-truth cut-out's origin as an argument, or reads it
     from the ground-truth file if stored. It uses the crop origin to place predictions in the
     same coordinates before clipping both to the cut-out.
   - Headline metrics (`f1_050`, `f1_075`, with precision and recall) ignore objects that touch
     the edge:
     - ground-truth objects touching the cut-out edge are excluded;
     - predicted objects are dropped if they touch the edge or if their best match is an
       excluded ground-truth object.
   - Also report `n_gt_excluded` and `n_pred_excluded`, plus `f1_050_all` and `f1_075_all`,
     which clip both and count every object.
8. **Small items.**
   - `resampled_shape_zyx` = `(int(Z × anisotropy), Y, X)`. This is Cellpose v4's own formula
     (`CellposeModel._run_net`); the baseline gives 311×512×512. Fill it only for native `3d`.
     Checked in the installed v4: the network runs on the resampled volume, and with
     `resample=True` (the default) the flows are resized back to the acquired shape before
     masks are built. So only the network stage pays for the extra Z slices, and `net_s`
     includes the resize back.
   - `--save-masks` writes labels as `uint32`, not `uint16`, to avoid wraparound above 65,535
     objects.
   - `h5py` is added (by Dave, via `pixi add`) only when the PlantSeg loader is written and the
     format is confirmed. `make_ladder.py` writes OME-TIFF with tifffile. `run_ladder.sh`
     always passes `--xy-size` and `--z-step`, so `bioio-ome-tiff` isn't needed.
   - The optional Cellpose 3 environment is a separate pixi feature with its own solve group.
     Deferred until the main work is done.
   - Channel order for cpsam: compare `--channels 2 0` with `--channels 0 2` on the test file,
     in the same session as the cells-input test (decision 3), and record the result in
     `CLAUDE.md`.
9. **Work in stages.** Dave runs and checks each stage on the HPC before the next starts.
   1. Write each CSV row as soon as its case finishes; metadata, unit-conversion and `gpuh_*`
      columns; `read_s`; stage timing (`net_s`, `masks_s`, `stitch_s`); `--log-gpu` with host
      memory sampling; `--warmup-crop`; `uint32` masks.
      *Check:* the pinned baseline command (decision 2) reproduces the §1 table, and stage
      timing shows where Cellpose's time goes.
   2. `--channels`, `--task`, Cellpose `both` as two calls, InstanSeg
      `fluorescence_nuclei_and_cells`; tests of the cells input and channel order.
      *Check:* multi-channel cases run and the counts look sensible.
   3. PlantSeg loader (after the format check and `h5py`), `make_ladder.py`, `run_ladder.sh`
      (one process per case) with an example SLURM script, `fit_scaling.py`.
      *Check:* end to end, producing `scaling_fit.csv`.
   4. `evaluate_masks.py` on the lateral-root ground truth.
      *Check:* F1 for every method.
   5. Allen Cell / BlastoSPIM / NIS3D, InstanSeg batch > 1, the Cellpose 3 environment
      (optional or as needed).
   Stage 1's results may change the priorities of later stages.
10. **`--warmup-crop Z,Y,X` (§2.4) is replaced by `--warmup-z N`.** Warm-up uses the N central
    Z slices at full XY, so it uses the same per-slice shape as the timed runs; `2d` always
    warms up on the full plane. The `--warmup-crop` references in §3.2 and §7.9 now mean
    `--warmup-z`. (2026-12-01)
    The first reason given for this, that XY cropping caused InstanSeg's slow first repeats,
    was **wrong**: they were just as slow with a full-XY warm-up. InstanSeg's TorchScript
    model needs more calls to settle than the warm-up gives it. `diagnose_instanseg_warmup.py`
    showed steady times from about call 20, so `run_case` now gives InstanSeg at least 20
    warm-up model calls (`--warmup` is a minimum). The `warmup` column records the warm-up
    runs actually done.
11. **Stage 1 finding: native Cellpose 3D is network-bound, not CPU-bound** (§1.3's
    hypothesis): the network is 98% of the time and the GPU is busy 86%. Details are in
    `CLAUDE.md`, "Where the time goes".
12. **Stage 2 design (2026-12-01).**
    - Channels are given as `--channels <membrane> <nuclear>`. A single channel is nuclear and
      allows only `--task nuclei`. `cells` and `both` need exactly two channels.
    - `--task nuclei` uses the **nuclear channel only, for both models**, even when two
      channels are given. This keeps the nuclei numbers comparable with the baseline, and it
      is the same input as Cellpose's nuclei pass in `both`.
    - The InstanSeg model is chosen automatically: `single_channel_nuclei` for `nuclei`,
      `fluorescence_nuclei_and_cells` (all channels) for `cells` and `both`. An explicit
      `--instanseg-model` overrides this; an impossible combination is recorded as a failed
      row. The model used is recorded per row.
    - The Cellpose cells-pass input is set by `--cellpose-cells-input
      membrane|membrane+nuclear`, defaulting to `membrane+nuclear` until the cells-input test
      (decision 3) decides.
13. **Stage 3 on hold: the published lateral-root data doesn't match §4.1 (logged
    2026-12-01).** Found by looking up the data only; nothing was downloaded.
    - **PlantSeg OSF** (`osf.io/uzq3w`, component LateralRootPrimordia `osf.io/2rszy`; file
      lists from the OSF API) holds only crops:
      - `train`: 21 files `Movie*_t*_crop_gt.h5`, 21–109 MiB
      - `val`: 2 files, 58–64 MiB
      - `test`: 4 files, 62–112 MiB
      - `nuclei`: 3 files `t000{15,30,45}_s01_uint8_cropped_gt.h5`, 87–124 MiB, described as
        for training a nuclei **binary-mask** CNN
    - Per the OSF wiki and PlantSeg docs (not yet confirmed by opening a file): HDF5 with `raw`
      (uint8) and `label` (uint16, cell instances); voxel size 0.25 × 0.1625 × 0.1625 µm (ZYX).
      No licence is declared on OSF. BioImage Archive S-BIAD1367 mirrors the same cell-boundary
      data.
    - **How this differs from §4.1:**
      - no full ~2048×1050×486 time points (each file is at most about 124 MiB of uint8);
      - each file is probably single-channel (not confirmed);
      - no nuclei **instance** ground truth (only binary masks);
      - so the "dense nuclei + cells ground truth on ~1000×450×200" in §4.1 isn't from this
        release. It may come from the lifted-multicut paper (arXiv 1905.10535); not checked.
    - **Other leads, unchecked:** GoNuclear's training data (BioImage Archive S-BIAD1026:
      3D nuclei `.h5`; species and label type not stated on its page). Zenodo 7774145 is a
      trained model only, not data.
    - **Consequences:** the OSF crops are too small for the scaling ladder, though their cell
      labels could serve for cell F1 in stage 4. Nuclei F1 needs another dataset.
    - **Options when resumed:**
      1. Download the smallest file (21 MiB) to confirm channels, shape and dtype (needs
         `h5py`).
      2. Ask the Kreshuk lab for the full two-channel movies, or trace where §4.1's numbers
         came from.
      3. Use a different large volume for the ladder and keep the lateral-root crops for cell
         accuracy only.
14. **Main dataset switched to BioImage Archive S-BIAD1026 (GoNuclear, Arabidopsis ovules)
    (Dave, 2026-12-02).** This replaces §4.1 for the ladder, the multi-channel runs and nuclei
    accuracy.
    - **Why:** OSF downloads failed with HTTP 500 on 2026-12-02, from scripts and from the
      browser. The listing worked: `2rszy`'s data is in child components `train`/`val`/`test`/
      `nuclei`, which `fetch_osf_lateral_root.py` now handles. The lateral-root data didn't
      match §4.1 anyway (decision 13). The BIA mirror S-BIAD1367 holds the same crops only (largest
      raw file 108 MiB).
    - **S-BIAD1026 facts, from BIA metadata and file lists (not yet confirmed by opening the
      files):**
      - Leica SP8 confocal, 63×, voxel 0.126 × 0.126 × 0.33 µm (anisotropy ≈ 2.6, against ~1.5
        for the lateral root). Bit depth "12 or 16 bit". Licence CC0.
      - Channels are separate TIFFs per stack: cell wall (SR2200) and nuclei (TO-PRO-3), e.g.
        `420_cellwall.tif` + `420_n_stain_TO-PRO-3.tif`. Training stacks also have
        H2B-tdTomato. Equal file sizes suggest the channels share a voxel grid.
      - Ladder source: `Figure_4_Cell_nuclei_linking_Analysis.zip` (8.69 GB). Volume `3-I/420` is
        3552 MiB per channel (≈ 1.86 G voxels if uncompressed 16-bit). `2-IV/450` is 2026 MiB.
        Their `*_cellseg.tif` / `*_nseg.tif` are segmentation outputs, **not ground truth**.
      - Accuracy source: `Training image dataset_Tiff Files.zip` (2.80 GB), stacks 1135, 1136,
        1137, 1139 and 1170, 264–670 MiB per channel. `*_n_stain_StarDist_goldGT.tif` holds
        proofread nuclei instance labels. Whether `*_cellseg.tif` was curated is unknown.
      - Download: `https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/026/S-BIAD1026/Files/Nuclei_training_segmentation/<zip>`.
    - **Consequences:**
      - The ladder sizes in §3.1 (XY up to 2048×1050, Z up to 486) are fitted to the real shape of
        volume 420 once it is known.
      - The loader reads two single-channel TIFFs, so no HDF5 loader is needed for the ladder
        (h5py stays, for `inspect_h5.py`; both `inspect_h5.py` and `fetch_osf_lateral_root.py`
        were removed on 2026-12-03, so h5py can go too).
      - The data is confocal plant tissue, not light-sheet.
    - **First step:** `inspect_tiff.py` on the HPC, to get each file's shape, dtype, real bit
      depth and pixel-size tags.
    - **Confirmed with `inspect_tiff.py` (2026-12-02):**
      - **Volume 420** (`3-I/420`): `cellwall` and `n_stain_TO-PRO-3` are each **397 × 1761 ×
        2664 (ZYX), uint16**, uncompressed ImageJ TIFFs (1.86 G voxels, 3.47 GiB per channel).
        - XY pixel is **0.0632 µm**, half the 0.126 µm in the study metadata, and Z spacing
          is 0.2289 µm, so anisotropy is ≈ 3.6.
        - Values use the full 16-bit range: p99.9 is about 49–53k and the max is 65535, so
          some pixels are saturated.
        - `420_cellseg.tif` (397 slices) and `420_nseg.tif` (**398** slices) are uint16
          label images.
      - **Training stacks** (e.g. 1135: 264 × 1024 × 1024; 1170: 241 × 754 × 1672) are **uint8**,
          not 12/16-bit. They are at 0.127 µm XY and about 0.28 µm Z.
        - In 1135, `cellwall` has 264 slices but `n_stain_TO-PRO-3` and `goldGT` have 263, so
          the channels don't always have the same Z extent. Which end the extra slice is at
          is not known.
        - `*_goldGT.tif` and `*_nseg_initialGT.tif` are uint16 nuclei labels (about 1,000+
          labels in 16 sampled planes). `*_cellseg` holds cell labels; in some files (e.g.
          1136) the background is labelled **1**, not 0 (PlantSeg convention).
      - All files have ImageJ metadata (`spacing`, `unit`) and XY resolution tags with
        `ResolutionUnit=NONE`. `benchmark.py`'s `read_xy_pixel_size` returns None for that unit,
        so runs on these files **must pass `--xy-size`** (and `--z-step`), as §3.1 already
        prefers.
      - `inspect_tiff.py` had a bug on Fiji-saved files (no PhotometricInterpretation tag gives
        int 0, not an enum); fixed.
    - **Ladder and resolution (Dave, 2026-12-02):**
      - Ladder from volume 420, centred on the volume centre (no GT cut-out to centre on):
        - XY ladder at Z = 120: 256², 512², 1024², 1761², and the full 1761 × 2664;
        - Z ladder at XY 1024²: 30, 60, 120, 240, 397 (the volume has 397 slices, not the
          planned 486);
        - the full volume, 397 × 1761 × 2664 (1.86 G voxels).
        `120 × 1024²` is on both ladders, so there are 10 crops in total, about 14.9 GB as 2-channel uint16.
      - **Native resolution (0.0632 µm), no downsampling**, because GPU-h/TB is about the data as
        acquired.
      - Crops are ZCYX OME-TIFF with **channel 0 = nuclear, 1 = membrane**. The configurations
        are `--channels 0 --task nuclei` and `--channels 1 0 --task both`, always with
        `--xy-size 0.0632 --z-step 0.2289`.
    - **2D check at native resolution** (local RTX 4070, middle slice z = 198, 1024² centre crop,
      `--task both`, 2026-12-02):
      - Cellpose found 51 nuclei (median diameter 69 px ≈ 4.4 µm) and 71 cells (91 px). Cells
        follow the walls well; nuclei are mostly correct, with a few merges or misses at
        the edges.
      - InstanSeg found 55 nuclei and 60 cells. Detection is reasonable, but outlines are
        blocky (steps of about 8 px, minimum object 2,048 px) and some interior cells are merged.
        This fits InstanSeg rescaling to its training resolution, so it processes far fewer
        pixels than were acquired. Keep this in mind when comparing times.
      - Conclusion: native resolution is usable for both models. Accuracy is scored separately,
        on the training stacks.
    - **Also surveyed (2026-12-02, metadata only):**
      - Backup: S-BSST498 (same stains, up to ≈ 1.2 G voxels, no licence stated, no nuclei GT).
      - Zenodo 22078388 (mouse intestinal organoid, membrane + H2B, CC-BY, probably only ~75–100
        Z).
      - NIS3D (nuclei only, up to 170×1920×1920).
      - Zenodo 6546550: mouse embryo nuclei and membranes as separate volumes.
15. **Ladder run design (Dave, 2026-12-02).**
    - **Crops cut** on the HPC with `make_ladder.py`: the 10 crops of decision 14, with origins
      consistent with the volume centre (198, 880, 1332).
    - **Smoke test** on `420_z120_y256_x256` (`--channels 1 0 --task both`, A100, 1 repeat):
      - It reads as `(120, 2, 256, 256)` uint16, with the right channel roles.
      - Cellpose `3d`: 122.6 s for both passes, i.e. 2.2 µs per resampled voxel per pass
        (against 1.4 µs on the test file).
      - Cellpose `3d-stitch`: 30.6 s, with `masks_s` 17.8 s against `net_s` 11.7 s. That is
        about 0.12 s per slice per pass, so for small XY, time follows the number of slices
        more than voxels. Expect a poor linear fit and a log–log exponent below 1 on the XY
        ladder.
      - InstanSeg downsamples heavily at 0.0632 µm (3 nuclei / 4 cells in 2D on 256², against
        Cellpose's 9 / 15), so its times are for much less work than Cellpose's.
    - **Native Cellpose `3d` is capped at 0.13 G voxels per crop** (up to 120 × 1024²). Larger
      crops get a row recorded as skipped, with the cap. The full volume was estimated at
      2.6+ h per pass and more than 80 GB of host RAM for the flows alone. `2d` and
      `3d-stitch` run on every crop.
    - **Repeats:** below 0.3 G voxels, 3 repeats and 1 full warm-up. At or above 0.3 G voxels,
      2 repeats with `--warmup-z 30`.
    - **Execution:** `run_ladder.sh` writes a task list with one line per case (crop ×
      configuration × model × mode). It runs as a plain loop or as a SLURM array, one task per
      line. Each case runs as its own process with its own output directory and CSV; a killed
      process gets a failed row with its exit code.
    - **The SLURM example uses placeholders** for partition, memory, time and account, with
      suggested values per crop size.
    - **Implemented (2026-12-02):** `ladder_tasks.py` (`list` / `run` / `status` / `collect`),
      `run_ladder.sh` and `run_ladder.slurm`; usage is in `CLAUDE.md`. A SLURM time limit
      kills the runner along with the case, so the runner can't always write a failed row.
      Instead, `run` leaves `started.txt`, and `collect` turns a started task without a
      result into a `started-no-result` row. `collect` writes `ladder_results.csv`, the input
      for `fit_scaling.py`.
    - **First HPC run (array job 65668152, tasks 1–20 = all `2d` cases, A100, 2026-12-02):**
      - All 20 tasks finished, with no failures.
      - The three 1024² crops (Z = 30, 120, 240) gave identical 2D counts and times, as
        expected.
      - Cellpose 2D on 1024²: nuclei-only 0.53 s (51 nuclei), `both` 1.17 s (51 nuclei,
        71 cells).
      - InstanSeg `both` on 1024²: 0.042 s (50 nuclei, 54 cells).
      - **Open: InstanSeg `single_channel_nuclei` fails at native resolution.** It found 0
        nuclei on the 512² and 1024² crops (7 on 256²), so its 6–9 ms times are for a failed
        segmentation.
        - Local probe on the same slice (2026-12-03): results depend erratically on
          `pixel_size`. At 1024², 0.0632 → 0 nuclei, 0.126 → 6 and 0.25 → 30.
          `fluorescence_nuclei_and_cells` given the nuclear channel alone also finds 0; given
          both channels it works (55 nuclei).
        - **A Gaussian pre-smooth of the nuclear channel (σ = 2, 4 or 8 px) restores
          detection at the true pixel size:** 9 / 23 / 59 nuclei at 256² / 512² / 1024²,
          against Cellpose's 9 / 23 / 51.
        - Likely cause: pixel noise at 0.063 µm survives InstanSeg's ~8× internal
          downsampling (aliasing). The membrane channel rescues the two-channel model.
        - **Decision (Dave, 2026-12-03): report it as a finding and don't fix it.** InstanSeg
          nuclei-only doesn't work on 0.063 µm confocal data without pre-processing.
          - The ladder still runs the InstanSeg `nuclei` tasks (they're cheap), but
            `fit_scaling.py` **excludes them from the fit**.
          - The model comparison uses the two-channel `both` configuration: Cellpose (two calls)
            against InstanSeg `fluorescence_nuclei_and_cells`.
          - Pre-smoothing (σ = 2 px) was the alternative and was not adopted.
    - **`fit_scaling.py` implemented (2026-12-03)**, as in §3.3, with these choices:
      - A third fit, `all`, uses every valid crop, including the full volume, which is on
        neither ladder.
      - `2d` has one plane size on the Z ladder, so it gets no fit there.
      - **A change from decision 4:** `read_s` grows with the file, so it isn't added to
        the fixed cost. `fixed_cost_s` = `model_load_s` + `a`, and reading is reported
        separately as throughput (`read_gb_per_s`).
16. **Known issue, documented and not fixed (Dave, 2026-12-17): re-run tasks are counted
    twice.**
    - `benchmark.py` writes a new `benchmark_<stamp>.csv` on every run. `ladder_tasks.py
      collect` reads every one in a case directory, so a retried task gives two rows for one
      case, and `fit_scaling.py` double-weights it without warning.
    - This was found on the Eddie H200 run (`eddie/EDDIE_RUNBOOK.md`, "Re-running a task
      duplicates its result rows"), where a test run of tasks 1–4 was followed by the full
      array.
    - **Workaround:** before `collect`, check with `find OUTDIR/cases -name 'benchmark_*.csv'
      | sed 's|/[^/]*$||' | sort | uniq -c | awk '$1>1'`, and keep only the newest CSV in each
      listed directory. `run_ladder.ps1` avoids the problem by skipping finished tasks.
    - **Possible fix, if needed later:** in `collect`, keep only the newest CSV per case
      directory and warn when there's more than one. Documented in `CLAUDE.md` and
      `README.md`.
