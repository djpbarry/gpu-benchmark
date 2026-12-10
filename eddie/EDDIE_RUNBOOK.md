# Running the benchmark on a Grid Engine cluster

Written for **Eddie**, the University of Edinburgh's HPC cluster (ECDF), which runs
Altair Grid Engine rather than SLURM. The scheduler mechanics apply to any Grid Engine
site; queue names, module names and filesystem paths are Eddie's and will differ.

Sources: the Eddie wiki (GPUs, 31 Aug 2026; Memory Specification, 9 Nov 2026;
Job Submission; Data Staging) plus guidance from local HPC support. Results from the runs
described here are in `../baselines/`.

| file | purpose |
|---|---|
| `probe_eddie.sh` | read-only reconnaissance on a **login** node |
| `probe_gpu_node.sge` | 5-minute job on a **GPU** node: the driver version |
| `run_ladder.sge` | the GPU array job |
| `run_ladder_cpu.sge` | the CPU comparison array job |

---

## The five rules that matter most

These are the ones that fail *quietly* rather than loudly, which makes them the dangerous ones.

**1. Use `-l h_rss`, never `-l h_vmem`.** Eddie moved from virtual memory to resident set size.
`h_vmem` no longer provisions physical memory, so a job relying on it gets killed for running out of
memory. This has bitten us before.

**2. Keep `h_rss` at or below 24G, always.** It is *per slot*. Per IGC HPC support: it must be
≤ 24G to run on all the newer nodes and ≤ 32G on UoE nodes, so 24G is the only universally safe
ceiling. The wiki's table agrees — 32G/slot on A100 nodes, 48G on L40S, but only 24G on H200 and on
the IGC nodes. Over-asking does not error; the job just queues indefinitely.

**3. Need more memory? Ask for more slots, not more per slot.** Total = `h_rss` × slots, even if
the code never uses the extra cores. `8 × 8G = 64G`, `8 × 20G = 160G`.

**4. Every scheduler option goes BEFORE the script name.** The wiki is explicit: "Options added to
the qsub line after the job script will be ignored." An `-l` that lands after the script is silently
dropped. Command-line options *do* override the `#$` directives inside the script, which is how
these scripts are meant to be driven.

**5. You must request both the queue and the resource: `-q gpu -l gpu=1`.** Omitting either leaves
the job queueing forever, or running with no GPU at all. `run_ladder.sge` aborts if
`CUDA_VISIBLE_DEVICES` is unset, so a lost GPU request fails loudly instead of quietly recording CPU
timings in a file labelled as a GPU run.

---

## The GPUs available, and why we run the ladder three times

| | A100 80GB | L40S 48GB | H200 141GB |
|---|---|---|---|
| nodes | 7 | 14 | 2 (+1 IGC-only) |
| GPUs/node | 4 | 4 | 8 |
| cores/node | 64 | 48 | 96 |
| node RAM | 768 GB | 1 TB | 1 TB |
| max `h_rss`/slot | 32G | 48G | 24G |
| architecture | sm_80 | sm_89 (Ada) | sm_90 |
| request with | `-l a100=true` | `-l l40s=true` | `-l h200=true` |

**`-l gpu=1` on its own gives whichever of an A100 or L40S is free.** For a benchmark that is
useless: one ladder would silently mix two different GPUs and the fitted slope would be meaningless.
Always pin the type, and run the ladder once per type.

Three types is a feature, not a chore. It gives you a three-point hardware curve from one
cluster, and each has a purpose:

- **A100** — directly comparable to upstream's published figures, so it validates our whole setup.
- **L40S** — same architecture (Ada, sm_89) as the RTX 5000 Ada workstation, so it isolates
  "data-centre card vs workstation card" from "different architecture".
- **H200** — the newest hardware, and the strongest argument about where the ceiling now is.

There are also MIG partitions on two A100 nodes (`-l gpu-mig=1`, one partition per job, 20 GB each).
Good for the *setup* smoke test, as the wiki recommends — but never for timings: a MIG partition is
a slice of an A100, and `benchmark.py`'s NVML lookup raises on MIG instances so `--log-gpu` cannot
read utilisation.

---

## Runtime bands — ask for under an hour where you can

Default is 48 h. The maximum on GPU nodes is 48 h (28 days on standard nodes, but few of them).
Runtimes are banded, and the bands matter for queueing:

- **under 60 minutes** — runs on any node, *plus* two nodes reserved for short jobs. Schedules fast.
- **under 48 hours** — any node except those two.
- **over 48 hours** — a small number of nodes, not supported on GPU nodes by default.

Upstream says most ladder tasks take minutes. So submit tasks 1–74 with `-l h_rt=00:59:00` to land
in the fast band, and let the framework catch any that overrun: a task killed by the time limit
shows up as `started-no-result` in `ladder_tasks.py status`, costs only itself, and can be
resubmitted with a longer limit. That is strictly faster than asking for 2 h up front.

---

## Stage 1 — reconnaissance

```bash
bash eddie/probe_eddie.sh 2>&1 | tee eddie_probe.txt   # login node
qsub -l a100=true eddie/probe_gpu_node.sge             # then read logs/
```

The GPU probe exists for one reason: **the driver version**, which no wiki page states. The
committed `pixi.lock` builds linux-64 torch 2.15.0 against the **CUDA 13** runtime
(`nvidia-cudnn-cu13`, `nvidia-cublas 13.4.1.3`). CUDA 13 needs a recent driver and dropped support
for pre-Turing GPUs. A100/L40S/H200 are all Turing-or-later so the *cards* are fine; only the driver
is unverified. If it is too old, pin the Linux torch in `pixi.toml` to an older CUDA build the way
the Windows target already is — and record that, because it makes Eddie's software stack slightly
different from the workstation's, which belongs in the methods notes.

---

## Stage 2 — decide where things live

| what | size | where | why |
|---|---|---|---|
| the repo | 61 MB | scratch or group space | **not home** |
| pixi environment | several GB | scratch | large, rebuildable |
| raw data + crops | ~30 GB | scratch | large, re-downloadable |
| results (CSVs) | KB | DataStore / group space | the actual output |

`-cwd` plus a home directory is a documented trap: home is small and fills up. Put the repo on
scratch (`/exports/eddie/scratch/$USER/`) and submit from there, or use `-wd`.

Scratch is working space, not storage. **Copy results off as they are produced.** If you have a
DataStore group space mounted on Eddie, that is the right home for them — it comes with a free
200 GB matching space on the Eddie filesystem, and for IGC/IGMM it mounts at
`/exports/igmm/datastore` on the staging nodes (`-q staging`, or `qlogin -q staging`).

---

## Stage 3 — install pixi and the environment

Set the cache variables **before** installing, or several GB lands in `~/.cache` and fills home:

```bash
export SCRATCH=/exports/eddie/scratch/$USER
export PIXI_CACHE_DIR=$SCRATCH/.cache/pixi
export RATTLER_CACHE_DIR=$SCRATCH/.cache/rattler
export UV_CACHE_DIR=$SCRATCH/.cache/uv
export CELLPOSE_LOCAL_MODELS_PATH=$SCRATCH/.cellpose
export INSTANSEG_BIOIMAGEIO_PATH=$SCRATCH/.instanseg
cd $SCRATCH/gpu-benchmark && pixi install
```

Put those in `~/.bashrc` so every later shell and job agrees. If pixi is not on Eddie it installs as
a single binary into your own space, no admin rights needed — but it needs internet on the login
node, which `probe_eddie.sh` checks.

---

## Stage 4 — cache the model weights from a login node

Compute nodes are expected to have no internet. The weights download on first use:

- **Cellpose cpsam, ~1.15 GB** — `CELLPOSE_LOCAL_MODELS_PATH`, default `~/.cellpose/models`, i.e.
  it **will** hit the home quota unless redirected.
- **InstanSeg** — `INSTANSEG_BIOIMAGEIO_PATH`, default a folder *inside the installed package*, so
  it follows the environment rather than home. Set it explicitly anyway, so the weights survive an
  environment rebuild.

Login nodes have no GPU, so trigger the download with a CPU run:

```bash
pixi run python benchmark.py --device cpu --modes 2d --warmup 0 --repeats 1
```

---

## Stage 5 — smoke test on a GPU node

An interactive session is the easiest way to debug the first run. Note the two interactive quirks:
you **must** give `-l h_rt` or it will never be scheduled, and `CUDA_VISIBLE_DEVICES` is *not* set
automatically in `qlogin` sessions — you have to source the environment yourself.

```bash
qlogin -q gpu -l gpu=1 -l h_rt=02:00:00
source /exports/applications/support/set_qlogin_environment.sh
```

For more than one core or more than ~32 GB in an interactive session, use `-pe interactivemem N`
(not `sharedmem`). Then:

```bash
cd $SCRATCH/gpu-benchmark
pixi run python benchmark.py --modes 2d --warmup 0 --repeats 1
```

Expect `Device: cuda (NVIDIA A100-SXM4-80GB)`. **If it says `cpu`, stop** — that is the CUDA 13
driver question from stage 1. Then the reference run, matching the workstation exactly:

```bash
pixi run python benchmark.py --z-step 1 --modes 2d --warmup 2 --repeats 5 \
    --cellpose-batch 64 --channels 2 0 --task both
```

Do not compare these timings against another machine's: one repeat with little warm-up
is dominated by first-call overhead. What must match is the object counts - see below.

---

## Stage 6 — get the data

BioImage Archive **S-BIAD1026**, volume `3-I/420`, in
`Figure_4_Cell_nuclei_linking_Analysis.zip`: `420_n_stain_TO-PRO-3.tif` (nuclear) and
`420_cellwall.tif` (membrane), each 397 × 1761 × 2664 uint16, 0.0632 µm XY, 0.2289 µm Z, ~3.7 GB.

Download from a login node or an interactive session (compute nodes have no internet), onto scratch.
Then verify, because TIFF pixel-size tags are often wrong and the entire cost-per-TB figure depends
on them:

```bash
pixi run python inspect_tiff.py 420_n_stain_TO-PRO-3.tif 420_cellwall.tif
```

---

## Stage 7 — cut the crop ladder

```bash
pixi run python make_ladder.py --nuclear 420_n_stain_TO-PRO-3.tif \
    --membrane 420_cellwall.tif --xy-um 0.0632 --z-um 0.2289 \
    --outdir $SCRATCH/ladder_420/ --dry-run
```

`--dry-run` first, to list what it would write. It writes 10 crops plus `ladder.csv`, plane by plane,
so memory is modest — but it is I/O heavy, so run it as a batch job rather than on a login node.

**Cut the ladder once and copy the crops to every system.** `make_ladder.py` centres its crops
deterministically so re-cutting should be identical, but copying removes the argument, and
cross-system comparability is the whole point.

---

## Stage 8 — submit the array

```bash
pixi run python ladder_tasks.py list $SCRATCH/ladder_420/ results/ladder_420_a100/
```

90 tasks for the standard ladder (10 native-3D cases skipped, over the voxel cap). It prints which
task numbers count as "large". Then, from the repo root:

```bash
# small: 8 slots x 8G = 64G, in the under-60-minute fast band
qsub -t 1-74 -tc 8 -l a100=true -l h_rt=00:59:00 -l h_rss=8G \
     eddie/run_ladder.sge results/ladder_420_a100/tasks.tsv

# large: 8 slots x 20G = 160G
qsub -t 75-90 -tc 4 -l a100=true -l h_rt=08:00:00 -l h_rss=20G \
     eddie/run_ladder.sge results/ladder_420_a100/tasks.tsv
```

`-tc` caps concurrent tasks. Worth setting: it is polite on a shared system, and it stops a
systematic mistake from burning the whole allocation before you notice.

### Right-size the memory instead of guessing

After the first batch, read what was actually used:

```bash
qacct -j <JOBID>        # the maxrss field, in bytes
```

Then set `h_rss` from measurement plus an overhead. Upstream's 64G/160G figures are estimates from a
different cluster; `maxrss` is the truth on this one.

### Monitoring

```bash
qstat                                                        # scheduler's view
qstat -j <JOBID>                                             # why is it still queueing?
pixi run python ladder_tasks.py status results/ladder_420_a100/
```

`status` distinguishes what matters:

- `done` — produced results
- `failed` — ran and recorded an error (see the `error` column)
- `started-no-result` — **killed before finishing**: the signature of `h_rt` or `h_rss` being too
  low. `qacct` gives the exit status; 137 = 128 + 9, i.e. SIGKILL, typically out of memory.
- `not-started` — never ran

Each task runs in its own process and directory, so one kill costs that case only. Resubmit just the
failed task numbers.

---

## Stage 9 — collect and fit

```bash
pixi run python ladder_tasks.py collect results/ladder_420_a100/
pixi run python fit_scaling.py results/ladder_420_a100/ladder_results.csv
```

`scaling_fit.csv`'s `gpuh_per_TB_raw` is the headline number, with `loglog_exponent` (about 1 means
time grows linearly with data) and `r2` alongside it.

**`tasks.tsv` stores absolute paths**, so run `collect` **on Eddie** and copy the resulting CSV off —
not the case directories. Upstream hit this exact problem.

File results under `baselines/<machine>/` with a README naming the GPU, driver, CPU, RAM and
torch version - see `baselines/h200-nvl/` and
`baselines/rtx5000-ada/` for the layout.

---

## Stage 10 — CPU comparison

A GPU-hours-per-TB figure does not by itself show a GPU is *needed*. The speed-up ratio is the
actual argument, and upstream estimates roughly 48× for Cellpose 2D on an A100 against a 20-core
i7. See the header of `run_ladder_cpu.sge` for the submission lines. These go to standard compute
nodes, where big-memory capacity is far easier to get than on the GPU nodes.

---

## Still unverified

Everything above about Eddie comes from its documentation. These remain open:

1. **GPU driver version** — the CUDA 13 question. `probe_gpu_node.sge` answers it.
2. **Scratch quota, and how long scratch is kept.**
3. **Home quota** — only matters if the cache redirection is wrong.
4. **Internet from login nodes** — direct, or via proxy.
5. **Whether pixi is already installed.**
6. **Whether `-t` / `-tc` array syntax behaves as standard Grid Engine** — the docs show array jobs
   exist (`ja-task-ID` in `qstat`) but do not spell out `-t`.
7. **GPU fair-share or budget limits.** The default project is `uoe_baseline` (free, low priority),
   so no `-P` flag is needed unless you have a paid priority project. The full ladder is 90 GPU
   tasks per GPU type.

---

## Confirmed storage layout (checked on login02, 2026-12-09)

| space | quota | state when checked | use for |
|---|---|---|---|
| `$HOME` | 10 GB | 6.77 GB used (68%) | **nothing bulky.** Only ~3 GB free. |
| `/exports/eddie/scratch/$USER` | 2 TB | empty | repo, pixi environment, caches, raw data, crops |
| IGMM imaging group spaces on `/gpfs/igmmfs01/eddie/` | 200 GB each | mostly empty | **results**, which must outlive scratch |

So: all the bulk and all the churn goes on scratch, which has 2 TB and nothing in it. Results get
copied to a group space, because scratch is working space, not storage.

Home having only ~3 GB free is exactly why the cache variables in stage 3 are not optional. A
default `pixi install` would put several GB in `~/.cache` and fill it, and a full home directory
produces confusing failures rather than a clear "disk full".

Note that the group spaces on `/gpfs/igmmfs01/eddie/` are the Eddie-filesystem spaces, distinct
from DataStore mounts (which appear at `/exports/igmm/datastore` on staging nodes only). Whether
they are writable from a GPU compute node still needs confirming on the first real job - if not,
results get copied in a separate `-q staging` job.

## Confirmed login-node environment (login02, 2026-12-09)

- **Only module loaded by default is `uge/2024.1.0`** (Altair Grid Engine). So array-job syntax is
  modern Grid Engine; `-t` and `-tc` are expected to behave as standard.
- **The default `python` is Anaconda 5.3.1 / Python 3.7.4**, from
  `/exports/applications/apps/SL7/anaconda/5.3.1/bin/python`, and its base environment is active by
  default - that is what the `(5.3.1)` in the shell prompt is. It is an SL7-era build on a
  newer OS, which breaks things: `curl` resolves to Anaconda's own copy and dies with
  `libssl.so.1.0.0: cannot open shared object file`. **Use `/usr/bin/curl` explicitly**, or get
  Anaconda off the PATH. Nothing in this workflow should use that Python.
- **pixi is not installed and is not a module.** Install it into scratch; it is a single binary and
  needs no admin rights.
- **CUDA modules available: 11.8, 12.1.1, 12.9.1 - there is no CUDA 13 module.** This does not by
  itself block the CUDA 13 torch wheels, which bundle their own runtime and depend only on the
  driver, but it is a hint that the driver may be from the 12.x era. Still to be settled by
  `probe_gpu_node.sge`.
- **Fallbacks if pixi proves awkward:** `miniforge/26.5.3-0`, `mamba/1.5.8`, `python/3.12.9`.
- The job scripts deliberately do **not** `module load cuda`, to keep a system CUDA off
  LD_LIBRARY_PATH where it could shadow the torch wheels' bundled libraries.

### Scratch purge policy (confirmed from the wiki)

> 2 TB quota for all users. Files older than one month will be deleted. Total capacity limited so
> users may be asked to remove files from their scratch area if capacity is reached.

**It is age-based, not access-based.** Re-reading a file does not protect it: a crop created on day
1 is deleted on day 31 whether or not it was used that morning. So what matters is the length of the
*campaign*, not the length of *use* - and a campaign usually includes waiting on access to
other systems, which is easily more than four weeks of calendar time even though the compute inside it is
only days.

Worse than wholesale loss: crops cut at different times are purged at different times, so a long
campaign can hit a **partially purged ladder**. The affected tasks then fail as file-not-found and
are recorded as failures, which reads like a code or memory fault rather than a storage policy.

Note the second warning too - capacity is shared, so scratch may need clearing before the month is
up. It is not guaranteed for 30 days; it is guaranteed for nothing.

**Therefore: write the crops straight into the group space, not onto scratch.** That removes the
copy step entirely and there is nothing to forget:

    pixi run python make_ladder.py ... --outdir /gpfs/igmmfs01/eddie/<Imaging-space>/ladder_420/

The raw TIFFs can stay on scratch - they are only needed while cutting, and are re-downloadable.
This also vindicates keeping the pixi environment off scratch: it would otherwise have been deleted
mid-campaign, and the failure would have looked like a broken install rather than a purge.


The compute is not what takes a month: upstream ran a full 90-task ladder across 12 A100 nodes in
parallel, and the same ladder took about 17 hours *sequentially* on a workstation. Three GPU ladders
plus a CPU run is days of wall-clock, not weeks.

The risk is a gap, not a total. The crops only have to sit untouched for one 30-day stretch -
waiting on access to another system, or on other work - and they are gone, and you find out at the
moment you wanted to use them.

But the real argument for copying them out is not timing at all. It is that the insurance is nearly
free (20 GB once, against an empty 200 GB quota) and what it protects is the guarantee that **every
system ran bit-identical inputs**. `make_ladder.py` is deterministic, so re-cutting *should*
reproduce the crops exactly - but "should" is the kind of unverified assumption this exercise exists
to remove. "The same files" is a better answer to a reviewer than "the script is deterministic".

Two consequences:

1. **Copy results to the group space as they are produced**, not at the end of the campaign. They
   are only kilobytes.
2. **Keep the canonical crops in the group space too**, once cut (~20 GB of a 200 GB quota). Not
   just so they survive a purge: every system in the comparison - the three Eddie GPU types,
   any other cluster, the workstations - should run the *same* crop files. `make_ladder.py` is
   deterministic, so re-cutting should produce identical crops, but "should" is exactly the
   uncertainty this whole exercise exists to avoid. Cut once, keep that copy, point everything at it.

### REVISED storage layout, now that scratch is known to be purged monthly

This supersedes the table above. The rule is: anything that cannot be regenerated in minutes must
not live on scratch.

| what | size | where | survives purge? |
|---|---|---|---|
| pixi binary | ~30 MB | `$HOME/.pixi` | yes - small enough for a 10 GB home |
| the repo | 61 MB | group space, e.g. `.../<group>/gpu-benchmark` | yes |
| pixi environment (`.pixi/`) | several GB | inside the repo, so group space | yes |
| **canonical crops** | ~20 GB | group space | **yes - this is the important one** |
| results (CSVs) | KB | group space, beside the repo | yes |
| raw downloaded data | ~7.5 GB | scratch | no, but re-downloadable |
| pixi / torch / uv caches | several GB | scratch | no, but rebuildable |

A 200 GB group space absorbs the repo, environment, crops and results with room to spare.

Both scratch and the group spaces sit on Eddie's own filesystem, so read speed should be comparable.
It matters less than it might: `benchmark.py` excludes model loading and file reading from
`median_s`, and records read throughput separately. If I/O ever does look like a factor, copy the
crops to scratch for the duration of a run - but keep the group-space copy as canonical.

---

## GPU node facts, measured (job 63636193, 2026-12-09)

**Driver 610.57.04, CUDA UMD 13.3.** CUDA 13 needs roughly driver 580+, so the committed
`pixi.lock` (linux-64 torch 2.15.0 against the CUDA 13 runtime) works unmodified. **No pixi.toml
pinning is needed.** This was the one open risk to the environment plan; it is closed.

**MIG is Disabled** on the H200 node's GPUs, so `--log-gpu` returns real utilisation. (NVML raises
on MIG instances, which would blank that column.)

**`-l gpu=1` with no type landed on an H200**, not an A100 or L40S. So the pool genuinely spans all
three cards - reinforcing that the GPU type must always be pinned (`-l a100=true` / `-l l40s=true` /
`-l h200=true`) or a ladder will mix hardware.

### The nodes are shared, and that is a measurement caveat

The H200 node had other users' jobs running at 99-100% utilisation on three of its eight GPUs when
our probe ran. Grid Engine gives exclusive use of the GPU(s) it allocates (via
`CUDA_VISIBLE_DEVICES`), so GPU compute and GPU memory on *our* device are not contended. What *is*
shared is the host: CPU cores beyond our slots, memory bandwidth, PCIe and the filesystem.

That matters unevenly across the two models:

- **Cellpose is network-bound** (about 98% of native-3D time is the network, GPU busy 86%), so it is
  largely insulated from host contention.
- **InstanSeg is not.** About 80% of its 3d-stitch time is CPU stitching with the GPU at ~7%
  utilisation. Its numbers are therefore sensitive to whatever else is running on the node.

Practical consequences:
1. Medians over repeats are not optional here, they are load-bearing.
2. Expect Eddie's InstanSeg figures to be noisier than a dedicated workstation's, and say so in the
   methods rather than presenting them as equally precise.
3. If an InstanSeg result looks anomalous, re-run before believing it - and record the node name,
   which `benchmark.py` already captures.

---

## Mental model: why everything is prepared on a login node

Nothing is ever pushed from a login node to a compute node. **The nodes share the same disks.**

`/home/$USER`, `/exports/eddie/scratch/$USER` and `/gpfs/igmmfs01/eddie/<space>` are network storage
mounted identically on the login nodes and on every compute node. So `pixi install` run on login02
writes `.pixi/` into the group space, and a job on an H200 node later reads those same files off the
same disk. No transfer, no copy, no sync.

Proof you will have seen already: a batch job runs on a compute node and writes
`logs/<name>.o<JOBID>`, and you then read that file from the login node. The file did not travel.

**Not shared:**
- processes and memory - each job gets its own;
- **`/tmp`** - node-local. A file left in `/tmp` on login02 does not exist on login01 or on any
  compute node. This is why nothing we need lives there;
- the GPU.

**So a login node is used for exactly two things:**
1. **Internet.** Login nodes reach pypi.org and github.com; compute nodes are not expected to. Every
   download - pixi, the environment, the model weights - happens there and lands on shared disk.
2. **Submitting jobs.** Only login01, login02 and interactive nodes can run `qsub`.

**What changes when the same environment runs on a GPU node:** only that a GPU exists. Same files,
same Python, same torch; `torch.cuda.is_available()` flips from False to True. A `False` on a login
node is correct, not a fault to fix.

### Login nodes cap you at 200 processes - cap BLAS threads there

Any Python run on a login node must limit its thread pools, or it dies before doing anything:

    OpenBLAS blas_thread_init: pthread_create failed for thread 61 of 64
    OpenBLAS blas_thread_init: RLIMIT_NPROC 200 current, 200 max

OpenBLAS sizes its pool from the node's 64 cores, ignoring the 200-process ulimit. The import of
scipy then fails. So for anything run on a login node (e.g. caching the model weights):

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pixi run python benchmark.py ...

This does not affect batch jobs: `run_ladder.sge` and `run_ladder_cpu.sge` already export
`OMP_NUM_THREADS`/`MKL_NUM_THREADS` from `$NSLOTS`, which was there to stop PyTorch oversubscribing
a node it does not own, and prevents this failure as a side effect. Consider adding
`OPENBLAS_NUM_THREADS` to those scripts as well if OpenBLAS ever shows up in a job log.

### Model weights must NOT live on scratch (correction)

Initially the scripts cached the model weights under `/exports/eddie/scratch/$USER/`. That is wrong.

Scratch is purged monthly, and the compute nodes that need the weights **have no internet to
re-fetch them**. A purge would therefore break every job with a download failure - a symptom that
points at the network rather than at the real cause.

The distinction that matters:

- **package caches** (`PIXI_CACHE_DIR`, `RATTLER_CACHE_DIR`, `UV_CACHE_DIR`) belong on scratch: any
  node can rebuild them from the internet, and they are large.
- **model weights** (`CELLPOSE_LOCAL_MODELS_PATH`, `INSTANSEG_BIOIMAGEIO_PATH`, `TORCH_HOME`) belong
  in persistent group space: only a login node can fetch them, and they are small (1.2 GB Cellpose,
  17 MB InstanSeg).

The job scripts now require `BENCH_WEIGHTS` to be set to a non-purged path and fail loudly if it is
not, rather than silently defaulting somewhere that will be deleted:

    export BENCH_WEIGHTS=/gpfs/igmmfs01/eddie/<space>/model_weights

### Two things a batch job must not assume

**1. It does not reliably source `~/.bashrc`.** So every variable the run depends on must be set
inside the job script, and `pixi` must be called by full path (`$HOME/.pixi/bin/pixi`). A job that
inherits nothing will put pixi's caches in `~/.cache` and look for model weights in `~/.cellpose` -
the first fills a 10 GB home quota, the second tries to download 1.15 GB from a node with no
internet. Observed: a job missing `PIXI_CACHE_DIR` logged

    WARN cache for Repodata at /home/<user>/.cache/rattler/cache/repodata is on a
    network/parallel filesystem ... redirected to /local/<job>/pixi-cache-... for this run

**2. `pixi run` validates the environment every time.** Use `pixi run --no-install`: the environment
is installed once on a login node, so each of 90 array tasks re-checking it just hammers the group
space over GPFS for nothing. `--no-install` activates and runs, nothing more.

---

## Setup validated (2026-12-09)

GPU smoke test on `node1o15` (the IGC-only H200 node), job 63636364:

    host=node1o15.ecdf.ed.ac.uk  gpus=7  slots=8
    Device: cuda (NVIDIA H200 NVL), torch 2.15.0+cu132
    Cellpose model loaded in 4.82 s (bfloat16=True)

**Object counts agree across three platforms** - 7 nuclei (Cellpose) and 9 (InstanSeg) on the
bundled test image, from: a workstation GPU, Eddie's login node (CPU), and Eddie's H200. Same inputs, same answers on different hardware, OS and device. This is the correctness check
to repeat whenever a new system joins the comparison; it costs seconds and catches a broken install
immediately.

Timings from that run are **not** measurements: one repeat, no warm-up. Cellpose read 1.575 s where
upstream measures 0.19 s on an A100 with warm-up - the difference is first-call overhead, not
hardware. InstanSeg's 0.012 s is meaningful (the code forces 20 warm-up calls regardless) and sits
sensibly against upstream's 0.016 s on an A100.

### OPTIONAL: reproduce upstream's published A100 baseline

Not required, and not the default path. The correctness check that matters is the object counts
above, which already agree across three platforms. Reproducing upstream's *timings* would only
support a methods-section footnote ("our figures agree with the published ones"), and it costs queue
time waiting for a specific GPU type when the deliverable is this cluster's own numbers.

Worth doing only if a reviewer is likely to ask, or if a result later looks implausible and you want
a known-good reference point. Upstream's baseline command and its published A100-SXM4-80GB results,
for when that happens:

| model | mode | median s | peak GPU MB | objects |
|---|---|---|---|---|
| cellpose | 2d | 0.19 | 1610 | 7 |
| instanseg | 2d | 0.016 | 40 | 9 |
| cellpose | 3d | 111.8 | 7773 | 53 |
| cellpose | 3d-stitch | 10.9 | 7773 | 38 |
| instanseg | 3d-stitch | 1.14 | 41 | 57 |

If you do run it, use upstream's command **exactly** (`--z-step 1 --warmup 2 --repeats 5
--cellpose-batch 64`, no `--log-gpu`) and pin `-l a100=true`. Changing anything else would leave a
discrepancy unattributable.

---

## First real measurement: H200 vs A100, test image (job 63636473, 2026-12-09)

Baseline command (`--z-step 1 --warmup 2 --repeats 5 --cellpose-batch 64 --log-gpu`) on
`test_data/18.06.10_Experiment.lif_7.ome.tiff`, one GPU, 8 slots, 9 minutes wall clock.
(The raw CSV for this run stayed on the cluster and is not included here; the full
ladder results in `baselines/h200-nvl/` supersede it.)

| model | mode | A100 (upstream) | Eddie H200 | ratio |
|---|---|---|---|---|
| cellpose | 2d | 0.19 | 0.1095 | 1.74x |
| instanseg | 2d | 0.016 | 0.0085 | 1.88x |
| cellpose | 3d | 111.8 | 68.57 | 1.63x |
| cellpose | 3d-stitch | 10.9 | 6.377 | 1.71x |
| instanseg | 3d-stitch | 1.14 | 0.8167 | 1.40x |

**The H200 is 1.4-1.9x an A100 here.** Two independent signs the measurement is sound: peak GPU
memory matches upstream almost exactly (Cellpose 2d 1610.2 MB vs 1610; native 3d 7772.0 vs 7773),
and so does GPU utilisation (3d-stitch 62.5% vs 62%, InstanSeg 3d-stitch 29.6% vs 30%). The optional
A100 cross-check above was therefore obtained for free.

### Where the time goes: the GPU stages gain, the CPU stitching does not

Compare the stage columns against upstream's stage table (its 3d run was ~3% slower than the
baseline, so treat these as approximate):

| stage | A100 | H200 | ratio |
|---|---|---|---|
| Cellpose 3d-stitch `net_s` | 6.70 | 3.884 | 1.7x |
| Cellpose 3d-stitch `masks_s` | 3.73 | 2.061 | 1.8x |
| Cellpose 3d-stitch `stitch_s` | 0.34 | 0.308 | **1.1x** |
| InstanSeg 3d-stitch `net_s` | 0.84 | 0.512 | 1.6x |
| InstanSeg 3d-stitch `stitch_s` | 0.32 | 0.304 | **1.05x** |

The GPU stages gained ~1.7x. **The CPU stitching did not move.** That is why InstanSeg gains least
overall (1.40x): 37% of its time is CPU stitching a faster GPU cannot touch. The same pattern
appears in reverse in the RTX 4070 comparison in CLAUDE.md.

**So: for stitch-bound methods, GPU-h per TB improves far less than the GPU's headline spec
suggests.** This is an argument about where the bottleneck sits, not a single number.

### Minor observations

- **3D object counts differ by one** from upstream (Cellpose 3d 54 vs 53, 3d-stitch 39 vs 38); 2D
  counts match exactly (7 and 9), as do InstanSeg's (9, 57). Different GPU kernels give slightly
  different borderline objects, and CLAUDE.md already records that 3D counts include small
  artefacts. Not a concern, but do not quote 3D counts as if they were exact.
- `metrics.py:176 RuntimeWarning: invalid value encountered in divide` is harmless - a 0/0 in the
  IoU calculation when a slice has no objects to match.
- Utilisation figures for sub-second cases (both 2d rows) are meaningless at 4 Hz sampling; ignore
  the 65% and 57%.
- **This is one run, on one shared node, on a 31 MiB test image.** It is a platform check, not the
  deliverable. The deliverable is the ladder on volume 420.

### Anaconda shadows wget too - use /usr/bin/ explicitly for network tools

The module `anaconda/5.3.1`, loaded by default, puts SL7-era builds of common tools ahead of the
system ones on `PATH`. Two instances hit so far:

- `curl` -> `/exports/applications/apps/SL7/anaconda/5.3.1/bin/curl`, which dies with
  `libssl.so.1.0.0: cannot open shared object file`. This made the pixi installer fail with error 127.
- `wget` -> refused a connection that `/usr/bin/curl` made successfully to the same IP and port
  seconds later:

      Connecting to ftp.ebi.ac.uk|193.62.193.165|:443... failed: Connection refused.

So **call network tools by absolute path**: `/usr/bin/curl`, `/usr/bin/wget`. Do not reorder `PATH`
permanently - that would change which `python` the user's other work picks up.

### Downloading S-BIAD1026 volume 420

The study holds **no standalone TIFFs**: all 11 entries are zips under `Nuclei_training_segmentation/`.
Volume 420 lives inside the Figure 4 zip (confirmed by CLAUDE.md, which names it as the ladder source):

    https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/026/S-BIAD1026/Files/Nuclei_training_segmentation/Figure_4_Cell_nuclei_linking_Analysis.zip
    8,686,212,787 bytes (8.09 GiB) - verified with /usr/bin/curl -sIL from a login node

The file-list API is the way to enumerate the study, and it pages: `recordsTotal` is 11 but only 5
are returned by default, so pass `?start=5&length=20` for the rest.

    https://www.ebi.ac.uk/biostudies/api/v1/files/S-BIAD1026

**Storage split, by what is regenerable:**
- the zip and the extracted source TIFFs -> **scratch** (disposable; re-download or re-extract);
- the crop ladder -> **group space** (must stay bit-identical across every system compared).

Download with `/usr/bin/curl -L -C - -O` (resumable) from a login node; compute nodes have no
internet and the staging queue is for DataStore transfers, not external HTTPS.

### Crop provenance - whose crops these are

The crops used here were cut locally on 2026-12-09 from `dl_fig4/Figure_4.zip` of the S-BIAD1026
deposit. They are **not** the same files upstream used, so do not assert that these numbers share
inputs with the published A100 and RTX 4070 runs until it is checked.

(It was checked afterwards, and they do: see `baselines/h200-nvl/README.md`, where full-volume
object counts agree with the published ones to better than 1%.)

What holds without checking: copying *these* files to every system you benchmark makes them
directly comparable. That is the reason not to re-cut anywhere.

What is likely but unverified: that these crops are byte-identical to Dave's. `make_ladder.py` is a
deterministic extraction at fixed origins with no resampling or recompression ("a crop matches the
source voxel for voxel"), and `ladder.csv` matches CLAUDE.md's recorded source metadata exactly -
397 x 1761 x 2664, 7,449,790,752 bytes uncompressed, xy 0.0632 um, z 0.2289 um. Same source, same
code, same origins should give the same bytes.

**Cheap test for it:** CLAUDE.md records that InstanSeg `single_channel_nuclei` found **455 nuclei on
the 256-squared crop**, against 0-14 on most others. That number is specific enough to be
diagnostic. One task on the smallest crop settles whether the crops match. If it does not reproduce,
Eddie's results stand on their own and continuity with his runs simply is not claimed.

`ladder.csv`'s `source_file` column holds Windows paths (`plantseg_data\vol420\...`). Harmless:
`ladder_tasks.py` never reads that column, and crop paths are resolved as `ladder_dir / file`, so the
folder is relocatable with no rewriting.

### DataStore is reachable from staging nodes (confirmed, job 63636908)

A `-q staging` job on `node1f17` sees the DataStore mounts; **login nodes do not**
(`ls /exports/igmm/datastore/` fails there with "No such file or directory").

Roots visible from a staging node:

    /exports/igmm/datastore/     <- the "igmm" share, group dirs directly beneath
    /exports/cmvm/datastore/     <- cmvm, eb, edmed, gencancer, sbms, scs, smgphs, specialprojects
    /exports/csce/datastore/     <- biology, chem, eng, geos, inf, maths, ph, scecoll

So the UNC path maps by **share name, not hostname** - `\cmvm.datastore.ed.ac.uk\igmm\X` is
`/exports/igmm/datastore/X`, despite the host being called cmvm. The real mounts are per-group
autofs points under `/mnt/nfsstaging/<share>/datastore/<group>`, triggered on first access through
the `/exports` path, so a `[ -d ... ]` test is enough to mount one.

**Copying from DataStore to the group space** therefore needs a staging job, not a login shell:

    #$ -q staging
    #$ -l h_rt=04:00:00
    #$ -l h_rss=4G
    rsync -av --no-perms --no-owner --no-group "$SRC/" "$DEST/"

`--no-perms --no-owner --no-group` matters: plain `rsync -a` tries to carry DataStore's ACLs onto
GPFS and warns or fails. Only the bytes are wanted.

Crops land in `<repo>/plantseg_data/ladder_420`, matching upstream's layout; `.gitignore` already
covers `plantseg_data/`, so 15 GB of TIFFs cannot be staged for commit by accident.

### Permanent fix for the login-node thread limit

Added to `~/.bashrc` on 2026-12-09, guarded so it applies only outside a job:

    if [ -z "${NSLOTS:-}" ]; then
      export OMP_NUM_THREADS=4
      export OPENBLAS_NUM_THREADS=4
      export MKL_NUM_THREADS=4
    fi

Why guarded: on a login node the cap is always correct (64 cores, 200-process limit, so a 64-thread
BLAS pool can never start). **Inside a job it would be wrong** - there the job should use the cores
it was allocated, which the job scripts set from `$NSLOTS`. `NSLOTS` is set by Grid Engine only
inside a job, so it is a reliable discriminator. If a job script forgets to set the thread variables
it now inherits 4 rather than 64, which is the safe direction to fail in.

**The failure is reported misleadingly.** The OpenBLAS thread-creation failure leaves a pending
signal that Python surfaces as `KeyboardInterrupt` at the next bytecode check, usually deep inside an
unrelated import (`scipy.linalg._fblas`). The traceback looks like the user pressed Ctrl+C and says
nothing about threads. The real error is the four `blas_thread_init` lines above it. Anyone
debugging this from the traceback alone will look in entirely the wrong place.

Note `ladder_tasks.py list` writes `tasks.tsv` before `skipped.csv`, and only the latter imports
`benchmark` (for `FIELDS`), so a run that dies there has already written a usable task list.

### Re-running a task duplicates its result rows

`benchmark.py` writes a **new timestamped** `benchmark_<stamp>.csv` each run, and `collect` reads
every match (`ladder_tasks.py` line 165):

    for p in sorted(glob.glob(str(case_dir / "benchmark_*.csv"))):

So a case directory that has been run twice yields **two rows for one task**, double-weighting it in
`fit_scaling.py`. Nothing warns about it. This bites whenever a task is retried after a failure, or -
as happened on 2026-12-09 - when a dry run of tasks 1-4 is followed by an array job covering 1-74.

`tasks.tsv` itself is never written by `run` (input only; only `list` writes it), and tasks cannot
collide with each other because each writes into its own `cases/NNN_.../` directory.
`started.txt` and `exit_code.txt` are simply overwritten, which is correct.

**Run this before every `collect`** - it keeps only the newest CSV per case directory, is idempotent,
and does nothing where there is only one:

    cd results/ladder_420/cases
    for d in */; do ls -t "$d"/benchmark_*.csv 2>/dev/null | tail -n +2 | xargs -r rm -v; done

Check for the problem instead of assuming:

    find results/ladder_420/cases -name 'benchmark_*.csv' | sed 's|/[^/]*$||' | sort | uniq -c | awk '$1>1'

## Results

The full ladder ran on an H200 NVL node on 2026-12-09: 90 tasks done, 10 skipped by
`NATIVE_3D_CAP`, no failures, all on one node. Collected results and the fit are in
`baselines/h200-nvl/`.

A ladder on an RTX 5000 Ada workstation is in `baselines/rtx5000-ada/`, and
`baselines/README.md` carries the per-method figures for both alongside this
repository's published A100 and RTX 4070 fits.
