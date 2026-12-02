"""Task list and runner for the stage 3 scaling ladder (brief §3.2, decisions 1, 14 and 15).

One task = one case: crop x configuration x model x mode, run by benchmark.py in its own process
and its own directory, so an out-of-memory kill or a time limit affects only that case.

  list LADDER_DIR OUTDIR [--extra "ARGS"]   write OUTDIR/tasks.tsv (runnable tasks, smallest first)
                                            and OUTDIR/skipped.csv (native 3d above the cap)
  run OUTDIR/tasks.tsv N                    run task N (1-based; e.g. $SLURM_ARRAY_TASK_ID)
  status OUTDIR                             done / failed / started-no-result / not started
  collect OUTDIR                            merge all rows into OUTDIR/ladder_results.csv,
                                            adding failed rows for tasks that left no result

Configurations (crops are ZCYX with channel 0 = nuclear, 1 = membrane; make_ladder.py):
  nuclei  --channels 0 --task nuclei
  both    --channels 1 0 --task both
Decision 15:
  - native Cellpose 3d only up to NATIVE_3D_CAP voxels per crop;
  - below LARGE_CASE voxels: 3 repeats and 1 full warm-up;
  - at or above LARGE_CASE voxels: 2 repeats and --warmup-z 30.
Every run passes the crop's --xy-size/--z-step from ladder.csv, --cellpose-batch 64 and --log-gpu.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "benchmark.py"

CONFIGS = {
    "nuclei": ["--channels", "0", "--task", "nuclei"],
    "both": ["--channels", "1", "0", "--task", "both"],
}
CASES = [  # (model, mode)
    ("cellpose", "2d"), ("cellpose", "3d"), ("cellpose", "3d-stitch"),
    ("instanseg", "2d"), ("instanseg", "3d-stitch"),
]
NATIVE_3D_CAP = 130_000_000  # voxels per crop; 120 x 1024^2 = 125.8 M is the largest allowed
LARGE_CASE = 300_000_000  # voxels processed by the case
COMMON_ARGS = ["--cellpose-batch", "64", "--log-gpu"]

TASK_FIELDS = [
    "task_id", "crop", "ladders", "config", "model", "mode", "size_z", "size_y", "size_x",
    "crop_voxels", "case_voxels", "repeats", "warmup", "warmup_z", "xy_um", "z_step_um",
    "image", "case_dir", "args",
]
# Columns added to every collected row, so results can be grouped by ladder and configuration.
TASK_COLUMNS = ["task_id", "crop", "ladders", "config", "status"]


def task_args(t: dict) -> list[str]:
    args = [
        "--image", t["image"], "--xy-size", str(t["xy_um"]), "--z-step", str(t["z_step_um"]),
        "--models", t["model"], "--modes", t["mode"], *CONFIGS[t["config"]],
        "--repeats", str(t["repeats"]), "--warmup", str(t["warmup"]),
    ]
    if t["warmup_z"]:
        args += ["--warmup-z", str(t["warmup_z"])]
    return args + COMMON_ARGS


# ------------------------------------------------------------------------- list


def cmd_list(ns) -> None:
    ladder_dir, out = Path(ns.ladder_dir).resolve(), Path(ns.outdir).resolve()
    with open(ladder_dir / "ladder.csv", newline="") as f:
        crops = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(ns.extra) if ns.extra else []

    tasks, skipped = [], []
    for c in crops:
        z, y, x = int(c["size_z"]), int(c["size_y"]), int(c["size_x"])
        crop_vox = z * y * x
        for config in CONFIGS:
            for model, mode in CASES:
                case_vox = y * x if mode == "2d" else crop_vox
                large = case_vox >= LARGE_CASE
                t = {
                    "crop": Path(c["file"]).stem.removesuffix(".ome"), "ladders": c["ladders"],
                    "config": config, "model": model, "mode": mode,
                    "size_z": z, "size_y": y, "size_x": x,
                    "crop_voxels": crop_vox, "case_voxels": case_vox,
                    "repeats": 2 if large else 3, "warmup": 1, "warmup_z": 30 if large else "",
                    "xy_um": c["xy_um"], "z_step_um": c["z_step_um"],
                    "image": str(ladder_dir / c["file"]),
                }
                if mode == "3d" and crop_vox > NATIVE_3D_CAP:
                    skipped.append(t)
                else:
                    tasks.append(t)

    tasks.sort(key=lambda t: (t["case_voxels"], t["crop"], t["config"], t["model"], t["mode"]))
    for i, t in enumerate(tasks, 1):
        t["task_id"] = i
        t["case_dir"] = str(out / "cases" / f"{i:03d}_{t['crop']}_{t['config']}_{t['model']}_{t['mode']}")
        t["args"] = shlex.join(task_args(t) + extra)
    with open(out / "tasks.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TASK_FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(tasks)

    rows = [failure_row(t, "skipped", f"skipped: native 3d above cap of {NATIVE_3D_CAP:,} voxels per crop")
            for t in skipped]
    write_rows(out / "skipped.csv", rows)

    large = [t["task_id"] for t in tasks if t["case_voxels"] >= LARGE_CASE]
    print(f"{len(tasks)} tasks -> {out / 'tasks.tsv'}; {len(skipped)} skipped -> {out / 'skipped.csv'}")
    if large:
        print(f"tasks 1-{large[0] - 1} are below {LARGE_CASE:,} voxels; tasks {large[0]}-{len(tasks)} are large "
              "(consider a longer time limit for those)")


# -------------------------------------------------------------------------- run


def read_tasks(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def cmd_run(ns) -> int:
    tasks = read_tasks(ns.tasks)
    if not 1 <= ns.n <= len(tasks):
        raise SystemExit(f"task {ns.n} out of range 1-{len(tasks)}")
    t = tasks[ns.n - 1]
    case_dir = Path(t["case_dir"])
    case_dir.mkdir(parents=True, exist_ok=True)
    started = {
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array": f"{os.environ.get('SLURM_ARRAY_JOB_ID', '')}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}",
    }
    (case_dir / "started.txt").write_text("".join(f"{k}={v}\n" for k, v in started.items()))
    cmd = [sys.executable, str(BENCHMARK), *shlex.split(t["args"]), "--outdir", str(case_dir)]
    print(f"task {t['task_id']}: {t['crop']} {t['config']} {t['model']} {t['mode']}\n  {shlex.join(cmd)}", flush=True)

    rc = subprocess.run(cmd, cwd=HERE).returncode
    (case_dir / "exit_code.txt").write_text(f"{rc}\n")
    if rc != 0 and not result_rows(case_dir):
        sig = -rc if rc < 0 else (rc - 128 if rc > 128 else None)
        why = f"process exited with code {rc}"
        if sig == 9:
            why += " (SIGKILL: e.g. killed for exceeding the memory limit)"
        write_rows(case_dir / "failed.csv", [failure_row(t, "failed", why)])
        print(f"task {t['task_id']} failed: {why}", flush=True)
    return rc


# ---------------------------------------------------------------- status/collect


def result_rows(case_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(str(case_dir / "benchmark_*.csv"))):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def task_status(t: dict) -> tuple[str, list[dict]]:
    case_dir = Path(t["case_dir"])
    rows = result_rows(case_dir)
    if rows:
        return ("failed" if any(r.get("error") for r in rows) else "done"), rows
    if (case_dir / "failed.csv").exists():
        with open(case_dir / "failed.csv", newline="") as f:
            return "failed", list(csv.DictReader(f))
    if (case_dir / "started.txt").exists():
        why = "no result: process or job killed (e.g. time limit) before the case finished; see the job log"
        return "started-no-result", [failure_row(t, "started-no-result", why)]
    return "not-started", [failure_row(t, "not-started", "not run")]


def cmd_status(ns) -> None:
    out = Path(ns.outdir)
    counts: dict[str, int] = {}
    for t in read_tasks(out / "tasks.tsv"):
        status, rows = task_status(t)
        counts[status] = counts.get(status, 0) + 1
        if status != "done" or ns.all:
            err = next((r.get("error", "") for r in rows if r.get("error")), "")
            print(f"{int(t['task_id']):4d} {status:18s} {t['crop']:22s} {t['config']:6s} "
                  f"{t['model']:9s} {t['mode']:9s} {err[:80]}")
    print("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


def cmd_collect(ns) -> None:
    out = Path(ns.outdir)
    rows = []
    for t in read_tasks(out / "tasks.tsv"):
        status, task_rows = task_status(t)
        for r in task_rows:
            r.update({"task_id": t["task_id"], "crop": t["crop"], "ladders": t["ladders"],
                      "config": t["config"], "status": status})
        rows += task_rows
    if (out / "skipped.csv").exists():
        with open(out / "skipped.csv", newline="") as f:
            rows += list(csv.DictReader(f))
    write_rows(out / "ladder_results.csv", rows)
    print(f"{len(rows)} rows -> {out / 'ladder_results.csv'}")


# ------------------------------------------------------------------------ rows


def failure_row(t: dict, status: str, error: str) -> dict:
    """A results row for a case that produced none (skipped, killed, not run)."""
    z, y, x = int(t["size_z"]), int(t["size_y"]), int(t["size_x"])
    shape = (1, y, x) if t["mode"] == "2d" else (z, y, x)
    return {
        "task_id": t.get("task_id", ""), "crop": t["crop"], "ladders": t["ladders"],
        "config": t["config"], "status": status,
        "model": t["model"], "mode": t["mode"], "task": t["config"], "error": error,
        "image": t["image"], "shape_zyx": "x".join(map(str, shape)),
        "voxels_acquired_per_channel": shape[0] * shape[1] * shape[2],
        "xy_um": t["xy_um"], "z_step_um": t["z_step_um"],
        "channel_indices": ";".join(CONFIGS[t["config"]][1:CONFIGS[t["config"]].index("--task")]),
        "repeats": 0,
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write rows with the benchmark's column order first, then any task columns, then the rest."""
    from benchmark import FIELDS  # imports torch; only needed when writing

    keys = list(dict.fromkeys(TASK_COLUMNS + FIELDS + [k for r in rows for k in r]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("ladder_dir")
    s.add_argument("outdir")
    s.add_argument("--extra", help='extra benchmark.py arguments for every task, e.g. "--save-masks"')
    s = sub.add_parser("run")
    s.add_argument("tasks")
    s.add_argument("n", type=int)
    s = sub.add_parser("status")
    s.add_argument("outdir")
    s.add_argument("--all", action="store_true", help="also list finished tasks")
    s = sub.add_parser("collect")
    s.add_argument("outdir")
    ns = p.parse_args()
    if ns.cmd == "list":
        cmd_list(ns)
    elif ns.cmd == "run":
        sys.exit(cmd_run(ns))
    elif ns.cmd == "status":
        cmd_status(ns)
    else:
        cmd_collect(ns)


if __name__ == "__main__":
    main()
