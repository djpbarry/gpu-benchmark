#!/bin/bash
# CPU-only version of run_ladder.slurm: the same ladder tasks with benchmark.py on the CPU, to measure
# how much a GPU speeds things up. Build a separate task list with the CPU arguments:
#   EXTRA="--device cpu --warmup 0 --repeats 1" ./run_ladder.sh LADDER_DIR OUTDIR_CPU
# (later arguments win, so these override each task's own --warmup/--repeats; InstanSeg still gets its
# minimum of 20 warm-up calls). Then submit the tasks you want, e.g. for the volume-420 ladder:
#   sbatch --array=1-52,54-55,57-58,60-61,63-64,66-67,69-74 --mem=64G --time=12:00:00 run_ladder_cpu.slurm OUTDIR_CPU/tasks.tsv
#   sbatch --array=75-86,88,90 --mem=160G --time=24:00:00 run_ladder_cpu.slurm OUTDIR_CPU/tasks.tsv
# This leaves out native 3d on the 1024^2 crops and Cellpose 3d-stitch on the full volume, which are
# estimated at 14-23 h per run on a CPU.
#
#SBATCH --job-name=cpu-ladder
#SBATCH --partition=CHANGE_ME          # a CPU partition
#SBATCH --cpus-per-task=32             # CHANGE_ME: cores per task; ideally all cores of one socket or node
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=ladder_cpu_%A_%a.out

set -euo pipefail
TASKS=${1:?usage: sbatch --array=... run_ladder_cpu.slurm OUTDIR/tasks.tsv}
cd "${SLURM_SUBMIT_DIR:-.}"
# PyTorch otherwise sizes its thread pool from the node's cores, not the allocation.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
pixi run python ladder_tasks.py run "$TASKS" "$SLURM_ARRAY_TASK_ID"
