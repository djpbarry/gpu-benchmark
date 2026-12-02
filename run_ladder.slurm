#!/bin/bash
# SLURM array job for the stage 3 ladder: array task N runs line N of tasks.tsv (ladder_tasks.py).
# Build the task list with ./run_ladder.sh LADDER_DIR OUTDIR, which prints the sbatch command:
#   sbatch --array=1-N run_ladder.slurm OUTDIR/tasks.tsv
#
# Edit the CHANGE_ME lines for your cluster. Suggested values, which are estimates
# (decision 15; full volume = 397 x 1761 x 2664, 2 channels uint16):
#   memory: 64G is enough for the small and medium crops. Give the largest crops (tasks flagged
#           "large" by `ladder_tasks.py list`) 160G: the full crop is 7.4 GB as uint16, and
#           Cellpose keeps float32 copies plus label volumes.
#   time:   most tasks take minutes. The largest 3d-stitch cases (full volume, both) are
#           estimated at about 1-2 h per repeat, plus warm-up, so allow 8h. A task killed by the
#           time limit shows up as "started-no-result" in `ladder_tasks.py status`.
# To give large tasks different limits, submit two arrays over the ranges that `list` prints.
# For the volume-420 ladder this should be 90 tasks (10 native-3d cases skipped), with tasks 75-90 large:
#   sbatch --array=1-74 --mem=64G --time=02:00:00 run_ladder.slurm OUTDIR/tasks.tsv
#   sbatch --array=75-90 --mem=160G --time=08:00:00 run_ladder.slurm OUTDIR/tasks.tsv
#
#SBATCH --job-name=gpu-ladder
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:1                # CHANGE_ME if your cluster names GPU types (e.g. gpu:a100:1)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=ladder_%A_%a.out
##SBATCH --account=CHANGE_ME

set -euo pipefail
TASKS=${1:?usage: sbatch --array=1-N run_ladder.slurm OUTDIR/tasks.tsv}
cd "${SLURM_SUBMIT_DIR:-.}"
pixi run python ladder_tasks.py run "$TASKS" "$SLURM_ARRAY_TASK_ID"
