#!/usr/bin/env bash
# Run the stage 3 scaling ladder (brief §3.2, decision 15). See ladder_tasks.py for the details.
#
#   ./run_ladder.sh LADDER_DIR OUTDIR            build the task list and print the sbatch command
#   ./run_ladder.sh LADDER_DIR OUTDIR --loop     build the task list and run every task here, in turn
#
# LADDER_DIR holds make_ladder.py's crops and ladder.csv. Set EXTRA to pass more benchmark.py
# arguments to every task, e.g. EXTRA="--save-masks" ./run_ladder.sh ...
# Afterwards:  pixi run python ladder_tasks.py status OUTDIR
#              pixi run python ladder_tasks.py collect OUTDIR   (-> OUTDIR/ladder_results.csv)
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,11p' "$0"
    exit 1
fi
LADDER_DIR=$1
OUTDIR=$2
MODE=${3:-}
cd "$(dirname "$0")"

# --extra=VALUE (with '='): EXTRA starts with '--', which argparse would otherwise read as an option.
pixi run python ladder_tasks.py list "$LADDER_DIR" "$OUTDIR" ${EXTRA:+"--extra=$EXTRA"}
N=$(( $(wc -l < "$OUTDIR/tasks.tsv") - 1 ))

if [[ "$MODE" == "--loop" ]]; then
    for i in $(seq 1 "$N"); do
        # A failed task records its own row; carry on with the rest.
        pixi run python ladder_tasks.py run "$OUTDIR/tasks.tsv" "$i" || true
    done
    pixi run python ladder_tasks.py status "$OUTDIR"
    pixi run python ladder_tasks.py collect "$OUTDIR"
else
    echo
    echo "Submit as a SLURM array (edit the CHANGE_ME lines in run_ladder.slurm first):"
    echo "  sbatch --array=1-$N run_ladder.slurm $OUTDIR/tasks.tsv"
    echo "Add %K to the range (e.g. --array=1-$N%4) to run at most K tasks at once."
fi
