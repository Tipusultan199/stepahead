#!/usr/bin/env bash
# Starts the study in the background on this GPU machine: you can close the browser tab while it runs.
# If it is stopped (time limit, restart), the same command continues where it stopped.
#
#   bash hpc/run_here.sh                                 the full study (configs/main.yaml)
#   CONFIG=configs/quick.yaml bash hpc/run_here.sh       a first look, roughly a tenth of the work
#   GPU=1 bash hpc/run_here.sh                           use GPU 1 (the numbers nvidia-smi shows)
#   WORKERS=2 bash hpc/run_here.sh                       fewer training processes, if GPU memory is short
{
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
unset PYTHONPATH
CONFIG=${CONFIG:-configs/main.yaml}
if [ ! -x .venv/bin/stepahead ]; then echo "Run the one-time setup first:  bash hpc/setup_env.sh"; exit 1; fi
if ! .venv/bin/python -c "import stepahead" 2> /dev/null; then
    echo "The setup in this folder does not work on $(hostname). Run it again here:  bash hpc/setup_env.sh"; exit 1
fi
NAME=$(sed -n 's/^name: *//p' "$CONFIG")
for f in logs/*.pid; do  # two runs of one study in one folder would do the same work twice
    [ -f "$f" ] || continue
    read -r PID WHERE WHAT < "$f" || true
    if [ "$WHERE" = "$(hostname)" ] && [ "$WHAT" = "$NAME" ] && kill -0 "$PID" 2> /dev/null; then
        echo "The $NAME study is already running (process $PID). Follow it:  tail -f ${f%.pid}.out"; exit 1
    fi
done
FREE=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2> /dev/null | grep '^[0-9]' | sort -t, -k2 -nr || true)
if [ -z "$FREE" ] && [ -z "${ALLOW_CPU:-}" ]; then
    echo "This session on $(hostname) has no GPU. Start a session with 1 GPU and run this there."; exit 1
fi
if [ -n "$FREE" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    # the GPU given as GPU=..., otherwise the one with the most free memory
    PICK=${GPU:-$(echo "$FREE" | head -n 1 | cut -d, -f1)}
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$PICK
fi
export SLURM_SUBMIT_DIR=$PWD  # a JupyterLab session is itself a SLURM job, started from another folder
LOG=logs/$NAME-$(hostname | cut -d. -f1)-$(date +%m%d-%H%M%S)
START=(nohup); if command -v setsid > /dev/null; then START=(setsid nohup); fi
CONFIG=$CONFIG "${START[@]}" bash hpc/run.sbatch > "$LOG.out" 2>&1 < /dev/null &
echo "$! $(hostname) $NAME" > "$LOG.pid"
echo "Started $CONFIG on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}."
echo "Follow it:  tail -f $LOG.out      (Ctrl+C stops following; the study goes on)"
echo "Stop it:    kill -- -$!"
exit
}
