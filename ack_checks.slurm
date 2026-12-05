#!/usr/bin/env bash
#SBATCH --job-name=arabic-ack
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=semharq-ack-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f run_ack_checks.py ]]; then
    echo "Submit from the extracted ACK checks project directory." >&2
    exit 2
fi

python_bin="${SEMHARQ_PYTHON:-$PWD/.venv-slurm/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Set SEMHARQ_PYTHON to the working shared Slurm Python." >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=()
if [[ -n "${SEMHARQ_BASE:-}" ]]; then
    base+=(--base-path "$SEMHARQ_BASE")
fi

out="runs/$SLURM_JOB_ID"
mkdir -p "$out"
"$python_bin" -u run_ack_checks.py collect "${base[@]}" --out "$out/traces" \
    --train-limit "${1:-192}" --calibration-limit "${2:-64}"
"$python_bin" -u run_ack_checks.py fit --traces "$out/traces" --out "$out/checks"
eval_cases=()
if [[ -n "${4:-}" ]]; then
    eval_cases+=(--cases "$4")
fi
"$python_bin" -u run_ack_checks.py evaluate "${base[@]}" "${eval_cases[@]}" \
    --checks "$out/checks" --out "$out/results" --limit "${3:-64}"
