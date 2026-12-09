#!/usr/bin/env bash
#SBATCH --job-name=qcml17
#SBATCH --array=0-5
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
set -euo pipefail
: "${QCML_CODE:?export QCML_CODE as the absolute path to the unzipped QCML directory}"
: "${QCML_PREPARED:?export QCML_PREPARED as the absolute path to the private verified prepared data}"
: "${QCML_OUT:?export QCML_OUT as a NEW experiment directory}"
: "${QCML_PYTHON:?export QCML_PYTHON from the activated environment}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
id=${SLURM_ARRAY_TASK_ID:?submit with sbatch}
if ((id < 3)); then model=gnn; seed=$id; else model=transformer; seed=$((id-3)); fi
dst="$QCML_OUT/$model/seed$seed"
if [[ -e "$dst" ]]; then echo "Choose an unused output directory: $dst" >&2; exit 1; fi
mkdir -p "$QCML_OUT/$model"
exec "$QCML_PYTHON" -B "$QCML_CODE/models/joint17/qcml.py" train --prepared "$QCML_PREPARED" --model "$model" --seed "$seed" --epochs 3000 --threads 1 --device cpu --out "$dst"
