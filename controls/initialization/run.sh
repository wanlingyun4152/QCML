#!/bin/bash
set -euo pipefail
qcml_control_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
qcml_control_env="${CONDA_PREFIX:-}"
if [[ "${qcml_control_env##*/}" != "liujie_rebuild" ]]; then
    echo 'Run conda activate liujie_rebuild first.' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$CONDA_PREFIX/bin/python" -u -B "$qcml_control_root/reproduce.py" "$@"
