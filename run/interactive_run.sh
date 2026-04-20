#!/usr/bin/env bash
# FraudGT launch script.
#
# Usage:
#   chmod +x ./run/interactive_run.sh
#   ./run/interactive_run.sh [path/to/config.yaml]
#
# Defaults to configs/HI-Small/config.yaml when no argument is given.
set -euo pipefail

CONFIG="${1:-configs/HI-Small/config.yaml}"

# Activate the conda environment described in Section 5 of the spec.
# `conda activate` requires `conda` shell integration; if that is not
# available we fall back to the current environment.
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate fraudGT || echo "warning: could not activate fraudGT env; using current env"
fi

# Logs and checkpoints are written to the `out_dir` field inside the
# YAML config (see configs/HI-Small/config.yaml).
python -m fraudGT.train --config "${CONFIG}"
