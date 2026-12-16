#!/usr/bin/env bash
# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
set -euo pipefail

offline=0
cpu=0
for arg in "$@"; do
    case "$arg" in
        --offline) offline=1 ;;
        --cpu-only) cpu=1 ;;
        *) echo "Usage: bash scripts/install.sh [--offline] [--cpu-only]" >&2; exit 2 ;;
    esac
done

root=$(cd "$(dirname "$0")/.." && pwd -P)
runtime="$root/.runtime"
mkdir -p "$runtime"/{home,cache,tmp}
export HOME="$runtime/home" XDG_CACHE_HOME="$runtime/cache" PIP_CACHE_DIR="$runtime/cache/pip"
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export TORCH_HOME="$runtime/cache/torch" CUDA_CACHE_PATH="$runtime/cache/cuda"
export TRITON_CACHE_DIR="$runtime/cache/triton" TORCH_EXTENSIONS_DIR="$runtime/cache/extensions"

if (( offline )); then
    export PIP_NO_INDEX=1
    "${PYTHON:-python3}" -m venv --system-site-packages "$root/.venv"
else
    "${PYTHON:-python3}" -m venv "$root/.venv"
fi
export PATH="$root/.venv/bin:$PATH"
python="$root/.venv/bin/python"
if (( offline )); then
    "$python" -m pip install --no-deps --no-build-isolation -e "$root"
else
    "$python" -m pip install --upgrade pip setuptools wheel
    if (( cpu )); then
        "$python" -m pip install -e "$root[test]"
    else
        "$python" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
        "$python" -m pip install -e "$root[gpu,test]"
    fi
fi

# Resolve any local source paths relative to the calling directory.
"$python" "$root/scripts/stage.py" "$offline"
if (( ! cpu )); then
    cd "$root/build/jet/jet_mlip"
    export JET_CONFIGS=mace JET_TRAIN=0 MAX_JOBS="${MAX_JOBS:-2}"
    "$python" setup.py build_ext --inplace
fi
echo "Activate with: source \"$root/.venv/bin/activate\""
