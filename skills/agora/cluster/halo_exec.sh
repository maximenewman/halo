#!/bin/bash
# Runs one command in the Halo image under Apptainer, the way the repo's `docker run` recipe runs it.
#   halo_exec.sh <command> [args...]     for example: halo_exec.sh python scripts/benchmarks/reference/compare.py list
# Settings, all optional:
#   HALOC_ROOT      the competition folder                     default $SCRATCH/halo-competition
#   HALOC_SIF       the image                                  default $HALOC_ROOT/images/halo-hopper-1.3.0.sif
#   HALOC_CHECKOUT  the checkout mounted at /workspace         default $HALOC_ROOT/src
#   HALOC_DATA      Halo's scratch root (HALO_DATA_ROOT)       default $HALOC_ROOT/data
#   HALOC_HOME      the home directory inside the container    default $HALOC_ROOT/home
#   HALOC_ENV_FILE  KEY=value lines to pass in (keys, tokens)  default none
set -euo pipefail
ROOT=${HALOC_ROOT:-$SCRATCH/halo-competition}
SIF=${HALOC_SIF:-$ROOT/images/halo-hopper-1.3.0.sif}
CHECKOUT=${HALOC_CHECKOUT:-$ROOT/src}
DATA=${HALOC_DATA:-$ROOT/data}
HOME_DIR=${HALOC_HOME:-$ROOT/home}
# TMPDIR stays short: a multiprocessing socket path under it is capped at 108 bytes.
TMP=${SLURM_TMPDIR:-/tmp/$USER}/ht
mkdir -p "$DATA/hf/datasets" "$HOME_DIR" "$TMP"
command -v apptainer >/dev/null 2>&1 || module load apptainer

# docker's --ulimit stack=67108864 and --ulimit memlock=-1. Apptainer keeps the caller's limits.
ulimit -s 65536 2>/dev/null || true
ulimit -l unlimited 2>/dev/null || true

args=(--cleanenv --home "$HOME_DIR" --pwd /workspace
      --bind "$CHECKOUT:/workspace" --bind "$DATA:$DATA" --bind "$TMP:$TMP"
      --env "HF_HOME=$DATA/hf" --env "HF_DATASETS_CACHE=$DATA/hf/datasets" --env "TMPDIR=$TMP"
      --env "HALO_DATA_ROOT=$DATA" --env PYTHONPATH=/workspace --env PYTHONNOUSERSITE=1
      --env CUDA_DEVICE_MAX_CONNECTIONS=1)
if command -v nvidia-smi >/dev/null 2>&1; then args+=(--nv); fi
if [ -n "${SLURM_TMPDIR:-}" ]; then args+=(--bind "$SLURM_TMPDIR:$SLURM_TMPDIR"); fi
if [ -n "${HALOC_ENV_FILE:-}" ]; then args+=(--env-file "$HALOC_ENV_FILE"); fi
# --cleanenv drops the caller's environment. These are the variables Halo, the kit and the launchers read. Each goes
# in as APPTAINERENV_<name>: --env splits a value at its commas, and SLURM_EXPORT_ENV holds some.
for name in $(compgen -e | grep -E '^(CUDA_VISIBLE_DEVICES|HF_HUB_OFFLINE|HF_DATASETS_OFFLINE|TRANSFORMERS_OFFLINE|REF_[A-Z0-9_]+|HALO_[A-Z0-9_]+|DIST_[A-Z0-9_]+|NVLINK_[A-Z0-9_]+|NCCL_[A-Z0-9_]+|SLURM_[A-Z0-9_]+)$'); do
    case "$name" in HALO_DATA_ROOT) continue ;; esac
    export "APPTAINERENV_$name=${!name}"
done
exec apptainer exec "${args[@]}" "$SIF" "$@"
