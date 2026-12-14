#!/bin/bash
# halo_exec.sh for a GPU host with Docker and no Apptainer, such as a Brev instance: runs one command in a Halo image
# with the same mounts and variables, as the calling user. kernel_env_eval.sbatch takes it as HALOC_EXEC.
#   halo_exec_docker.sh <command> [args...]
# HALOC_SIF names the image here (default public.ecr.aws/whitecircle/halo:hopper-1.3.0). CUDA_VISIBLE_DEVICES picks
# the GPUs the container gets, numbered from 0 inside it. The other settings are halo_exec.sh's.
set -euo pipefail
ROOT=${HALOC_ROOT:-$SCRATCH/halo-competition}
IMAGE=${HALOC_SIF:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
CHECKOUT=${HALOC_CHECKOUT:-$ROOT/src}
DATA=${HALOC_DATA:-$ROOT/data}
HOME_DIR=${HALOC_HOME:-$ROOT/home}
# TMPDIR stays short: a multiprocessing socket path under it is capped at 108 bytes.
TMP=${SLURM_TMPDIR:-/tmp/$USER}/ht
mkdir -p "$DATA/hf/datasets" "$HOME_DIR" "$TMP"

args=(--rm --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size 64g --entrypoint ""
      --user "$(id -u):$(id -g)" -w /workspace
      -v "$CHECKOUT:/workspace" -v "$ROOT:$ROOT" -v "$DATA:$DATA" -v "$TMP:$TMP"
      -e "HOME=$HOME_DIR" -e "USER=$(id -un)" -e "HF_HOME=$DATA/hf" -e "HF_DATASETS_CACHE=$DATA/hf/datasets"
      -e "TMPDIR=$TMP" -e "HALO_DATA_ROOT=$DATA" -e PYTHONPATH=/workspace -e PYTHONNOUSERSITE=1
      -e CUDA_DEVICE_MAX_CONNECTIONS=1)
if command -v nvidia-smi >/dev/null 2>&1; then args+=(--gpus "\"device=${CUDA_VISIBLE_DEVICES:-all}\""); fi
if [ -n "${SLURM_TMPDIR:-}" ]; then args+=(-v "$SLURM_TMPDIR:$SLURM_TMPDIR"); fi
if [ -n "${HALOC_ENV_FILE:-}" ]; then args+=(--env-file "$HALOC_ENV_FILE"); fi
# The variables Halo, the kit and the launchers read, as halo_exec.sh passes them; `-e NAME` copies the value whole.
for name in $(compgen -e | grep -E '^(HF_HUB_OFFLINE|HF_DATASETS_OFFLINE|TRANSFORMERS_OFFLINE|REF_[A-Z0-9_]+|HALO_[A-Z0-9_]+|DIST_[A-Z0-9_]+|NVLINK_[A-Z0-9_]+|NCCL_[A-Z0-9_]+|SLURM_[A-Z0-9_]+)$'); do
    case "$name" in HALO_DATA_ROOT) continue ;; esac
    args+=(-e "$name")
done
exec docker run "${args[@]}" "$IMAGE" "$@"
