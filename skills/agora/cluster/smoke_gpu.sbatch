#!/bin/bash
# Checks that the Halo image sees the GPU through Apptainer on this cluster. Every check runs, pass or fail.
#SBATCH --job-name=halo-smoke
#SBATCH --time=00:25:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
echo "== host =="
hostname; date
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
echo "memlock limit: $(ulimit -l) | stack limit: $(ulimit -s) | cpus: $(nproc) | /dev/shm: $(df -h /dev/shm | tail -1 | awk '{print $2}')"
echo "node-local disk: $(df -h "$SLURM_TMPDIR" | tail -1 | awk '{print $2, "total,", $4, "free"}')"
echo "== internet from this compute node =="
curl -sS -m 15 -o /dev/null -w "huggingface.co: HTTP %{http_code}\n" https://huggingface.co || echo "huggingface.co: unreachable"
echo "== the stack inside the image =="
"$X" python - <<'PY'
import importlib, sys, time
import torch

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda runtime", torch.version.cuda)
print("cuda available:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    print(f"bf16 8192x8192 matmul: {(time.perf_counter() - t) / 20 * 1e3:.2f} ms each, finite: {bool(torch.isfinite(b.float()).all())}")
for name in ("transformers", "trl", "accelerate", "peft", "flash_attn", "flash_attn_interface", "deep_ep", "triton", "halo"):
    try:
        module = importlib.import_module(name)
        print(f"import {name}: ok {getattr(module, '__version__', '')}")
    except Exception as error:  # noqa: BLE001
        print(f"import {name}: FAILED {type(error).__name__}: {error}")
PY
echo "== the reference kit reads its rows from the checkout =="
"$X" python scripts/benchmarks/reference/compare.py list 2>&1 | head -12
echo "== git inside the image sees the checkout =="
"$X" git -C /workspace log --oneline -1
date
echo SMOKE_DONE
