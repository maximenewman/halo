"""Run the KernelBook probe on Modal H100s, one container per shard, network blocked (the rows are third-party code).

    modal run skills/assay/modal/kernelbook_probe_run.py --selected /tmp/kb/selected.jsonl --out /tmp/kb/probes.jsonl \
        [--l2 200] [--shard-rows 60]

Takes every L1 row and a seeded sample of `--l2` L2 rows from the `select` output. Each shard writes its records to
the `halo-runs` volume under `kernelbook/<run>/` itself, so a detached run survives losing its client; the merged
records are written to `--out` when the client is still attached."""

import json
import random
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

import modal

ASSAY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASSAY_ROOT))

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"TRITON_CACHE_DIR": "/tmp/triton"})
    .add_local_python_source("assay", "kernelrt")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App(f"assay-kernelbook-probe-{uuid.uuid4().hex[:8]}")


@app.function(image=image, gpu="H100", timeout=3 * 3600, block_network=True, volumes={"/mnt/halo": volume})
def probe_shard(run: str, index: int, rows: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as work:
        shard, out = Path(work) / "rows.jsonl", Path(work) / "probes.jsonl"
        shard.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "assay.kernel.kernelbook_probe", str(shard), str(out)], check=True)
        text = out.read_text(encoding="utf-8")
    target = Path("/mnt/halo/kernelbook") / run / f"shard-{index:03d}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    volume.commit()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@app.local_entrypoint()
def main(selected: str, out: str, l2: int = 200, shard_rows: int = 60, seed: int = 0) -> None:
    rows = [json.loads(line) for line in Path(selected).read_text(encoding="utf-8").splitlines() if line.strip()]
    l1_rows = [r for r in rows if r["level"] == "L1"]
    l2_rows = [r for r in rows if r["level"] == "L2"]
    chosen = l1_rows + random.Random(seed).sample(l2_rows, min(l2, len(l2_rows)))
    shards = [chosen[i : i + shard_rows] for i in range(0, len(chosen), shard_rows)]
    run = f"probes-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"probing {len(chosen)} rows ({len(l1_rows)} L1) in {len(shards)} shards to kernelbook/{run}/")
    results = [probe for shard in probe_shard.map([run] * len(shards), range(len(shards)), shards) for probe in shard]
    Path(out).write_text("".join(json.dumps(p) + "\n" for p in results), encoding="utf-8")
    print(json.dumps(Counter("ok" if p["ok"] else p["reason"].split(" ")[0] for p in results)))
