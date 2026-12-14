"""The kernel grader as a deployed Modal service: an H100 class that answers one grader request per call, scaled to
zero when idle. Rollout and data loops call it from anywhere with Modal credentials.

    modal app stop -y assay-kernel-grader; modal deploy skills/assay/modal/kernel_grader_service.py
    (stop first: a redeploy leaves warm containers serving the old code)
    modal.Cls.from_name("assay-kernel-grader", "Grader")().grade.remote(task_json, request_json)

`ASSAY_GRADER_IMAGE=vllm` at deploy builds the same grader on the vLLM 0.32 image as `assay-kernel-grader-vllm`, for
tasks whose baseline calls vLLM's own kernels (`extra.grader_image`); stop that app the same way before redeploying."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# `add_local_python_source` finds the package through sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HELION = ("helion==1.4.0", "filecheck==1.0.6")
MODAL_CLIENT = "modal==1.7.0"
MAX_CONTAINERS = 8
GRADER_IMAGE = os.environ.get("ASSAY_GRADER_IMAGE", "")


def build_image() -> modal.Image:
    """The Halo image with Helion, or with ASSAY_GRADER_IMAGE=vllm the vLLM image, whose own Python (torch, vLLM)
    must also run Modal's client: the grader's workers are spawned from that interpreter."""
    if GRADER_IMAGE == "vllm":
        base = (
            modal.Image.from_registry(VLLM_IMAGE_TAG)
            .entrypoint([])
            .run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python", f"python -m pip install {MODAL_CLIENT}")
            .env(
                {
                    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                    "ASSAY_WORKER_PREIMPORT": "vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe,"
                    "vllm.model_executor.layers.fused_moe.oracle.mxfp4",
                }
            )
        )
    elif not GRADER_IMAGE:
        base = (
            modal.Image.from_registry(IMAGE_TAG)
            .entrypoint([])
            .run_commands(f"pip install --no-deps {' '.join(HELION)}")
        )
    else:
        raise ValueError(f"ASSAY_GRADER_IMAGE must be unset or 'vllm', got {GRADER_IMAGE!r}")
    return base.env({"TRITON_CACHE_DIR": "/tmp/triton", "ASSAY_GRADER_IMAGE": GRADER_IMAGE}).add_local_python_source(
        "assay", "kernelrt"
    )


image = build_image()
app = modal.App(f"assay-kernel-grader-{GRADER_IMAGE}" if GRADER_IMAGE else "assay-kernel-grader")


@app.cls(image=image, gpu="H100", timeout=1800, scaledown_window=240, max_containers=MAX_CONTAINERS)
class Grader:
    @modal.enter()
    def warm(self) -> None:
        """Import the grader once and start the pool of pre-spawned workers each call takes its roles from."""
        from assay.kernel import grader, pool  # noqa: PLC0415  (imported in the container only, where torch exists)
        from assay.kernel.records import Request  # noqa: PLC0415
        from assay.kernel.task import Task  # noqa: PLC0415

        self.grader, self.request_cls, self.task_cls = grader, Request, Task
        self.runner = grader.warm_runner(pool.WorkerPool())

    @modal.method()
    def grade(self, task: dict, request: dict) -> dict:
        """One record for one request; the reference and candidate run in fresh pre-spawned workers."""
        record = self.grader.grade(
            self.request_cls.from_json(request), self.task_cls.from_json(task), runner=self.runner
        )
        return record.to_json()

    @modal.method()
    def grade_cold(self, task: dict, request: dict) -> dict:
        """The same record through fresh processes (`assay.kernel.grader` as a script), for comparing the paths."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tasks.jsonl").write_text(json.dumps(task) + "\n")
            Path(tmp, "requests.jsonl").write_text(json.dumps(request) + "\n")
            done = subprocess.run(
                [sys.executable, "-m", "assay.kernel.grader", f"{tmp}/tasks.jsonl", f"{tmp}/requests.jsonl"],
                capture_output=True,
                text=True,
            )
        if done.returncode:
            raise RuntimeError(f"grader failed:\n{done.stderr[-6000:]}")
        return json.loads(done.stdout.strip().splitlines()[-1])
