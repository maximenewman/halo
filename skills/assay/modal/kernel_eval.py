"""kernel_env_eval.sbatch on Modal: vLLM serves the model in its own image on one H100, and a Halo-image H100 runs the
kernel grader and the KernelEnvironment eval against it, through a Modal tunnel guarded by a per-launch API key. The
code is a `git archive` of one commit, as for kernel_sft.py, holding the paths the eval reads:

    git archive <commit> halo scripts jinja-templates pyproject.toml skills/assay skills/agora/cluster docker/vllm \\
        skills/agora/results/hill-climb-28780657/tasks.jsonl | tar -x -C <dir> && echo <commit> > <dir>/COMMIT
    KERNEL_SFT_CODE=<dir> modal run --detach skills/assay/modal/kernel_eval.py --model /mnt/halo/models/sft-r3 --name r3

`--model` is a path on the `halo-runs` volume. The results land in /mnt/halo/runs/eval-<name>/ as the cluster job
writes them: env.txt, rows.log, system.txt, eval.log, results.json, trajectories.jsonl, summary.txt."""

import contextlib
import hashlib
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CODE_DIR = os.environ.get("KERNEL_SFT_CODE", "/nonexistent")
TASKS = "/code/skills/agora/results/hill-climb-28780657/tasks.jsonl"
SERVER_START_SECONDS = 1800
# Modal restarts a preempted function with the same input, so the driver and the server can each run twice.
RESTARTED = "restarted after a preemption"
LAUNCH_ATTEMPTS = 2

halo_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/code", "PYTHONNOUSERSITE": "1", "TRITON_CACHE_DIR": "/tmp/triton", "WANDB_MODE": "disabled",
          "HF_HUB_OFFLINE": "1"})
    .add_local_dir(CODE_DIR, "/code")
)
vllm_image = (
    # Modal runs on an interpreter of its own: vLLM is only ever started as a subprocess.
    modal.Image.from_registry(VLLM_IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    .pip_install("modal==1.7.0")
    .env({"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(CODE_DIR, "/code")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("kernel-eval")


def _wait_healthy(url: str, process: subprocess.Popen, log: Path, headers: dict | None = None) -> None:
    deadline = time.time() + SERVER_START_SECONDS
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode}:\n{log.read_text()[-4000:]}")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise RuntimeError(f"{url} not healthy after {SERVER_START_SECONDS} s:\n{log.read_text()[-4000:]}")


@app.function(image=vllm_image, gpu="H100", cpu=8.0, memory=65536, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def serve(model: str, key: str, state: modal.Dict) -> None:
    """Serves `model` as the cluster job does, publishes the tunnel's URL in `state`, and runs until `state` says done."""
    if "url" in state:  # the driver still holds the first tunnel's URL
        state["server_restarted"] = True
    log = Path("/tmp/vllm.log")
    with open(log, "w") as log_out:
        server = subprocess.Popen(
            ["vllm", "serve", model, "--served-model-name", "gpt-oss-20b", "--port", "8000", "--api-key", key,
             "--moe-backend", "triton", "--max-model-len", "131072", "--gpu-memory-utilization", "0.88",
             "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
             "--tool-call-parser", "gpt_oss_text",
             "--reasoning-parser-plugin", "/code/docker/vllm/plugins/gpt_oss_reasoning_parser.py",
             "--reasoning-parser", "openai_gptoss",
             "--chat-template", "/code/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"],
            stdout=log_out, stderr=subprocess.STDOUT,
        )
        try:
            _wait_healthy("http://127.0.0.1:8000/health", server, log)
            with modal.forward(8000) as tunnel:
                state["url"] = tunnel.url
                while not state.get("done", False):
                    if server.poll() is not None:
                        state["error"] = log.read_text()[-4000:]
                        return
                    time.sleep(10)
        finally:
            state["vllm_log"] = log.read_text()[-20000:]
            server.terminate()


@contextlib.contextmanager
def _local_grader(work: Path, out: Path):
    """The kernel grader on this container's GPU, as the cluster job runs it, on the second half of the cores."""
    cores = sorted(os.sched_getaffinity(0))
    log = work / "grader.log"
    with open(log, "w") as log_out:
        grader = subprocess.Popen(
            ["python", "-m", "assay.kernel.server", "--port", "8765",
             "--cpus", ",".join(map(str, cores[len(cores) // 2:]))],
            cwd="/code/skills/assay", stdout=log_out, stderr=subprocess.STDOUT,
        )
        try:
            _wait_healthy("http://127.0.0.1:8765/health", grader, log)
            yield ["--grader-url", "http://127.0.0.1:8765"]
        finally:
            grader.terminate()
            (out / "grader.log").write_text(log.read_text()[-200000:])


def _run_eval(name: str, model: str, key: str, state: modal.Dict, tasks: str, grader: str, samples: int, effort: str,
              arm: str, timing: str, max_tokens: int, workers: int, drop_prefix: str, keep_reasoning: bool,
              fallback: bool) -> str:
    """The cluster job's eval against the served model, grading on this container's GPU (`local`) or through the
    deployed assay-kernel-grader apps (`modal`); returns the summary. Sets `state["done"]` on every exit so the server
    stops."""
    work, out = Path("/tmp/eval"), Path(f"/mnt/halo/runs/eval-{name}")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    driver = ["python", "skills/agora/cluster/kernel_env_eval.py"]
    try:
        if state.get("driver_started", False):  # the first run's exit told the server to stop
            raise RuntimeError(f"the driver was {RESTARTED}")
        state["driver_started"] = True
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                             capture_output=True, text=True).stdout if grader == "local" else "no GPU on the driver\n"
        tasks_sha = hashlib.sha256(Path(tasks).read_bytes()).hexdigest()[:16]
        (out / "env.txt").write_text(
            f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\ncode {Path('/code/COMMIT').read_text().strip()}\n"
            f"carry none template /code/jinja-templates/gpt-oss/gpt-oss-harmony.jinja model {model} "
            f"tasks {tasks} (sha256 {tasks_sha}) grader {grader} arm {arm} timing {timing} effort {effort} "
            f"samples {samples} max_tokens {max_tokens} workers {workers} drop_prefix {drop_prefix!r} "
            f"keep_reasoning {keep_reasoning} fallback {fallback}\n"
            f"modal: vLLM on its own H100 behind a tunnel, the driver here\n{gpu}"
        )
        rows = subprocess.run([*driver, "rows", tasks, str(work / "rows.jsonl"), "--arm", arm,
                               "--drop-prefix", drop_prefix], cwd="/code",
                              capture_output=True, text=True, check=True)
        (out / "rows.log").write_text(rows.stdout + rows.stderr)
        (out / "system.txt").write_text((work / "rows.jsonl.system.txt").read_text())
        graders = _local_grader(work, out) if grader == "local" else contextlib.nullcontext(["--grader-backend", "modal"])
        with graders as grader_args:
            deadline = time.time() + SERVER_START_SECONDS
            while "url" not in state:
                if "error" in state or time.time() > deadline:
                    raise RuntimeError(f"vLLM did not come up: {state.get('error', 'timed out')}")
                time.sleep(10)
            url = state["url"]
            sys.stdout.write(f"servers up {time.strftime('%H:%M:%S')}\n")
            with open(out / "eval.log", "w") as log:
                code = subprocess.run(
                    [*driver, "run", str(work / "rows.jsonl"), "--arm", arm, "--timing", timing, "--effort", effort,
                     "--carry", "none", *grader_args, *(["--keep-reasoning"] if keep_reasoning else []),
                     *(["--fallback-submit"] if fallback else []), "--",
                     "--base_url", f"{url}/v1", "--api_key", key, "--model", "gpt-oss-20b", "--num_examples", "0",
                     "--num_samples", str(samples), "--temperature", "1.0", "--top_p", "1.0",
                     "--max_tokens", str(max_tokens), "--max_workers", str(workers), "--request_timeout", "3600",
                     "--output_path", str(out / "results.json"),
                     "--save_trajectories", str(out / "trajectories.jsonl")],
                    cwd="/code", stdout=log, stderr=subprocess.STDOUT,
                ).returncode
        if state.get("server_restarted", False):
            raise RuntimeError(f"the server was {RESTARTED}, behind a new tunnel the driver never reached")
        if code != 0:
            raise RuntimeError(f"eval exited {code}:\n{(out / 'eval.log').read_text()[-4000:]}")
        summary = subprocess.run([*driver, "summary", str(out / "trajectories.jsonl")], cwd="/code",
                                 capture_output=True, text=True, check=True).stdout
        (out / "summary.txt").write_text(summary)
        return summary
    finally:
        state["done"] = True
        time.sleep(15)
        (out / "vllm.log").write_text(state.get("vllm_log", ""))
        volume.commit()


@app.function(image=halo_image, gpu="H100", cpu=16.0, memory=131072, volumes={"/mnt/halo": volume},
              timeout=4 * 3600)
def evaluate(*args) -> str:
    return _run_eval(*args)


@app.function(image=halo_image, cpu=8.0, memory=32768, volumes={"/mnt/halo": volume}, timeout=4 * 3600,
              nonpreemptible=True)
def evaluate_on_modal_grader(*args) -> str:
    return _run_eval(*args)


@app.local_entrypoint()
def main(model: str, name: str, tasks: str = TASKS, grader: str = "local", samples: int = 16, effort: str = "medium",
         arm: str = "timing", timing: str = "train", max_tokens: int = 30000, workers: int = 16,
         drop_prefix: str = "kb-", keep_reasoning: bool = False, fallback: bool = False) -> None:
    """`--tasks` is a path in the container (/code/... or /mnt/halo/...); `--grader modal` grades through the deployed
    assay-kernel-grader apps, as a task on the vLLM grader image needs. `--drop-prefix ""` keeps KernelBook tasks.
    `--fallback` grades an episode that ends without a submit on its last kernel that passed test."""
    if grader not in ("local", "modal"):
        raise SystemExit(f"--grader must be local or modal, got {grader!r}")
    runner = evaluate if grader == "local" else evaluate_on_modal_grader
    for attempt in range(1, LAUNCH_ATTEMPTS + 1):
        key = secrets.token_urlsafe(24)
        with modal.Dict.ephemeral() as state:
            server = serve.spawn(model, key, state)
            try:
                sys.stdout.write(runner.remote(name, model, key, state, tasks, grader, samples, effort, arm, timing,
                                               max_tokens, workers, drop_prefix, keep_reasoning, fallback))
                return
            except RuntimeError as error:
                if RESTARTED not in str(error) or attempt == LAUNCH_ATTEMPTS:
                    raise
                sys.stdout.write(f"{error}: launching again with a fresh server and driver\n")
            finally:
                server.cancel()
