"""Run the kernel grader's GPU worker on a Modal H100, in the Halo hopper image with Helion 1.4.0.

    modal run skills/assay/modal/kernel_gpu.py --command aa [--pairs 200]
    modal run skills/assay/modal/kernel_gpu.py --command controls   # the grader on its known-answer kernels

Helion and filecheck are installed with --no-deps, as the day-0 probe unpacked them, so torch and triton stay the
image's own. The worker's JSON report is printed and kept on the `halo-runs` volume under `kernels/`."""

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

ASSAY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASSAY_ROOT))

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HELION = ("helion==1.4.0", "filecheck==1.0.6")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .run_commands(f"pip install --no-deps {' '.join(HELION)}")
    .env({"TRITON_CACHE_DIR": "/tmp/triton"})
    .add_local_python_source("assay", "kernelrt")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# A name per launch, so one launch exiting never stops another running beside it.
app = modal.App(f"assay-kernel-{uuid.uuid4().hex[:8]}")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def run_worker(args: list[str]) -> dict:
    done = subprocess.run([sys.executable, "-m", "assay.kernel.worker", *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"worker failed:\n{done.stderr[-4000:]}")
    report = json.loads(done.stdout.strip().splitlines()[-1])
    target = Path("/mnt/halo/kernels") / f"{args[0]}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def run_controls() -> dict:
    """Every control kernel through the grader; a control whose status differs from its expected one fails."""
    work = Path("/tmp/controls")
    work.mkdir(exist_ok=True)
    for module, name in (
        ("assay.kernel.seed_tasks", "seed.jsonl"),
        ("assay.kernel.muse_tasks", "muse.jsonl"),
        ("assay.kernel.controls", "requests.jsonl"),
    ):
        subprocess.run([sys.executable, "-m", module, str(work / name)], check=True)
    (work / "tasks.jsonl").write_text((work / "seed.jsonl").read_text() + (work / "muse.jsonl").read_text())
    done = subprocess.run(
        [sys.executable, "-m", "assay.kernel.grader", str(work / "tasks.jsonl"), str(work / "requests.jsonl")],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise RuntimeError(f"grader failed:\n{done.stderr[-6000:]}")
    requests = [json.loads(line) for line in (work / "requests.jsonl").read_text().splitlines()]
    records = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    rows = [
        {
            "control": q["episode"],
            "expect": q["expect"],
            "status": r["status"],
            "ok": q["expect"] == r["status"],
            "reward": r["reward"],
            "timing": r["timing"],
            "shapes": r["shapes"],
            "error": r["error"][-1500:],
            "reason": r["reason"],
            "violations": r["violations"],
        }
        for q, r in zip(requests, records, strict=True)
    ]
    report = {"all_ok": all(row["ok"] for row in rows), "controls": rows}
    target = Path("/mnt/halo/kernels") / f"controls-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


env_test_image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .run_commands(f"pip install --no-deps {' '.join(HELION)}")
    .pip_install("modal==1.7.0", "pytest")
    .add_local_python_source("assay", "kernelrt")
    .add_local_dir(ASSAY_ROOT / "tests", "/root/tests")
)


@app.function(image=env_test_image, timeout=900)
def run_env_tests() -> str:
    """The environment tests inside the Halo image, where `halo` imports."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "/root/tests/test_kernel_environment.py"], capture_output=True, text=True
    )
    return done.stdout[-6000:] + done.stderr[-3000:]


SERVER_CHECK = """
import json, subprocess, sys, time, urllib.request
server = subprocess.Popen(
    [sys.executable, "-m", "assay.kernel.servers", "--gpus", "0", "--cpus", "0-7"],
    stdout=subprocess.PIPE, stderr=open("/tmp/server.err", "w"), text=True,
)
url = server.stdout.readline().strip()
print("launcher url:", url)
from assay.kernel.controls import NVRTC_HEAT
from assay.kernel.domain_tasks import TASKS
from assay.kernel.environment import KernelEnvironment
task = json.dumps({t.task_id: t for t in TASKS}["stencil-heat2d-1step"].to_json())
env = KernelEnvironment(arm="timing", grader_backend="http", grader_urls=[url])
ids, _ = env.reset(["write the heat step"], [{"answer": task}])
call = lambda name: [{"id": "c_" + name, "function": {"name": name, "arguments": json.dumps({"kernel_src": NVRTC_HEAT})}}]
started = time.time()
first = env.step(ids, ["test"], [{"tool_calls": call("test")}])[0]
done = env.step(ids, ["submit"], [{"tool_calls": call("submit")}])[0]
trajectory = env.get_trajectories(ids)[0]
print(json.dumps({"test_done": first.done, "submit_done": done.done, "reward": trajectory.total_reward,
                  "metrics": {k: v for k, v in env.rollout_metrics(trajectory).items() if k.startswith(("outcome", "gaming"))},
                  "seconds": round(time.time() - started, 1)}))
server.kill()
print("SERVER STDERR HEAD:", open("/tmp/server.err").read()[:2500])
"""


@app.function(image=env_test_image, gpu="H100", timeout=1200)
def run_server_check() -> str:
    """A real episode of the RL environment against a local grader server on this GPU, then the environment tests."""
    check = subprocess.run([sys.executable, "-c", SERVER_CHECK], capture_output=True, text=True)
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "/root/tests/test_kernel_environment.py"], capture_output=True, text=True
    )
    return check.stdout[-3000:] + check.stderr[-3000:] + "\n" + tests.stdout[-1500:]


@app.local_entrypoint()
def main(command: str = "aa", pairs: int = 200) -> None:
    if command == "server-check":
        sys.stdout.write(run_server_check.remote() + "\n")
        return
    if command == "env-tests":
        sys.stdout.write(run_env_tests.remote() + "\n")
        return
    report = run_controls.remote() if command == "controls" else run_worker.remote([command, str(pairs)])
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
