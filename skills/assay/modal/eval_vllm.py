"""Evaluate a model on an Assay task, served by Halo's vLLM image on Modal.

    modal run skills/assay/modal/eval_vllm.py --task skills/assay/tasks/page_records.py \
        --task-args 'heldout=<file>,checkout=<dir>' --model openai/gpt-oss-20b --family gpt-oss \
        --reasoning low --limit 8 --gpu H100 --out <dir>

The container serves the model and returns raw answers; items, scoring and the record are built on this machine
with the Assay core, so the task's scorer never has to exist in the image. The record and every answer land in
`--out`. A `--seeds` list runs the same items under each seed, one record per seed; it needs `--temperature` above 0.

`--model` takes a Hub id, whose weights a CPU container caches on the volume first, or an absolute path on the
`halo-runs` volume as the container mounts it (`/mnt/halo/...`), such as a merged fine-tune, which is served as is.

Launch with `modal run --detach` for anything longer than a smoke run: the container keeps going when this
machine's client disconnects, and writes each seed's answers to the `halo-runs` volume under
`evals/<out dir name>/<config hash>/`. Then run the same command with `--rescore` to build the records from the
volume without generating again."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ASSAY_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ASSAY_ROOT.parent.parent
sys.path.insert(0, str(ASSAY_ROOT))

from assay import HARNESS_VERSION  # noqa: E402
from assay.adapters.vllm import get_family  # noqa: E402
from assay.canonical import Experiment  # noqa: E402
from assay.evaluate import Response, evaluate, load_task, parse_seeds, select_items, task_data_sha  # noqa: E402
from assay.provenance import git_provenance  # noqa: E402
from assay.record import save_record  # noqa: E402

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
SERVER_START_SECONDS = 1800

image = (
    # Modal runs on an interpreter of its own: the image's Python lacks Modal's runtime packages, and vLLM is
    # only ever started as a subprocess.
    modal.Image.from_registry(IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    # The added interpreter starts empty; Modal's runtime needs its own client's dependencies there.
    .pip_install("modal==1.7.0")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"})
    .add_local_dir(REPO_ROOT / "jinja-templates", "/jinja-templates")
    .add_local_python_source("assay")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# A name per launch, so one launch exiting never stops another running beside it.
app = modal.App(f"assay-eval-{uuid.uuid4().hex[:8]}")


def _wait_for_server(server: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + SERVER_START_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}:\n{log_path.read_text()[-4000:]}")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(5)
    raise RuntimeError(f"vLLM was not healthy after {SERVER_START_SECONDS} s:\n{log_path.read_text()[-4000:]}")


def _ask(request: dict) -> dict:
    body = json.dumps(request["body"]).encode()
    started = time.monotonic()
    try:
        http = urllib.request.Request(
            f"http://localhost:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(http, timeout=1800) as reply:
            data = json.loads(reply.read())
        choice = data["choices"][0]
        message = choice["message"]
        return {
            "id": request["id"],
            "content": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason") or "",
            "completion_tokens": data.get("usage", {}).get("completion_tokens", 0),
            "seconds": time.monotonic() - started,
        }
    except Exception as error:  # every failure is a per-item result, never a lost run
        detail = error.read().decode()[:500] if isinstance(error, urllib.error.HTTPError) else ""
        return {"id": request["id"], "error": f"{type(error).__name__}: {error} {detail}".strip()}


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def generate(model: str, server_args: list[str], requests: list[dict], concurrency: int, result_path: str) -> dict:
    """Serves `model` and answers every request. The result, or the server log of a failed start, is written to the
    volume at `result_path` before returning, so a launch whose client disconnects can be scored later."""
    log_path = Path("/tmp/vllm.log")
    target = Path("/mnt/halo") / result_path
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", model, "--port", str(PORT), "--served-model-name", "policy", *server_args],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for_server(server, log_path)
        ready = time.monotonic()
        with ThreadPoolExecutor(concurrency) as pool:
            answers = list(pool.map(_ask, requests))
        done = time.monotonic()
    except Exception:
        target.with_suffix(".server.log").write_text(log_path.read_text(), encoding="utf-8")
        volume.commit()
        raise
    finally:
        server.terminate()
        server.wait(timeout=60)
    result = {
        "answers": answers,
        "server_log_tail": log_path.read_text()[-6000:],
        "startup_seconds": ready - started,
        "generation_seconds": done - ready,
        "wall_seconds": done - started,
    }
    target.write_text(json.dumps(result), encoding="utf-8")
    volume.commit()
    return result


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def prefetch(model: str) -> str:
    """Downloads the model's weights into the volume's Hub cache on a CPU container, so no GPU waits on a download.
    A model already cached costs one quick check."""
    done = subprocess.run(
        ["hf", "download", model, "--quiet"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "HF_XET_HIGH_PERFORMANCE": "1"},
    )
    if done.returncode:
        raise RuntimeError(f"downloading {model} failed:\n{done.stderr[-4000:]}")
    volume.commit()
    return done.stdout.strip()


def _requests(items: list[dict], template_kwargs: dict, temperature: float, max_tokens: int, seed: int) -> list:
    return [
        {
            "id": item["id"],
            "body": {
                "model": "policy",
                "messages": item["messages"],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
                "chat_template_kwargs": template_kwargs,
            },
        }
        for item in items
    ]


@app.local_entrypoint()
def main(
    task: str,
    model: str,
    family: str,
    out: str,
    task_args: str = "",
    reasoning: str = "low",
    limit: int = 0,
    seeds: str = "0",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_model_len: int = 32768,
    gpu: str = "H100",
    concurrency: int = 16,
    selection_seed: int = 0,
    rescore: bool = False,
) -> None:
    profile = get_family(family)
    seed_list = parse_seeds(seeds, temperature)
    template_kwargs = profile.template_kwargs(reasoning)
    arguments = dict(pair.split("=", 1) for pair in task_args.split(",") if pair)
    module = load_task(Path(task))
    items = select_items(module.items(**arguments), limit, selection_seed)
    server_args = [*profile.server_args, "--max-model-len", str(max_model_len)]
    experiment = Experiment(
        base_model=model,
        data_sha=task_data_sha(module, arguments),
        config={
            "kind": "eval",
            "family": family,
            "server_args": server_args,
            "template_kwargs": template_kwargs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "items": len(items),
            "selection_seed": selection_seed,
        },
        eval_split_id=f"{module.NAME}",
    )
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    source = git_provenance(REPO_ROOT, ASSAY_ROOT)
    if source["git_dirty"]:
        sys.stdout.write(
            f"the checkout differs from {source['git_commit'][:9]} ({', '.join(source['dirty_paths'][:5])}): "
            "records will be review, not clean; commit first for a clean record\n"
        )
    generator = generate.with_options(gpu=gpu)
    # An absolute path names a model already on the volume (a merged fine-tune): there is nothing to download.
    if not rescore and not model.startswith("/"):
        started = time.monotonic()
        prefetch.remote(model)
        sys.stdout.write(f"weights cached in {time.monotonic() - started:.0f} s\n")
    for seed in seed_list:
        result_path = f"evals/{target.name}/{experiment.config_hash}/seed-{seed}.json"
        if rescore:
            result = json.loads(b"".join(volume.read_file(result_path)))
        else:
            requests = _requests(items, template_kwargs, temperature, max_tokens, seed)
            result = generator.remote(model, server_args, requests, concurrency, result_path)
        responses = [Response(**{k: v for k, v in a.items() if k != "seconds"}) for a in result["answers"]]
        evaluation = evaluate(
            module,
            items,
            responses,
            experiment=experiment,
            seed=seed,
            provenance={
                **source,
                "image": IMAGE_TAG,
                "task": str(Path(task)),
                "task_args": arguments,
                "launch": " ".join(sys.argv),
            },
            cost={
                "gpu": gpu,
                "wall_seconds": round(result["wall_seconds"], 1),
                "startup_seconds": round(result["startup_seconds"], 1),
                "generation_seconds": round(result["generation_seconds"], 1),
                "harness_version": HARNESS_VERSION,
            },
        )
        save_record(evaluation.record, target / f"record-seed-{seed}.json")
        with open(target / f"answers-seed-{seed}.jsonl", "w", encoding="utf-8") as fh:
            for row in evaluation.scored:
                fh.write(json.dumps(row, default=str) + "\n")
        (target / "server-log-tail.txt").write_text(result["server_log_tail"], encoding="utf-8")
        record = evaluation.record
        primary = record.metrics[0] if record.metrics else None
        sys.stdout.write(
            f"seed {seed}: {record.verdict.label}; "
            + (f"{primary.name}={primary.value:.3f} over {primary.n_reached}/{primary.n}; " if primary else "")
            + f"parse rate {record.diagnostics['parse_rate']}; finish {record.diagnostics['finish_reasons']}; "
            + f"startup {result['startup_seconds']:.0f} s, generation {result['generation_seconds']:.0f} s\n"
        )
        for reason in record.diagnostics["reasons"]:
            sys.stdout.write(f"  {reason}\n")
    sys.stdout.write(f"config {experiment.config_hash}; records in {target}\n")
