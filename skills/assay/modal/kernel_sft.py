"""SFT of gpt-oss-20b on assembled kernel rows, on one Modal H100: kernel_sft.sbatch's recipe, with the Hub release as
the base (the clusters' bf16 base is that checkpoint merged at learning rate 0); `--method grpo` runs one offline-GRPO
pass over `grpo_rows.py`'s groups instead, from a merged checkpoint on the volume (`--model /mnt/halo/models/...`). The
code is a `git archive` of one commit, overlaid on the Halo image as the clusters mount their checkout:

    git archive <commit> halo scripts jinja-templates pyproject.toml | tar -x -C <dir> && echo <commit> > <dir>/COMMIT
    modal volume put halo-runs <rows.jsonl> /data/sft/<rows.jsonl>
    KERNEL_SFT_CODE=<dir> modal run --detach skills/assay/modal/kernel_sft.py --rows /data/sft/<rows.jsonl> --name r3

Each finished epoch's merged checkpoint is copied to /mnt/halo/models/sft-<name>-checkpoint-<step> as it lands, so a
run the timeout ends keeps its last finished epoch; the last one becomes /mnt/halo/models/sft-<name>. The job's logs
go to /mnt/halo/runs/sft-<name>/."""

import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CODE_DIR = os.environ.get("KERNEL_SFT_CODE", "/nonexistent")
TOKENIZER_FILES = ("tokenizer*", "special_tokens_map.json", "chat_template.jinja")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/code",
            "PYTHONNOUSERSITE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "WANDB_MODE": "disabled",
        }
    )
    .add_local_dir(CODE_DIR, "/code")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("kernel-sft")

RECIPE = """model_name_or_path: {model}
dataset:
- {work}/rows.jsonl
conversation_field: messages
tools_field: tools
reasoning_effort_field: reasoning_effort
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true
train_on_completions_only: true
train_on_last_assistant_only: true
assistant_message_template: "<|start|>assistant"
attn_implementation: flex_attention
reset_sinks: false
moe_balancing: none
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]
merge_expert_lora_on_save: true
per_device_train_batch_size: 1
gradient_accumulation_steps: {accumulate}
num_train_epochs: {epochs}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
lr_scheduler_type: cosine
warmup_steps: 0.05
max_length: {max_length}
output_dir: {work}/run
save_only_model: true
save_strategy: epoch
logging_steps: 1
logging_first_step: true
liger_kernel_config:
  fused_linear_cross_entropy: true
report_to: none
dataloader_num_workers: 1
seed: 0
"""

# One on-policy round: the rows are this model's own attempts, so one pass, a constant rate and no KL.
GRPO_RECIPE = """model_name_or_path: {model}
dataset:
- {work}/rows.jsonl
tools_field: tools
reasoning_effort_field: reasoning_effort
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true
attn_implementation: flex_attention
reset_sinks: false
moe_balancing: none
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]
merge_expert_lora_on_save: true
advantage_method: {advantage}
drop_degenerate_groups: true
loss_type: dapo
policy_gradient_formulation: {pg_formulation}
kl_beta: {kl_beta}
min_log_prob: {min_log_prob}
use_chunked_grpo_logprobs: true
max_prompt_length: 8192
max_completion_length: {max_length}
per_device_train_batch_size: 1
gradient_accumulation_steps: {accumulate}
num_train_epochs: {epochs}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
lr_scheduler_type: constant
warmup_steps: 0
generate_eval_examples: false
eval_strategy: "no"
remove_unused_columns: false
output_dir: {work}/run
save_only_model: true
save_strategy: epoch
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 1
seed: 0
"""
METHODS = {"sft": (RECIPE, "scripts/training/sft.py"), "grpo": (GRPO_RECIPE, "scripts/training/grpo/offline.py")}


def _keep_checkpoints(run: Path, save: str, base: Path, out: Path) -> None:
    """Copies each complete checkpoint (trainer_state.json is written last) to the volume once, with the base's
    tokenizer files where the save left them out and without its resume adapter."""
    for directory in sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        copy = Path(f"{save}-{directory.name}")
        if not (directory / "trainer_state.json").exists() or copy.exists():
            continue
        partial = Path(f"{copy}.partial")
        shutil.copytree(directory, partial, ignore=shutil.ignore_patterns("resume_adapter"))
        for pattern in TOKENIZER_FILES:
            for file in base.glob(pattern):
                if not (partial / file.name).exists():
                    shutil.copy(file, partial)
        partial.rename(copy)
        with open(out / "kept.txt", "a") as log:
            log.write(f"kept {directory.name} as {copy} {time.strftime('%H:%M:%S')}\n")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    ephemeral_disk=512 * 1024,  # the smallest Modal grants; two merged checkpoints take about 82 GB
    timeout=10 * 3600,
)
def train(
    rows: str, name: str, model: str, epochs: int, lr: float, lora_r: int, accumulate: int, max_length: int,
    method: str = "sft", advantage: str = "", kl_beta: float = 0.0, min_log_prob: str = "-3.0",
    pg_formulation: str = "reinforce",
) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415  (present only in the image)

    work, out = Path("/tmp/sft"), Path(f"/mnt/halo/runs/sft-{name}")
    save = f"/mnt/halo/models/sft-{name}"
    if Path(save).exists():
        raise SystemExit(f"{save} exists: pick another --name")
    for path in (work / "tmp", work / "hfds", out, Path("/mnt/halo/models")):
        path.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TMPDIR": str(work / "tmp"), "HF_DATASETS_CACHE": str(work / "hfds"),
           "HALO_DATA_ROOT": str(work)}
    shutil.copy(rows, work / "rows.jsonl")
    data = (work / "rows.jsonl").read_bytes()
    # gpt-oss ships its weights twice more, under original/ and metal/, which training never reads.
    base = Path(model) if model.startswith("/") else Path(snapshot_download(model, ignore_patterns=["original/*",
                                                                                                    "metal/*"]))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout
    (out / "env.txt").write_text(
        f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}\ncode {Path('/code/COMMIT').read_text().strip()}\n"
        f"rows {rows} ({data.count(b'\n')} rows, sha256 {hashlib.sha256(data).hexdigest()[:16]}) base {model} at {base}\n"
        f"method {method} advantage {advantage or '-'} epochs {epochs} lr {lr} r {lora_r} accumulate {accumulate} "
        f"max_length {max_length} kl_beta {kl_beta} min_log_prob {min_log_prob} pg_formulation {pg_formulation}\n{gpu}"
    )
    template, script = METHODS[method]
    recipe = template.format(model=base, work=work, lora_r=lora_r, lora_alpha=2 * lora_r, accumulate=accumulate,
                             epochs=epochs, lr=lr, max_length=max_length, advantage=advantage, kl_beta=kl_beta,
                             min_log_prob=min_log_prob, pg_formulation=pg_formulation)
    (work / "sft.yaml").write_text(recipe)
    (out / "sft.yaml").write_text(recipe)
    volume.commit()

    with open(work / "mem.txt", "w") as memory_out, open(work / "train.log", "w") as log:
        memory = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "1000"],
            stdout=memory_out,
        )
        started = time.time()
        trainer = subprocess.Popen(
            ["torchrun", "--nproc_per_node=1", "--master_port=29511", script, str(work / "sft.yaml")],
            cwd="/code", env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        while trainer.poll() is None:
            time.sleep(60)
            _keep_checkpoints(work / "run", save, base, out)
            shutil.copy(work / "train.log", out / "train.log")
            volume.commit()
        memory.terminate()
    shutil.copy(work / "train.log", out / "train.log")
    with open(work / "mem.txt") as lines:
        peak = max((int(line) for line in lines if line.strip().isdigit()), default=0)
    result = {"exit": trainer.returncode, "seconds": round(time.time() - started), "peak_mib": peak}
    if trainer.returncode == 0:
        _keep_checkpoints(work / "run", save, base, out)
        kept = [p for p in Path("/mnt/halo/models").glob(f"sft-{name}-checkpoint-*") if not p.name.endswith(".partial")]
        kept.sort(key=lambda p: int(p.name.split("-")[-1]))
        if not kept:
            raise SystemExit(f"no checkpoint under {work / 'run'}")
        kept[-1].rename(save)
        result["model"] = save
        result["files"] = sorted(p.name for p in Path(save).iterdir())
    (out / "result.txt").write_text(f"{result}\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(
    rows: str,
    name: str,
    model: str = "openai/gpt-oss-20b",
    epochs: int = 2,
    lr: float = 1.0e-4,
    lora_r: int = 16,
    accumulate: int = 8,
    max_length: int = 32768,
    method: str = "sft",
    advantage: str = "",
    kl_beta: float = 0.0,
    min_log_prob: str = "-3.0",
    pg_formulation: str = "reinforce",
) -> None:
    if method not in METHODS:
        raise SystemExit(f"--method must be one of {', '.join(METHODS)}, got {method!r}")
    if method == "grpo" and not advantage:
        raise SystemExit("--method grpo needs --advantage: the group advantage is a choice each run states")
    if (kl_beta or min_log_prob != "-3.0" or pg_formulation != "reinforce") and method != "grpo":
        raise SystemExit("--kl-beta, --min-log-prob and --pg-formulation apply to --method grpo only")
    if pg_formulation not in ("reinforce", "prob_weighted"):
        raise SystemExit(f"--pg-formulation is reinforce or prob_weighted, got {pg_formulation!r}")
    if min_log_prob != "null" and not float(min_log_prob) < 0:
        raise SystemExit(f"--min-log-prob is a log probability below 0, or null for no floor; got {min_log_prob!r}")
    result = train.remote(f"/mnt/halo{rows}", name, model, epochs, lr, lora_r, accumulate, max_length, method,
                          advantage, kl_beta, min_log_prob, pg_formulation)
    sys.stdout.write(f"{result}\n")
    if result["exit"] != 0:
        raise SystemExit(result["exit"])
