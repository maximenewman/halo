"""Scores the same completion tokens under several weight sets of one gpt-oss model, in fp32 on CPU: the base, the
base plus an adapter's exact fp32 update (the policy as trained, since training adds the adapter beside frozen
weights), and merged checkpoints of that adapter. Prints the RMS per-token log-prob change from the base to the
trained policy, and for each merged checkpoint its RMS gap to the trained policy and the share of the trained change
it keeps, (m . d) / (d . d) over every scored token.

    python merge_logprobs.py score <grpo rows.jsonl> <base> <adapter> --merged r3=<dir> [--merged r3-sr=<dir>] \
        [--form <one weight set>] [--count 16] [--max-tokens 4096] [--out scores.pt]
    python merge_logprobs.py combine <scores.pt> [<scores.pt> ...]

Each chosen row, among those whose rewards differ, gives one completion, alternately its best and worst rewarded. Its
tokens are the rendered prompt and completion cut at --max-tokens, so a long completion is scored on its opening.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import torch
from merge_adapter_sr import adapter_delta
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def _samples(rows_path: Path, tokenizer, count: int, max_tokens: int) -> list[tuple[str, torch.Tensor, int]]:
    """(name, token ids, index of the first completion token) for `count` rows chosen with seed 0."""
    with open(rows_path, encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    random.Random(0).shuffle(rows)
    samples = []
    for row in rows:
        if len(samples) == count:
            break
        rewards = row["rewards"]
        if max(rewards) == min(rewards):  # a flat group, which training drops
            continue
        pick = max if len(samples) % 2 == 0 else min
        index = rewards.index(pick(rewards))
        kwargs = {"tools": row.get("tools"), "reasoning_effort": row.get("reasoning_effort")}
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, **kwargs)
        full = tokenizer.apply_chat_template(row["prompt"] + row["completions"][index], tokenize=False, **kwargs)
        if not full.startswith(prompt):
            raise SystemExit(f"{row['task_id']}: the rendered completion does not extend the rendered prompt")
        start = len(tokenizer(prompt, add_special_tokens=False).input_ids)
        ids = tokenizer(full, add_special_tokens=False).input_ids[:max_tokens]
        if len(ids) - start < 16:
            continue
        samples.append((f"{row['task_id']}#{index} reward {rewards[index]:.3f}", torch.tensor(ids), start))
    return samples


def _load(folder: Path, adapter: Path | None = None) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
    if adapter is None:
        return model
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    expert_scale = config["ep_expert_lora"]["lora_alpha"] / config["ep_expert_lora"]["r"]
    added = 0
    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as lora, torch.no_grad():
        expected = len(list(lora.keys())) // 2  # noqa: SIM118
        for name, param in model.named_parameters():
            if (delta := adapter_delta(lora, name, scale, expert_scale)) is not None:
                param.add_(delta)
                added += 2 if name.endswith("gate_up_proj") else 1
    if added != expected:
        raise SystemExit(f"added {added} adapted projections, the adapter holds {expected}")
    return model


@torch.no_grad()
def _score(model: torch.nn.Module, ids: torch.Tensor, start: int) -> torch.Tensor:
    """Log-probabilities of ids[start:], each given every token before it."""
    logits = model(input_ids=ids[None], logits_to_keep=len(ids) - start + 1).logits[0, :-1]
    return torch.log_softmax(logits.float(), dim=-1).gather(-1, ids[start:, None])[:, 0]


def _report(names: list[str], scores: dict[str, list[torch.Tensor]]) -> None:
    flat = {form: torch.cat(rows) for form, rows in scores.items()}
    merged = [form for form in scores if form not in ("base", "trained")]
    d = flat["trained"] - flat["base"]
    print(f"trained vs base: RMS change {d.square().mean().sqrt():.5f}, mean change {d.mean():+.5f} (nats per token)")
    for form in merged:
        m = flat[form] - flat["base"]
        md, mm, dd = float(m @ d), float(m @ m), float(d @ d)
        print(f"{form}: RMS gap to trained {(flat[form] - flat['trained']).square().mean().sqrt():.5f}, "
              f"RMS change from base {m.square().mean().sqrt():.5f}, kept along the trained change "
              f"{md / dd:.3f}, correlation {md / math.sqrt(mm * dd):.3f}")
    for i, name in enumerate(names):
        print(f"  {name}: mean change trained {float((scores['trained'][i] - scores['base'][i]).mean()):+.4f}  "
              + "  ".join(f"{f} {float((scores[f][i] - scores['base'][i]).mean()):+.4f}" for f in merged))


def score(args: argparse.Namespace) -> None:
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    samples = _samples(args.rows, AutoTokenizer.from_pretrained(args.base), args.count, args.max_tokens)
    print(f"{len(samples)} completions, {sum(len(i) - s for _, i, s in samples)} scored tokens", flush=True)
    forms = {"base": (args.base, None), "trained": (args.base, args.adapter)}
    forms |= {spec.split("=", 1)[0]: (Path(spec.split("=", 1)[1]), None) for spec in args.merged}
    if unknown := set(args.form or ()) - forms.keys():
        raise SystemExit(f"no weight set named {sorted(unknown)}")
    scores = {}
    for form, (folder, adapter) in forms.items():
        if args.form and form not in args.form:
            continue
        model = _load(folder, adapter)
        scores[form] = [_score(model, ids, start) for _, ids, start in samples]
        del model
        print(f"{form} scored", flush=True)
    names = [name for name, _, _ in samples]
    if args.out:
        torch.save({"samples": names, "scores": scores}, args.out)
    if {"base", "trained"} <= scores.keys():
        _report(names, scores)


def combine(args: argparse.Namespace) -> None:
    names, scores = None, {}
    for path in args.files:
        saved = torch.load(path)
        if names is not None and saved["samples"] != names:
            raise SystemExit(f"{path} scored other completions")
        names = saved["samples"]
        scores |= saved["scores"]
    _report(names, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("score", help="score the weight sets; --form picks some, each job saving its own --out")
    run.add_argument("rows", type=Path)
    run.add_argument("base", type=Path)
    run.add_argument("adapter", type=Path)
    run.add_argument("--merged", action="append", default=[], help="name=folder of a merged checkpoint")
    run.add_argument("--form", action="append", help="score only this weight set: base, trained or a --merged name")
    run.add_argument("--count", type=int, default=16, help="completions to score")
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--out", type=Path)
    run.set_defaults(handler=score)
    join = commands.add_parser("combine", help="report over the --out files of separate score jobs")
    join.add_argument("files", type=Path, nargs="+")
    join.set_defaults(handler=combine)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
