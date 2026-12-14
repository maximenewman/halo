"""R6's accumulation size, chosen before training (Astra's rule): the trainer's own row rendering, degenerate-group
drop and seeded shuffle (MultiGroupSampler) over the rows, then for each size the optimizer steps' weighted completion
tokens, each token weighted 1/group size as the dapo normalizer weights it, and the last step's fill. The pick is the
size closest to the target whose last step is full or at least 75% full. Runs in the Halo image from the training
checkout:

    python step_plan.py <rows.jsonl> <model dir> <chat template> [--seed 0] [--sizes 28 36] [--target 32]

A completion's count is its tokenized length under the recipe's caps; on R5's rows the per-step sums at size 32 come
out one token per completion above the trainer's logged count of unmasked output tokens, which drops the first. Every
prompt and completion is also measured before the caps: one over its cap, which the trainer would cut, or an empty
completion exits 1 (Astra's check that every row trains whole), as do rows left empty."""

import argparse
import json
import sys
from pathlib import Path

from scripts.training.grpo.offline import render_offline_grpo_row
from transformers import AutoTokenizer

from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler

PROMPT_CAP, COMPLETION_CAP = 8192, 30000
MIN_FILL = 0.75


def _completions(rows: str, model: str, template: str) -> tuple[list[tuple[int, int, int]], list[int], list[int]]:
    """(group, tokens, group size) per completion in the trainer's flat order, degenerate groups dropped as
    drop_degenerate_groups drops them; and every kept prompt's and completion's length before any cap."""
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.chat_template = Path(template).read_text(encoding="utf-8")
    out, prompts, lengths = [], [], []
    with open(rows, encoding="utf-8") as lines:
        for group, row in enumerate(map(json.loads, lines)):
            rewards = row["rewards"]
            if len(rewards) < 2 or max(rewards) == min(rewards):
                continue
            rendered = render_offline_grpo_row(row, tokenizer, "tools", "reasoning_effort")
            prompt, completions = tokenize_prompt_completions(
                rendered["prompt"],
                rendered["completions"],
                tokenizer,
                max_prompt_length=None,
                max_completion_length=None,
                truncation_mode="keep_end",
                joint_boundary=False,
                eos_token_ids=frozenset(),
            )
            out += [(group, min(len(ids), COMPLETION_CAP), len(rewards)) for ids in completions]
            prompts.append(len(prompt))
            lengths += [len(ids) for ids in completions]
    return out, prompts, lengths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rows")
    parser.add_argument("model")
    parser.add_argument("template")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sizes", type=int, nargs=2, default=(28, 36))
    parser.add_argument("--target", type=int, default=32)
    args = parser.parse_args()
    completions, prompts, lengths = _completions(args.rows, args.model, args.template)
    if not completions:
        raise SystemExit("no completion to train: the rows are empty once degenerate groups are dropped")
    cut = (sum(n > PROMPT_CAP for n in prompts), sum(n > COMPLETION_CAP for n in lengths))
    empty = sum(n == 0 for n in lengths)
    sampler = MultiGroupSampler([c[0] for c in completions], rank=0, world_size=1, shuffle=True, seed=args.seed)
    order = list(iter(sampler))
    write = sys.stdout.write
    write(f"{len(completions)} completions in {len({c[0] for c in completions})} groups, seed {args.seed}\n")
    write(
        f"tokens: prompts up to {max(prompts)} (cap {PROMPT_CAP}, {cut[0]} over), completions up to {max(lengths)} "
        f"(cap {COMPLETION_CAP}, {cut[1]} over), {empty} empty\n"
    )
    write("size  steps  last step  fill   weighted tokens per step: min / max      tokens per step: min / max\n")
    plans = {}
    for size in range(args.sizes[0], args.sizes[1] + 1):
        steps = [order[i : i + size] for i in range(0, len(order), size)]
        weighted = [sum(completions[k][1] / completions[k][2] for k in step) for step in steps]
        tokens = [sum(completions[k][1] for k in step) for step in steps]
        fill = len(steps[-1]) / size
        plans[size] = (fill, weighted, tokens)
        write(
            f"{size:4d} {len(steps):6d} {len(steps[-1]):10d} {fill:5.2f}   {min(weighted):12.0f} / {max(weighted):<12.0f}"
            f"        {min(tokens):9d} / {max(tokens)}\n"
        )
    eligible = [s for s, (fill, _, _) in plans.items() if fill >= MIN_FILL]
    if not eligible:
        write(f"no size from {args.sizes[0]} to {args.sizes[1]} leaves a last step {MIN_FILL:.0%} full\n")
        return
    # Closest to the target; a tie goes to the fuller last step.
    pick = min(eligible, key=lambda s: (abs(s - args.target), -plans[s][0]))
    fill, weighted, tokens = plans[pick]
    write(
        f"pick {pick}: last step {fill:.0%} full, {len(tokens)} steps; weighted tokens per step "
        f"{[round(w) for w in weighted]}; tokens per step {tokens}\n"
    )
    if any(cut) or empty:
        raise SystemExit(f"incomplete rows: {cut[0]} prompts and {cut[1]} completions over their caps, {empty} empty")


if __name__ == "__main__":
    main()
