"""Offline-GRPO groups from one round of single-turn KernelEnvironment episodes (`kernel_env_eval.py run --arm single`
trajectories saved with --keep-reasoning), for Halo's `grpo/offline.py` under gpt-oss-harmony.jinja with
`tools_field: tools`.

    python grpo_rows.py <trajectories.jsonl> [more ...] --held-out tasks.jsonl [more Task JSONL ...] --out rows.jsonl \
        [--branch]

One row per task: the system prompt and card as `prompt`, each episode's one assistant reply as a completion, and the
episode's reward (KernelEnvironment's objective: 0 without a passing submission, 0.2 to 1.0 with one) as its reward.
Truncated and refused replies stay in at their reward, which is 0. A reply that calls a tool renders as sft_assemble
writes a call turn: its reasoning and visible text join as the analysis in `content`, then the call; a reply without
one keeps its reasoning in `thinking` and its text in `content`. A reply whose call's arguments are not an object of
the tool's declared parameters leaves its group: the served tool parser rewrites such arguments (an unparseable string
becomes `{"_raw": ...}`), so the text would train something the model never wrote. A task in a --held-out file is
refused, since nothing of the held-out set may reach training. With `--branch` the trajectories are branch episodes
(`kernel_env_eval.py rows --branches`): each decision point is a group, its prompt the system prompt, the card and the
history with its calls and tool replies, and the completion the first reply after the history, rewarded with how the
branch ended. Prints the round's statistics as one JSON line on stderr."""

import argparse
import collections
import json
import statistics
import sys

FLAT_SPREAD = 1e-6
PROMPT_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")


def _analysis_text(reasoning: str) -> str:
    """The analysis channel's own text. The served reasoning parser splits the model's output as plain text, with the
    harmony special tokens dropped, so a channel's name survives as a word: the reasoning starts with the channel's
    name, `analysis`, and ends with the next message's role, `assistant`. Trained as text, the two teach the model to
    write channel names where it should emit the tokens, and its tool calls stop parsing."""
    text = reasoning.strip()
    text = text.removeprefix("analysis")
    text = text.removesuffix("assistant")
    return text.strip()


def _fits_tool(message: dict, parameters: dict[str, dict]) -> bool:
    """Whether the reply's call, if any, names a declared tool with arguments inside its schema's properties and holding
    its required ones."""
    calls = message.get("tool_calls") or []
    if not calls:
        return True
    call = calls[0]["function"]
    if call["name"] not in parameters:
        return False
    try:
        arguments = json.loads(call["arguments"])
    except json.JSONDecodeError:
        return False
    schema = parameters[call["name"]]
    return (isinstance(arguments, dict) and set(arguments) <= set(schema.get("properties", {}))
            and set(schema.get("required", [])) <= set(arguments))


def _completion(message: dict, reasoning: str) -> dict:
    reasoning = _analysis_text(reasoning)
    content = (message.get("content") or "").strip()
    calls = message.get("tool_calls") or []
    if not calls:
        return {"role": "assistant", "thinking": reasoning, "content": content}
    call = calls[0]["function"]
    return {"role": "assistant", "content": "\n\n".join(t for t in (reasoning, content) if t),
            "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectories", nargs="+")
    parser.add_argument("--held-out", nargs="+", required=True, help="Task JSONL files whose ids never train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--branch", action="store_true", help="branch episodes: train the first reply after the history")
    args = parser.parse_args()

    held_out = set()
    for path in args.held_out:
        with open(path, encoding="utf-8") as lines:
            held_out |= {json.loads(line)["task_id"] for line in lines if line.strip()}
    groups, meta, efforts = collections.defaultdict(list), None, {}
    stats = collections.Counter()
    for path in args.trajectories:
        with open(path, encoding="utf-8") as lines:
            for line in map(json.loads, lines):
                if line.get("type") == "meta":
                    meta = meta or line
                    parameters = {t["function"]["name"]: t["function"]["parameters"] for t in meta["tools"]}
                    continue
                if meta is None:
                    raise SystemExit(f"{path}: an episode before the meta line, whose tools the calls are checked against")
                task_id = line["id"].split("@")[0]
                if task_id in held_out:
                    raise SystemExit(f"{task_id} is held out: its episodes may not become training rows")
                messages = line["messages"]
                replies = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
                if args.branch:
                    start = int(line["id"].rsplit("@", 1)[1])
                    turn = next(n for n, i in enumerate(replies) if i >= start)
                elif len(replies) != 1:
                    raise SystemExit(f"{line['id']} sample {line['sample_index']}: {len(replies)} assistant replies, "
                                     "want 1 (run the single arm, whose episodes are one turn)")
                else:
                    turn = 0
                reply = messages[replies[turn]]
                kept = line["info"].get("reasoning")
                if kept is None:
                    raise SystemExit(f"{line['id']}: the episode kept no reasoning text: run with --keep-reasoning")
                if not _fits_tool(reply, parameters):
                    stats["off_schema"] += 1
                    continue
                prompt = [{k: m[k] for k in PROMPT_KEYS if m.get(k) is not None} for m in messages[: replies[turn]]]
                groups[line["id"]].append((prompt, _completion(reply, kept[turn]), float(line["reward"])))
                efforts[line["id"]] = line.get("reasoning_effort")
                stats["episodes"] += 1
                stats["truncated"] += bool(line.get("truncated"))
                stats["no_call"] += not reply.get("tool_calls")
                stats["submit_first"] += any(c["function"]["name"] == "submit" for c in reply.get("tool_calls") or [])
                stats["passed"] += float(line["reward"]) > 0
                stats["chars"] += len(kept[turn]) + len(reply.get("content") or "")
    if meta is None:
        raise SystemExit("no meta line: pass eval_env's --save_trajectories output")

    flat, rewards = 0, []
    with open(args.out, "w", encoding="utf-8") as out:
        for task_id, episodes in groups.items():
            prompts = {json.dumps(p) for p, _, _ in episodes}
            if len(prompts) != 1:
                raise SystemExit(f"{task_id}: its episodes were prompted differently")
            group_rewards = [r for _, _, r in episodes]
            flat += max(group_rewards) - min(group_rewards) < FLAT_SPREAD
            rewards += group_rewards
            out.write(json.dumps({"prompt": episodes[0][0], "completions": [[c] for _, c, _ in episodes],
                                  "rewards": group_rewards, "tools": meta["tools"],
                                  "reasoning_effort": efforts[task_id], "task_id": task_id.split("@")[0],
                                  "group": task_id}) + "\n")
    n = stats["episodes"]
    sys.stderr.write(json.dumps({
        "groups": len(groups), "episodes": n, "flat_groups": flat, "mean_reward": round(statistics.fmean(rewards), 4),
        "pass_rate": round(stats["passed"] / n, 4), "truncation_rate": round(stats["truncated"] / n, 4),
        "no_call_rate": round(stats["no_call"] / n, 4), "mean_reply_chars": round(stats["chars"] / n),
        "off_schema_dropped": stats["off_schema"], "submit_first_rate": round(stats["submit_first"] / n, 4),
    }) + "\n")


if __name__ == "__main__":
    main()
