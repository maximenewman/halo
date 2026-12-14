"""The teacher's tool loop: an OpenRouter model calls the deployed grader's `compile`, `test`, `bench` and `submit`
on one task until it submits, runs out of calls or replies three times running without a tool call. Then its fastest
passing kernel is graded as the answer, so an episode's final kernel always matches a passing record. Needs
OPENROUTER_API_KEY in the environment."""

import json
import os
import time
import urllib.request

from assay.kernel.records import model_view

OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOOL_CALLS = 10
MAX_IDLE_REPLIES = 3
OPS = {"compile": "compile", "test": "test", "bench": "bench", "submit": "grade"}
# NativeTool.budget_exhausted_message's default, which KernelEnvironment's budgets answer with.
BUDGET_SPENT = "Not executed: this task's budget for {} is spent."


def build_tools(language: str) -> list[dict]:
    properties = {"kernel_src": {"type": "string", "description": "the whole Python file"}}
    if language == "helion":
        properties["config"] = {
            "type": "object",
            "description": "optional helion.Config fields, overriding the decorator's",
        }
    params = {"type": "object", "properties": properties, "required": ["kernel_src"]}
    return [
        {"type": "function", "function": {"name": name, "description": text, "parameters": params}}
        for name, text in (
            ("compile", "Static checks and compilation only."),
            ("test", "Correctness on the visible shapes."),
            ("bench", "Correctness, then paired timing against the baseline, on the visible shapes."),
            ("submit", "Final answer: graded on hidden shapes. Ends the episode."),
        )
    ]


def chat(messages: list[dict], model: str, tools: list[dict], *, effort: str, provider: str | None) -> dict:
    """One OpenRouter completion. `provider` pins a single upstream with no fallback: providers of one model differ in
    quantization, tool-call handling and how much reasoning they return, so a row set mixing them is not one teacher."""
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "reasoning": {"effort": effort},
        "usage": {"include": True},
        "max_tokens": 16000,
    }
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    request = urllib.request.Request(
        OPENROUTER,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read())
        except Exception:  # noqa: BLE001  (network and rate-limit errors retry with backoff)
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def _submit_best(records: list[dict], task, grader, base: dict) -> dict | None:
    passing = [r for r in records if r["record"].get("status") == "pass" and r["tool"] in ("bench", "test")]
    if not passing:
        return None
    best = max(passing, key=lambda r: (r["record"].get("timing") or {}).get("speedup") or 0.0)
    request = {
        **base,
        "op": "grade",
        "kernel_src": best["kernel_src"],
        "config": best.get("config"),
        "call_index": len(records),
    }
    record = grader.grade.remote(task.to_json(), request)
    records.append({"tool": "auto_submit", "record": record, "kernel_src": best["kernel_src"]})
    return record


def run_episode(
    system: str,
    prompt: str,
    task,
    grader,
    model: str,
    *,
    language: str,
    seed: int,
    tag: str,
    effort: str = "medium",
    provider: str | None = None,
    timing: str = "eval",
    bench_budget: int | None = None,
) -> dict:
    """One episode: the conversation, every grader record, token usage, the reasoning effort and upstream providers
    that served it, the tool schema it was given, and the final `grade` record (None when no kernel passed).
    `timing` is the grader's timing mode, and a `bench` call past `bench_budget` is refused with KernelEnvironment's
    own wording, so an episode can run under the RL environment's rules."""
    tools = build_tools(language)
    base = {"task_id": task.task_id, "language": language, "seed": seed, "episode": tag, "timing": timing}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    records, usage, final = [], {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}, None
    idle, providers = 0, []
    for _ in range(MAX_TOOL_CALLS + 2):
        reply = chat(messages, model, tools, effort=effort, provider=provider)
        providers.append(reply.get("provider"))
        for key in usage:
            usage[key] += (reply.get("usage") or {}).get(key) or 0
        message = reply["choices"][0]["message"]
        messages.append({k: message[k] for k in ("role", "content", "tool_calls", "reasoning") if message.get(k)})
        calls = message.get("tool_calls") or []
        if not calls:
            idle += 1
            if idle >= MAX_IDLE_REPLIES:
                break
            messages.append({"role": "user", "content": "Use the tools: test your kernel, then call `submit`."})
            continue
        idle = 0
        for call in calls:
            name = call["function"]["name"]
            args: dict = {}
            benched = sum(1 for r in records if r["tool"] == "bench")
            if name == "bench" and bench_budget is not None and benched >= bench_budget:
                records.append({"tool": name, "record": {"status": "budget_spent"}})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": BUDGET_SPENT.format(name)})
                continue
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                request = {
                    **base,
                    "op": OPS[name],
                    "kernel_src": args["kernel_src"],
                    "config": args.get("config") or None,
                    "call_index": len(records),
                }
                record = grader.grade.remote(task.to_json(), request)
            except (KeyError, json.JSONDecodeError, TypeError) as error:
                record = {"status": "bad_tool_call", "reason": f"{type(error).__name__}: {error}"}
            except Exception as error:  # noqa: BLE001  (a grader crash is recorded, never fatal to the batch)
                record = {"status": "grader_error", "reason": str(error)[-1500:]}
            records.append(
                {"tool": name, "record": record, "kernel_src": args.get("kernel_src"), "config": args.get("config")}
            )
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": model_view(record)})
            if name == "submit" and "record_id" in record:
                final = record
        if final or len(records) >= MAX_TOOL_CALLS:
            break
        if len(records) >= MAX_TOOL_CALLS - 2:
            messages.append(
                {"role": "user", "content": f"{MAX_TOOL_CALLS - len(records)} tool calls left: submit now."}
            )
    if final is None:
        final = _submit_best(records, task, grader, base)
    return {
        "final": final,
        "records": records,
        "messages": messages,
        "usage": usage,
        "effort": effort,
        "providers": sorted(set(filter(None, providers))),
        "tools": tools,
    }
