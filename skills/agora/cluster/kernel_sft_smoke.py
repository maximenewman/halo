"""SFT smoke for gpt-oss-20b kernel rows: stand-in rows of an exact token length, and a vLLM check of the merged model.

    python kernel_sft_smoke.py rows <model> <tasks.jsonl> <replies.jsonl> <out.jsonl> <tokens> <count> [--vary]
    python kernel_sft_smoke.py serve <model> <tasks.jsonl> <replies.jsonl> <out.json>
    python kernel_sft_smoke.py compare <reference.json> <other.json>

`rows` (Halo image) writes `count` conversations: the trial's system primer stand-in, a task card, and one assistant
turn whose `thinking` is cut so the row renders under gpt-oss-harmony to exactly `tokens` tokens (`--vary` spreads the
rows over the last 2,048 tokens below it instead, so every row has another length). The text is gpt-oss-20b's own
trial replies: it measures memory, step time and compiles, not learning. `serve` (vLLM image, one model per process)
scores eight held replies with prompt log-probs and samples one reply; `compare` prints the second model's change in
mean log-prob per reply against the first. A merge that scrambled a layout drops it by nats, not hundredths."""

import json
import sys
from pathlib import Path

HARMONY = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
FINAL = "assistantfinal"
SYSTEM = "You write fast, correct Triton kernels for NVIDIA H100 GPUs. Answer with the complete module in one ```python block."


def _card(task: dict) -> str:
    return (f"Task {task['task_id']}: write a triton kernel `{task['entry']}{task['signature']}` equal to this PyTorch "
            f"reference.\n\n{task['reference_src'].strip()}")


def _split(text: str) -> tuple[str, str]:
    at = text.rfind(FINAL)
    analysis = text[: at] if at >= 0 else text
    return analysis.removeprefix("analysis"), text[at + len(FINAL):] if at >= 0 else ""


def _token_ids(tokenizer, messages: list[dict], **template_kwargs) -> list[int]:
    """The rendered conversation's token ids: the template's text, encoded as the trainer encodes it."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, **template_kwargs)
    return tokenizer.encode(text, add_special_tokens=False)


def _conversations(tasks_path: str, replies_path: str):
    tasks = {t["task_id"]: t for t in map(json.loads, open(tasks_path, encoding="utf-8"))}
    replies = sorted(map(json.loads, open(replies_path, encoding="utf-8")), key=lambda r: -r["completion_tokens"])
    return tasks, replies


def rows(model: str, tasks_path: str, replies_path: str, out_path: str, tokens: int, count: int, vary: bool) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415  (only the Halo image has it beside the template)

    tokenizer = AutoTokenizer.from_pretrained(model)
    template = Path(HARMONY).read_text(encoding="utf-8")
    tasks, replies = _conversations(tasks_path, replies_path)
    pool = "\n\n".join(_split(r["text"])[0] for r in replies)

    def render(messages):
        return len(_token_ids(tokenizer, messages, chat_template=template))

    lengths = []
    with open(out_path, "w", encoding="utf-8") as sink:
        for i in range(count):
            reply = replies[i % len(replies)]
            final = _split(reply["text"])[1]
            target = tokens - (i * 2048 // count if vary else 0)
            thinking = pool[i * 5000:] + pool[: i * 5000]
            base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _card(tasks[reply["task_id"]])}]
            lo, hi = 0, min(len(thinking), 8 * tokens)
            while lo < hi:  # the longest cut that renders within the target
                mid = (lo + hi + 1) // 2
                n = render(base + [{"role": "assistant", "thinking": thinking[:mid], "content": final}])
                lo, hi = (mid, hi) if n <= target else (lo, mid - 1)
            messages = base + [{"role": "assistant", "thinking": thinking[:lo], "content": final}]
            lengths.append(render(messages))
            sink.write(json.dumps({"messages": messages}) + "\n")
    print(f"rows {out_path}: {len(lengths)} rows of {lengths} tokens (target {tokens})", flush=True)
    if not all(tokens - 2048 - 256 <= n <= tokens for n in lengths):
        raise SystemExit(f"a row missed its target of {tokens} tokens: {lengths}")


def serve(model: str, tasks_path: str, replies_path: str, out_path: str) -> None:
    from vllm import LLM, SamplingParams  # noqa: PLC0415  (only the vLLM image has it)

    tasks, replies = _conversations(tasks_path, replies_path)
    held = [r for r in replies if r["completion_tokens"] < 6000][:8]
    llm = LLM(model=model, moe_backend="triton", max_model_len=16384, gpu_memory_utilization=0.85, seed=0,
              enforce_eager=True)
    tokenizer = llm.get_tokenizer()
    prompts, spans = [], []
    for r in held:
        base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _card(tasks[r["task_id"]])}]
        analysis, final = _split(r["text"])
        head = _token_ids(tokenizer, base, add_generation_prompt=True)
        full = _token_ids(tokenizer, base + [{"role": "assistant", "thinking": analysis, "content": final}])
        if full[: len(head)] != head:
            raise SystemExit("the chat template renders the prompt differently inside the full conversation")
        prompts.append({"prompt_token_ids": full})
        spans.append((len(head), len(full)))
    scored = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0), use_tqdm=False)
    mean_logprob = []
    for out, (a, b) in zip(scored, spans, strict=True):
        lps = [next(iter(d.values())).logprob for d in out.prompt_logprobs[a:b]]
        mean_logprob.append(sum(lps) / len(lps))
    card = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": _card(tasks[held[0]["task_id"]])}]
    sample = llm.chat([card], SamplingParams(max_tokens=8000, temperature=1.0, seed=0),
                      chat_template_kwargs={"reasoning_effort": "low"}, use_tqdm=False)[0].outputs[0]
    report = {"model": model, "held": [r["episode"] for r in held], "reply_tokens": [b - a for a, b in spans],
              "mean_logprob": mean_logprob, "sample_finish": sample.finish_reason,
              "sample_has_code": "```python" in sample.text, "sample_tail": sample.text[-600:]}
    print(json.dumps({k: v for k, v in report.items() if k != "sample_tail"}), flush=True)
    json.dump(report, open(out_path, "w", encoding="utf-8"), indent=1)


def compare(reference_path: str, other_path: str) -> None:
    reference, other = (json.load(open(p, encoding="utf-8")) for p in (reference_path, other_path))
    if reference["held"] != other["held"]:
        raise SystemExit("the two reports scored different replies")
    deltas = [o - r for o, r in zip(other["mean_logprob"], reference["mean_logprob"], strict=True)]
    print(f"  {reference['model']}: mean log-prob per token {[round(v, 4) for v in reference['mean_logprob']]}")
    print(f"  {other['model']}: mean log-prob per token {[round(v, 4) for v in other['mean_logprob']]}")
    print(f"  difference: {[round(v, 4) for v in deltas]}, mean {sum(deltas) / len(deltas):+.4f}")
    print(f"  sample of the second: finish {other['sample_finish']}, code block {other['sample_has_code']}")


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "rows":
        rows(args[0], args[1], args[2], args[3], int(args[4]), int(args[5]), "--vary" in args[6:])
    elif command == "serve":
        serve(*args[:4])
    elif command == "compare":
        compare(*args[:2])
    else:
        raise SystemExit(f"unknown command {command!r}: rows, serve or compare")
