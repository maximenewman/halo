"""Routing census for gpt-oss-20b: which experts each MoE layer picks on one-shot kernel replies, on kernel fix replies
written after grader feedback, on speedups written after a profile of a passing kernel, on general code and on prose.
It tests whether the kernel modes (plan A, one shot; plan B, feedback turns) reach different experts, which a
two-expert design would need.

`python routing_census.py <model> prompts.jsonl replies.jsonl records.jsonl counts.json [samples] [profile_turns.jsonl]`

Phase 1 generates every reply with hooks off: one-shot replies to each card, one fix per failed ablation attempt (its
saved reply plus the grader's error as the next user turn), `samples` speedups per profile-response conversation (a
passing kernel and its profile as the next user turn), and replies to plain code and prose prompts. Phase 2 runs
each finished sequence once through prefill, with a forward hook on every router recording each token's top-4 experts,
and counts them per set, span (prompt or reply) and layer. Prefix caching is off so every token is routed."""

import json
import sys
import time

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

TOP_K, EXPERTS = 4, 32
ACTIVE = [False]
CALLS = []  # (layer, top-k ids as a [tokens, k] tensor on CPU) for every router call while ACTIVE

CODE = [
    "Write a Python function that merges overlapping intervals and explain its complexity.",
    "Implement an LRU cache class in Python with get and put in O(1).",
    "Write a SQL query that returns each customer's three most recent orders.",
    "Write a bash script that finds the ten largest files under a directory.",
    "Implement Dijkstra's shortest path in Python using heapq.",
    "Write a JavaScript debounce function and show how to use it on an input field.",
    "Write a Rust function that parses a CSV line with quoted fields.",
    "Refactor a Python class that mixes file IO and parsing into two testable parts; show the code.",
]
PROSE = [
    "Explain why the sky is blue during the day and red at sunset.",
    "Summarise the causes of the French Revolution in a few paragraphs.",
    "Write a short story about a lighthouse keeper whose ships stop carrying passengers.",
    "Compare central bank responses to the 2008 crisis and the 2020 pandemic.",
    "Explain photosynthesis to a ten-year-old.",
    "Give advice for someone preparing for their first marathon.",
    "Describe how a bill becomes law in Canada.",
    "What makes a good cup of coffee? Discuss beans, grind and water.",
]


def install(model):
    layer = 0
    for name, module in model.named_modules():
        if name.endswith("router") or name.endswith(".gate"):
            def hook(_module, _inputs, output, _layer=layer):
                if not ACTIVE[0]:
                    return
                logits = output[0] if isinstance(output, tuple) else output
                if logits.dim() == 2 and logits.shape[-1] == EXPERTS:
                    CALLS.append((_layer, torch.topk(logits.float(), TOP_K, dim=-1).indices.cpu()))
            module.register_forward_hook(hook)
            layer += 1
    return layer


def final_text(text: str) -> str:
    return text.split("assistantfinal", 1)[1] if "assistantfinal" in text else text


def feedback(record: dict) -> str:
    parts = [f"The grader did not accept this kernel. Status: {record['status']}."]
    if record.get("reason"):
        parts.append(f"Reason: {record['reason']}")
    if record.get("violations"):
        parts.append("Violations: " + json.dumps(record["violations"])[:1500])
    if record.get("error"):
        parts.append("Error (last lines):\n" + record["error"][-1500:])
    parts.append("Fix the kernel. Answer with the complete corrected module in one ```python block.")
    return "\n".join(parts)


def main() -> None:
    model, prompts_path, replies_path, records_path, out_path = sys.argv[1:6]
    samples = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    profile_turns = [json.loads(line) for line in open(sys.argv[7], encoding="utf-8")] if len(sys.argv) > 7 else []
    cards = [json.loads(line) for line in open(prompts_path, encoding="utf-8")]
    by_card = {(c["variant"], c["task_id"]): c for c in cards}
    replies = {r["episode"]: r for r in map(json.loads, open(replies_path, encoding="utf-8"))}
    records = [json.loads(line) for line in open(records_path, encoding="utf-8")]

    llm = LLM(model=model, enforce_eager=True, enable_prefix_caching=False, max_model_len=32768,
              gpu_memory_utilization=0.85, seed=0)
    layers = llm.apply_model(install)
    layers = layers[0] if isinstance(layers, list) else layers
    print(f"hooked {layers} routers", flush=True)

    # Phase 1: generate. Each job is (set, conversation, n).
    jobs = []
    for c in cards:
        jobs.append(("kernel_oneshot", [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}],
                     samples, f"{c['variant']}/{c['task_id']}"))
    for r in records:
        if r["status"] == "pass" or r["episode"] not in replies:
            continue
        v, task, _ = r["episode"].split("/")
        c = by_card[(v, task)]
        conv = [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]},
                {"role": "assistant", "content": final_text(replies[r["episode"]]["text"])},
                {"role": "user", "content": feedback(r)}]
        jobs.append(("kernel_fix", conv, 1, r["episode"]))
    for t in profile_turns:
        jobs.append((t["set"], t["messages"], samples, t["key"]))
    for set_name, prompts in (("code", CODE), ("prose", PROSE)):
        for p in prompts:
            jobs.append((set_name, [{"role": "user", "content": p}], 2, p[:40]))
    start = time.time()
    outs = []
    for n in sorted({j[2] for j in jobs}):
        group = [j for j in jobs if j[2] == n]
        params = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=16000, seed=0)
        res = llm.chat([j[1] for j in group], params, chat_template_kwargs={"reasoning_effort": "medium"}, use_tqdm=False)
        for j, o in zip(group, res, strict=True):
            for comp in o.outputs:
                outs.append({"set": j[0], "key": j[3], "prompt": list(o.prompt_token_ids), "reply": list(comp.token_ids),
                             "finish": comp.finish_reason})
    print(f"phase 1: {len(outs)} sequences in {time.time() - start:.0f} s", flush=True)

    # Phase 2: route every finished sequence through prefill, one at a time.
    start = time.time()
    seqs = []
    one = SamplingParams(max_tokens=1, temperature=0.0)
    for k, s in enumerate(outs):
        ids = (s["prompt"] + s["reply"])[: 32768 - 8]
        CALLS.clear()
        ACTIVE[0] = True
        llm.generate([TokensPrompt(prompt_token_ids=ids)], one, use_tqdm=False)
        ACTIVE[0] = False
        per_layer = [[] for _ in range(layers)]
        for layer, top in CALLS:
            per_layer[layer].append(top)
        routed = [torch.cat(x)[: len(ids)] if x else torch.empty(0, TOP_K, dtype=torch.long) for x in per_layer]
        if any(r.shape[0] < len(ids) for r in routed):
            print(f"skip {k}: routed {min(r.shape[0] for r in routed)} of {len(ids)} tokens", flush=True)
            continue
        p = len(s["prompt"])
        counts = {}
        for span, (a, b) in {"prompt": (0, p), "reply": (p, len(ids))}.items():
            counts[span] = [torch.bincount(r[a:b].reshape(-1), minlength=EXPERTS).tolist() for r in routed]
        seqs.append({"set": s["set"], "key": s["key"], "finish": s["finish"], "prompt_tokens": p,
                     "reply_tokens": len(ids) - p, "counts": counts})
    print(f"phase 2: {len(seqs)} sequences routed in {time.time() - start:.0f} s", flush=True)
    json.dump({"model": model, "layers": layers, "experts": EXPERTS, "top_k": TOP_K, "sequences": seqs},
              open(out_path, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
