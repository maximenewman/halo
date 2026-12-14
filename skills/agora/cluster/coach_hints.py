"""A coach's diagnoses of broken kernels: a model on OpenAI's Responses API reads a branch episode up to its decision
point (the task card, every kernel the student sent and every grader reply) and writes at most a few sentences on
what is wrong and what to change, with no code. A reply that holds code, or runs long, is asked for once more, then
dropped. With `--style code` the tip may also hold a short snippet of the fix, never a whole kernel; with `--style
snippet --diagnoses <prose coach.jsonl>` the model sees a state's prose diagnosis and writes only a snippet that
illustrates it, and the tip is that diagnosis word for word with the snippet below, so the two arms differ by the code
alone. Runs on the laptop; needs OPENAI_API_KEY.

    python coach_hints.py <branches.jsonl> <coach.jsonl> --states <ids file> --arms select,fresh,coach \
        --model gpt-6.3-astra --budget 20 --ledger <spend.jsonl>

Each output line is `{id, arms, diagnosis | code_tip, model, effort, usage, cost}` for kernel_env_eval.py
`rows --coach`. Every
call is appended to `--ledger` with its cost, and a call starts only while the ledger's total plus the call's upper
bound (its input at 2 characters a token and the full output cap) stays within `--budget`."""

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

OPENAI_RESPONSES = "https://api.openai.com/v1/responses"
# Dollars per million tokens (input, cached input, cache write, output). OpenAI returns no cost, so the budget counts
# from these; gpt-6.3-astra's are the launch list prices.
OPENAI_PRICES = {"gpt-6.3-astra": (8.00, 0.40, 10.00, 40.00)}
MAX_OUTPUT_TOKENS = 8000
MAX_DIAGNOSIS_CHARS = 700
MAX_CODE_TIP_CHARS = 2500
MAX_CODE_TIP_LINES = 30
MAX_REPLY_CHARS = 3000
CODE = re.compile(r"`|@triton|\btl\.\w|\btorch\.\w|\bdef\s|\bimport\s|^\s{4,}\S|[{}]|\w\s*[=<>!+*/-]?=\s*\w|\w\s*[<>]\s*\w|"
                  r"\w\[|\w\(\w", re.MULTILINE)
INSTRUCTIONS = (
    "You coach a student model that writes Triton GPU kernels for an NVIDIA H100. You see the task the student was "
    "given, every kernel it sent to the grader's tools and the grader's replies, ending with the reply to its latest "
    "kernel, which failed.\n\n"
    "Write a diagnosis for the student: at most three sentences that say what is wrong in its latest kernel and what "
    "to change. Rules:\n"
    "- No code of any kind: no kernel source, no code lines or expressions, no function calls written out, no "
    "backticks. Name variables, operations and Triton features in plain words.\n"
    "- Do not write the solution out; point at the bug and the fix.\n"
    "- Plain text, one short paragraph."
)
RETRY = (
    "Your diagnosis held code or ran past three sentences. Rewrite it as at most three plain sentences with no code, "
    "expressions or backticks."
)
CODE_INSTRUCTIONS = (
    "You coach a student model that writes Triton GPU kernels for an NVIDIA H100. You see the task the student was "
    "given, every kernel it sent to the grader's tools and the grader's replies, ending with the reply to its latest "
    "kernel, which failed.\n\n"
    "Write a tip for the student: one or two sentences that say what is wrong in its latest kernel, then the corrected "
    "lines as a short code snippet that shows the fix. Rules:\n"
    "- The snippet holds only the lines that change and what they need around them, at most 15 lines.\n"
    "- Never write the whole kernel or its launcher out.\n"
    "- No other text."
)
CODE_RETRY = (
    "Your tip ran too long. Rewrite it as one or two sentences and a snippet of at most 15 lines with only the lines "
    "that change."
)
SNIPPET_INSTRUCTIONS = (
    "You coach a student model that writes Triton GPU kernels for an NVIDIA H100. You see the task the student was "
    "given, every kernel it sent to the grader's tools and the grader's replies, ending with the reply to its latest "
    "kernel, which failed, and then the diagnosis the student will be given.\n\n"
    "Write a short code snippet that illustrates the fix this diagnosis describes, as the corrected lines of the "
    "student's latest kernel. Rules:\n"
    "- Only the lines that change and what they need around them, at most 15 lines.\n"
    "- Never write the whole kernel or its launcher out.\n"
    "- Code only, with no prose before or after it."
)
SNIPPET_RETRY = "Your snippet ran too long. Rewrite it as at most 15 lines with only the lines that change, code only."


def transcript(episode: dict) -> str:
    """The episode up to its decision point as plain text: the card, then each tool call's kernel and the reply."""
    messages = episode["messages"][: episode["decision"]]
    parts = [f"## The task\n\n{messages[1]['content']}\n\n## The student's attempt"]
    for message in messages[2:]:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                function = call["function"]
                try:
                    source = json.loads(function["arguments"]).get("kernel_src", function["arguments"])
                except json.JSONDecodeError:
                    source = function["arguments"]
                parts.append(f"### The student calls {function['name']}\n\n{source}")
        elif message["role"] == "tool":
            parts.append(f"### The grader replies\n\n{message['content'][:MAX_REPLY_CHARS]}")
    return "\n\n".join(parts)


def is_diagnosis(text: str) -> bool:
    return bool(text.strip()) and len(text) <= MAX_DIAGNOSIS_CHARS and not CODE.search(text)


def is_code_tip(text: str) -> bool:
    """A tip short enough to be a fix and not a kernel: within the length caps, and not both a jit function and a
    launcher, which together make a whole kernel file."""
    whole = "@triton.jit" in text and len(re.findall(r"^\s*def\s", text, re.MULTILINE)) >= 2
    return (bool(text.strip()) and len(text) <= MAX_CODE_TIP_CHARS
            and len(text.splitlines()) <= MAX_CODE_TIP_LINES and not whole)


def snippet_of(text: str) -> str:
    """The reply's code without the fences a model may put around it."""
    lines = [line for line in text.strip().splitlines() if not line.strip().startswith("```")]
    return "\n".join(lines).strip("\n")


STYLES = {"prose": (INSTRUCTIONS, RETRY, is_diagnosis, "diagnosis"),
          "code": (CODE_INSTRUCTIONS, CODE_RETRY, is_code_tip, "code_tip"),
          "snippet": (SNIPPET_INSTRUCTIONS, SNIPPET_RETRY, is_code_tip, "code_tip")}


class Ledger:
    """Spend on one budget, shared by every call and every run that names the same file."""

    def __init__(self, path: str, budget: float):
        self.path, self.budget, self.lock = path, budget, threading.Lock()
        self.reserved = 0.0

    def spent(self) -> float:
        if not os.path.exists(self.path):
            return 0.0
        with open(self.path, encoding="utf-8") as source:
            return sum(json.loads(line)["cost"] for line in source if line.strip())

    def reserve(self, bound: float) -> bool:
        with self.lock:
            if self.spent() + self.reserved + bound > self.budget:
                return False
            self.reserved += bound
            return True

    def settle(self, bound: float, entry: dict) -> None:
        with self.lock:
            self.reserved -= bound
            with open(self.path, "a", encoding="utf-8") as sink:
                sink.write(json.dumps(entry) + "\n")


def _post(body: dict) -> dict:
    request = urllib.request.Request(
        OPENAI_RESPONSES, data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise SystemExit(f"OpenAI answered {error.code}: {error.read().decode()[:500]}") from error
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def _cost(usage: dict, model: str) -> float:
    price_in, price_cached, price_write, price_out = OPENAI_PRICES[model]
    details = usage.get("input_tokens_details") or {}
    cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    uncached = usage.get("input_tokens", 0) - cached - written
    return (uncached * price_in + cached * price_cached + written * price_write
            + usage.get("output_tokens", 0) * price_out) / 1e6


def _text(response: dict) -> str:
    return "".join(part["text"] for item in response.get("output") or [] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text").strip()


def diagnose(episode: dict, state: str, args: argparse.Namespace, ledger: Ledger) -> dict | None:
    """The state's diagnosis after at most two calls, or None when the budget stops it or both replies hold code."""
    instructions, retry, accepted, field = STYLES[args.style]
    shown = transcript(episode)
    if args.style == "snippet":
        shown += f"\n\n## The diagnosis the student will be given\n\n{args.diagnoses[state]}"
    conversation = [{"role": "developer", "content": instructions}, {"role": "user", "content": shown}]
    usage_total, cost_total = {"input_tokens": 0, "output_tokens": 0}, 0.0
    for attempt in range(2):
        chars = sum(len(m["content"]) for m in conversation)
        price_in, _, _, price_out = OPENAI_PRICES[args.model]
        bound = (chars / 2 * price_in + MAX_OUTPUT_TOKENS * price_out) / 1e6
        if not ledger.reserve(bound):
            print(f"{state}: stopped, the budget cannot cover another call")
            return None
        response = _post({"model": args.model, "input": conversation, "reasoning": {"effort": args.effort},
                          "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False})
        usage, text = response.get("usage") or {}, _text(response)
        if args.style == "snippet":
            text = f"{args.diagnoses[state]}\n\n```python\n{snippet_of(text)}\n```" if snippet_of(text) else ""
        cost = _cost(usage, args.model)
        ledger.settle(bound, {"id": state, "attempt": attempt, "model": args.model, "usage": usage, "cost": cost,
                              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        usage_total = {k: usage_total[k] + usage.get(k, 0) for k in usage_total}
        cost_total += cost
        if accepted(text):
            return {"id": state, "arms": args.arms.split(","), field: text, "model": args.model,
                    "effort": args.effort, "usage": usage_total, "cost": round(cost_total, 6)}
        print(f"{state}: reply {attempt} refused ({len(text)} characters): {text[:200]!r}")
        conversation += [{"role": "assistant", "content": text or "(no text)"}, {"role": "user", "content": retry}]
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("branches", help="episode lines that carry `decision`, as kernel_env_eval.py rows --branches reads")
    p.add_argument("out", help="coach JSONL for kernel_env_eval.py rows --coach")
    p.add_argument("--states", required=True, help="file of decision-point ids, <task>@<sample>@<decision>, one a line")
    p.add_argument("--arms", default="select,fresh,coach", help="comma-separated arms each state runs")
    p.add_argument("--model", default="gpt-6.3-astra", choices=sorted(OPENAI_PRICES))
    p.add_argument("--effort", default="medium")
    p.add_argument("--style", default="prose", choices=sorted(STYLES),
                   help="prose: no code; code: a sentence or two and a snippet; snippet: a --diagnoses tip and a snippet")
    p.add_argument("--diagnoses", dest="diagnoses_path", help="prose coach JSONL whose diagnoses --style snippet keeps word for word")
    p.add_argument("--budget", type=float, required=True, help="dollars the ledger may reach, across runs")
    p.add_argument("--ledger", required=True, help="JSONL of every call and its cost")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with open(args.branches, encoding="utf-8") as source:
        episodes = {f"{e['id']}@{e['sample_index']}@{e['decision']}": e
                    for e in map(json.loads, source) if e.get("type") == "episode"}
    with open(args.states, encoding="utf-8") as source:
        states = [line.strip() for line in source if line.strip()]
    missing = [s for s in states if s not in episodes]
    if missing:
        raise SystemExit(f"no branch episode for {', '.join(missing)}")
    args.diagnoses = {}
    if args.style == "snippet":
        if not args.diagnoses_path:
            raise SystemExit("--style snippet needs --diagnoses")
        with open(args.diagnoses_path, encoding="utf-8") as source:
            args.diagnoses = {line["id"]: line["diagnosis"] for line in map(json.loads, source)}
        states = [s for s in states if s in args.diagnoses]
    ledger = Ledger(args.ledger, args.budget)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda s: diagnose(episodes[s], s, args, ledger), states))
    kept = [r for r in results if r]
    with open(args.out, "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(r) + "\n" for r in kept)
    print(f"{len(kept)} of {len(states)} states diagnosed to {args.out}; this run "
          f"${sum(r['cost'] for r in kept):.4f} kept, ledger total ${ledger.spent():.4f} of ${args.budget:.2f}")


if __name__ == "__main__":
    main()
