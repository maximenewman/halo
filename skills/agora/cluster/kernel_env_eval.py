"""Kernel eval in the RL tool format: Halo's standalone environment eval (`eval_env.py`) runs `KernelEnvironment`
against a served model, so every episode has the training environment's tools, budgets, nudges and grade. Runs in
the Halo image.

    python kernel_env_eval.py rows <tasks.jsonl> <rows.jsonl> [--arm timing] [--drop-prefix kb-] \
        [--hints <kernels.jsonl[.gz]> --hint-fraction 0.5 | --hint-mode wrapper]
        [--branches <trajectories.jsonl> --per-episode 2 --at pass [--coach <coach.jsonl>]]
    python kernel_env_eval.py run <rows.jsonl> --arm timing [--carry none|last|all] [--fallback-submit] \
        --grader-url http://127.0.0.1:8765 -- <eval_env flags>   (or --grader-backend modal, the deployed Modal graders)
    python kernel_env_eval.py pool <trajectories.jsonl> <pool.jsonl>
    python kernel_env_eval.py summary <trajectories.jsonl> [--baseline 1.0]
    python kernel_env_eval.py compare <base trajectories.jsonl> <trained trajectories.jsonl>

`rows` writes one row per task: the card as `prompt`, the task's JSON as `answer`, its family as `family`, and the
arm's system prompt beside the rows in `<rows>.system.txt`. With `--hints`, a task whose id the file holds gets that
passing kernel up to `--hint-fraction` of its `@triton.jit` lines in its card, or with `--hint-mode wrapper` the whole
kernel with every `@triton.jit` body cut; the hint stays in the prompt that trains.
With `--branches`, a row is a decision point of a multi-turn run instead: a `test` or `bench` that just passed with the
model taking another turn, or with `--at fail` a failed `compile`, `test` or `bench` before any passed. The row's
`history` holds the episode's messages after the card through that tool reply, and its id is
`<task>@<sample>@<messages before the decision>`. An episode line that carries `decision`, the index just past the
tool reply, is branched there alone, whatever `--at` and `--per-episode` say. `run` opens each episode there, its
turns counted against `max_turns` and its calls against the tool budgets, so every sample is a branch of the same
prefix played to its end. With `--coach`, only the decision points its lines name are kept, each as one row per arm
the line lists, `<id>+<arm>`; the `coach` arm's last tool reply carries the line's `diagnosis` and the `coach_code`
arm's its `code_tip` (coach_hints.py), so the same prefix runs with and without a coach's words.
`run` registers the environment and hands the rest of the command line to eval_env.py; with `--fallback-submit`, an
episode that ends without a submit is graded on its last kernel that passed `test`, and `summary` and `compare` count
those passes apart from the model's own submits. `summary` reads the trajectories file: per task the passes and the
best passing speedup over its samples, and per family the geometric mean of that best with a task that never passed counted at
1.0x (the baseline keeps its kernel), as the headline counts it, and the tool-protocol counts: episodes that called
no tool and calls whose kernel got past the compiler and the static checks. `compare` sets two runs on the same tasks
side by side, per task and pooled, with a two-sided Fisher exact p for each episode-level count; calls within one
episode are not independent, so the compile rate gets no p."""

import argparse
import ast
import collections
import gzip
import hashlib
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "skills" / "assay"))
sys.path.insert(0, str(REPO))

from assay.kernel.hints import wrapper_view  # noqa: E402
from assay.kernel.prompting import TOOL_NOTES, card, system_prompt  # noqa: E402
from assay.kernel.task import Task  # noqa: E402
from seed_schedule import HEADER  # noqa: E402

UNCOMPILED = ("compile_error", "refused")  # tool-result statuses of a kernel that never reached a run
COACH_TIPS = {"coach": "diagnosis", "coach_code": "code_tip"}  # arm: the coach line's field its tool reply carries


def _jit_functions(src: str) -> list[ast.FunctionDef]:
    jitted = [f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)
              and any("jit" in ast.unparse(d) for d in f.decorator_list)]
    if not jitted:
        raise SystemExit("a hint kernel holds no @triton.jit function")
    return jitted


def _body_hint(src: str, fraction: float) -> str:
    """The kernel's lines up to `fraction` of its `@triton.jit` code; the launch wrapper below it is never shown."""
    lines = src.splitlines()
    jitted = sorted(i for f in _jit_functions(src) for i in range(f.decorator_list[0].lineno, f.end_lineno + 1))
    head = "\n".join(lines[: jitted[max(1, round(len(jitted) * fraction)) - 1]])
    return ("Hint: the first part of a kernel that passes this task. Finish it, change it, or write your own.\n\n"
            f"```python\n{head}\n```")


def _hint(kernel_src: str, fraction: float, mode: str = "body") -> str:
    src = kernel_src.strip()
    if mode == "wrapper":
        return ("Hint: a kernel that passes this task, with its @triton.jit body removed. The launch wrapper is "
                "complete; write the kernel body, change anything, or write your own.\n\n"
                f"```python\n{wrapper_view(src)}\n```")
    return _body_hint(src, fraction)


def _decisions(messages: list[dict], per_episode: int, at: str) -> list[int]:
    """The first `per_episode` indices just past a tool reply that the model answered with a turn: at `pass`, a `test`
    or `bench` that passed; at `fail`, a `compile`, `test` or `bench` that failed before any of them passed."""
    names = {call["id"]: call["function"]["name"] for m in messages for call in m.get("tool_calls") or []}
    found = []
    for i, message in enumerate(messages[:-1]):
        tool = names.get(message.get("tool_call_id")) if message["role"] == "tool" else None
        if tool not in ("compile", "test", "bench"):
            continue
        try:
            status = json.loads(message["content"]).get("status")
        except (json.JSONDecodeError, AttributeError):
            status = "malformed"
        passed = status == "pass" and tool != "compile"
        if at == "fail" and passed:
            break
        chosen = passed if at == "pass" else status not in ("pass", "grader_error")
        if chosen and messages[i + 1]["role"] == "assistant":
            found.append(i + 1)
    return found[:per_episode]


def _branch_points(episode: dict, per_episode: int, at: str) -> list[int]:
    """The episode's own `decision`, the index just past the tool reply to branch at, when it names one; otherwise
    the decision points `_decisions` finds."""
    if "decision" in episode:
        return [episode["decision"]]
    return _decisions(episode["messages"], per_episode, at)


def _coached(reply: str, diagnosis: str) -> str:
    """The tool reply with a coach's tip: a `coach` key in a JSON object, or a closing line on any other reply."""
    try:
        record = json.loads(reply)
    except json.JSONDecodeError:
        return f"{reply}\n\nCoach: {diagnosis}"
    if not isinstance(record, dict):
        return f"{reply}\n\nCoach: {diagnosis}"
    return json.dumps({**record, "coach": diagnosis})


def _coach_arms(rows: list[dict], coach: list[dict]) -> list[dict]:
    """One row per arm of each decision point `coach` names; a name with no decision point raises."""
    by_id = {row["id"]: row for row in rows}
    missing = [line["id"] for line in coach if line["id"] not in by_id]
    if missing:
        raise SystemExit(f"--coach names decision points the branches do not hold: {', '.join(missing)}")
    out = []
    for line in coach:
        for arm in line["arms"]:
            row = {**by_id[line["id"]], "id": f"{line['id']}+{arm}"}
            if arm in COACH_TIPS:
                history = json.loads(row["history"])
                history[-1] = {**history[-1], "content": _coached(history[-1]["content"], line[COACH_TIPS[arm]])}
                row["history"] = json.dumps(history)
            out.append(row)
    return out


def _branch_rows(args: argparse.Namespace, tasks: dict[str, Task], system: str) -> list[dict]:
    keys = ("role", "content", "name", "tool_calls", "tool_call_id")
    out = []
    with open(args.branches, encoding="utf-8") as source:
        episodes = [line for line in map(json.loads, source) if line.get("type") == "episode"]
    for line in episodes:
        if line["id"] not in tasks:
            continue
        messages = line["messages"]
        if messages[0] != {"role": "system", "content": system} or messages[1]["role"] != "user":
            raise SystemExit(f"{line['id']}: the source episode opens on another system prompt than the "
                             f"{args.arm} arm's")
        for start in _branch_points(line, args.per_episode, args.at):
            task = tasks[line["id"]]
            history = [{k: m[k] for k in keys if m.get(k) is not None} for m in messages[2:start]]
            out.append({"id": f"{task.task_id}@{line['sample_index']}@{start}", "family": task.family,
                        "prompt": messages[1]["content"], "answer": json.dumps(task.to_json()),
                        "history": json.dumps(history)})
    if args.coach:
        out = _coach_arms(out, [json.loads(line) for line in open(args.coach, encoding="utf-8") if line.strip()])
    return out


def _scheduled(path: str, task_ids: list[str]) -> dict[str, list[dict]]:
    """Each task's attempts in a seed schedule (seed_schedule.py), as row fields; refuses a schedule that leaves a
    task out or names one the rows do not hold."""
    out = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        header, *lines = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    if tuple(header) != HEADER:
        raise SystemExit(f"{path}: not a seed schedule, its header is {header}")
    for _, task, attempt, sampling, grading in lines:
        out[task].append({"attempt": int(attempt), "sampling_seed": int(sampling), "grading_seed": int(grading)})
    if set(out) != set(task_ids):
        raise SystemExit(f"{path} does not cover the rows' tasks: missing {sorted(set(task_ids) - set(out))}, "
                         f"extra {sorted(set(out) - set(task_ids))}")
    count = len(out[task_ids[0]])
    uneven = [t for t, a in out.items() if sorted(x["attempt"] for x in a) != list(range(count))]
    if uneven:
        raise SystemExit(f"{path}: every task needs attempts 0 to {count - 1}, once each; not {uneven[:4]}")
    return out


def rows(args: argparse.Namespace) -> None:
    out = Path(args.out)
    tasks = [Task.from_json(t) for t in map(json.loads, open(args.tasks, encoding="utf-8"))]
    tasks = [t for t in tasks if not (args.drop_prefix and t.task_id.startswith(args.drop_prefix))]
    if args.branches:
        system = system_prompt(args.arm)
        branched = _branch_rows(args, {t.task_id: t for t in tasks}, system)
        with open(out, "w", encoding="utf-8") as sink:
            sink.writelines(json.dumps(row) + "\n" for row in branched)
        Path(f"{out}.system.txt").write_text(system, encoding="utf-8")
        print(f"{len(branched)} decision points to {out}, from "
              f"{len({r['id'].rsplit('@', 1)[0] for r in branched})} episodes of {args.branches}")
        return
    hints = {}
    if args.hints:
        opener = gzip.open if args.hints.endswith(".gz") else open
        with opener(args.hints, "rt", encoding="utf-8") as source:
            hints = {h["task_id"]: h["kernel_src"] for h in map(json.loads, source)}
    attempts = _scheduled(args.schedule, [t.task_id for t in tasks]) if args.schedule else {}
    with open(out, "w", encoding="utf-8") as sink:
        for task in tasks:
            prompt = card(task)
            if task.task_id in hints:
                prompt = f"{prompt}\n\n{_hint(hints[task.task_id], args.hint_fraction, args.hint_mode)}"
            row = {"id": task.task_id, "family": task.family, "prompt": prompt, "answer": json.dumps(task.to_json())}
            for seeds in attempts.get(task.task_id, [{}]):
                sink.write(json.dumps({**row, **seeds}) + "\n")
    Path(f"{out}.system.txt").write_text(system_prompt(args.arm), encoding="utf-8")
    hinted = [t.task_id for t in tasks if t.task_id in hints]
    print(f"{sum(len(attempts.get(t.task_id, [{}])) for t in tasks)} rows to {out}: "
          f"{', '.join(t.task_id for t in tasks)}" + (f", one per attempt of {args.schedule}" if attempts else ""))
    if args.hints:
        shown = "the wrapper of" if args.hint_mode == "wrapper" else f"{args.hint_fraction} of the @triton.jit lines of"
        print(f"{len(hinted)} hinted with {shown} a passing kernel: {', '.join(hinted)}")


def pool(args: argparse.Namespace) -> None:
    """One passing kernel per task from a run's trajectories, the fastest, as the self-hint pool of `--hint-policy`."""
    best = {}
    with open(args.trajectories, encoding="utf-8") as source:
        episodes = list(map(json.loads, source))
    for episode in episodes:
        submission = (episode.get("info") or {}).get("kernel_submission") or {}
        if episode.get("type") != "episode" or submission.get("status") != "pass":
            continue
        calls = [c for m in episode["messages"] if m.get("role") == "assistant" for c in m.get("tool_calls") or []]
        submits = [c for c in calls if c["function"]["name"] == "submit"]
        if not submits:
            continue
        src = json.loads(submits[-1]["function"]["arguments"])["kernel_src"]
        speed = submission.get("speedup") or 0.0
        if episode["id"] not in best or speed > best[episode["id"]][0]:
            best[episode["id"]] = (speed, src)
    with open(args.out, "w", encoding="utf-8") as sink:
        for task_id, (_, src) in sorted(best.items()):
            sink.write(json.dumps({"task_id": task_id, "kernel_src": src}) + "\n")
    print(f"{len(best)} tasks with a passing kernel to {args.out}")


def run(args: argparse.Namespace, rest: list[str]) -> None:
    from assay.kernel.environment import KernelEnvironment  # noqa: PLC0415

    from halo.entrypoints.generic_env_eval import run_generic_env_eval  # noqa: PLC0415
    from halo.environments.registry import register_environment  # noqa: PLC0415
    from halo.log import configure_cli_logging  # noqa: PLC0415
    from scripts.environments.inference import eval_env  # noqa: PLC0415

    system = Path(f"{args.rows}.system.txt").read_text(encoding="utf-8")
    env_kwargs = {"arm": args.arm, "language": "triton", "timing": args.timing, "system_prompt": system,
                  "grader_backend": args.grader_backend, "reasoning_effort": args.effort,
                  "carry_reasoning": args.carry != "none", "fallback_submit": args.fallback_submit}
    if args.hint_policy:
        env_kwargs["hints"] = json.loads(args.hint_policy)
    if args.grader_backend == "http":
        if not args.grader_url:
            raise SystemExit("--grader-backend http needs --grader-url")
        servers = collections.defaultdict(list)
        for spec in args.grader_url:  # [image=]url, the Halo image when no image is named
            image, _, url = spec.partition("=") if not spec.startswith("http") else ("", "", spec)
            servers[image].append(url)
        env_kwargs["grader_urls"] = dict(servers)
    carry_all, keep_reasoning = args.carry == "all", args.keep_reasoning
    progress_lock, progress_keys = threading.Lock(), {}

    class EvalKernelEnvironment(KernelEnvironment):
        """Stamps each assistant turn's reasoning length on the episode, which the saved trajectory otherwise drops, and
        with --keep-reasoning its text, which training rows need; under --carry all, sends back every earlier turn's
        reasoning, as harmony keeps it until the final answer, where carry_reasoning sends only the last turn's."""

        def observation_view(self, messages):
            return list(messages) if carry_all else super().observation_view(messages)

        def _reset_single(self, prompt, context=None):
            history = json.loads((context or {}).get("history") or "[]")
            if not history:
                trajectory = super()._reset_single(prompt, context)
            else:
                trajectory = super()._reset_single([{"role": "user", "content": prompt}, *history], context)
                for message in history:
                    for call in message.get("tool_calls") or []:
                        self._count_tool_call(trajectory, call["function"]["name"])
            if args.progress:
                progress_keys[id(trajectory)] = hashlib.sha256(json.dumps([prompt, history]).encode()).hexdigest()[:16]
            if (context or {}).get("grading_seed") is not None:  # a scheduled attempt's hidden shapes
                trajectory.info["_seed"] = int(context["grading_seed"])
            trajectory.info["eval_seeds"] = {"attempt": (context or {}).get("attempt"), "grading": trajectory.info["_seed"]}
            return trajectory

        def _env_step(self, trajectory, reward=0.0):
            trajectory.info["reasoning_chars"] = [len(m.thinking or "") for m in trajectory.messages
                                                  if m.role == "assistant"]
            if keep_reasoning:
                trajectory.info["reasoning"] = [m.thinking or "" for m in trajectory.messages if m.role == "assistant"]
            return super()._env_step(trajectory, reward)

        def _release_episode(self, episode_id):
            # The episode loop releases every episode on every path, the turn cap's and an error's included.
            trajectory = self._trajectories.get(episode_id)
            key = progress_keys.pop(id(trajectory), None) if trajectory is not None else None
            if key is not None:
                ended = "truncated" if trajectory.truncated else "done" if trajectory.done else "ended"
                with progress_lock, open(args.progress, "a", encoding="utf-8") as sink:
                    sink.write(f"{key}\t{ended}\t{time.time():.0f}\n")
            super()._release_episode(episode_id)

    register_environment("assay_kernel", lambda env_config: EvalKernelEnvironment(**env_config))
    with open(args.rows, encoding="utf-8") as first:
        row = json.loads(first.readline())
    fields = [f for f in ("history", "attempt", "sampling_seed", "grading_seed") if f in row]
    samples = rest[rest.index("--num_samples") + 1] if "--num_samples" in rest else "1"
    if "sampling_seed" in row and samples != "1":
        raise SystemExit(f"{args.rows} holds one row per scheduled attempt, each with its own seeds; --num_samples "
                         f"{samples} would sample each row's seeds more than once: run it with --num_samples 1")
    sys.argv = ["eval_env.py", "--env_type", "assay_kernel", "--dataset", args.rows, "--split", "train",
                "--id_field", "id", "--group_by", "family", "--env_kwargs", json.dumps(env_kwargs),
                *(["--context_fields", *fields] if fields else []), *rest]
    configure_cli_logging()
    run_generic_env_eval(eval_env.parse_args())



def _call_statuses(messages: list[dict]) -> list[str]:
    """Each tool result's status, `malformed` for a call the environment could not parse."""
    statuses = []
    for message in messages:
        if message["role"] == "tool":
            try:
                statuses.append(json.loads(message["content"]).get("status") or "malformed")
            except (json.JSONDecodeError, AttributeError):
                statuses.append("malformed")
    return statuses


def _episodes(path: str) -> tuple[dict[tuple, list[dict]], list[int]]:
    """The run's episodes by (family, task), and every assistant turn's reasoning length."""
    tasks, reasoning = collections.defaultdict(list), []
    for line in map(json.loads, open(path, encoding="utf-8")):
        if line.get("type") != "episode":
            continue
        info = line.get("info") or {}
        submission = info.get("kernel_submission") or {}
        stats = info.get("eval_stats") or {}
        reasoning += info.get("reasoning_chars") or []
        last = line["messages"][-1] if line["messages"] else {}
        statuses = _call_statuses(line["messages"])
        tasks[(line.get("group"), line["id"])].append({
            "submitted": bool(submission),
            "pass": submission.get("status") == "pass",
            "fallback_pass": submission.get("status") == "pass" and submission.get("submitted_by") == "fallback",
            "speedup": submission.get("speedup") if submission.get("status") == "pass" else None,
            "status": submission.get("status") or "no submit",
            "tool_calls": stats.get("tool_calls", 0),
            "no_call": stats.get("tool_calls", 0) == 0,
            "calls_compiled": sum(s not in (*UNCOMPILED, "malformed") for s in statuses),
            "calls_graded": len(statuses),
            "length_capped": bool(stats.get("length_capped")),
            "error": line.get("generation_error"),
            "text_call": last.get("role") == "assistant" and "to=functions." in (last.get("content") or ""),
        })
    return tasks, reasoning


def summary(args: argparse.Namespace) -> None:
    tasks, reasoning = _episodes(args.trajectories)
    families = collections.defaultdict(list)
    print(f"{'family':12s} {'task':34s} {'n':>2s} {'sub':>3s} {'pass':>4s} {'best':>7s}  statuses")
    for (family, task), samples in sorted(tasks.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        speedups = [s["speedup"] for s in samples if s["speedup"]]
        best = max(speedups) if speedups else None
        families[family].append(max(best or args.baseline, args.baseline))
        statuses = collections.Counter(s["status"] for s in samples)
        print(f"{str(family):12s} {task:34s} {len(samples):2d} {sum(s['submitted'] for s in samples):3d} "
              f"{sum(s['pass'] for s in samples):4d} {best if best is None else round(best, 3)!s:>7s}  "
              f"{dict(statuses)} fallback_passes={sum(s['fallback_pass'] for s in samples)} "
              f"calls={sum(s['tool_calls'] for s in samples)} "
              f"capped={sum(s['length_capped'] for s in samples)} errors={sum(bool(s['error']) for s in samples)} "
              f"text_calls={sum(s['text_call'] for s in samples)} no_call={sum(s['no_call'] for s in samples)} "
              f"compiled={sum(s['calls_compiled'] for s in samples)}/{sum(s['calls_graded'] for s in samples)}")
    for family, values in sorted(families.items(), key=lambda kv: str(kv[0])):
        mean = math.exp(sum(math.log(v) for v in values) / len(values))
        print(f"family {family}: geometric mean of best-of-n speedup, a task with no pass at {args.baseline}x: "
              f"{mean:.4f} over {len(values)} tasks")
    if reasoning:
        print(f"reasoning: {sum(1 for r in reasoning if r)} of {len(reasoning)} assistant turns carry any, median "
              f"{statistics.median(reasoning):.0f} characters a turn")


def _fisher(a: int, n1: int, b: int, n2: int) -> float:
    """Two-sided Fisher exact p for a of n1 against b of n2: the tables no likelier than the one seen."""
    k, n = a + b, n1 + n2
    def chance(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    seen = chance(a)
    return min(1.0, sum(chance(x) for x in range(max(0, k - n2), min(k, n1) + 1) if chance(x) <= seen * (1 + 1e-9)))


def compare(args: argparse.Namespace) -> None:
    base, _ = _episodes(args.base)
    trained, _ = _episodes(args.trained)
    if base.keys() != trained.keys():
        raise SystemExit(f"the runs cover different tasks: {sorted(base)} against {sorted(trained)}")
    counts = (("submitted", "submitted"), ("passed", "pass"), ("by fallback", "fallback_pass"),
              ("no tool call", "no_call"), ("text-call end", "text_call"))
    print(f"{'task':34s} {'metric':14s} {'base':>9s} {'trained':>9s}")
    pooled = {side: collections.defaultdict(int) for side in ("base", "trained")}
    for key in sorted(base, key=lambda k: (str(k[0]), k[1])):
        for side, run in (("base", base), ("trained", trained)):
            for _, field in counts:
                pooled[side][field] += sum(e[field] for e in run[key])
            pooled[side]["episodes"] += len(run[key])
            pooled[side]["compiled"] += sum(e["calls_compiled"] for e in run[key])
            pooled[side]["graded"] += sum(e["calls_graded"] for e in run[key])
        for label, field in counts:
            b, t = (sum(e[field] for e in run[key]) for run in (base, trained))
            print(f"{key[1]:34s} {label:14s} {b:>4d}/{len(base[key]):<4d} {t:>4d}/{len(trained[key]):<4d}")
    b_n, t_n = pooled["base"]["episodes"], pooled["trained"]["episodes"]
    print(f"pooled over {len(base)} tasks:")
    for label, field in counts:
        b, t = pooled["base"][field], pooled["trained"][field]
        print(f"  {label:14s} {b:>4d}/{b_n:<4d} {t:>4d}/{t_n:<4d} Fisher exact p {_fisher(b, b_n, t, t_n):.3f}")
    for side in ("base", "trained"):
        c, g = pooled[side]["compiled"], pooled[side]["graded"]
        print(f"  {side} calls past the compiler and static checks: {c}/{g}" + (f" ({c / g:.0%})" if g else ""))


def main() -> None:
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rows")
    p.add_argument("tasks")
    p.add_argument("out")
    p.add_argument("--arm", default="timing", choices=sorted(TOOL_NOTES))
    p.add_argument("--drop-prefix", default="kb-", help="task ids to leave out (KernelBook stays a probe)")
    p.add_argument("--hints", help="JSONL (or .gz) of {task_id, kernel_src}: passing kernels to hint from")
    p.add_argument("--hint-fraction", type=float, default=0.5, help="share of the hint's @triton.jit lines shown")
    p.add_argument("--branches", help="multi-turn trajectories whose decision points become the rows")
    p.add_argument("--per-episode", type=int, default=2, help="decision points taken from each episode, earliest first")
    p.add_argument("--at", default="pass", choices=("pass", "fail"),
                   help="branch after a passing test or bench, or after a failing call before any test passed")
    p.add_argument("--coach", help="JSONL of {id, arms, diagnosis | code_tip}: with --branches, the decision points to "
                   "keep and their arms, a coach arm's last tool reply carrying its tip")
    p.add_argument("--hint-mode", default="body", choices=("body", "wrapper"),
                   help="body: the first part of the @triton.jit code; wrapper: the file with every kernel body cut")
    p.add_argument("--schedule", help="seed schedule (seed_schedule.py write): one row per task and attempt, carrying "
                   "the attempt's sampling and grading seeds")
    p = sub.add_parser("run")
    p.add_argument("rows")
    p.add_argument("--arm", default="timing", choices=sorted(TOOL_NOTES))
    p.add_argument("--timing", default="train", choices=("train", "eval"))
    p.add_argument("--effort", default="medium", choices=("low", "medium", "high", "random"))
    p.add_argument("--carry", default="none", choices=("none", "last", "all"),
                   help="earlier turns' reasoning sent back: none, the last turn's (carry_reasoning), or every turn's")
    p.add_argument("--grader-url", action="append", help="[image=]url, e.g. vllm=http://...:8765")
    p.add_argument("--fallback-submit", action="store_true",
                   help="grade an episode that ends without a submit on its last kernel that passed test")
    p.add_argument("--keep-reasoning", action="store_true",
                   help="save each assistant turn's reasoning text in the episode's info, for training rows")
    p.add_argument("--hint-policy", help='in-episode hints, off when unset (every held-out eval): JSON such as '
                   '{"self": "pool.jsonl", "teacher": "sol.jsonl.gz", "cues": true, "escalate_after": 3}, read on the '
                   'node that runs the environment')
    p.add_argument("--grader-backend", default="http", choices=("http", "modal"),
                   help="modal: the deployed assay-kernel-grader app of each task's grader image, in place of URLs")
    p.add_argument("--progress", help="a file to append one line to as each episode ends: its history's key, how it "
                   "ended and the time, so a running job counts its finished episodes and histories")
    p = sub.add_parser("pool")
    p.add_argument("trajectories")
    p.add_argument("out")
    p = sub.add_parser("summary")
    p.add_argument("trajectories")
    p.add_argument("--baseline", type=float, default=1.0)
    p = sub.add_parser("compare")
    p.add_argument("base")
    p.add_argument("trained")
    args = parser.parse_args(argv)
    if args.command == "rows":
        rows(args)
    elif args.command == "run":
        run(args, rest)
    elif args.command == "pool":
        pool(args)
    elif args.command == "summary":
        summary(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
