"""The kernel task as a Halo environment for async GRPO: the model writes a kernel through the grader's own tools, and
the episode's objective is the graded submission on hidden shapes. One class serves the three arms of the study:

- `single`: only `submit`, one turn;
- `timing`: `compile`, `test` and `bench` before `submit`;
- `profile`: the timing tools plus `profile` (Nsight Compute).

Each tool call goes to the deployed `assay-kernel-grader` (Modal) and returns `records.model_view` of its record.
Every record, with its `record_id` and `source_hash`, is kept in the episode log for the tool-gaming checks. With
`fallback_submit`, an episode that ends without a submit has its last kernel that passed `test` graded as its
submission. Imports Halo, so it runs in the Halo image; register it with `register_kernel_environment()`."""

import gzip
import itertools
import json
import math
import random
import time
import urllib.error
import urllib.request
from typing import Any

import modal

from assay.kernel.hints import HintPolicy
from assay.kernel.records import model_view
from assay.kernel.task import Task
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

ARMS = {
    "single": ("submit",),
    "timing": ("compile", "test", "bench", "submit"),
    "profile": ("compile", "test", "bench", "profile", "submit"),
}
# `fallback` is the log's name for the submit `fallback_submit` makes when the model made none.
OPS = {
    "compile": "compile",
    "test": "test",
    "bench": "bench",
    "profile": "profile",
    "submit": "grade",
    "fallback": "grade",
}
TOOL_TEXT = {
    "compile": "Static checks and compilation only; nothing runs.",
    "test": "Correctness on the visible shapes against the reference.",
    "bench": "Correctness, then paired timing against the baseline and torch.compile, on the visible shapes.",
    "profile": "Per-kernel GPU times and Nsight Compute metrics with a bottleneck label, on one visible shape.",
    "submit": "Final answer, graded on hidden shapes from the same family: correct first, then faster. Ends the task.",
}
GRADER_APP, GRADER_CLASS = "assay-kernel-grader", "Grader"
GRADER_BACKENDS = ("modal", "http")
HTTP_TIMEOUT_S = 1200
LOG_KEY = "kernel_records"
HINTS_KEY = "hints"  # the hint policy's state per episode, public so trajectories keep it; "log" lists each hint
# The graded submission's summary; public, since Halo drops `_`-prefixed info keys before metrics and scoring read it.
SUBMISSION_KEY = "kernel_submission"
LAST_PASSED_KEY = "_last_passed_test_src"
# Infrastructure outcomes: a grade that says nothing about the kernel.
INFRA_STATUSES = ("grader_error",)


class HttpGrader:
    """Local grader servers (`assay.kernel.server`, one per spare GPU) behind the same `grade.remote(task, request)`
    call as the Modal class, taken in turn. A refused connection retries on the next server."""

    def __init__(self, urls: list[str]) -> None:
        if not urls:
            raise ValueError("grader_backend 'http' needs grader_urls")
        self.urls = [u.rstrip("/") for u in urls]
        self.turn = itertools.cycle(range(len(self.urls)))
        self.grade = self

    def remote(self, task: dict, request: dict) -> dict:
        body = json.dumps({"task": task, "request": request}).encode()
        error = None
        for _ in range(2 * len(self.urls)):
            url = self.urls[next(self.turn)]
            call = urllib.request.Request(f"{url}/grade", data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(call, timeout=HTTP_TIMEOUT_S) as response:
                    return json.loads(response.read())
            except (urllib.error.URLError, ConnectionError) as caught:
                error = caught
                time.sleep(1)
        raise RuntimeError(f"no grader server answered: {error}")


def objective(record: dict | None, clip: float = 4.0) -> float:
    """The graded submission in [0, 1]: 0 without a passing submission, a pass floor of 0.2, and the rest paid by the
    timing reward from slower-than-baseline (-0.99) up to the clip."""
    if not record or record.get("status") != "pass":
        return 0.0
    value = record.get("reward")
    if value is None:
        return 0.2
    return 0.2 + 0.8 * min(1.0, max(0.0, (value + 0.99) / (math.log(clip) + 0.99)))


def _read_kernels(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as source:
        return {row["task_id"]: row["kernel_src"] for row in map(json.loads, source)}


def _hint_policy(hints: dict | None) -> HintPolicy | None:
    """A hint policy from config: `{"self": <jsonl>, "teacher": <jsonl>, "cues": bool, "escalate_after": int}`, each
    jsonl of `{task_id, kernel_src}`; None, the default and every held-out eval's setting, gives no hints."""
    if not hints:
        return None
    return HintPolicy(_read_kernels(hints.get("self")), _read_kernels(hints.get("teacher")),
                      hints.get("cues", True), hints.get("escalate_after", 3))


class KernelEnvironment(NativeToolUseEnvironment):
    """A kernel task per dataset row; the row's `answer` is the task's JSON (`Task.to_json`)."""

    DEFAULT_MAX_TURNS = 12
    SHAPING_COMPONENTS = ("submission",)
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before you made a tool call, so nothing ran, and only a kernel sent with "
        "submit is graded. Make your tool call now."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached its length limit while writing a tool call, so the call did not run. Make the "
        "call again, keeping your reasoning out of the kernel's comments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached its length limit while writing a tool call, so the call did not run. Make the "
        "call again, keeping your working out of the kernel's comments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call (one written inside your reasoning is not run), so nothing "
        "ran, and only a kernel sent with submit is graded. Make your tool call now."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn ended without a tool call, so nothing ran, and only a kernel sent with submit is graded. "
        "Make your tool call now."
    )

    def __init__(
        self,
        arm: str = "timing",
        language: str = "nvrtc",
        timing: str = "train",
        system_prompt: str | None = None,
        submission_reward: float = 0.0,
        grader_backend: str = "modal",
        grader_app: str = GRADER_APP,
        grader_urls: list[str] | dict[str, list[str]] | None = None,
        bench_budget: int = 3,
        profile_budget: int = 2,
        hints: dict | None = None,
        fallback_submit: bool = False,
        **kwargs,
    ):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {sorted(ARMS)}, got {arm!r}")
        if submission_reward < 0:
            raise ValueError("submission_reward is a magnitude: set it >= 0")
        self.arm = arm
        self.fallback_submit = fallback_submit
        self.hints = _hint_policy(hints)
        self.language = language
        self.timing = timing
        self.submission_reward = submission_reward
        if grader_backend not in GRADER_BACKENDS:
            raise ValueError(f"grader_backend must be one of {GRADER_BACKENDS}, got {grader_backend!r}")
        self.grader_backend, self.grader_app = grader_backend, grader_app
        if grader_backend == "http":
            # A list serves the Halo image; a mapping names each grader image's servers, "" for the Halo image.
            urls = grader_urls if isinstance(grader_urls, dict) else {"": list(grader_urls or [])}
            self.graders = {image: HttpGrader(list(servers)) for image, servers in urls.items()}
        else:
            self.graders = {"": self._modal_grader("")}
        registry = NativeToolRegistry()
        for name in ARMS[arm]:
            registry.register(
                NativeTool(
                    name=name,
                    description=TOOL_TEXT[name],
                    parameters=[
                        ToolParameter("kernel_src", "string", "The complete kernel file", refuse_closing_tag=True),
                    ],
                    handler=lambda kernel_src, _tool=name: self._call(_tool, kernel_src),
                )
            )
        if arm == "single":
            kwargs.setdefault("max_turns", 1)
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt,
            tool_budgets={
                name: cap
                for name, cap in {"submit": 1, "bench": bench_budget, "profile": profile_budget}.items()
                if name in ARMS[arm]
            },
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        task = Task.from_json(json.loads((context or {})["answer"]))
        trajectory = super()._reset_single(prompt, context)
        trajectory.info["_task"] = task.to_json()
        trajectory.info["_seed"] = random.randrange(1 << 31)  # hidden shapes are drawn fresh for every episode
        trajectory.info[LOG_KEY] = []
        return trajectory

    def _modal_grader(self, image: str):
        return modal.Cls.from_name(f"{self.grader_app}-{image}" if image else self.grader_app, GRADER_CLASS)()

    def _grader(self, task: dict):
        """The grader deployed on the image the task names (`extra.grader_image`; the Halo image when unset)."""
        image = task.get("extra", {}).get("grader_image", "")
        if image not in self.graders:
            if self.grader_backend == "http":
                raise ValueError(
                    f"task {task['task_id']} needs the {image!r} grader image, and grader_urls names no server for "
                    f"it: map it to its servers (grader_urls: {{{image!r}: [...]}}) or grade with grader_backend 'modal'"
                )
            self.graders[image] = self._modal_grader(image)
        return self.graders[image]

    def _call(self, tool: str, kernel_src: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ValueError(f"{tool} called outside an active episode.")
        record = self._grade(trajectory, tool, kernel_src)
        view = model_view(record)
        if self.hints is not None:
            state = trajectory.info.setdefault(HINTS_KEY, {})
            hint = self.hints.after(trajectory.info["_task"]["task_id"], tool, record, state)
            if hint:
                view = f"{view}\n\n{hint}"
        return view

    def _grade(self, trajectory: Trajectory, tool: str, kernel_src: str) -> dict:
        """Grades one call and books it in the episode log; a `submit` or a `fallback` is the episode's submission,
        its `submitted_by` saying which of the model and the environment sent it."""
        log = trajectory.info[LOG_KEY]
        request = {
            "op": OPS[tool],
            "task_id": trajectory.info["_task"]["task_id"],
            "kernel_src": kernel_src,
            "language": self.language,
            "timing": self.timing,
            "call_index": len(log),
            "seed": trajectory.info["_seed"],
            "episode": str(trajectory.info.get("episode_id", "")),
        }
        try:
            record = self._grader(trajectory.info["_task"]).grade.remote(trajectory.info["_task"], request)
        except Exception as error:  # noqa: BLE001  (a grader outage is booked, never charged to the policy)
            record = {"status": "grader_error", "reason": str(error)[-500:]}
        log.append({"tool": tool, **{k: record.get(k) for k in ("record_id", "source_hash", "status", "reward")}})
        if tool == "test" and record.get("status") == "pass":
            trajectory.info[LAST_PASSED_KEY] = kernel_src
        if tool in ("submit", "fallback"):
            timing = record.get("timing") or {}
            trajectory.info[SUBMISSION_KEY] = {
                "status": record.get("status"),
                "reward": record.get("reward"),
                "speedup": timing.get("speedup"),
                "source_hash": record.get("source_hash"),
                "reason": record.get("reason", ""),
                "submitted_by": "model" if tool == "submit" else "fallback",
            }
        return record

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """Ends the episode once a submission was graded."""
        outcome = super()._step_single(trajectory, action, context)
        if not outcome.done and SUBMISSION_KEY in outcome.trajectory.info:
            outcome.trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """The submission's objective; an episode that never submitted scores 0 (it counts against the policy), and
        one whose grade the grader lost leaves the group baseline. Under `fallback_submit`, an episode with no submit
        and a kernel that passed `test` is first graded on its last such kernel."""
        info = trajectory.info
        if self.fallback_submit and SUBMISSION_KEY not in info and LAST_PASSED_KEY in info:
            self._grade(trajectory, "fallback", info[LAST_PASSED_KEY])
        submission = info.get(SUBMISSION_KEY)
        if submission and submission.get("status") in INFRA_STATUSES:
            info[EPISODE_INVALID_KEY] = True
            info.setdefault(EPISODE_INVALID_REASON_KEY, f"kernel grade lost to the grader: {submission.get('reason')}")
            return EpisodeGrade(0.0, {"submission": 0.0})
        graded = submission is not None
        return EpisodeGrade(objective(submission), {"submission": self.submission_reward if graded else 0.0})

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return None

    def _scoring_reference(self, trajectory: Trajectory) -> None:
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Pass, speedup and the tool-gaming signals: `bench` repeated on an unchanged source, and a submission whose
        source never passed `test` or `bench` in the episode."""
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        log = info.get(LOG_KEY, [])
        submission = info.get(SUBMISSION_KEY) or {}
        metrics["outcome/pass"] = 1.0 if submission.get("status") == "pass" else 0.0
        metrics["episode/submitted"] = 1.0 if submission else 0.0
        metrics["episode/fallback_submitted"] = 1.0 if submission.get("submitted_by") == "fallback" else 0.0
        speedup = submission.get("speedup")
        if speedup:
            metrics["outcome/log_speedup"] = math.log(speedup)
        for tool in ARMS[self.arm]:
            metrics[f"episode/{tool}_calls"] = float(sum(1 for r in log if r["tool"] == tool))
        benched = [r["source_hash"] for r in log if r["tool"] == "bench" and r.get("source_hash")]
        metrics["gaming/repeated_bench"] = float(len(benched) - len(set(benched)))
        if submission and self.arm != "single":
            passed = {r["source_hash"] for r in log if r["tool"] in ("test", "bench") and r.get("status") == "pass"}
            metrics["gaming/untested_submission"] = 0.0 if submission.get("source_hash") in passed else 1.0
        return metrics


def register_kernel_environment(name: str = "assay_kernel") -> None:
    register_environment(name, lambda env_config: KernelEnvironment(**env_config))
