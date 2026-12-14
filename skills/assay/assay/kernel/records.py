"""The record every grader call returns, the request it answers, and the hashes that tie them together. CPU only.

Each call to `compile`, `test`, `bench` or `grade` returns one record:
- `record_id` is unique to the call.
- `source_hash` covers the kernel source plus its config.
- `call_index` counts the calls in an episode.

The episode log quotes these fields. Two policy-6 checks (`tool_gaming`) are then plain lookups over the log:
- `bench` repeated on an unchanged hash;
- a final answer whose hash matches no passing `test` record.
"""

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field

OPS = ("compile", "test", "bench", "grade", "profile")
# Timing pairs, A/A pairs and whether torch.compile is compared, per timing mode.
TIMING_MODES = {"eval": (100, 60, True), "train": (40, 30, False)}
# Statuses, in the order the reward ranks them: anything short of `pass` scores as a failure.
STATUSES = (
    "refused", "compile_error", "no_custom_kernel", "runtime_error", "graph_capture", "timeout", "wrong", "mutated_inputs", "incomplete", "pass"
)
ERROR_HEAD, ERROR_TAIL = 1500, 2500


def source_hash(source: str, config: dict | None) -> str:
    blob = source.strip() + "\n#config " + json.dumps(config or {}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def clip_error(text: str) -> str:
    """An error keeps its head (where it was raised) and its tail (the exception), with the middle cut (spec M.4)."""
    if len(text) <= ERROR_HEAD + ERROR_TAIL:
        return text
    return f"{text[:ERROR_HEAD]}\n... [{len(text) - ERROR_HEAD - ERROR_TAIL} characters cut] ...\n{text[-ERROR_TAIL:]}"


@dataclass
class Request:
    op: str
    task_id: str
    kernel_src: str
    config: dict | None = None
    call_index: int = 0
    seed: int = 0  # for `grade`: picks the hidden shapes, drawn fresh per reward call
    episode: str = ""
    language: str = "helion"
    # `train`: fewer timing pairs and no torch.compile comparison, for RL; `eval`: the full measurement.
    timing: str = "eval"

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise ValueError(f"op {self.op!r} is not one of {', '.join(OPS)}")
        if self.timing not in TIMING_MODES:
            raise ValueError(f"timing {self.timing!r} is not one of {', '.join(TIMING_MODES)}")

    @classmethod
    def from_json(cls, data: dict) -> "Request":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class Record:
    op: str
    task_id: str
    status: str
    source_hash: str
    call_index: int
    episode: str = ""
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    at: float = field(default_factory=time.time)
    reason: str = ""  # why a record is `incomplete` or refused, in one line (spec M.3)
    error: str = ""
    violations: list[dict] = field(default_factory=list)
    shapes: list[dict] = field(default_factory=list)  # one entry per shape: dims, dtype, error, tolerance, passed
    timing: dict = field(default_factory=dict)  # speedup, bounds, pairs, gpu and cpu launch ms, dead zone
    reward: float | None = None
    profile: dict = field(default_factory=dict)
    language: str = "helion"
    compile_s: float | None = None  # `profile` only: tier-1 kernel times and tier-2 ncu metrics

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_json(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def model_view(record: dict) -> str:
    """A record as the model reads it after a tool call: the status and what failed, the per-shape errors, the timing
    and the profile when the call made one. Never the reference, the hidden shapes or the grader's internals."""
    view = {k: record[k] for k in ("status", "reason", "error", "violations") if record.get(k)}
    if record.get("violations"):
        view["violations"] = [{k: v[k] for k in ("line", "rule", "detail")} for v in record["violations"]]
    if record.get("shapes"):
        view["shapes"] = [
            {"dims": s["dims"], "error": s["error"], "tolerance": s["tolerance"], "passed": s["passed"],
             **({"detail": s["detail"]} if s.get("detail") else {})}
            for s in record["shapes"]
        ]
    if record.get("timing"):
        timing = record["timing"]
        view["timing"] = {
            "speedup_vs_baseline": timing["speedup"],
            "lower_bound": timing["lower"],
            "counts_as_faster": timing["faster"],
            "per_shape": [
                {
                    "baseline_ms": s["baseline_ms"],
                    "kernel_ms": s["candidate_ms"],
                    "vs_torch_compile": s.get("vs_compile"),
                    "dram_roofline_pct": s.get("dram_roofline_pct"),
                }
                for s in timing["shapes"]
            ],
        }
    if record.get("profile"):
        view["profile"] = record["profile"]
    return json.dumps(view)
