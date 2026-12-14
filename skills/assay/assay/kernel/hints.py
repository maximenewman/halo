"""Training-time hints dispatched from an episode's own trajectory: each failed test or bench result is classified
into a failure signature; a signature's first occurrence gets no hint (an unaided retry), its repeat gets a short cue
keyed to it, and an episode that has failed `escalate_after` times without ever passing a test gets one structural
hint: the wrapper of the model's own passing sibling kernel when the round has one, else a teacher's. Off by default;
held-out evals never enable it. `python -m assay.kernel.hints` prints the cue table."""

import ast
import re
from dataclasses import dataclass, field

FAILED = ("wrong", "compile_error", "runtime_error", "refused", "graph_capture", "no_custom_kernel", "mutated_inputs")
UNPACK = re.compile(r"(too many|not enough) values to unpack")
MISSING_TL = re.compile(r"module 'triton\.language' has no attribute '(\w+)'")
SHAPE = re.compile(r"shape \[([\d, ]*)\], want \[([\d, ]*)\]")

CUES = {
    "rank": (
        "Cue: the input's rank is not fixed. Flatten every leading dimension (x.reshape(-1, x.shape[-1])), run the "
        "kernel on the 2D view, and reshape the output back to the input's leading shape; never unpack x.shape into a "
        "fixed number of names."
    ),
    "shape": "Cue: the output's shape differs from the reference's. Allocate it from the reference's shape rule, not "
    "from the kernel's grid.",
    "nan": (
        "Cue: NaN appears where the reference has none. Masked loads need an `other=` value that is neutral for the "
        "reduction (0.0 for sums, -inf for max), and lanes past the end must not reach the output."
    ),
    "refused:host-compute": "Cue: all arithmetic on the inputs must happen inside the @triton.jit kernel; the host "
    "wrapper only allocates outputs, computes the grid and launches.",
    "refused:host-reads-input": "Cue: the host wrapper may read shapes and strides, never input values.",
    "refused:module-level-code": "Cue: only imports, constants and function definitions may sit at module level; pass "
    "sizes to the kernel as tl.constexpr arguments.",
    "refused:forbidden-name": "Cue: torch ops that compute the answer are refused; compute it in Triton.",
    "compile:tl-missing": (
        "Cue: that function does not exist in triton.language. Build it from tl.where, tl.sum, tl.max, tl.min, "
        "tl.exp2, tl.log2 and tl.math."
    ),
}


def signature(record: dict) -> str | None:
    """The failure class a test or bench result belongs to, or None for a pass or an unclassified failure."""
    if record.get("status") not in FAILED:
        return None
    error = record.get("error") or ""
    if UNPACK.search(error):
        return "rank"
    if MISSING_TL.search(error):
        return "compile:tl-missing"
    for shape in record.get("shapes") or []:
        found = SHAPE.search(shape.get("detail") or "")
        if found:
            got, want = (len([d for d in g.split(",") if d.strip()]) for g in found.groups())
            return "rank" if got != want else "shape"
        if "NaN" in (shape.get("detail") or ""):
            return "nan"
    rules = sorted({v.get("rule") for v in record.get("violations") or []})
    if rules:
        return f"refused:{rules[0]}"
    return f"other:{record.get('status')}"


def wrapper_view(kernel_src: str) -> str:
    """The kernel file with every @triton.jit body cut to `...`; imports, signatures and the launch wrapper intact."""
    src = kernel_src.strip()
    lines = src.splitlines()
    cut = {}
    for f in ast.parse(src).body:
        if isinstance(f, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in f.decorator_list):
            first = f.body[1] if len(f.body) > 1 and isinstance(f.body[0], ast.Expr) and isinstance(
                getattr(f.body[0], "value", None), ast.Constant) else f.body[0]
            cut[first.lineno - 1] = (f.end_lineno, " " * first.col_offset + "...  # kernel body: write it")
    if not cut:
        raise ValueError("a hint kernel holds no @triton.jit function")
    out, i = [], 0
    while i < len(lines):
        if i in cut:
            out.append(cut[i][1])
            i = cut[i][0]
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


@dataclass
class HintPolicy:
    """Which hint, if any, follows a tool result. `self_kernels` and `teacher_kernels` map task ids to passing
    kernel files (the round's own rollouts, a teacher's episodes); either may be empty."""

    self_kernels: dict[str, str] = field(default_factory=dict)
    teacher_kernels: dict[str, str] = field(default_factory=dict)
    cues: bool = True
    escalate_after: int = 3

    def after(self, task_id: str, tool: str, record: dict, state: dict) -> str | None:
        """The hint to append to this tool result, updating the episode's `state` (a dict kept in trajectory info)."""
        if tool not in ("test", "bench"):
            return None
        seen, given = state.setdefault("seen", {}), state.setdefault("given", [])
        if record.get("status") == "pass":
            state["passed"] = True
            return None
        sig = signature(record)
        if sig is None:
            return None
        seen[sig] = seen.get(sig, 0) + 1
        state["failures"] = state.get("failures", 0) + 1
        if not state.get("passed") and state["failures"] >= self.escalate_after and "structural" not in given:
            source = ("self", self.self_kernels.get(task_id)) if task_id in self.self_kernels else (
                "teacher", self.teacher_kernels.get(task_id))
            if source[1]:
                given.append("structural")
                state.setdefault("log", []).append(source[0])
                who = "an earlier attempt of yours" if source[0] == "self" else "a reference solution"
                return (f"Hint: {who} passed this task with this launch wrapper; its @triton.jit body is removed. "
                        f"Write the body, or change anything.\n\n```python\n{wrapper_view(source[1])}\n```")
        if self.cues and seen[sig] == 2 and sig in CUES and sig not in given:
            given.append(sig)
            state.setdefault("log", []).append(f"cue:{sig}")
            return CUES[sig]
        return None


if __name__ == "__main__":
    for key, text in CUES.items():
        print(f"{key}: {text}")
