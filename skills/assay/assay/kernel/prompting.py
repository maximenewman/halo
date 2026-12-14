"""The prompt a kernel episode reads: each KernelEnvironment arm's system prompt and the task card. The teacher round,
the RL config and the eval take both from here, so SFT rows, RL and the eval show the model one text. The primer and
the Triton reference are the routing census's own (`context_cards.py`), read without importing it, since it imports
vLLM."""

import ast
from pathlib import Path

CONTEXT_CARDS = Path(__file__).resolve().parents[3] / "agora" / "cluster" / "context_cards.py"
CODE_BLOCK_SENTENCE = " Answer with the complete file in one fenced code block."
_TOOL_FORMAT = "\n\nInstead of answering in a code block, use the tools: "
_SUBMIT_ONCE = (
    " Each takes the whole file as `kernel_src`. Call `submit` exactly once, with your best kernel: it ends the task, "
    "and a task that never submits scores 0."
)
TOOL_NOTES = {
    "single": (
        "\n\nInstead of answering in a code block, call `submit` once with the whole file as `kernel_src`. It is "
        "graded on hidden shapes, correct first, then faster."
    ),
    "timing": (
        _TOOL_FORMAT + "`compile`, `test` (correctness on the visible shapes), `bench` (correctness, then timing "
        "against the baseline on the visible shapes; at most 3 calls) and `submit` (graded on hidden shapes, correct "
        "first, then faster)." + _SUBMIT_ONCE
    ),
    "profile": (
        _TOOL_FORMAT + "`compile`, `test` (correctness on the visible shapes), `bench` (correctness, then timing "
        "against the baseline on the visible shapes; at most 3 calls), `profile` (per-kernel GPU times and Nsight "
        "Compute metrics on one visible shape; at most 2 calls) and `submit` (graded on hidden shapes, correct first, "
        "then faster)." + _SUBMIT_ONCE
    ),
}


def census_constants() -> dict[str, str]:
    """`SYSTEM` and `TRITON_REFERENCE` as the census's card builder defines them."""
    tree = ast.parse(CONTEXT_CARDS.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("SYSTEM", "TRITON_REFERENCE"):
                out[name] = ast.literal_eval(node.value)
    return out


def system_prompt(arm: str) -> str:
    """The census primer without its code-block instruction, then the arm's tool note with the environment's limits."""
    system = census_constants()["SYSTEM"]
    if CODE_BLOCK_SENTENCE not in system:
        raise ValueError("the census SYSTEM no longer carries the code-block sentence the tool format removes")
    return system.replace(CODE_BLOCK_SENTENCE, "") + TOOL_NOTES[arm]


def card(task, reference: str | None = None) -> str:
    """The task block, the regime block when the task has one, and the Triton reference (the census's by default)."""
    shapes = ", ".join(f"{d} in [{lo}, {hi}]" for d, (lo, hi) in task.shapes.dims.items())
    blocks = [
        f"Task {task.task_id}: write a triton kernel `{task.entry}{task.signature}` equal to this PyTorch reference.\n\n"
        f"{task.reference_src.strip()}\n\nShapes: {shapes}. Dtypes: {', '.join(task.dtypes)}.\n\n{task.notes}"
    ]
    if task.extra.get("regime"):
        blocks.append(task.extra["regime"])
    blocks.append(census_constants()["TRITON_REFERENCE"] if reference is None else reference)
    return "\n\n".join(blocks)
