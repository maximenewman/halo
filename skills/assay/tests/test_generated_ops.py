"""The generated Lane A tasks never carry a held-out op set, a sigmoid-family gate or an MXFP4 format."""

import json

from assay.kernel import generated_ops
from assay.kernel import kernelbench
from assay.kernel.generated_ops import TASKS, build_tasks, held_out_reason, held_out_signatures
from assay.kernel.task import ShapeFamily, Task

HELD_OUT_ROWS = [json.loads(line) for line in generated_ops.HELD_OUT_TASKS.read_text().splitlines() if line.strip()]


def _task(reference_src: str, task_id: str = "gen-probe", **extra) -> Task:
    return Task(
        task_id=task_id,
        family="probe",
        entry="probe",
        signature="(x: torch.Tensor) -> torch.Tensor",
        reference_src=reference_src,
        inputs_src="",
        shapes=ShapeFamily({"m": (1, 2)}),
        visible=({"m": 1},),
        dtypes=("float32",),
        extra=extra,
    )


def test_every_held_out_reference_is_refused():
    held_out = held_out_signatures()
    for row in HELD_OUT_ROWS:
        assert held_out_reason(_task(row["reference_src"]), held_out) is not None, row["task_id"]


def test_no_generated_task_shares_a_held_out_op_set():
    held_out = held_out_signatures()
    assert {t.task_id for t in TASKS}.isdisjoint(r["task_id"] for r in HELD_OUT_ROWS)
    for task in TASKS:
        assert kernelbench.canonical_ops(task.reference_src) not in held_out, task.task_id
        assert held_out_reason(task, held_out) is None, task.task_id


def test_sigmoid_family_gates_are_refused_whatever_their_name():
    src = "\nimport torch\n\ndef reference(x, y):\n    return torch.nn.functional.silu(x) * y\n"
    assert held_out_reason(_task(src, gated=True, op="silu"), set()) == "sigmoid-gate"
    assert not any(t.extra.get("gated") and t.extra.get("op") in generated_ops.SIGMOID_GATES for t in TASKS)


def test_mxfp4_and_swiglu_names_are_refused():
    for token in ("mxfp4", "e2m1", "e8m0", "swiglu", "swish"):
        src = f"\nimport torch\n\ndef reference(x):\n    return x  # {token}\n"
        assert held_out_reason(_task(src), set()) == "banned-token", token


def test_a_held_out_op_set_drops_a_matching_candidate():
    kept, dropped = build_tasks({frozenset({"relu"})})
    assert dropped["gen-relu-plain"] == "held-out-ops"
    assert "gen-relu-plain" not in {t.task_id for t in kept}


def test_ids_are_unique_and_tasks_round_trip():
    ids = [t.task_id for t in TASKS]
    assert len(ids) == len(set(ids))
    for task in TASKS:
        assert Task.from_json(task.to_json()) == task


def test_no_generated_task_repeats_a_kernelbench_problem():
    passed, dropped = kernelbench.gate([t.to_json() for t in TASKS])
    assert not dropped
    assert len(passed) == len(TASKS)


def test_a_silu_spelled_as_x_sigmoid_x_matches_a_held_out_silu():
    spelled = "\nimport torch\n\ndef reference(x):\n    return x * torch.sigmoid(x)\n"
    named = "\nimport torch\n\ndef reference(x):\n    return torch.nn.functional.silu(x)\n"
    assert held_out_reason(_task(spelled), {kernelbench.canonical_ops(named)}) == "held-out-ops"
