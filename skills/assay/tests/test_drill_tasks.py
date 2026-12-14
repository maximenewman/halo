"""The drill tasks clear the held-out gate, and each carries a correct and a buggy Triton kernel that pass the static
checks, define the task's entry and differ from each other."""

from assay.kernel import drill_tasks
from assay.kernel.generated_ops import held_out_reason, held_out_signatures
from assay.kernel.languages import check_triton


def test_every_drill_is_kept_and_clears_the_held_out_gate():
    tasks, dropped, _controls = drill_tasks.build()
    assert dropped == {}
    assert len(tasks) == len(drill_tasks.DRILLS)
    held_out = held_out_signatures()
    assert all(held_out_reason(task, held_out) is None for task in tasks)


def test_controls_pair_a_correct_and_a_different_buggy_kernel_per_task():
    tasks, _dropped, controls = drill_tasks.build()
    entries = {task.task_id: task.entry for task in tasks}
    for task_id, entry in entries.items():
        mine = [c for c in controls if c["task_id"] == task_id]
        good = {c["kernel_src"] for c in mine if c["expect"] == "pass"}
        buggy = {c["kernel_src"] for c in mine if c["expect"] == "fail"}
        assert len(good) == 1 and len(buggy) == 1 and good != buggy, task_id
        for source in good | buggy:
            assert f"def {entry}(" in source, task_id
            assert check_triton(source, entry) == [], task_id


def test_shapes_reach_every_rank_and_both_sides_of_a_block():
    tasks = {task.task_id: task for task in drill_tasks.build()[0]}
    rank = tasks["drill-rank-channel-range"]
    ranks = {(s["b"] + s["c"] + s["s"] + s["t"]) % 2 for s in rank.hidden_shapes(seed=1, count=40)}
    assert ranks == {0, 1}
    lead = tasks["drill-rank-linear-bias-lastdim"]
    assert {(s["b"] + s["h"] + s["m"]) % 4 for s in lead.hidden_shapes(seed=1, count=40)} == {0, 1, 2, 3}
    offsets = tasks["drill-off-row-range"]
    widths = {2 ** s["p"] + s["d"] - 1 for s in offsets.hidden_shapes(seed=1, count=40)}
    assert any(w % 256 == 255 for w in widths) and any(w % 256 == 1 for w in widths)
