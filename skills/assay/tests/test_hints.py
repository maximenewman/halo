"""The hint policy's dispatch: a failure signature's first occurrence gets nothing, its repeat a cue, and an episode
that keeps failing without a passing test one structural hint, the model's own sibling before a teacher's."""

import ast

from assay.kernel.hints import CUES, HintPolicy, signature, wrapper_view

KERNEL = '''import torch
import triton
import triton.language as tl


@triton.jit
def _k(X, Y, N: tl.constexpr):
    """Doc."""
    i = tl.program_id(0)
    tl.store(Y + i, tl.load(X + i))


def entry(x):
    y = torch.empty_like(x)
    _k[(x.numel(),)](x.reshape(-1), y, x.numel())
    return y
'''
RANK = {"status": "runtime_error", "error": "ValueError: too many values to unpack (expected 2)"}
RANK_SHAPE = {"status": "wrong", "shapes": [{"detail": "output 0: shape [24, 4], want [2, 12, 4]"}]}
NAN = {"status": "wrong", "shapes": [{"detail": "output 0: 5 of 8 values are NaN where the reference has none"}]}
REFUSED = {"status": "refused", "violations": [{"rule": "host-compute", "line": 3, "detail": "x"}]}


def test_signatures():
    assert signature(RANK) == signature(RANK_SHAPE) == "rank"
    assert signature({"status": "wrong", "shapes": [{"detail": "output 0: shape [4, 3], want [4, 5]"}]}) == "shape"
    assert signature(NAN) == "nan"
    assert signature(REFUSED) == "refused:host-compute"
    assert signature({"status": "compile_error", "error": "module 'triton.language' has no attribute 'any'"}) == (
        "compile:tl-missing")
    assert signature({"status": "pass"}) is None
    assert signature({"status": "wrong"}) == "other:wrong"


def test_first_failure_gets_nothing_and_the_repeat_gets_its_cue_once():
    policy, state = HintPolicy(), {}
    assert policy.after("t", "test", RANK, state) is None
    assert policy.after("t", "test", RANK_SHAPE, state) == CUES["rank"]
    assert policy.after("t", "test", RANK, state) is None
    assert state["log"] == ["cue:rank"]


def test_submit_and_profile_never_get_hints():
    policy, state = HintPolicy(escalate_after=1), {}
    assert policy.after("t", "submit", RANK, state) is None
    assert policy.after("t", "submit", RANK, state) is None
    assert state == {}


def test_structural_hint_prefers_the_models_own_kernel_and_comes_once():
    policy, state = HintPolicy({"t": KERNEL}, {"t": "teacher"}, escalate_after=2), {}
    assert policy.after("t", "test", NAN, state) is None
    hint = policy.after("t", "bench", REFUSED, state)
    assert hint.startswith("Hint: an earlier attempt of yours")
    assert "tl.store" not in hint and "torch.empty_like(x)" in hint
    assert policy.after("t", "test", REFUSED, state) == CUES["refused:host-compute"]
    assert policy.after("t", "test", NAN, state) == CUES["nan"]
    assert state["log"] == ["self", "cue:refused:host-compute", "cue:nan"]


def test_teacher_kernel_when_no_sibling_and_none_after_a_pass():
    policy = HintPolicy({}, {"t": KERNEL}, escalate_after=1)
    assert policy.after("t", "test", NAN, {}).startswith("Hint: a reference solution")
    state = {}
    policy.after("t", "test", {"status": "pass"}, state)
    assert policy.after("t", "test", NAN, state) is None
    assert policy.after("u", "test", NAN, {}) is None


def test_wrapper_view_cuts_every_jit_body_and_parses():
    view = wrapper_view(KERNEL)
    ast.parse(view)
    assert "tl.store" not in view and '"""Doc."""' in view and "def entry(x):" in view
