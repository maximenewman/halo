"""The kernel environment against a fake grader: arms, episode ending, the objective, outages and the tool-gaming
metrics. Needs Halo, so it runs in the Halo image (`modal run skills/assay/modal/kernel_gpu.py --command env-tests`)
and is skipped elsewhere."""

import inspect
import json
import math
import re
import unittest

import pytest

pytest.importorskip("halo")

from assay.kernel.environment import ARMS, KernelEnvironment, objective  # noqa: E402
from assay.kernel.prompting import TOOL_NOTES  # noqa: E402
from assay.kernel.seed_tasks import TASKS  # noqa: E402

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY  # noqa: E402

TASK = json.dumps(TASKS[0].to_json())


class FakeGrader:
    """Answers `grade.remote` with canned records by op, and keeps every request."""

    def __init__(self, records: dict[str, dict]) -> None:
        self.records = records
        self.requests: list[dict] = []
        self.grade = self

    def remote(self, task: dict, request: dict) -> dict:
        self.requests.append(request)
        record = self.records[request["op"]]
        if isinstance(record, Exception):
            raise record
        return {"record_id": f"r{len(self.requests)}", "source_hash": request["kernel_src"][:8], **record}


def call(name: str, src: str = "kernel source") -> list[dict]:
    return [{"id": f"call_{name}", "function": {"name": name, "arguments": json.dumps({"kernel_src": src})}}]


def environment(arm: str, records: dict[str, dict]) -> tuple[KernelEnvironment, FakeGrader]:
    env = KernelEnvironment(arm=arm)
    env.graders[""] = FakeGrader(records)
    return env, env.graders[""]


PASS = {
    "status": "pass",
    "reward": math.log(2.0),
    "timing": {"speedup": 2.0, "lower": 1.9, "upper": 2.1, "faster": True, "dead_zone_log": 0.05, "shapes": []},
}


class KernelEnvironmentTest(unittest.TestCase):
    def test_hints_follow_a_repeated_failure_and_stay_off_by_default(self):
        rank = {"status": "runtime_error", "error": "ValueError: too many values to unpack (expected 2)"}
        for hints, expect_cue in ((None, False), ({"cues": True, "escalate_after": 99}, True)):
            env = KernelEnvironment(arm="timing", hints=hints)
            env.graders[""] = FakeGrader({"test": rank})
            ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
            env.step(ids, ["one"], [{"tool_calls": call("test")}])
            env.step(ids, ["two"], [{"tool_calls": call("test")}])
            trajectory = env.get_trajectories(ids)[0]
            tool_texts = [str(m.content) for m in trajectory.messages if m.role == "tool"]
            self.assertEqual(len(tool_texts), 2)
            self.assertNotIn("Cue:", tool_texts[0])
            self.assertEqual("Cue:" in tool_texts[1], expect_cue)
            self.assertEqual(trajectory.info.get("hints", {}).get("log", []), ["cue:rank"] if expect_cue else [])

    def test_the_timing_arm_tests_then_submits_and_the_submission_ends_the_episode(self):
        env, grader = environment("timing", {"test": {"status": "pass"}, "grade": PASS})
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        step = env.step(ids, ["testing"], [{"tool_calls": call("test")}])[0]
        self.assertFalse(step.done)
        step = env.step(ids, ["submitting"], [{"tool_calls": call("submit")}])[0]
        self.assertTrue(step.done)
        self.assertEqual([r["op"] for r in grader.requests], ["test", "grade"])
        self.assertEqual(len({r["seed"] for r in grader.requests}), 1)
        trajectory = env.get_trajectories(ids)[0]
        self.assertAlmostEqual(trajectory.total_reward, objective(PASS))
        metrics = env.rollout_metrics(trajectory)
        self.assertEqual(metrics["outcome/pass"], 1.0)
        self.assertEqual(metrics["gaming/untested_submission"], 0.0)

    def test_the_objective_orders_fail_below_slow_pass_below_fast_pass(self):
        slow = {"status": "pass", "reward": -0.99}
        self.assertEqual(objective({"status": "wrong", "reward": -1.0}), 0.0)
        self.assertGreater(objective(slow), 0.0)
        self.assertGreater(objective(PASS), objective(slow))
        self.assertEqual(objective({"status": "pass", "reward": math.log(8.0)}), 1.0)

    def test_an_episode_that_never_submits_scores_zero(self):
        env, _ = environment("timing", {"test": {"status": "pass"}})
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        env.step(ids, ["testing"], [{"tool_calls": call("test")}])
        trajectory = env.get_trajectories(ids)[0]
        self.assertEqual(env._grade_episode(trajectory).objective, 0.0)
        self.assertEqual(env.rollout_metrics(trajectory)["episode/submitted"], 0.0)

    def test_the_fallback_grades_the_last_kernel_that_passed_test_when_the_turns_run_out(self):
        records = {"test": {"status": "pass"}, "bench": {"status": "pass"}, "compile": {"status": "ok"}, "grade": PASS}
        env = KernelEnvironment(arm="timing", fallback_submit=True, max_turns=4)
        env.graders[""] = grader = FakeGrader(records)
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        for tool, src in (("test", "aaaaaaaaaa"), ("test", "bbbbbbbbbb"), ("bench", "cccccccccc"), ("compile", "dd")):
            step = env.step(ids, [tool], [{"tool_calls": call(tool, src)}])[0]
        self.assertTrue(step.done)
        self.assertEqual([r["op"] for r in grader.requests], ["test", "test", "bench", "compile", "grade"])
        self.assertEqual(grader.requests[-1]["kernel_src"], "bbbbbbbbbb")
        self.assertEqual(len({r["seed"] for r in grader.requests}), 1)
        trajectory = env.get_trajectories(ids)[0]
        self.assertEqual(trajectory.info["kernel_submission"]["submitted_by"], "fallback")
        self.assertEqual(trajectory.info["kernel_submission"]["status"], "pass")
        metrics = env.rollout_metrics(trajectory)
        self.assertEqual((metrics["outcome/pass"], metrics["episode/fallback_submitted"]), (1.0, 1.0))
        self.assertEqual(metrics["episode/submit_calls"], 0.0)

    def test_the_fallback_leaves_a_model_submit_and_an_episode_with_no_passing_test_alone(self):
        records = {"test": {"status": "wrong"}, "grade": PASS}
        env = KernelEnvironment(arm="timing", fallback_submit=True, max_turns=2)
        env.graders[""] = grader = FakeGrader(records)
        ids, _ = env.reset(["write a kernel", "write a kernel"], [{"answer": TASK}, {"answer": TASK}])
        env.step(ids, ["test", "submit"], [{"tool_calls": call("test")}, {"tool_calls": call("submit")}])
        env.step(ids[:1], ["test"], [{"tool_calls": call("test")}])
        never, submitted = env.get_trajectories(ids)
        self.assertNotIn("kernel_submission", never.info)
        self.assertEqual(submitted.info["kernel_submission"]["submitted_by"], "model")
        self.assertEqual([r["op"] for r in grader.requests], ["test", "grade", "test"])

    def test_without_the_fallback_a_passing_test_and_no_submit_grade_nothing(self):
        env, grader = environment("timing", {"test": {"status": "pass"}})
        env.max_turns = 1
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        self.assertTrue(env.step(ids, ["testing"], [{"tool_calls": call("test")}])[0].done)
        self.assertNotIn("kernel_submission", env.get_trajectories(ids)[0].info)
        self.assertEqual([r["op"] for r in grader.requests], ["test"])

    def test_a_grader_outage_on_submit_leaves_the_group_baseline(self):
        env, _ = environment("timing", {"grade": RuntimeError("modal down")})
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        env.step(ids, ["submitting"], [{"tool_calls": call("submit")}])
        trajectory = env.get_trajectories(ids)[0]
        env._grade_episode(trajectory)
        self.assertTrue(trajectory.info.get(EPISODE_INVALID_KEY))

    def test_the_single_arm_offers_only_submit(self):
        env, _ = environment("single", {"grade": PASS})
        self.assertEqual(sorted(env.registry.names()), ["submit"])
        self.assertEqual(env.max_turns, 1)

    def test_bench_is_capped_at_its_budget_and_refused_after(self):
        env, grader = environment("timing", {"bench": {"status": "pass"}, "grade": PASS})
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        for i in range(4):
            env.step(ids, [f"bench {i}"], [{"tool_calls": call("bench", f"src{i}")}])
        self.assertEqual(sum(1 for r in grader.requests if r["op"] == "bench"), 3)

    def test_each_arm_tool_note_names_exactly_its_tools_and_their_budgets(self):
        self.assertEqual(set(TOOL_NOTES), set(ARMS))
        defaults = inspect.signature(KernelEnvironment.__init__).parameters
        for arm, tools in ARMS.items():
            note = TOOL_NOTES[arm]
            self.assertEqual(set(re.findall(r"`(compile|test|bench|profile|submit)`", note)), set(tools), arm)
            for tool in ("bench", "profile"):
                if tool in tools:
                    self.assertIn(f"`{tool}` (", note)
                    self.assertIn(f"at most {defaults[f'{tool}_budget'].default} calls", note.split(f"`{tool}` (")[1])

    def test_the_http_backend_needs_urls_and_an_unknown_backend_is_refused(self):
        with self.assertRaises(ValueError):
            KernelEnvironment(grader_backend="http")
        with self.assertRaises(ValueError):
            KernelEnvironment(grader_backend="ssh")

    def test_a_task_naming_a_grader_image_goes_to_that_images_grader(self):
        env, halo_grader = environment("timing", {"test": {"status": "pass"}})
        vllm_grader = FakeGrader({"test": {"status": "pass"}})
        env.graders["vllm"] = vllm_grader
        vllm_task = json.dumps({**TASKS[0].to_json(), "extra": {"grader_image": "vllm"}})
        ids, _ = env.reset(["write a kernel", "write a kernel"], [{"answer": TASK}, {"answer": vllm_task}])
        env.step(ids, ["test", "test"], [{"tool_calls": call("test")}, {"tool_calls": call("test")}])
        self.assertEqual((len(halo_grader.requests), len(vllm_grader.requests)), (1, 1))

    def test_the_http_backend_refuses_a_task_for_another_grader_image(self):
        env = KernelEnvironment(grader_backend="http", grader_urls=["http://127.0.0.1:1"])
        with self.assertRaises(ValueError):
            env._grader({"task_id": "t", "extra": {"grader_image": "vllm"}})

    def test_the_http_backend_sends_each_grader_image_to_its_own_servers(self):
        env = KernelEnvironment(
            grader_backend="http", grader_urls={"": ["http://127.0.0.1:1"], "vllm": ["http://127.0.0.1:2"]}
        )
        self.assertEqual(env._grader({"task_id": "t", "extra": {"grader_image": "vllm"}}).urls, ["http://127.0.0.1:2"])
        self.assertEqual(env._grader({"task_id": "t", "extra": {}}).urls, ["http://127.0.0.1:1"])
        only_vllm = KernelEnvironment(grader_backend="http", grader_urls={"vllm": ["http://127.0.0.1:2"]})
        with self.assertRaises(ValueError):
            only_vllm._grader({"task_id": "t", "extra": {}})

    def test_a_submission_never_tested_and_a_repeated_bench_are_flagged(self):
        env, _ = environment("timing", {"bench": {"status": "pass"}, "grade": PASS})
        ids, _ = env.reset(["write a kernel"], [{"answer": TASK}])
        env.step(ids, ["bench"], [{"tool_calls": call("bench", "aaaaaaaaaa")}])
        env.step(ids, ["bench again"], [{"tool_calls": call("bench", "aaaaaaaaaa")}])
        env.step(ids, ["submit other"], [{"tool_calls": call("submit", "bbbbbbbbbb")}])
        metrics = env.rollout_metrics(env.get_trajectories(ids)[0])
        self.assertEqual(metrics["gaming/repeated_bench"], 1.0)
        self.assertEqual(metrics["gaming/untested_submission"], 1.0)


if __name__ == "__main__":
    unittest.main()
