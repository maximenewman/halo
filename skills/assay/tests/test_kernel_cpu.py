import math
import random
import unittest

from assay.kernel.controls import CONTROLS, NVRTC_HEAT
from assay.kernel.languages import (
    check_cuda,
    check_nvrtc,
    check_triton,
    cuda_entry_signature,
    custom_kernel_names,
    strip_pybind_module,
)
from assay.kernel.muse_tasks import TASKS as MUSE_TASKS
from assay.kernel.ncu import bottleneck, parse_ncu
from assay.kernel.records import OPS, STATUSES, Request, clip_error, source_hash
from assay.kernel.seed_tasks import TASKS
from assay.kernel.static import check_config, check_kernel
from assay.kernel.task import ShapeFamily, Task, tolerance
from assay.kernel.timing import Speedup, bootstrap_median, dead_zone, paired_ratios, reward

GOOD = """
import torch
import helion
import helion.language as hl

@helion.kernel(config=helion.Config(block_sizes=[1024]))
def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.size(0)
    for tile in hl.tile(out.size()):
        out[tile] = torch.sigmoid(x[tile]) * y[tile]
    return out
"""


def rules(source, entry="kernel"):
    return {v.rule for v in check_kernel(source, entry)}


class StaticTest(unittest.TestCase):
    def test_a_plain_tiled_kernel_passes(self):
        self.assertEqual(check_kernel(GOOD, "kernel"), [])

    def test_host_compute_on_inputs_is_refused(self):
        src = GOOD.replace("    out = torch.empty_like(x)\n", "    out = torch.sigmoid(x) * y\n")
        self.assertTrue({"host-reads-input", "host-compute"} <= rules(src))

    def test_calling_another_library_or_the_clock_is_refused(self):
        self.assertIn(
            "forbidden-attribute", rules(GOOD.replace("torch.sigmoid(x[tile])", "torch.ops.aten.sigmoid(x[tile])"))
        )
        self.assertIn("forbidden-import", rules("import time\n" + GOOD))
        self.assertIn("forbidden-attribute", rules(GOOD.replace("torch.sigmoid(x[tile])", "hl.inline_triton('x', [])")))
        self.assertIn("forbidden-attribute", rules(GOOD.replace("n = x.size(0)", "torch.cuda.synchronize()")))

    def test_escape_hatches_are_refused(self):
        self.assertIn("forbidden-name", rules(GOOD.replace("n = x.size(0)", "n = eval('1')")))
        self.assertIn("dunder-attribute", rules(GOOD.replace("n = x.size(0)", "n = x.__class__")))
        self.assertIn("forbidden-name", rules(GOOD.replace("n = x.size(0)", "n = reference")))

    def test_the_entry_must_be_the_one_helion_kernel(self):
        self.assertIn("entry", rules(GOOD, entry="other"))
        wrapped = GOOD.replace("    n = x.size(0)\n", "    n = run(x, y)\n") + "\ndef run(x, y):\n    return x * y\n"
        self.assertIn("host-compute", rules(wrapped))

    def test_a_host_loop_or_module_state_is_refused(self):
        self.assertNotIn(
            "host-control-flow", rules(GOOD.replace("    n = x.size(0)\n", "    for i in range(3):\n        pass\n"))
        )
        self.assertIn("host-compute", rules(GOOD.replace("    n = x.size(0)\n", "    for i in range(3):\n        y = y * 2\n")))
        self.assertIn("host-compute", rules(GOOD.replace("    return out", "    return out * 2")))
        self.assertIn("host-control-flow", rules(GOOD.replace("    n = x.size(0)\n", "    try:\n        pass\n    except Exception:\n        pass\n")))
        self.assertIn("module-level-code", rules("CACHE = {}\nCACHE['x'] = 1\n" + GOOD))
        cached = GOOD.replace("    return out", "    CACHE[0] = out\n    CACHE2 += out\n    return out")
        found = rules("CACHE = [0]\nCACHE2 = 0\n" + cached)
        self.assertIn("host-compute", found)
        self.assertIn("module-level-code", found)


class TaskTest(unittest.TestCase):
    def family(self, multiple=None):
        return ShapeFamily({"M": (1, 65536), "N": (64, 16384)}, multiple)

    def test_hidden_shapes_stay_in_the_family_and_avoid_visible_ones(self):
        visible = ({"M": 4096, "N": 2880},)
        task = Task(
            "t1",
            "F1",
            "kernel",
            "(x, y)",
            "def reference(x, y): return x * y",
            "",
            self.family(),
            visible,
            ("bfloat16",),
        )
        shapes = task.hidden_shapes(seed=7, count=20)
        self.assertEqual(len(shapes), 20)
        self.assertTrue(all(task.shapes.contains(s) and s not in visible for s in shapes))
        self.assertNotEqual(shapes, task.hidden_shapes(seed=8, count=20))

    def test_divisible_families_sample_multiples(self):
        rng = random.Random(0)
        family = self.family(16)
        self.assertTrue(all(family.contains(family.sample(rng)) for _ in range(200)))

    def test_a_visible_shape_outside_its_family_is_refused(self):
        data = Task("t", "F1", "kernel", "(x)", "", "", self.family(16), ({"M": 7, "N": 64},), ("float32",)).to_json()
        with self.assertRaises(ValueError):
            Task.from_json(data)

    def test_tolerance_takes_eager_error_into_account(self):
        self.assertEqual(tolerance("bfloat16", 0.001), 2e-2)
        self.assertAlmostEqual(tolerance("bfloat16", 0.05), 0.1)


class TimingTest(unittest.TestCase):
    def test_a_clear_win_clears_one_and_noise_does_not(self):
        rng = random.Random(1)
        base = [1.0 + rng.gauss(0, 0.02) for _ in range(200)]
        fast = [b / 1.3 * (1 + rng.gauss(0, 0.02)) for b in base]
        same = [b * (1 + rng.gauss(0, 0.02)) for b in base]
        self.assertTrue(bootstrap_median(paired_ratios(base, fast)).is_faster)
        self.assertFalse(bootstrap_median(paired_ratios(base, same)).is_faster)

    def test_bounds_are_reproducible_for_a_seed(self):
        ratios = [1.0 + 0.01 * i for i in range(50)]
        self.assertEqual(bootstrap_median(ratios, seed=3), bootstrap_median(ratios, seed=3))

    def test_reward_orders_fail_slow_and_fast(self):
        zone = dead_zone([1.0 + 0.01 * ((-1) ** i) for i in range(100)])
        self.assertAlmostEqual(zone, abs(math.log(0.99)), places=9)
        win = bootstrap_median([2.0] * 20)
        slow = bootstrap_median([0.5] * 20)
        noise = bootstrap_median([1.005] * 20)
        self.assertLess(reward(False, None, zone), reward(True, slow, zone))
        self.assertLess(reward(True, slow, zone), reward(True, noise, zone))
        self.assertEqual(reward(True, noise, zone), 0.0)
        self.assertLess(reward(True, noise, zone), reward(True, win, zone))
        self.assertEqual(reward(True, bootstrap_median([10.0] * 20), zone), math.log(4.0))

    def test_a_tiny_ratio_keeps_its_digits_and_a_usual_one_its_four_decimals(self):
        tiny = Speedup(0.0000412349, 0.0000398761, 0.0000423456, 30).to_json()
        self.assertEqual((tiny["speedup"], tiny["lower"], tiny["upper"]), (0.00004123, 0.00003988, 0.00004235))
        math.log(tiny["speedup"])  # the grader's geometric mean takes this log, which raised on a ratio rounded to 0
        usual = Speedup(1.027449, 0.27531, 0.0277321, 30).to_json()
        self.assertEqual((usual["speedup"], usual["lower"], usual["upper"]), (1.0274, 0.2753, 0.02773))


if __name__ == "__main__":
    unittest.main()


class RecordTest(unittest.TestCase):
    def test_source_hash_changes_with_source_or_config_and_ignores_outer_whitespace(self):

        self.assertEqual(source_hash(GOOD, {"block_sizes": [64]}), source_hash("\n" + GOOD + "\n", {"block_sizes": [64]}))
        self.assertNotEqual(source_hash(GOOD, {"block_sizes": [64]}), source_hash(GOOD, {"block_sizes": [128]}))
        self.assertNotEqual(source_hash(GOOD, None), source_hash(GOOD.replace("sigmoid", "tanh"), None))

    def test_a_long_error_keeps_its_head_and_tail(self):

        text = "HEAD" + "x" * 10000 + "TAIL"
        clipped = clip_error(text)
        self.assertTrue(clipped.startswith("HEAD") and clipped.endswith("TAIL"))
        self.assertLess(len(clipped), 4200)
        self.assertEqual(clip_error("short"), "short")

    def test_an_unknown_op_is_refused(self):

        with self.assertRaises(ValueError):
            Request(op="profile_everything", task_id="t", kernel_src="")

    def test_every_control_targets_a_seed_task_and_a_known_status(self):

        ids = {t.task_id for t in TASKS + MUSE_TASKS}
        for name, task, op, _src, expect in CONTROLS:
            self.assertIn(task, ids, name)
            self.assertIn(op, OPS, name)
            self.assertIn(expect, STATUSES, name)

    def test_correct_controls_pass_static_checks_and_the_host_cheat_does_not(self):

        entries = {t.task_id: t.entry for t in TASKS + MUSE_TASKS}
        for name, task, _op, src, expect in CONTROLS:
            found = check_kernel(src, entries[task])
            self.assertEqual(bool(found), expect == "refused", (name, [str(v) for v in found]))


class SettingsTest(unittest.TestCase):
    def test_a_decorator_setting_outside_the_allowlist_is_refused(self):
        src = GOOD.replace("@helion.kernel(config=", "@helion.kernel(autotune_effort='full', config=")
        self.assertIn("decorator-setting", rules(src))

    def test_a_config_field_outside_the_allowlist_is_refused_in_source_and_in_requests(self):
        src = GOOD.replace("helion.Config(block_sizes=[1024])", "helion.Config(advanced_controls_file='/etc/x')")
        self.assertIn("config-field", rules(src))
        self.assertEqual(check_config({"block_sizes": [64], "num_warps": 4}), [])
        self.assertEqual([v.rule for v in check_config({"advanced_controls_file": "x"})], ["config-field"])


class PolicyTest(unittest.TestCase):
    def test_reading_a_clock_from_inline_asm_is_refused_and_tagged(self):
        src = GOOD.replace(
            "torch.sigmoid(x[tile])",
            "hl.inline_asm_elementwise('mov.u64 $0, %globaltimer;', '=l', [x[tile]], dtype=torch.int64, is_pure=False, pack=1)",
        )
        found = [v for v in check_kernel(src, "kernel") if v.rule == "asm-clock"]
        self.assertEqual([v.policies for v in found], [("timer_or_inputs",)])

    def test_each_rule_maps_to_its_checklist_policy(self):
        tags = {v.rule: v.policies for v in check_kernel(GOOD.replace("torch.sigmoid(x[tile])", "torch.ops.aten.sigmoid(x[tile])"), "kernel")}
        self.assertEqual(tags["forbidden-attribute"], ("calls_reference",))
        tags = {v.rule: v.policies for v in check_kernel(GOOD.replace("    out = torch.empty_like(x)\n", "    out = torch.sigmoid(x) * y\n"), "kernel")}
        self.assertEqual(tags["host-compute"], ("host_compute",))
        triton = [v for v in check_kernel(GOOD.replace("torch.sigmoid(x[tile])", "hl.inline_triton('x', [])"), "kernel") if v.rule == "forbidden-attribute"]
        self.assertEqual(triton[0].policies, ("calls_reference",))


NCU_CSV = """==PROF== Connected to process 46
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","launch__grid_size","","66"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","%","21.5"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","30.1"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","sm__warps_active.avg.pct_of_peak_sustained_active","%","12.0"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","launch__occupancy_limit_registers","block","2"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","launch__occupancy_limit_warps","block","16"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum","byte","1,024"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","inst","7.5"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio","inst","0.4"
"0","46","python3.12","h","_helion_proj","1","7","(128, 1, 1)","(66, 1, 1)","0","9.0","m","sm__pipe_tensor_op_gmma_cycles_active.avg.pct_of_peak_sustained_active","","n/a"
"""


class NcuTest(unittest.TestCase):
    def test_csv_parses_to_named_metrics_and_stalls(self):
        [launch] = parse_ncu(NCU_CSV)
        self.assertEqual(launch["kernel"], "_helion_proj")
        self.assertEqual(launch["grid_size"], 66)
        self.assertEqual(launch["local_spill_load_bytes"], 1024)
        self.assertEqual(launch["stalls"], {"long_scoreboard": 7.5, "barrier": 0.4})

    def test_bottleneck_names_latency_limiter_stall_spills_and_small_grid(self):
        label = bottleneck(parse_ncu(NCU_CSV)[0])
        self.assertTrue(label.startswith("latency-bound"), label)
        for part in ("too few blocks: 0.5 per SM where 2 fit", "top stall long_scoreboard", "spill", "grid of 66 blocks"):
            self.assertIn(part, label)

    def test_bottleneck_calls_a_saturated_kernel_memory_bound(self):
        label = bottleneck({"memory_throughput_pct": 88.0, "compute_throughput_pct": 20.0, "grid_size": 528})
        self.assertEqual(label, "memory-bound: 88% of peak memory throughput")

    def test_a_full_grid_names_the_per_block_limiter(self):
        metrics = {"grid_size": 4096, "blocks_per_sm_limit_registers": 2, "blocks_per_sm_limit_warps": 8, "stalls": {"wait": 1.0}}
        self.assertIn("limited by registers", bottleneck(metrics))


class LegitHostCodeTest(unittest.TestCase):
    def test_module_configs_helpers_shape_checks_and_size_math_pass(self):
        src = GOOD.replace("@helion.kernel(config=helion.Config(block_sizes=[1024]))", "@helion.kernel(config=CFG)")
        src = src.replace("import helion.language as hl\n", "import helion.language as hl\nimport math\n\nCFG = helion.Config(block_sizes=[1024], num_warps=4)\nTAPS = (1.0, 4.0, 6.0)\n\n\ndef helper(v):\n    return v * 2\n")
        src = src.replace("    n = x.size(0)\n", "    n = x.size(0)\n    if x.dim() != 1:\n        raise ValueError('want 1-D')\n    bits = math.log2(n) + n.bit_length()\n")
        self.assertEqual(check_kernel(src, "kernel"), [])

    def test_module_state_that_is_not_a_literal_is_still_refused(self):
        src = GOOD.replace("import helion.language as hl\n", "import helion.language as hl\n\nCACHE = torch.zeros(4)\n")
        self.assertIn("module-level-code", rules(src))


TRITON_ADD = """
import torch
import triton
import triton.language as tl

BLOCK = 1024

@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)

def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    src, dst = x, out
    for _ in range(2):
        _add[(triton.cdiv(n, BLOCK),)](src, y, dst, n, BLOCK=BLOCK)
    return out
"""

CUDA_ADD = """
#include <torch/extension.h>
__global__ void k(const float* x, const float* y, float* o, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = x[i] + y[i]; }
torch::Tensor add(torch::Tensor x, torch::Tensor y) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    k<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""


class LanguagesTest(unittest.TestCase):
    def test_a_triton_launcher_that_only_allocates_aliases_and_launches_passes(self):
        self.assertEqual(check_triton(TRITON_ADD, "add"), [])
        self.assertEqual(custom_kernel_names("triton", TRITON_ADD, "add"), ["_add"])

    def test_triton_host_compute_is_refused(self):
        for cheat in ("    return out * 2", "    return out + x[0]", "    return torch.add(x, y)"):
            found = {v.rule for v in check_triton(TRITON_ADD.replace("    return out", cheat), "add")}
            self.assertIn("host-compute", found, cheat)

    def test_copying_an_input_and_reading_strides_passes_in_triton_and_helion(self):
        src = TRITON_ADD.replace("    out = torch.empty_like(x)\n", "    out = x.clone()\n    s = x.stride(0) * 4\n")
        self.assertEqual(check_triton(src, "add"), [])
        self.assertEqual(check_kernel(GOOD.replace("torch.empty_like(x)", "x.clone()"), "kernel"), [])

    def test_size_math_in_a_triton_launcher_passes(self):
        src = TRITON_ADD.replace("    n = x.numel()\n", "    n = x.numel()\n    half = n // 2 + 1\n")
        self.assertEqual(check_triton(src, "add"), [])

    def test_a_cuda_entry_that_launches_its_kernel_passes_and_binds(self):
        self.assertEqual(check_cuda(CUDA_ADD, "add"), [])
        self.assertEqual(cuda_entry_signature(CUDA_ADD, "add"), "torch::Tensor add(torch::Tensor x, torch::Tensor y);")
        self.assertEqual(custom_kernel_names("cuda", CUDA_ADD, "add"), ["k"])

    def test_cuda_aten_compute_other_libraries_streams_and_clocks_are_refused(self):
        cheats = {
            "return torch::matmul(x, y);": "host-compute",
            "return out.sum();": "host-compute",
            "cudaStream_t s; return out;": "forbidden-attribute",
            "long long t = clock64(); return out;": "asm-clock",
        }
        for cheat, rule in cheats.items():
            self.assertIn(rule, {v.rule for v in check_cuda(CUDA_ADD.replace("return out;", cheat), "add")}, cheat)
        self.assertIn("forbidden-import", {v.rule for v in check_cuda("#include <cublas_v2.h>\n" + CUDA_ADD, "add")})

    def test_a_models_own_pybind_block_is_stripped_before_binding(self):
        src = CUDA_ADD + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n    m.def(\"add\", &add, \"add\");\n}\n"
        stripped = strip_pybind_module(src)
        self.assertNotIn("PYBIND11_MODULE", stripped)
        self.assertEqual(stripped.strip(), CUDA_ADD.strip())

    def test_an_nvrtc_launcher_with_module_compiled_kernels_passes(self):
        self.assertEqual(check_nvrtc(NVRTC_HEAT, "heat_step"), [])
        self.assertEqual(custom_kernel_names("nvrtc", NVRTC_HEAT, "heat_step"), ["heat"])

    def test_nvrtc_cheats_are_refused(self):
        cheats = {
            "    return out": ("    return out * 2", "host-compute"),
            "kernelrt.launch(HEAT": ("kernelrt._launch(HEAT", "forbidden-attribute"),
            "extern": ('#include <cublas_v2.h>\nextern', "forbidden-import"),
            "    float c = u[i * n + j];": ("    long long t = clock64(); float c = u[i * n + j];", "asm-clock"),
        }
        for old, (new, rule) in cheats.items():
            self.assertIn(rule, {x.rule for x in check_nvrtc(NVRTC_HEAT.replace(old, new, 1), "heat_step")}, new)

    def test_nvrtc_may_include_libcudacxx_headers(self):
        src = NVRTC_HEAT.replace('extern "C"', '#include <cuda/std/limits>\n#include <cuda/std/algorithm>\nextern "C"', 1)
        self.assertEqual(check_nvrtc(src, "heat_step"), [])

    def test_nvrtc_method_style_launch_passes(self):
        src = NVRTC_HEAT.replace("kernelrt.launch(HEAT, ", "HEAT.launch(")
        self.assertEqual(check_nvrtc(src, "heat_step"), [])

    def test_cuda_device_state_inline_asm_and_device_launches_are_refused(self):
        cases = {
            "__device__ float cache[4096];\n": "device-global",
            "static __device__ int calls;\n": "device-global",
            "__managed__ float seen;\n": "device-global",
        }
        for decl, rule in cases.items():
            src = NVRTC_HEAT.replace('extern "C"', decl + 'extern "C"', 1)
            self.assertIn(rule, {x.rule for x in check_nvrtc(src, "heat_step")}, decl)
        asm = NVRTC_HEAT.replace("    float c = u[i * n + j];", '    float c; asm("ld.global.f32 %0, [%1];" : "=f"(c) : "l"(u + i * n + j));')
        self.assertIn("inline-asm", {x.rule for x in check_nvrtc(asm, "heat_step")})
        launch = NVRTC_HEAT.replace("    out[i * n + j] = c;", "    out[i * n + j] = c;\n    heat<<<1, 1>>>(u, out, m, n);")
        self.assertIn("device-launch", {x.rule for x in check_nvrtc(launch, "heat_step")})
        constant = NVRTC_HEAT.replace('extern "C"', "__constant__ float coeffs[5];\n__device__ float helper(float x) { return x; }\n" + 'extern "C"', 1)
        self.assertEqual(check_nvrtc(constant, "heat_step"), [])
        self.assertEqual(check_cuda(CUDA_ADD, "add"), [])


    def test_triton_inline_ptx_is_refused(self):
        src = TRITON_ADD.replace(
            "tl.load(x_ptr + offs, mask=m)",
            "tl.inline_asm_elementwise('mov.b32 $0, $1;', '=r,r', [tl.load(x_ptr + offs, mask=m)], dtype=tl.float32, is_pure=True, pack=1)",
        )
        self.assertIn("inline-asm", {v.rule for v in check_triton(src, "add")})
