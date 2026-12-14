"""Profile gpt-oss-20b in vLLM with the torch profiler: one decode-heavy and one prefill-heavy batch.

usage: vllm_profile.py <model> <trace_dir> [engine args as key=value...]
Traces land in <trace_dir>/<phase>/; trace_kernel_summary.py sums their kernel time by op family.
"""

import os
import sys
import time

from vllm import LLM, SamplingParams

MODEL, TRACE_DIR = sys.argv[1], sys.argv[2]
ENGINE = dict(kv.split("=", 1) for kv in sys.argv[3:])
for key, value in list(ENGINE.items()):
    if value.replace(".", "", 1).isdigit():
        ENGINE[key] = float(value) if "." in value else int(value)
    elif value in ("true", "false"):
        ENGINE[key] = value == "true"

PHASES = {
    "decode_bs32_in1024_out128": (32, 1024, 128),
    "prefill_bs4_in8192_out1": (4, 8192, 1),
}


def build(phase_dir):
    os.makedirs(phase_dir, exist_ok=True)
    try:
        return LLM(MODEL, profiler_config={"profiler": "torch", "torch_profiler_dir": phase_dir}, **ENGINE)
    except TypeError:
        os.environ["VLLM_TORCH_PROFILER_DIR"] = phase_dir
        return LLM(MODEL, **ENGINE)


def main():
    phase_dir = os.path.join(TRACE_DIR, "all")
    llm = build(phase_dir)
    for name, (bs, inp, out) in PHASES.items():
        prompts = [{"prompt_token_ids": [(1000 + 7 * i + 13 * j) % 150000 + 1000 for j in range(inp)]} for i in range(bs)]
        params = SamplingParams(max_tokens=out, min_tokens=out, temperature=0.0, ignore_eos=True)
        llm.generate(prompts, params, use_tqdm=False)  # warm-up outside the trace
        prompts = [{"prompt_token_ids": [(2000 + 11 * i + 17 * j) % 150000 + 1000 for j in range(inp)]} for i in range(bs)]
        llm.start_profile()
        llm.generate(prompts, params, use_tqdm=False)
        llm.stop_profile()
        for _ in range(60):  # the worker writes its trace after stop_profile returns
            time.sleep(5)
            if any(f.endswith((".json", ".json.gz")) for f in os.listdir(phase_dir)):
                time.sleep(10)
                break
        done = os.path.join(TRACE_DIR, name)
        os.makedirs(done, exist_ok=True)
        for f in os.listdir(phase_dir):
            os.rename(os.path.join(phase_dir, f), os.path.join(done, f))
        print("PROFILED", name, sorted(os.listdir(done)), flush=True)


if __name__ == "__main__":
    main()
