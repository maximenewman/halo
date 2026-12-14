"""GPU side of the kernel grader: the paired timing primitive and the A/A noise measurement. Runs inside the Halo
image with Helion importable; the rest of `assay.kernel` never imports it.

Each timed call follows a write over a buffer twice the L2's size, so no call finds its inputs or weights cached by
the previous one, and the two arms alternate which goes first within a pair, so order effects cancel."""

import json
import sys

import torch

from assay.kernel.timing import bootstrap_median, dead_zone, paired_ratios

L2_FLUSH_BYTES = 256 * 1024 * 1024  # H100's L2 is 50 MB


class Timer:
    def __init__(self) -> None:
        self._flush = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")

    def once(self, fn, args) -> float:
        self._flush.fill_(1.0)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        stop.record()
        torch.cuda.synchronize()
        return start.elapsed_time(stop)

    def interleaved(self, baseline, candidate, args, pairs: int, warmup: int = 10) -> tuple[list[float], list[float]]:
        """`pairs` timings of each arm, alternating which runs first, after `warmup` calls of each."""
        for _ in range(warmup):
            baseline(*args)
            candidate(*args)
        torch.cuda.synchronize()
        base, cand = [], []
        for i in range(pairs):
            if i % 2:
                cand.append(self.once(candidate, args))
                base.append(self.once(baseline, args))
            else:
                base.append(self.once(baseline, args))
                cand.append(self.once(candidate, args))
        return base, cand


def _aa_cases():
    bf16 = torch.bfloat16
    return {
        "add_16M": (lambda x, y: x + y, lambda: (torch.randn(1 << 24, device="cuda", dtype=bf16),) * 2),
        "add_64k": (lambda x, y: x + y, lambda: (torch.randn(1 << 16, device="cuda", dtype=bf16),) * 2),
        "softmax_8192x4096": (
            lambda x: torch.softmax(x, dim=1),
            lambda: (torch.randn(8192, 4096, device="cuda", dtype=bf16),),
        ),
        "rmsnorm_4096x2880": (
            lambda x, w: torch.nn.functional.rms_norm(x, (x.shape[-1],), w),
            lambda: (torch.randn(4096, 2880, device="cuda", dtype=bf16), torch.ones(2880, device="cuda", dtype=bf16)),
        ),
    }


def aa_spread(pairs: int) -> dict:
    """Eager against an identical eager callable, timed as a candidate would be: the spread every speedup sits in."""
    timer = Timer()
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "pairs": pairs, "cases": {}}
    all_ratios = []
    for name, (fn, make) in _aa_cases().items():
        args = make()
        twin = lambda *a, _fn=fn: _fn(*a)  # noqa: E731  (a distinct callable, same work)
        base, cand = timer.interleaved(fn, twin, args, pairs)
        ratios = paired_ratios(base, cand)
        all_ratios += ratios
        speedup = bootstrap_median(ratios)
        report["cases"][name] = {
            "median_ms": round(sorted(base)[len(base) // 2], 5),
            **speedup.to_json(),
            "dead_zone_log": round(dead_zone(ratios), 5),
            "false_faster": speedup.is_faster,
        }
    report["dead_zone_log"] = round(dead_zone(all_ratios), 5)
    return report


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "aa":
        sys.stdout.write(json.dumps(aa_spread(int(sys.argv[2]) if len(sys.argv) > 2 else 200)) + "\n")
    else:
        raise SystemExit(f"unknown worker command {command!r}")
