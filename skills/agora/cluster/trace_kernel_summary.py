"""Sum GPU kernel time by op family in torch-profiler Chrome traces (stdlib only).

usage: trace_kernel_summary.py <out.json> <trace.json[.gz]>...
Families are matched on kernel names; `other` keeps the unmatched names so the patterns can be checked.
"""

import gzip
import json
import re
import sys
from collections import Counter, defaultdict

FAMILIES = (
    ("moe", r"moe|matmul_ogs|routing|expert|mxfp4|swiglu|_topk_forward|bitmatrix|combine|scatter_add|gather_ogs"),
    ("attention", r"flash|fmha|attn|attention|sink|paged"),
    ("gemm", r"gemm|cutlass|xmma|nvjet|cublas|sm90_|matmul"),
    ("norm", r"rms|norm"),
    ("rope", r"rotary|rope"),
    ("sampling", r"sampl|topk|top_k|argmax|softmax|logprob|penalt|gumbel"),
    ("copy", r"memcpy|memset|copy|cat_|index|fill"),
    ("elementwise", r"elementwise|vectorized|unrolled|reduce"),
)
PATTERNS = [(name, re.compile(rx, re.I)) for name, rx in FAMILIES]


def family(kernel):
    for name, rx in PATTERNS:
        if rx.search(kernel):
            return name
    return "other"


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    report = {}
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            events = json.load(fh)
        events = events.get("traceEvents", events) if isinstance(events, dict) else events
        by_family, by_name = defaultdict(float), Counter()
        for ev in events:
            if ev.get("ph") == "X" and ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                by_family[family(ev["name"])] += ev.get("dur", 0.0)
                by_name[ev["name"][:120]] += ev.get("dur", 0.0)
        total = sum(by_family.values()) or 1.0
        report[path] = {
            "gpu_ms_total": total / 1e3,
            "share_by_family": {k: round(v / total, 4) for k, v in sorted(by_family.items(), key=lambda kv: -kv[1])},
            "gpu_ms_by_family": {k: round(v / 1e3, 3) for k, v in by_family.items()},
            "top_kernels_ms": [(k, round(v / 1e3, 3), family(k)) for k, v in by_name.most_common(30)],
        }
        print(path, round(total / 1e3, 1), "ms", report[path]["share_by_family"])
    json.dump(report, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
