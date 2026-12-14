"""Summarise a routing census: per layer, how far apart the expert distributions of the reply tokens of two sets are
(Jensen-Shannon divergence, bits), against a split-half noise floor inside one set, plus the overlap of each pair's
eight busiest experts and the share the busiest four take. `python census_summary.py counts.json summary.json`."""

import json
import math
import sys

SETS = ("kernel_oneshot", "kernel_fix", "kernel_profile", "code", "prose")
PAIRS = (("kernel_oneshot", "kernel_fix"), ("kernel_oneshot", "kernel_profile"), ("kernel_fix", "kernel_profile"),
         ("kernel_oneshot", "code"), ("kernel_oneshot", "prose"), ("code", "prose"))


def dist(seqs, layer):
    c = [0] * len(seqs[0]["counts"]["reply"][layer])
    for s in seqs:
        for e, v in enumerate(s["counts"]["reply"][layer]):
            c[e] += v
    t = sum(c) or 1
    return [v / t for v in c]


def jsd(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda x, y: sum(a * math.log2(a / b) for a, b in zip(x, y) if a > 0)  # noqa: E731
    return (kl(p, m) + kl(q, m)) / 2


def busiest(p, n):
    return set(sorted(range(len(p)), key=lambda e: -p[e])[:n])


def main() -> None:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    layers = data["layers"]
    by = {s: [q for q in data["sequences"] if q["set"] == s and q["reply_tokens"] > 0] for s in SETS}
    out = {"sequences": {s: len(v) for s, v in by.items()},
           "reply_tokens": {s: sum(q["reply_tokens"] for q in v) for s, v in by.items()}, "layers": []}
    for layer in range(layers):
        d = {s: dist(v, layer) for s, v in by.items() if v}
        row = {"layer": layer, "top4_share": {s: round(sum(sorted(p, reverse=True)[:4]), 3) for s, p in d.items()}}
        for s in ("kernel_oneshot", "kernel_fix", "kernel_profile"):
            if len(by[s]) >= 4:
                row[f"noise_{s}"] = round(jsd(dist(by[s][0::2], layer), dist(by[s][1::2], layer)), 4)
        for a, b in PAIRS:
            if a in d and b in d:
                row[f"jsd_{a}_vs_{b}"] = round(jsd(d[a], d[b]), 4)
                row[f"top8_overlap_{a}_vs_{b}"] = len(busiest(d[a], 8) & busiest(d[b], 8))
        out["layers"].append(row)
    keys = [k for k in out["layers"][0] if k.startswith(("jsd_", "noise_", "top8_"))]
    out["mean"] = {k: round(sum(r[k] for r in out["layers"]) / layers, 4) for k in keys}
    cols = (("oneshot~fix", "jsd_kernel_oneshot_vs_kernel_fix"), ("oneshot~profile", "jsd_kernel_oneshot_vs_kernel_profile"),
            ("fix~profile", "jsd_kernel_fix_vs_kernel_profile"), ("oneshot~prose", "jsd_kernel_oneshot_vs_prose"),
            ("noise(oneshot)", "noise_kernel_oneshot"), ("noise(profile)", "noise_kernel_profile"))
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
    print("sequences", out["sequences"], "reply tokens", out["reply_tokens"])
    for k, v in out["mean"].items():
        print(f"mean {k:45s} {v}")
    print("layer  " + "  ".join(f"{name:>15s}" for name, _ in cols) + "  top8 shared oneshot/fix oneshot/profile")
    for r in out["layers"]:
        print(f"{r['layer']:5d}  " + "  ".join(f"{r.get(key, float('nan')):15.4f}" for _, key in cols)
              + f"  {r.get('top8_overlap_kernel_oneshot_vs_kernel_fix', '-'):>23}"
              + f" {r.get('top8_overlap_kernel_oneshot_vs_kernel_profile', '-'):>15}")


if __name__ == "__main__":
    main()
