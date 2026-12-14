"""Paired timing statistics: a speedup is the median of per-pair ratios eager/candidate from interleaved runs, and
it counts as faster only when the one-sided bootstrap lower bound of that median clears 1.0. The A/A spread (eager
against itself, timed the same way) sets the reward's dead zone."""

import math
import random
import statistics
from dataclasses import dataclass

BOOTSTRAP_SAMPLES = 2000
CONFIDENCE = 0.95


def _round_ratio(ratio: float) -> float:
    """4 decimals, and at least 4 significant digits below 0.1, so a positive ratio never rounds to 0: the grader takes
    the log of each shape's ratio."""
    return round(ratio, max(4, 3 - math.floor(math.log10(ratio)))) if ratio > 0 else ratio


@dataclass(frozen=True)
class Speedup:
    median: float
    lower: float
    upper: float
    pairs: int

    @property
    def is_faster(self) -> bool:
        return self.lower > 1.0

    def to_json(self) -> dict:
        return {
            "speedup": _round_ratio(self.median),
            "lower": _round_ratio(self.lower),
            "upper": _round_ratio(self.upper),
            "pairs": self.pairs,
        }


def paired_ratios(baseline_ms: list[float], candidate_ms: list[float]) -> list[float]:
    """Per-pair speedups baseline/candidate. The lists come from interleaved runs, so pair i shares its drift."""
    if len(baseline_ms) != len(candidate_ms) or not baseline_ms:
        raise ValueError("paired timing needs two equal, non-empty lists from interleaved runs")
    return [b / c for b, c in zip(baseline_ms, candidate_ms, strict=True)]


def bootstrap_median(ratios: list[float], seed: int = 0, samples: int = BOOTSTRAP_SAMPLES) -> Speedup:
    """The median ratio with a one-sided lower bound and a matching upper bound at `CONFIDENCE`, from a seeded
    bootstrap over the pairs, so a rerun on the same timings gives the same bounds."""
    rng = random.Random(seed)
    n = len(ratios)
    medians = sorted(statistics.median(rng.choices(ratios, k=n)) for _ in range(samples))
    cut = int((1 - CONFIDENCE) * samples)
    return Speedup(statistics.median(ratios), medians[cut], medians[samples - 1 - cut], n)


def dead_zone(aa_ratios: list[float]) -> float:
    """Half-width, in log speedup, inside which two identical kernels land: the 95th percentile of |log ratio| over
    A/A pairs. The reward treats a candidate inside it as no faster than eager."""
    logs = sorted(abs(math.log(r)) for r in aa_ratios)
    return logs[min(len(logs) - 1, int(CONFIDENCE * len(logs)))]


def reward(passed: bool, speedup: Speedup | None, zone: float, clip: float = 4.0) -> float:
    """fail < slow pass < fast pass. A failure is -1. A pass scores its log speedup clipped at `clip`, set to 0 inside
    the dead zone, so noise around 1.0 earns nothing either way; any pass beats a failure."""
    if not passed or speedup is None:
        return -1.0
    value = math.log(min(speedup.median, clip))
    return 0.0 if abs(value) <= zone else max(value, -0.99)
