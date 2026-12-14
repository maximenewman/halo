"""Paired comparison of two evaluations on the same items: the discordant items carry the whole signal.

Two arms scored on the same items differ only where one is right and the other wrong. McNemar's exact test reads
those discordant pairs; comparing two independent proportions throws them away. Several seeds of one arm are
pooled per item as the share of seeds that got it right, and an item counts as solved by an arm when most of its
seeds did. A difference whose p-value is above `alpha` is reported as indistinguishable, never as a ranking."""

import math
from dataclasses import dataclass

ALPHA = 0.05


@dataclass(frozen=True)
class Paired:
    n: int
    left_rate: float
    right_rate: float
    left_only: int
    right_only: int
    p_value: float
    verdict: str
    left_only_ids: tuple[str, ...]
    right_only_ids: tuple[str, ...]

    def summary(self, left: str = "left", right: str = "right") -> str:
        return (
            f"{self.verdict}: {left} {self.left_rate:.3f} vs {right} {self.right_rate:.3f} over {self.n} paired items; "
            f"discordant {self.left_only} ({left} only) / {self.right_only} ({right} only), McNemar exact p={self.p_value:.3g}"
        )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: the binomial probability of a split at least this uneven among b + c
    discordant pairs under p = 0.5. 1.0 when there are none."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def pool_seeds(runs: list[dict[str, bool]]) -> dict[str, float]:
    """Per item, the share of runs (seeds) that solved it, over the items every run scored."""
    if not runs:
        raise ValueError("no runs to pool")
    shared = set(runs[0]).intersection(*runs[1:])
    return {item: sum(run[item] for run in runs) / len(runs) for item in shared}


def compare(left: dict[str, float], right: dict[str, float], alpha: float = ALPHA) -> Paired:
    """Compares two arms on the items both scored. A per-item value is a solve rate in [0, 1]; above one half
    counts as solved. Raises when the arms share no item, since unpaired results cannot be compared this way."""
    items = sorted(set(left) & set(right))
    if not items:
        raise ValueError("the two evaluations share no item id: pair them on the same items")
    solved_left = {i: left[i] > 0.5 for i in items}
    solved_right = {i: right[i] > 0.5 for i in items}
    left_only = tuple(i for i in items if solved_left[i] and not solved_right[i])
    right_only = tuple(i for i in items if solved_right[i] and not solved_left[i])
    p = mcnemar_exact(len(left_only), len(right_only))
    if p > alpha:
        verdict = "indistinguishable"
    else:
        verdict = "left better" if len(left_only) > len(right_only) else "right better"
    n = len(items)
    return Paired(
        n=n,
        left_rate=sum(left[i] for i in items) / n,
        right_rate=sum(right[i] for i in items) / n,
        left_only=len(left_only),
        right_only=len(right_only),
        p_value=p,
        verdict=verdict,
        left_only_ids=left_only,
        right_only_ids=right_only,
    )
