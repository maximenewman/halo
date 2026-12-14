"""The result record: the one schema every number that counts is written in, and the rules that make it admissible.

A claim without a record is inadmissible, and a record whose verdict is `incomplete` or `error` is evidence for
nothing. Every metric carries two denominators, the items asked and the items that reached the model, because an
infrastructure failure otherwise reads as model weakness."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from assay import HARNESS_VERSION
from assay.verdict import Verdict

KINDS = ("sft", "preference", "rl", "eval")


@dataclass
class Metric:
    """`value` is over all `n` items. `n_reached` counts the items the model answered; a shortfall is an
    infrastructure failure, not a model one, and keeps the record from being clean."""

    name: str
    value: float
    n: int
    split_id: str
    n_reached: int | None = None
    better: str = "higher"

    @property
    def shortfall(self) -> int:
        return 0 if self.n_reached is None else self.n - self.n_reached


@dataclass
class Record:
    """`config` is the experiment's canonical form, `Experiment.canonical()`, so a later run can diff against it."""

    config_hash: str
    family_hash: str
    seed: int
    kind: str
    verdict: Verdict
    metrics: list[Metric]
    config: dict
    shadow_metric: Metric | None = None
    harness_version: str = HARNESS_VERSION
    protocol: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    @property
    def admissible(self) -> bool:
        return not self.verdict.blocks_launch

    def problems(self) -> list[str]:
        """Every broken rule; an empty list means the record holds."""
        found = []
        if self.kind not in KINDS:
            found.append(f"kind {self.kind!r} is not one of {', '.join(KINDS)}")
        if not self.config_hash.startswith("cfg-") or not self.family_hash.startswith("fam-"):
            found.append("config_hash and family_hash come from `assay hash`, as cfg-… and fam-…")
        if self.verdict == Verdict.CLEAN and not self.metrics:
            found.append("a clean record carries at least one metric")
        for metric in self.metrics + ([self.shadow_metric] if self.shadow_metric else []):
            if metric.n <= 0:
                found.append(f"metric {metric.name}: n must be positive")
            if metric.n_reached is not None and not 0 <= metric.n_reached <= metric.n:
                found.append(f"metric {metric.name}: n_reached must lie in 0..n")
            if metric.shortfall and self.verdict == Verdict.CLEAN:
                found.append(
                    f"metric {metric.name}: {metric.shortfall} of {metric.n} items never reached the model, so the "
                    "record is review or incomplete, not clean"
                )
            if metric.better not in ("higher", "lower"):
                found.append(f"metric {metric.name}: better is higher or lower")
        if self.kind == "rl" and self.shadow_metric is None:
            found.append("an RL record declares a shadow metric the reward never sees")
        if self.shadow_metric and any(m.name == self.shadow_metric.name for m in self.metrics):
            found.append("the shadow metric is not also a primary metric")
        if self.verdict == Verdict.CLEAN and not self.provenance.get("git_commit"):
            found.append("a clean record names the git commit it ran from in provenance.git_commit")
        if self.verdict == Verdict.CLEAN and self.provenance.get("git_dirty"):
            found.append("a clean record ran from a checkout its commit holds, but provenance.git_dirty is true")
        return found

    def to_json(self) -> dict:
        out = asdict(self)
        out["verdict"] = self.verdict.label
        return out

    @classmethod
    def from_json(cls, data: dict) -> "Record":
        data = dict(data)
        data["verdict"] = Verdict.parse(data["verdict"])
        data["metrics"] = [Metric(**metric) for metric in data.get("metrics", [])]
        if data.get("shadow_metric"):
            data["shadow_metric"] = Metric(**data["shadow_metric"])
        return cls(**data)


def load_record(path: Path) -> Record:
    return Record.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def save_record(record: Record, path: Path) -> None:
    """Writes the record; refuses one that breaks a rule, naming each."""
    problems = record.problems()
    if problems:
        raise ValueError("the record breaks a rule:\n  " + "\n  ".join(problems))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_path(record: Record) -> str:
    """Where a record sits in the commit that reports it: one directory per config hash, one file per seed."""
    return f"assay-records/{record.config_hash}/seed-{record.seed}.json"
