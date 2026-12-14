"""The canonical form of an experiment, which is what the registry hashes, diffs and measures distance over.

Hashing the surface YAML leaks duplicates: field order, `1e-4` against `1.0e-04`, a default left implicit and a
bookkeeping field such as `output_dir` all change the text and none changes the run. The seed is left out of the
hash on purpose and stored in the record, so a repeated (hash, new seed) reads as a replication."""

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from assay import HARNESS_VERSION

# A YAML 1.1 loader reads `1e-4` as a string, so a float spelled without a dot must still lower to a number.
_FLOAT_TEXT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")

# Fields that never change what a run computes. The seed is here: it is a record field, not a hash field.
GENERIC_EXCLUDED = frozenset(
    {
        "seed",
        "data_seed",
        "output_dir",
        "run_name",
        "logging_dir",
        "report_to",
        "push_to_hub",
        "hub_model_id",
        "hub_token",
        "hub_private_repo",
        "overwrite_output_dir",
        "resume_from_checkpoint",
        "save_total_limit",
        "save_only_model",
        "disable_tqdm",
    }
)
GENERIC_EXCLUDED_PREFIXES = ("logging_", "wandb_", "trackio_")


def _lower_scalar(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str) and _FLOAT_TEXT.fullmatch(value.strip()):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return repr(value)
        if value.is_integer():
            return int(value)
        return float(repr(value))
    return value


def lower(value, excluded: frozenset[str] = frozenset(), prefixes: tuple[str, ...] = ()):
    """The value with mapping keys sorted, `None` entries dropped, numbers normalized and excluded top-level keys
    removed. Lists keep their order; an adapter sorts the ones whose order carries no meaning."""
    if isinstance(value, Mapping):
        out = {}
        for key in sorted(value, key=str):
            if key in excluded or str(key).startswith(prefixes):
                continue
            item = lower(value[key])
            if item is not None:
                out[str(key)] = item
        return out
    if isinstance(value, list | tuple):
        return [lower(item) for item in value]
    return _lower_scalar(value)


def digest(value, prefix: str) -> str:
    """A short content hash of a canonical value: `<prefix>-<16 hex>`."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{prefix}-{hashlib.sha256(text.encode()).hexdigest()[:16]}"


@dataclass
class Experiment:
    """The fields that decide what a run computes, lowered. `config` is the framework config after the adapter's
    defaults and exclusions; the other fields pin the data, the eval split and the harness that measured it."""

    base_model: str
    data_sha: str
    config: dict
    eval_split_id: str = ""
    framework_version: str = ""
    harness_version: str = HARNESS_VERSION
    weights: dict[str, float] = field(default_factory=dict)

    def canonical(self) -> dict:
        return {
            "base_model": self.base_model,
            "data_sha": self.data_sha,
            "config": self.config,
            "eval_split_id": self.eval_split_id,
            "framework_version": self.framework_version,
            "harness_version": self.harness_version,
        }

    @property
    def config_hash(self) -> str:
        return digest(self.canonical(), "cfg")

    @property
    def family_hash(self) -> str:
        """The recipe family: the base model and the data, whatever the objective and its settings."""
        return digest({"base_model": self.base_model, "data_sha": self.data_sha}, "fam")


def flatten(value, prefix: str = "") -> dict[str, object]:
    """Dotted leaf paths of a canonical value. A list is one leaf: its order and members are compared whole."""
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


@dataclass(frozen=True)
class Difference:
    path: str
    left: object
    right: object

    def __str__(self) -> str:
        return f"{self.path}: {_show(self.left)} -> {_show(self.right)}"


_MISSING = "<unset>"


def _show(value) -> str:
    return _MISSING if value is _MISSING else json.dumps(value)


def diff(left: Mapping, right: Mapping) -> list[Difference]:
    """Leaf differences between two canonical values, sorted by path."""
    a, b = flatten(dict(left)), flatten(dict(right))
    return [
        Difference(path, a.get(path, _MISSING), b.get(path, _MISSING))
        for path in sorted(a.keys() | b.keys())
        if a.get(path, _MISSING) != b.get(path, _MISSING)
    ]


def distance(differences: Iterable[Difference], weights: Mapping[str, float] | None = None) -> float:
    """The weighted count of differing leaves. A path takes the weight of its longest weighted prefix, else 1."""
    weights = weights or {}
    total = 0.0
    for difference in differences:
        parts = difference.path.split(".")
        weight = 1.0
        for end in range(len(parts), 0, -1):
            key = ".".join(parts[:end])
            if key in weights:
                weight = weights[key]
                break
        total += weight
    return total
