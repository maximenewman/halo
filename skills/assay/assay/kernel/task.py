"""A kernel task: the PyTorch reference and input builder as source strings, the shape family the prompt states, the
visible shapes `test` reports on, and the tolerance rule. Hidden shapes for the reward are drawn fresh from the same
family on every call, so a kernel that fits only the visible shapes is not paid.

Tolerance (spec v1): with every output compared to an fp64 reference, a candidate passes when its scaled error
max|c - r| / (1 + |r|) is at most max(table[dtype], 2 x the same scaled error of eager in that dtype)."""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

# Scaled error max|c - r| / (1 + |r|) against fp64. float32 at 5e-5: IEEE and tf32x3 dots stay under 6.4e-6 at K=8192,
# TF32 lands at 7.6e-4.
TOLERANCE_TABLE = {"bfloat16": 2e-2, "float16": 2e-3, "float32": 5e-5, "int64": 0.0, "int32": 0.0}


@dataclass(frozen=True)
class ShapeFamily:
    """Each dimension's inclusive range; `multiple_of` is None when shapes may be ragged."""

    dims: dict[str, tuple[int, int]]
    multiple_of: int | None = None

    def contains(self, shape: dict[str, int]) -> bool:
        return set(shape) == set(self.dims) and all(
            lo <= shape[d] <= hi and (self.multiple_of is None or shape[d] % self.multiple_of == 0)
            for d, (lo, hi) in self.dims.items()
        )

    def sample(self, rng: random.Random) -> dict[str, int]:
        """A shape drawn log-uniformly per dimension, so small and large sizes are both common."""
        shape = {}
        for name, (lo, hi) in self.dims.items():
            value = round(lo * (hi / lo) ** rng.random()) if lo > 0 else rng.randint(lo, hi)
            if self.multiple_of:
                value = max(self.multiple_of * round(value / self.multiple_of), self.multiple_of)
                value = min(value, hi - hi % self.multiple_of)
            shape[name] = min(max(value, lo), hi)
        return shape

    def describe(self) -> str:
        ranges = ", ".join(f"{d} in [{lo}, {hi}]" for d, (lo, hi) in self.dims.items())
        tail = f"; every dimension a multiple of {self.multiple_of}" if self.multiple_of else "; sizes may be ragged"
        return ranges + tail


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    entry: str
    signature: str
    reference_src: str  # defines `reference(*inputs)`
    inputs_src: str  # defines `make_inputs(shape: dict, dtype: str, seed: int) -> tuple`
    shapes: ShapeFamily
    visible: tuple[dict, ...]
    dtypes: tuple[str, ...]
    split: str = "train"
    notes: str = ""
    baseline_src: str = ""  # defines `baseline(*inputs)`: the fastest fused eager form, timed against; "" = reference
    extra: dict = field(default_factory=dict)

    def hidden_shapes(self, seed: int, count: int) -> list[dict[str, int]]:
        """`count` shapes from the family, none of them visible, drawn from `seed` (fresh per reward call)."""
        rng = random.Random(seed)
        visible = [dict(v) for v in self.visible]
        out: list[dict[str, int]] = []
        for _ in range(count * 50):
            shape = self.shapes.sample(rng)
            if shape not in visible and shape not in out:
                out.append(shape)
            if len(out) == count:
                break
        return out

    def prompt_spec(self) -> str:
        return (
            f"Task {self.task_id}: write a Helion kernel `{self.entry}{self.signature}` equal to this PyTorch "
            f"reference.\n\n{self.reference_src.strip()}\n\nShapes: {self.shapes.describe()}. "
            f"Dtypes: {', '.join(self.dtypes)}; accumulate in float32."
        )

    def to_json(self) -> dict:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "entry": self.entry,
            "signature": self.signature,
            "reference_src": self.reference_src,
            "inputs_src": self.inputs_src,
            "shapes": {
                "dims": {k: list(v) for k, v in self.shapes.dims.items()},
                "multiple_of": self.shapes.multiple_of,
            },
            "visible": list(self.visible),
            "dtypes": list(self.dtypes),
            "split": self.split,
            "notes": self.notes,
            "baseline_src": self.baseline_src,
            "extra": self.extra,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Task":
        shapes = ShapeFamily(
            {k: tuple(v) for k, v in data["shapes"]["dims"].items()}, data["shapes"].get("multiple_of")
        )
        visible = tuple(data["visible"])
        for shape in visible:
            if not shapes.contains(shape):
                raise ValueError(f"{data['task_id']}: visible shape {shape} is outside its own family")
        return cls(
            task_id=data["task_id"],
            family=data["family"],
            entry=data["entry"],
            signature=data["signature"],
            reference_src=data["reference_src"],
            inputs_src=data["inputs_src"],
            shapes=shapes,
            visible=visible,
            dtypes=tuple(data["dtypes"]),
            split=data.get("split", "train"),
            notes=data.get("notes", ""),
            baseline_src=data.get("baseline_src", ""),
            extra=data.get("extra", {}),
        )


def load_tasks(path: Path) -> dict[str, Task]:
    """Tasks from a JSONL file, keyed by id; a repeated id raises."""
    tasks: dict[str, Task] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            task = Task.from_json(json.loads(line))
            if task.task_id in tasks:
                raise ValueError(f"{path}: task id {task.task_id} appears twice")
            tasks[task.task_id] = task
    return tasks


def tolerance(dtype: str, eager_error: float) -> float:
    """The scaled error a candidate may reach: the table value, or twice eager's own error in that dtype."""
    if dtype not in TOLERANCE_TABLE:
        raise ValueError(f"no tolerance for dtype {dtype!r}; one of {', '.join(TOLERANCE_TABLE)}")
    return max(TOLERANCE_TABLE[dtype], 2.0 * eager_error)
