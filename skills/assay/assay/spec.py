"""The experiment spec the analyzer reads: what is launched, on which rows, and what it is expected to do.

A spec is YAML or JSON. Paths in it are relative to the spec's own directory."""

import json
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:  # JSON specs and configs still load; YAML ones name the missing package
    yaml = None

KINDS = ("sft", "preference", "rl")


def load_mapping(path: Path) -> dict:
    """A YAML or JSON file that holds one mapping."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        if yaml is None:
            raise RuntimeError(f"{path} is YAML and PyYAML is not installed: run with `--with pyyaml`")
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds a {type(data).__name__}, not a mapping")
    return data


@dataclass
class Spec:
    kind: str
    path: Path
    method: str = ""
    adapter: str = "halo"
    config: dict = field(default_factory=dict)
    train: Path | None = None
    eval: Path | None = None
    entity_key: str = ""
    slice_key: str = ""
    tokenizer: str = ""
    max_length: int | None = None
    shadow_metric: str = ""
    prediction: str = ""
    expected_consequence: str = ""
    sample: int = 2000
    near_duplicate_containment: float = 0.8
    plugins: list[Path] = field(default_factory=list)

    @property
    def uses_peft(self) -> bool:
        return bool(self.config.get("use_peft"))


def load_spec(path: Path) -> Spec:
    """The spec at `path`, with its config loaded and its paths resolved. An unknown key or kind raises."""
    path = Path(path).resolve()
    data = load_mapping(path)
    known = set(Spec.__dataclass_fields__) - {"path"}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path}: unknown spec keys {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    if data.get("kind") not in KINDS:
        raise ValueError(f"{path}: kind is one of {', '.join(KINDS)}, not {data.get('kind')!r}")
    base = path.parent

    def resolve(value):
        return (base / value).resolve() if value else None

    config_path = resolve(data.pop("config", None))
    spec = Spec(path=path, **data)
    spec.config = load_mapping(config_path) if config_path else {}
    spec.train, spec.eval = resolve(spec.train), resolve(spec.eval)
    spec.plugins = [resolve(p) for p in spec.plugins]
    if spec.max_length is None and isinstance(spec.config.get("max_length"), int):
        spec.max_length = spec.config["max_length"]
    if not spec.method:
        spec.method = spec.kind
    return spec
