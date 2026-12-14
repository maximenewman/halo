"""Interpolates two merged checkpoints of one architecture, shard by shard: a + t * (b - a) for each t, so t = 0.5 is
their average and t past 1 extrapolates beyond b. Computed in fp32 and stored in each tensor's dtype; a tensor that
is not floating point must match exactly. Prints the update's size, the norm of b - a against the norm of a.

    python interpolate_models.py <a> <b> --t 0.5 --out <dir> [--t 1.5 --out <dir> ...]
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SIDE_FILES = ("config.json", "generation_config.json", "chat_template.jinja", "model.safetensors.index.json",
              "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json")


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(path, framework="pt") as shard:
        return {name: shard.get_tensor(name) for name in shard.keys()}, shard.metadata() or {}  # noqa: SIM118


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--t", type=float, action="append", required=True)
    parser.add_argument("--out", type=Path, action="append", required=True)
    args = parser.parse_args()
    if len(args.t) != len(args.out):
        raise SystemExit("give one --out for each --t")

    weight_map = json.loads((args.b / "model.safetensors.index.json").read_text())["weight_map"]
    if json.loads((args.a / "model.safetensors.index.json").read_text())["weight_map"] != weight_map:
        raise SystemExit("the two checkpoints shard their tensors differently")
    for out in args.out:
        out.mkdir(parents=True)
    delta_sq = base_sq = 0.0
    for name in sorted(set(weight_map.values())):
        tensors_a, _ = _load(args.a / name)
        tensors_b, metadata = _load(args.b / name)
        if tensors_a.keys() != tensors_b.keys():
            raise SystemExit(f"{name}: the shards hold different tensors")
        outputs = [{} for _ in args.t]
        for key, b in tensors_b.items():
            a = tensors_a[key]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise SystemExit(f"{key}: {a.dtype}{tuple(a.shape)} against {b.dtype}{tuple(b.shape)}")
            if not b.is_floating_point():
                if not torch.equal(a, b):
                    raise SystemExit(f"{key}: an integer tensor differs, which no interpolation defines")
                for merged in outputs:
                    merged[key] = b
                continue
            a32, delta = a.float(), b.float() - a.float()
            delta_sq += float(delta.square().sum())
            base_sq += float(a32.square().sum())
            for t, merged in zip(args.t, outputs, strict=True):
                merged[key] = (a32 + t * delta).to(b.dtype)
        for out, merged in zip(args.out, outputs, strict=True):
            save_file(merged, out / name, metadata=metadata)
        print(f"{name}: {len(tensors_b)} tensors", flush=True)
    for out in args.out:
        for side in SIDE_FILES:
            if (args.b / side).exists():
                shutil.copy2(args.b / side, out / side)
    print(f"update norm {math.sqrt(delta_sq):.4f}, base norm {math.sqrt(base_sq):.2f}, "
          f"relative {math.sqrt(delta_sq / base_sq):.3e}")


if __name__ == "__main__":
    main()
