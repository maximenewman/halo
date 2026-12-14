"""Merges a gpt-oss adapter of Halo's EP expert LoRA into its bf16 base, shard by shard: each targeted weight becomes
base + delta in fp32, then rounds to bf16 stochastically, up or down with probability set by its distance to each
neighbour, so the merged update equals the trained one in expectation. Halo's merge rounds to nearest, which drops
every change under half a bf16 step; `--rounding nearest` reproduces it.

    python merge_adapter_sr.py <base> <adapter> --out <dir> [--rounding nearest] [--seed 0]
"""

import argparse
import json
import re
import shutil
import zlib
from pathlib import Path

import torch
from interpolate_models import SIDE_FILES
from safetensors import safe_open
from safetensors.torch import save_file

ATTENTION = re.compile(r"model\.layers\.(\d+)\.self_attn\.([qkvo]_proj)\.weight")
EXPERTS = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")


def adapter_delta(lora, name: str, scale: float, expert_scale: float) -> torch.Tensor | None:
    """The adapter's fp32 update to one Hub-layout weight, or None when the adapter leaves it alone."""
    if m := ATTENTION.fullmatch(name):
        pre = f"base_model.model.model.layers.{m.group(1)}.self_attn.{m.group(2)}"
        a, b = (lora.get_tensor(f"{pre}.lora_{x}.weight").float() for x in "AB")
        return scale * b @ a
    if m := EXPERTS.fullmatch(name):
        pre = f"base_model.model.model.layers.{m.group(1)}.mlp.experts"

        def expert(proj: str) -> torch.Tensor:  # Hub experts are [expert, in, out]: the update is A @ B per expert
            a, b = (lora.get_tensor(f"{pre}.{proj}.lora_{x}").float() for x in "AB")
            return expert_scale * torch.bmm(a, b)

        if m.group(2) == "down_proj":
            return expert("down_proj")
        # gate_up_proj interleaves its output columns: gate at even, up at odd.
        return torch.stack((expert("gate_proj_gmm"), expert("up_proj_gmm")), dim=-1).flatten(-2)
    return None


def _to_bf16(x: torch.Tensor, stochastic: bool, generator: torch.Generator) -> torch.Tensor:
    if not stochastic:
        return x.to(torch.bfloat16)
    # bf16 is fp32's top 16 bits: adding uniform noise below them and truncating rounds up with probability equal to
    # the distance from the lower neighbour, in units of the step, for either sign.
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, generator=generator)
    return ((bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounding", choices=("stochastic", "nearest"), default="stochastic")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    expert_scale = config["ep_expert_lora"]["lora_alpha"] / config["ep_expert_lora"]["r"]
    if config.get("use_rslora") or config["ep_expert_lora"].get("use_rslora") or config.get("use_dora"):
        raise SystemExit("rsLoRA and DoRA scale or merge differently; this merge covers plain LoRA only")
    weight_map = json.loads((args.base / "model.safetensors.index.json").read_text())["weight_map"]
    args.out.mkdir(parents=True)
    merged_count = 0
    with safe_open(args.adapter / "adapter_model.safetensors", framework="pt") as lora:
        expected = len(list(lora.keys())) // 2  # noqa: SIM118  one A and one B per adapted projection
        for shard in sorted(set(weight_map.values())):
            with safe_open(args.base / shard, framework="pt") as source:
                tensors, metadata = {n: source.get_tensor(n) for n in source.keys()}, source.metadata()  # noqa: SIM118
            for name, weight in tensors.items():
                delta = adapter_delta(lora, name, scale, expert_scale)
                if delta is None:
                    continue
                if delta.shape != weight.shape or weight.dtype != torch.bfloat16:
                    raise SystemExit(f"{name}: delta {tuple(delta.shape)} for a {weight.dtype}{tuple(weight.shape)}")
                generator = torch.Generator().manual_seed(args.seed * 1_000_003 + zlib.crc32(name.encode()))
                tensors[name] = _to_bf16(weight.float() + delta, args.rounding == "stochastic", generator)
                merged_count += 2 if name.endswith("gate_up_proj") else 1
            save_file(tensors, args.out / shard, metadata=metadata)
            print(f"{shard} written", flush=True)
    if merged_count != expected:
        raise SystemExit(f"merged {merged_count} adapted projections, the adapter holds {expected}")
    for side in SIDE_FILES:
        if (args.base / side).exists():
            shutil.copy2(args.base / side, args.out / side)
    print(f"merged {merged_count} projections with {args.rounding} rounding")


if __name__ == "__main__":
    main()
