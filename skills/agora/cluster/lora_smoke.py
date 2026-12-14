"""LoRA parity test for gpt-oss-20b: does vLLM apply non-zero expert and attention adapters the way HF + PEFT does?

`--hf` (Halo image) loads the bf16-dequantized model, fills random lora_B into PEFT adapters one component at a
time (gate_up, down, attention, all three) and saves each variant with its HF reference log-probs, plus two
controls built from the files: gate_up rows de-interleaved and each expert's down delta transposed, the two
mistakes a converter can make that the shapes do not catch. `--vllm` (vLLM image) serves the MXFP4 checkpoint
with every adapter and compares. Usage: python lora_smoke.py --hf|--vllm <snapshot> <out_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

RANK = 8
EXPERT_PARAMS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
# Candidate lora_B stds per component. Each component gets the one whose mean true-token shift lands closest to
# TARGET_SHIFT: well above the ~0.04 nats vLLM and HF differ by with no adapter, and below the range where
# the shift grows faster than the std and amplifies numeric differences.
COMPONENT_STDS = {"gate_up": [0.03, 0.1, 0.2, 0.3], "down": [0.1, 0.2, 0.3, 0.5, 1.0],
                  "attention": [0.003, 0.01, 0.02, 0.05, 0.1]}
TARGET_SHIFT = 0.3  # nats
EXPERT_SWEEP = [0.03, 0.1, 0.3]  # both expert components at one std: shows how the error scales with the shift
MAX_REL_SHIFT_ERR = 0.35
MIN_CORR = 0.9
HF_TOPK = 64
VLLM_TOPK = 20
SEED = 0
PROMPTS = [
    "Write a Triton kernel that adds two bf16 vectors elementwise. The kernel takes pointers to x, y and out, "
    "the number of elements, and a BLOCK_SIZE constexpr, and masks the tail block.",
    "The river had frozen early that year, and the ferryman, who had crossed it twice a day for forty years, "
    "stood on the bank wondering whether the ice would hold the weight of the mail cart.",
    "def topk_softmax(logits, k):\n    vals, idx = logits.topk(k, dim=-1)\n    probs = vals.softmax(dim=-1)\n"
    "    return probs, idx\n\n# Route each token to its top-4 experts out of 32 and renormalize the weights.",
    "Theorem. For every prime p and every integer a not divisible by p, a^(p-1) is congruent to 1 modulo p. "
    "Proof. Consider the residues a, 2a, ..., (p-1)a modulo p.",
]
CHECKED = ["gate_up_only", "down_only", "expert_only", "attn_only", "mixed"]
CONTROLS = {"gate_up_swapped": "gate_up_only", "down_transposed": "down_only"}


def _hf_logprobs(model, ids: list[list[int]]) -> list[list[dict]]:
    """Per prompt, per position i >= 1: the true token's log-prob and the top-HF_TOPK {id: logprob}."""
    out = []
    with torch.no_grad():
        for seq in ids:
            lp = torch.log_softmax(model(input_ids=torch.tensor([seq], device="cuda")).logits[0].float(), dim=-1)
            rows = []
            for i in range(1, len(seq)):
                vals, idx = lp[i - 1].topk(HF_TOPK)
                rows.append({"tok": seq[i], "lp": lp[i - 1, seq[i]].item(),
                             "top": dict(zip(idx.tolist(), vals.tolist()))})
            out.append(rows)
    return out


def _mean_true_shift(a: list[list[dict]], b: list[list[dict]]) -> float:
    d = [abs(x["lp"] - y["lp"]) for pa, pb in zip(a, b) for x, y in zip(pa, pb)]
    return sum(d) / len(d)


def _component(name: str, rows: int, gate_up_rows: int) -> str:
    if ".mlp.experts." not in name:
        return "attention"
    return "gate_up" if rows == gate_up_rows else "down"


def _fill_lora_b(model, adapter: str, units: dict[str, torch.Tensor], stds: dict[str, float],
                 gate_up_rows: int) -> None:
    """Set each lora_B of the adapter to unit noise times its component's std (0 for a component not named)."""
    for name, p in model.named_parameters():
        if f"lora_B.{adapter}." in name:
            p.data.copy_(units[name] * stds.get(_component(name, p.shape[0], gate_up_rows), 0.0))


def _load_adapter(src: Path) -> dict[str, torch.Tensor]:
    import safetensors.torch  # noqa: PLC0415

    return safetensors.torch.load_file(str(src / "adapter_model.safetensors"))


def _save_adapter(state: dict[str, torch.Tensor], src: Path, dst: Path) -> None:
    import safetensors.torch  # noqa: PLC0415

    dst.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(state, str(dst / "adapter_model.safetensors"))
    (dst / "adapter_config.json").write_text((src / "adapter_config.json").read_text())


def _deinterleave_gate_up(src: Path, dst: Path, gate_up_rows: int) -> int:
    """Copy the adapter with each gate_up lora_B's rows reordered [even rows, odd rows]."""
    state = _load_adapter(src)
    keys = [k for k, t in state.items() if "lora_B" in k and t.shape[0] == gate_up_rows]
    for k in keys:
        state[k] = torch.cat([state[k][0::2], state[k][1::2]], dim=0).contiguous()
    _save_adapter(state, src, dst)
    return len(keys)


def _transpose_down(src: Path, dst: Path, hidden: int, experts: int) -> int:
    """Copy the adapter with each expert's down delta B_e @ A_e replaced by its transpose (square when I == H).

    Uses the layout vLLM and PEFT share: lora_A is (experts * r, in), lora_B is (out, r * experts).
    """
    state = _load_adapter(src)
    keys = [k for k, t in state.items() if "lora_B" in k and ".mlp.experts." in k and t.shape[0] == hidden]
    for kb in keys:
        ka = kb.replace("lora_B", "lora_A")
        a3 = state[ka].reshape(experts, RANK, -1)
        b3 = state[kb].reshape(hidden, RANK, experts).permute(2, 0, 1)
        if a3.shape[-1] != hidden:
            sys.exit(f"{ka}: in_features {a3.shape[-1]} != out_features {hidden}, the down delta is not square")
        state[ka] = b3.transpose(1, 2).reshape(experts * RANK, hidden).contiguous()
        state[kb] = a3.transpose(1, 2).permute(1, 2, 0).reshape(hidden, RANK * experts).contiguous()
    _save_adapter(state, src, dst)
    return len(keys)


def run_hf(model_path: str, out: Path) -> None:
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model_path)
    ids = [tok(p)["input_ids"] for p in PROMPTS]
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="eager")
    cfg = model.config
    gate_up_rows = 2 * cfg.intermediate_size
    ref = {"base": _hf_logprobs(model, ids)}

    common = dict(r=RANK, lora_alpha=RANK, lora_dropout=0.0, bias="none", target_parameters=EXPERT_PARAMS)
    model = get_peft_model(model, LoraConfig(target_modules=[], **common), adapter_name="expert_only")
    model.add_adapter("mixed", LoraConfig(target_modules=ATTENTION_MODULES, **common))
    for adapter in ("expert_only", "mixed"):
        found = {_component(n, p.shape[0], gate_up_rows)
                 for n, p in model.named_parameters() if f"lora_B.{adapter}." in n}
        want = {"gate_up", "down"} | ({"attention"} if adapter == "mixed" else set())
        if found != want:
            sys.exit(f"adapter {adapter} adapts {sorted(found)}, expected {sorted(want)}")

    gen = torch.Generator(device="cuda").manual_seed(SEED)
    units = {n: torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype)
             for n, p in model.named_parameters() if "lora_B." in n}

    calibration, std = {}, {}
    for component, candidates in COMPONENT_STDS.items():
        adapter = "mixed" if component == "attention" else "expert_only"
        model.set_adapter(adapter)
        calibration[component] = {}
        for s in candidates:
            _fill_lora_b(model, adapter, units, {component: s}, gate_up_rows)
            calibration[component][s] = _mean_true_shift(ref["base"], _hf_logprobs(model, ids))
            print(f"{component} B std {s:g}: mean true-token shift {calibration[component][s]:.4f} nats", flush=True)
        std[component] = min(candidates, key=lambda s: abs(math.log(max(calibration[component][s], 1e-9) / TARGET_SHIFT)))

    experts = {"gate_up": std["gate_up"], "down": std["down"]}
    variants = {
        "gate_up_only": ("expert_only", {"gate_up": std["gate_up"]}),
        "down_only": ("expert_only", {"down": std["down"]}),
        "expert_only": ("expert_only", experts),
        "attn_only": ("mixed", {"attention": std["attention"]}),
        "mixed": ("mixed", experts | {"attention": std["attention"]}),
    } | {f"expert_sweep@{s:g}": ("expert_only", {"gate_up": s, "down": s}) for s in EXPERT_SWEEP}
    paths, shifts = {}, {}
    for name, (adapter, stds) in variants.items():
        model.set_adapter(adapter)
        _fill_lora_b(model, adapter, units, stds, gate_up_rows)
        ref[name] = _hf_logprobs(model, ids)
        shifts[name] = _mean_true_shift(ref["base"], ref[name])
        model.save_pretrained(str(out / "adapters" / name), selected_adapters=[adapter])
        paths[name] = str(out / "adapters" / name / adapter)
        print(f"{name}: B stds {stds}, mean true-token shift {shifts[name]:.4f} nats", flush=True)

    n = _deinterleave_gate_up(Path(paths["gate_up_only"]), out / "adapters" / "gate_up_swapped", gate_up_rows)
    m = _transpose_down(Path(paths["down_only"]), out / "adapters" / "down_transposed",
                        cfg.hidden_size, cfg.num_local_experts)
    if n != cfg.num_hidden_layers or m != cfg.num_hidden_layers:
        sys.exit(f"controls changed {n} gate_up and {m} down tensors, expected {cfg.num_hidden_layers} each")
    for name in CONTROLS:
        paths[name] = str(out / "adapters" / name)

    (out / "hf_ref.json").write_text(json.dumps({"ids": ids, "std": std, "calibration": calibration, "hf_shift": shifts,
                                                 "paths": paths, "ref": ref}))


def _vllm_rows(output) -> list[dict]:
    return [{"tok": t, "lp": pos[t].logprob, "top": {k: v.logprob for k, v in pos.items()}}
            for t, pos in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:])]


def _corr(x: list[float], y: list[float]) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def _compare(v_base, v_lora, h_base, h_lora) -> dict:
    """vLLM against HF over true tokens: absolute error, and how well vLLM's shift from the adapter tracks HF's."""
    v_shift, h_shift, err, top_err = [], [], [], []
    for vb, vl, hb, hl in zip(v_base, v_lora, h_base, h_lora):
        for a, b, c, d in zip(vb, vl, hb, hl):
            v_shift.append(b["lp"] - a["lp"])
            h_shift.append(d["lp"] - c["lp"])
            err.append(abs(b["lp"] - d["lp"]))
            # The HF reference went through JSON, so its token ids are string keys.
            top_err += [abs(lp - d["top"][str(t)]) for t, lp in b["top"].items() if str(t) in d["top"]]
    h_mean = sum(map(abs, h_shift)) / len(h_shift)
    shift_err = sum(abs(v - h) for v, h in zip(v_shift, h_shift)) / len(h_shift)
    return {"shift_corr": round(_corr(v_shift, h_shift), 4),
            "rel_shift_err": round(shift_err / h_mean, 4) if h_mean > 0 else float("nan"),
            "hf_shift_mean": round(h_mean, 4), "vllm_shift_mean": round(sum(map(abs, v_shift)) / len(v_shift), 4),
            "err_mean": round(sum(err) / len(err), 4), "err_max_true": round(max(err), 4),
            "err_max_topk": round(max(top_err, default=float("nan")), 4), "n_true": len(err), "n_topk": len(top_err)}


def run_vllm(model_path: str, out: Path) -> dict:
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    hf = json.loads((out / "hf_ref.json").read_text())
    ref, paths = hf["ref"], hf["paths"]
    prompts = [{"prompt_token_ids": s} for s in hf["ids"]]
    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=VLLM_TOPK)
    # The triton MoE backend refuses LoRA on MXFP4.
    llm = LLM(model=model_path, moe_backend="auto", gpu_memory_utilization=0.85, max_model_len=4096,
              enable_lora=True, max_lora_rank=RANK, max_loras=2, max_cpu_loras=len(paths), seed=SEED)
    got = {"base": [_vllm_rows(o) for o in llm.generate(prompts, params)]}
    for i, (name, path) in enumerate(paths.items(), start=1):
        got[name] = [_vllm_rows(o) for o in llm.generate(prompts, params, lora_request=LoRARequest(name, i, path))]

    result = {"std": hf["std"], "calibration": hf["calibration"],
              "base_vs_hf": _compare(got["base"], got["base"], ref["base"], ref["base"])}
    for name in paths:
        result[name] = _compare(got["base"], got[name], ref["base"], ref[CONTROLS.get(name, name)])
    checks = {}
    for name in CHECKED:
        checks[f"{name}: shift_corr >= {MIN_CORR}"] = result[name]["shift_corr"] >= MIN_CORR
        checks[f"{name}: rel_shift_err <= {MAX_REL_SHIFT_ERR}"] = result[name]["rel_shift_err"] <= MAX_REL_SHIFT_ERR
    for control, correct in CONTROLS.items():
        checks[f"{control} detected: rel_shift_err >= 2x {correct}'s"] = (
            result[control]["rel_shift_err"] >= 2 * result[correct]["rel_shift_err"])
    result["checks"] = checks
    result["pass"] = all(checks.values())
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hf", action="store_true")
    mode.add_argument("--vllm", action="store_true")
    ap.add_argument("model_path")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.hf:
        run_hf(args.model_path, out)
        return
    result = run_vllm(args.model_path, out)
    result["elapsed_s"] = round(time.time() - t0, 1)
    (out / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nLoRA parity: {'PASS' if result['pass'] else 'FAIL'}")
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
