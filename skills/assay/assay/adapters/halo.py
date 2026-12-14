"""Halo's YAML configs as Assay experiments, and how Halo renders and masks a row. Reads key names only: nothing
here imports Halo."""

from collections.abc import Mapping
from pathlib import Path

from assay.adapter import Adapter
from assay.tokens import RenderOptions

TEMPLATE_SUFFIXES = (".jinja", ".jinja2", ".j2")


def _chat_template(value: str | None, base: Path) -> str | None:
    """A template file's text, found as Halo finds it (from the working directory, the repo root) or beside the spec;
    any other string is the template itself."""
    if not value or not value.endswith(TEMPLATE_SUFFIXES):
        return value or None
    for path in (Path(value), base / value):
        if path.is_file():
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"chat_template {value} is neither under the working directory nor beside the spec")


def halo_render_options(config: Mapping, base: Path) -> RenderOptions:
    """The SFT script's rendering and completion-mask fields, with Halo's defaults."""
    return RenderOptions(
        chat_template=_chat_template(config.get("chat_template"), base),
        force_chat_template=bool(config.get("force_chat_template")),
        marker=config.get("assistant_message_template"),
        completions_only=config.get("train_on_completions_only", True),
        last_only=bool(config.get("train_on_last_assistant_only")),
        tools_field=config.get("tools_field"),
        reasoning_effort_field=config.get("reasoning_effort_field"),
        interleaved_thinking=bool(config.get("interleaved_thinking")),
        system_prompt=config.get("system_prompt"),
        system_role=config.get("model_supports_system_role", True),
        eos_token=config.get("eos_token"),
        packed=bool(config.get("packing") or config.get("padding_free")),
    )


HALO = Adapter(
    name="halo",
    base_model_key="model_name_or_path",
    # `dataset` names where the rows live; the experiment's `data_sha` names what they are.
    excluded=frozenset(
        {
            "dataset",
            "save_steps",
            "save_strategy",
            "eval_steps",
            "eval_strategy",
            "per_device_eval_batch_size",
            "dataloader_num_workers",
            "enable_torch_profiler",
            "rollout_adapter_dir",
        }
    ),
    unordered_lists=frozenset({"lora_target_modules"}),
    weights={"config.method": 4.0, "config.use_peft": 3.0, "config.loss_type": 2.0},
    render_options=halo_render_options,
)
