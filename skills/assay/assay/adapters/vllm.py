"""How each model family is served by Halo's vLLM image for evaluation: the server flags and how a request asks
for a reasoning level. Reads flag names only; nothing here imports vLLM.

The flags are the ones Halo's model pages give for each family. A reasoning parser moves the chain of thought
into `reasoning_content`, so `content` holds the answer alone."""

from dataclasses import dataclass, field

REASONING_LEVELS = ("off", "low", "medium", "high")


@dataclass(frozen=True)
class Family:
    name: str
    server_args: tuple[str, ...]
    # How a request sets reasoning: a chat-template kwarg taking the level, or a switch that is only on or off.
    effort_kwarg: str = ""
    switch_kwarg: str = ""
    levels: tuple[str, ...] = REASONING_LEVELS
    extra_kwargs: dict = field(default_factory=dict)

    def template_kwargs(self, level: str) -> dict:
        """The chat-template kwargs that ask for `level`. A level the family cannot express raises."""
        if level not in self.levels:
            raise ValueError(f"{self.name} takes reasoning {', '.join(self.levels)}, not {level!r}")
        kwargs = dict(self.extra_kwargs)
        if self.switch_kwarg:
            kwargs[self.switch_kwarg] = level != "off"
        if self.effort_kwarg and level != "off":
            kwargs[self.effort_kwarg] = level
        return kwargs


FAMILIES: dict[str, Family] = {
    "gpt-oss": Family(
        "gpt-oss",
        (
            "--moe-backend",
            "triton",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
        ),
        effort_kwarg="reasoning_effort",
        levels=("low", "medium", "high"),
    ),
    "nemotron-h": Family(
        "nemotron-h",
        (
            "--moe-backend",
            "triton",
            "--trust-remote-code",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--reasoning-parser",
            "nemotron_v3",
        ),
        switch_kwarg="enable_thinking",
        levels=("off", "high"),
    ),
    "muse-glimmer": Family(
        "muse-glimmer",
        (
            "--reasoning-parser",
            "muse_glimmer",
            "--chat-template",
            "/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        ),
        effort_kwarg="reasoning_effort",
        levels=("low", "medium", "high"),
    ),
    "gemma4": Family(
        "gemma4",
        (
            "--moe-backend",
            "triton",
            "--reasoning-parser",
            "gemma4",
            "--chat-template",
            "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ),
        effort_kwarg="reasoning_effort",
        switch_kwarg="enable_thinking",
    ),
    "qwen3": Family(
        "qwen3",
        ("--moe-backend", "triton", "--reasoning-parser", "qwen3"),
        switch_kwarg="enable_thinking",
        levels=("off", "high"),
    ),
}


def get_family(name: str) -> Family:
    if name not in FAMILIES:
        raise ValueError(f"unknown family {name!r}; one of {', '.join(sorted(FAMILIES))}")
    return FAMILIES[name]
