"""How one training framework's config lowers into an `Experiment`: the base-model field, the bookkeeping fields to
drop, the list fields whose order means nothing and the defaults a config may leave implicit."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from assay.canonical import GENERIC_EXCLUDED, GENERIC_EXCLUDED_PREFIXES, Experiment, lower
from assay.tokens import RenderOptions


@dataclass
class Adapter:
    name: str
    base_model_key: str
    excluded: frozenset[str] = frozenset()
    excluded_prefixes: tuple[str, ...] = ()
    unordered_lists: frozenset[str] = frozenset()
    defaults: Mapping[str, Mapping] = field(default_factory=dict)
    weights: Mapping[str, float] = field(default_factory=dict)
    # How the framework renders and masks a training row, read off its config; `base` resolves relative paths.
    render_options: Callable[[Mapping, Path], RenderOptions] = lambda config, base: RenderOptions(
        completions_only=False
    )

    def lower_config(self, config: Mapping, method: str = "") -> dict:
        """The config with this method's defaults filled in, bookkeeping dropped and unordered lists sorted."""
        merged = {**self.defaults.get(method, {}), **config}
        for key in self.unordered_lists & merged.keys():
            if isinstance(merged[key], list):
                merged[key] = sorted(merged[key], key=str)
        return lower(
            merged,
            excluded=GENERIC_EXCLUDED | self.excluded,
            prefixes=GENERIC_EXCLUDED_PREFIXES + self.excluded_prefixes,
        )

    def experiment(
        self,
        config: Mapping,
        *,
        data_sha: str,
        method: str = "",
        eval_split_id: str = "",
        framework_version: str = "",
    ) -> Experiment:
        if self.base_model_key not in config:
            raise ValueError(f"the config names no base model: {self.base_model_key!r} is missing")
        lowered = self.lower_config(config, method)
        return Experiment(
            base_model=str(config[self.base_model_key]),
            data_sha=data_sha,
            config={"method": method, **lowered} if method else lowered,
            eval_split_id=eval_split_id,
            framework_version=framework_version,
            weights=dict(self.weights),
        )
