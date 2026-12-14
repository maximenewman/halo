"""The registered framework adapters. The core knows nothing about any framework; each one plugs in here."""

from assay.adapter import Adapter
from assay.adapters.halo import HALO

ADAPTERS: dict[str, Adapter] = {
    "halo": HALO,
    "generic": Adapter(name="generic", base_model_key="model_name_or_path"),
}


def get_adapter(name: str) -> Adapter:
    if name not in ADAPTERS:
        raise ValueError(f"unknown adapter {name!r}; one of {', '.join(sorted(ADAPTERS))}")
    return ADAPTERS[name]
