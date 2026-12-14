"""Assay: an analysis and measurement harness for post-training runs.

It refuses a bad launch, makes a number trustworthy, or names the next experiment. The core imports nothing
outside the standard library; a training framework plugs in through `assay.adapters`."""

HARNESS_VERSION = "0.1.0"
