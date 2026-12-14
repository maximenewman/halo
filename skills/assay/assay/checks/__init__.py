"""The built-in checks. Importing this package registers them with the analyzer."""

from assay.checks import corpus_shape, objective, split

__all__ = ["corpus_shape", "objective", "split"]
