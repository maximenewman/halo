#!/usr/bin/env python3
"""Runs the Assay command line from a checkout: `python3.12 skills/assay/scripts/assay.py <command>`."""

import sys
from pathlib import Path

# The package sits one directory up and is not installed: put it on the path before importing it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assay.cli import main  # noqa: E402

sys.exit(main())
