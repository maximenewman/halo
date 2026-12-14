#!/bin/bash
# On a login node (it has the network): the pinned text sample and each row's tokenizer files, into the shared root.
#   prefetch_cpu_rows.sh <row> [<row> ...]
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=$ROOT/data/reference
for row in "$@"; do
    echo "== $row =="
    "$X" python scripts/benchmarks/reference/compare.py data "$row" --root "$REF" 2>&1 | tail -4
    "$X" python - "$row" <<'PY' 2>&1 | tail -3
import sys
sys.path.insert(0, "scripts/benchmarks/reference")
from launching import resolve_model_dir
from rows import load_rows

row = load_rows()[sys.argv[1]]
print("tokenizer snapshot:", resolve_model_dir(row))
PY
done
echo "files under the reference root: $(find "$REF" -type f | wc -l) | size: $(du -sh "$REF" | cut -f1)"
find "$REF" -maxdepth 4 -type f | head -12
echo "HF cache: $(du -sh "$ROOT/data/hf" | cut -f1), $(find "$ROOT/data/hf" | wc -l) entries"
