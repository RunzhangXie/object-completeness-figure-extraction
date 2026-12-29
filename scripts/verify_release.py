"""Recompute frozen evidence and compare the complete result with the reference."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/recomputed/independent_recalculation.json"
REFERENCE = ROOT / "validation_v22/evidence/recalculation_reference.json"

subprocess.run([sys.executable, str(ROOT / "scripts/recompute_evidence.py")], cwd=ROOT, check=True)
actual = json.loads(RESULT.read_text(encoding="utf-8"))
expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
if actual != expected:
    keys = sorted(set(actual) | set(expected))
    mismatch = [k for k in keys if actual.get(k) != expected.get(k)]
    raise SystemExit("Recalculation mismatch in: " + ", ".join(mismatch))
print("Verified: every recomputed manuscript evidence block matches the frozen reference.")
print(f"Evidence blocks: {len(actual)}")
print(f"Result: {RESULT.relative_to(ROOT)}")
