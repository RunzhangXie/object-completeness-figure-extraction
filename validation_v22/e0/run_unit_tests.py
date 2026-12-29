"""Run the E0 unit-test module and write evidence/e0/unit_test_results_v11.json.

Usage (from the project root)::

    python validation_v22/e0/run_unit_tests.py
    python -m validation_v22.e0.run_unit_tests

It executes ``validation_v22.tests.test_e0_unit`` with unittest and records a
per-test pass/fail entry.  E0 v1.1 adds the occlusion units U17–U24 and
occlusion extras on top of the v1.0 baseline (U01–U16 + 20 extras = 36 tests).
The v1.0 baseline file ``unit_test_results.json`` is preserved untouched (and
copied to ``unit_test_results_v10_baseline.json``); this runner writes the new
``unit_test_results_v11.json``.  Exit code is 0 only when every test passes and
all 16 baseline protocol units + all 8 occlusion units pass.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EVIDENCE_DIR = PROJECT_ROOT / "validation_v22" / "evidence" / "e0"
DEFAULT_OUT = EVIDENCE_DIR / "unit_test_results_v11.json"

UNIT_RE = re.compile(r"^test_u(\d{2})_")
OCCLUSION_CLASS = "TestE0OcclusionUnits"
BASELINE_UNIT_IDS = tuple(f"U{i:02d}" for i in range(1, 17))
OCCLUSION_UNIT_IDS = tuple(f"U{i:02d}" for i in range(17, 25))


class E0TestResult(unittest.TextTestResult):
    """Collect one machine-readable record per test method."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: list[dict] = []
        self._t0 = 0.0
        self._status = "pass"
        self._detail = ""

    def startTest(self, test):  # noqa: N802 - unittest API
        super().startTest(test)
        self._t0 = time.perf_counter()
        self._status = "pass"
        self._detail = ""

    def addSuccess(self, test):  # noqa: N802
        super().addSuccess(test)
        self._status = "pass"

    def addFailure(self, test, err):  # noqa: N802
        super().addFailure(test, err)
        self._status = "fail"
        self._detail = self._exc_info_to_string(err, test)[-4000:]

    def addError(self, test, err):  # noqa: N802
        super().addError(test, err)
        self._status = "error"
        self._detail = self._exc_info_to_string(err, test)[-4000:]

    def addSkip(self, test, reason):  # noqa: N802
        super().addSkip(test, reason)
        self._status = "skip"
        self._detail = str(reason)

    def stopTest(self, test):  # noqa: N802
        super().stopTest(test)
        duration_ms = round((time.perf_counter() - self._t0) * 1000.0, 3)
        method = test.id().split(".")[-1]
        parts = test.id().split(".")
        class_name = parts[-2] if len(parts) >= 2 else ""
        doc = (test.shortDescription() or "").strip()
        rec = {
            "test": method,
            "full_id": test.id(),
            "status": self._status,
            "duration_ms": duration_ms,
            "description": doc,
            "test_class": class_name,
        }
        if self._detail:
            rec["detail"] = self._detail
        m = UNIT_RE.match(method)
        if class_name == OCCLUSION_CLASS:
            if m:
                rec["id"] = "U" + m.group(1)
                rec["kind"] = "occlusion_unit"
            else:
                rec["id"] = method
                rec["kind"] = "occlusion_extra"
        elif m:
            rec["id"] = "U" + m.group(1)
            rec["kind"] = "protocol_unit"
        else:
            rec["id"] = method
            rec["kind"] = "extra"
        self.records.append(rec)


def _count(records: list[dict]) -> dict:
    return {
        "total": len(records),
        "passed": sum(1 for r in records if r["status"] == "pass"),
        "failed": sum(1 for r in records if r["status"] == "fail"),
        "errors": sum(1 for r in records if r["status"] == "error"),
        "skipped": sum(1 for r in records if r["status"] == "skip"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run E0 unit tests and write JSON evidence (v1.1)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output JSON path")
    args = parser.parse_args(argv)
    out_path = Path(args.out)

    suite = unittest.defaultTestLoader.loadTestsFromName("validation_v22.tests.test_e0_unit")
    runner = unittest.TextTestRunner(verbosity=2, resultclass=E0TestResult, stream=sys.stdout)
    t0 = time.perf_counter()
    result: E0TestResult = runner.run(suite)
    elapsed = round(time.perf_counter() - t0, 3)

    kind_order = {"protocol_unit": 0, "extra": 1, "occlusion_unit": 2, "occlusion_extra": 3}
    records = sorted(
        result.records,
        key=lambda r: (kind_order.get(r["kind"], 9), r.get("id", ""), r["test"]),
    )
    units = [r for r in records if r["kind"] == "protocol_unit"]
    extras = [r for r in records if r["kind"] == "extra"]
    occ_units = [r for r in records if r["kind"] == "occlusion_unit"]
    occ_extras = [r for r in records if r["kind"] == "occlusion_extra"]
    baseline36 = units + extras

    units.sort(key=lambda r: r["id"])
    occ_units.sort(key=lambda r: r["id"])
    for rec in units:
        rec["expected_id"] = rec["id"]
    for rec in occ_units:
        rec["expected_id"] = rec["id"]

    total = len(records)
    passed = sum(1 for r in records if r["status"] == "pass")
    failed = sum(1 for r in records if r["status"] == "fail")
    errors = sum(1 for r in records if r["status"] == "error")
    skipped = sum(1 for r in records if r["status"] == "skip")

    base_counts = _count(baseline36)
    all_counts = _count(records)
    payload = {
        "schema": "v22.e0.unit_test_results.v11",
        "e0_version": "E0 v1.1 — occlusion priority / z-order / object logic",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "python -m unittest validation_v22.tests.test_e0_unit -v",
        "runner": "validation_v22/e0/run_unit_tests.py",
        "python": sys.version.split()[0],
        "project_root": ".",
        "test_module": "validation_v22/tests/test_e0_unit.py",
        "vlm_note": "No real VLM was called: all VLM paths use FakeVlmClient stubs only.",
        "baseline_note": (
            "v1.0 baseline (36/36) is preserved untouched in "
            "evidence/e0/unit_test_results.json (and copied to unit_test_results_v10_baseline.json); "
            "this v1.1 file contains the old 36 tests re-run plus the new occlusion tests."
        ),
        "elapsed_s": elapsed,
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "old_36_total": base_counts["total"],
            "old_36_passed": base_counts["passed"],
            "new_total": len(occ_units) + len(occ_extras),
            "new_passed": sum(1 for r in occ_units + occ_extras if r["status"] == "pass"),
            "protocol_units_total": len(units),
            "protocol_units_passed": sum(1 for r in units if r["status"] == "pass"),
            "u01_u16_total": len(units),
            "u01_u16_passed": sum(1 for r in units if r["status"] == "pass"),
            "occlusion_units_total": len(occ_units),
            "occlusion_units_passed": sum(1 for r in occ_units if r["status"] == "pass"),
            "u17_u24_total": len(occ_units),
            "u17_u24_passed": sum(1 for r in occ_units if r["status"] == "pass"),
            "extra_total": len(extras),
            "extra_passed": sum(1 for r in extras if r["status"] == "pass"),
            "occlusion_extra_total": len(occ_extras),
            "occlusion_extra_passed": sum(1 for r in occ_extras if r["status"] == "pass"),
        },
        "unit_tests": units,
        "occlusion_unit_tests": occ_units,
        "extra_tests": extras,
        "occlusion_extra_tests": occ_extras,
        "all_tests": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== E0 v1.1 unit test evidence ===")
    print(f"total={total} passed={passed} failed={failed} errors={errors} skipped={skipped}")
    print(f"old 36 (U01-U16 + extras): {base_counts['passed']}/{base_counts['total']} pass")
    print(f"U01-U16: {sum(1 for r in units if r['status'] == 'pass')}/{len(units)} pass")
    print(f"U17-U24: {sum(1 for r in occ_units if r['status'] == 'pass')}/{len(occ_units)} pass")
    print(f"occlusion extras: {sum(1 for r in occ_extras if r['status'] == 'pass')}/{len(occ_extras)} pass")
    print(f"wrote {out_path}")
    ok = (
        failed == 0
        and errors == 0
        and len(units) == 16
        and all(r["status"] == "pass" for r in units)
        and len(occ_units) == 8
        and all(r["status"] == "pass" for r in occ_units)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
