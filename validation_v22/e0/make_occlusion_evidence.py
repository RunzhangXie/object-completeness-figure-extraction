"""Generate E0 v1.1 occlusion unit artifacts (U17–U24 + occlusion extras).

Usage (from the project root)::

    python validation_v22/e0/make_occlusion_evidence.py
    python -m validation_v22.e0.make_occlusion_evidence

Writes under ``validation_v22/evidence/e0/`` (v1.0 artifacts are never touched):

    occlusion_units/U17..U24/
        decisions.jsonl      full Decision records (incl. evidence.occlusion)
        masks/*.npz          before/after masks per decision (DecisionLogger)
        summary.json         scenario metadata + occlusion summary + RevisionResult
    occlusion_units/extras/x_occlusion_*/   explicit-relation / remove-exposes extras
    occlusion_units_index.json                 index of all occlusion artifacts

Everything is deterministic (no timestamps inside decisions/logs; the index
carries a generation timestamp only).  No real VLM is called.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation_v22.e0 import DecisionLogger, RevisionEngine, relation_edges  # noqa: E402
from validation_v22.e0.scenarios import (  # noqa: E402
    OCCLUSION_EXTRA_BUILDERS,
    OCCLUSION_UNIT_BUILDERS,
)

EVIDENCE_DIR = PROJECT_ROOT / "validation_v22" / "evidence" / "e0"
OCCLUSION_ORDER = ["U17", "U18", "U19", "U20", "U21", "U22", "U23", "U24"]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _clean_dir(path: Path, root: Path) -> None:
    resolved = path.resolve()
    root = root.resolve()
    if resolved == root or root not in resolved.parents:
        raise RuntimeError(f"refusing to clean outside evidence/e0: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _decision_occlusion_summary(d) -> dict:
    occ = d.evidence.occlusion or {}
    tr = occ.get("transfer") or {}
    comp = occ.get("competition") or {}
    return {
        "operation_id": d.operation_id,
        "operation_type": d.operation_type,
        "target_object_id": d.target_object_id,
        "source_object_id": d.source_object_id,
        "status": d.status,
        "selected": bool(d.selected),
        "reason_codes": list(d.reason_codes),
        "occlusion_status": occ.get("status"),
        "target_z_order": occ.get("target_z_order"),
        "source_z_order": occ.get("source_z_order"),
        "candidate_occluded_by_higher_z_px": (occ.get("candidate") or {}).get("occluded_by_higher_z_px"),
        "candidate_occluded_by": (occ.get("candidate") or {}).get("occluded_by"),
        "gap_before": {
            k: (occ.get("gap", {}).get("before") or {}).get(k)
            for k in ("occluded_gap_px", "visible_gap_px", "occluded_gap_count", "visible_gap_count")
        },
        "gap_after": {
            k: (occ.get("gap", {}).get("after") or {}).get(k)
            for k in ("occluded_gap_px", "visible_gap_px", "occluded_gap_count", "visible_gap_count")
        },
        "transfer_direction": tr.get("direction"),
        "transfer_priority_violation": bool(tr.get("priority_violation", False)),
        "exposes_lower_object": bool(occ.get("exposes_lower_object", False)),
        "exposed_lower_objects": sorted((occ.get("exposed_lower_objects") or {}).keys()),
        "competition_lost_to": comp.get("lost_to"),
        "decision_hash": d.decision_hash,
    }


def _run(sc, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    logger = DecisionLogger(outdir / "decisions.jsonl", mask_dir=outdir / "masks", save_masks=True)
    engine = RevisionEngine(sc.config, vlm_client=sc.vlm_client, logger=logger)
    try:
        res = engine.run(sc.context, proposals=list(sc.proposals))
    finally:
        logger.close()

    result_dict = res.to_dict(include_decisions=True)
    if result_dict.get("log_path"):
        result_dict["log_path"] = "decisions.jsonl"
    mask_dir = outdir / "masks"
    mask_files = sorted(p.name for p in mask_dir.glob("*.npz")) if mask_dir.exists() else []
    ctx = sc.context
    summary = {
        "unit_id": sc.unit_id,
        "title": sc.title,
        "case_id": sc.case_id,
        "expectation": sc.expectation,
        "notes": list(sc.notes),
        "config": sc.config.to_dict(),
        "config_hash": sc.config.config_hash(),
        "proposals": [p.to_dict() for p in sc.proposals],
        "vlm_client": type(sc.vlm_client).__name__ if sc.vlm_client is not None else None,
        "vlm_calls": len(sc.vlm_client.calls) if sc.vlm_client is not None else 0,
        "initial_z_order": {oid: int(ctx.specs[oid].z_order) for oid in ctx.object_ids},
        "occlusion_edges": [[h, t] for h, t in relation_edges(ctx.specs)],
        "occlusion_decisions": [_decision_occlusion_summary(d) for d in res.decisions],
        "result": result_dict,
        "decision_log": "decisions.jsonl",
        "mask_artifacts": mask_files,
    }
    write_json(outdir / "summary.json", summary)
    return res, summary


def _index_entry(unit_id: str, sc, summary: dict, rel_dir: str, *, kind: str) -> dict:
    rd = summary["result"]
    return {
        "unit_id": unit_id,
        "kind": kind,
        "title": sc.title,
        "case_id": sc.case_id,
        "status": rd["status"],
        "iterations_run": rd["iterations_run"],
        "stopped_reason": rd["stopped_reason"],
        "n_decisions": len(rd["decisions"]),
        "decision_ids": [d["decision_id"] for d in rd["decisions"]],
        "decision_statuses": [d["status"] for d in rd["decisions"]],
        "applied_operation_ids": rd["applied_operation_ids"],
        "alternatives": rd["alternatives"],
        "unresolved_operation_ids": rd["unresolved_operation_ids"],
        "before_state_hash": rd["before_state_hash"],
        "after_state_hash": rd["after_state_hash"],
        "initial_z_order": summary["initial_z_order"],
        "occlusion_edges": summary["occlusion_edges"],
        "occlusion_decisions": summary["occlusion_decisions"],
        "decisions_log": f"{rel_dir}/decisions.jsonl",
        "summary": f"{rel_dir}/summary.json",
        "mask_artifacts": summary["mask_artifacts"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate E0 v1.1 occlusion evidence artifacts")
    parser.add_argument("--out", default=str(EVIDENCE_DIR), help="evidence/e0 directory")
    args = parser.parse_args(argv)
    ev_dir = Path(args.out)
    ev_dir.mkdir(parents=True, exist_ok=True)
    occ_root = ev_dir / "occlusion_units"
    _clean_dir(occ_root, ev_dir)
    occ_root.mkdir(parents=True, exist_ok=True)

    index = {
        "schema": "v22.e0.occlusion_units_index.v11",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "e0_version": "E0 v1.1 — occlusion priority / z-order / object logic",
        "vlm_note": "No real VLM was called: all occlusion units use the CV-only path.",
        "units": [],
        "extras": [],
    }

    for unit_id in OCCLUSION_ORDER:
        sc = OCCLUSION_UNIT_BUILDERS[unit_id]()
        rel = f"occlusion_units/{unit_id}"
        res, summary = _run(sc, occ_root / unit_id)
        index["units"].append(_index_entry(unit_id, sc, summary, rel, kind="occlusion_unit"))
        print(
            f"[{unit_id}] status={res.status:10s} iterations={res.iterations_run} "
            f"decisions={len(res.decisions)} applied={list(res.applied_operation_ids)}"
        )

    for name, builder in OCCLUSION_EXTRA_BUILDERS.items():
        sc = builder()
        safe = name.lower().replace("x-", "x_")
        rel = f"occlusion_units/extras/{safe}"
        res, summary = _run(sc, occ_root / "extras" / safe)
        index["extras"].append(_index_entry(name, sc, summary, rel, kind="occlusion_extra"))
        print(f"[{name}] status={res.status:10s} decisions={len(res.decisions)}")

    write_json(ev_dir / "occlusion_units_index.json", index)
    print(f"\nwrote {ev_dir / 'occlusion_units_index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
