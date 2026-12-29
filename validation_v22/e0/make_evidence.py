"""Generate per-scenario E0 evidence artifacts (JSONL logs + npz masks + summaries).

Usage (from the project root)::

    python validation_v22/e0/make_evidence.py
    python -m validation_v22.e0.make_evidence

Writes under ``validation_v22/evidence/e0/``:

    scenarios/U01..U16/
        decisions.jsonl      full Decision records (structured evidence + hashes)
        masks/*.npz          before/after target masks + all object masks per decision
        summary.json         scenario metadata + RevisionResult + hashes
    scenarios/U11/determinism.json    rerun / reversed-order byte-equality evidence
    scenarios/U12/variants.json       4 colour-semantics configurations, geometry stability
    extras/<unit>/**                   extra rule tests (coverage-only, revise, ...)
    decisions_index.json               index of all unit & extra logs

Everything is deterministic (no timestamps in decisions/logs; the index carries
a generation timestamp only).  U13/U14 use FakeVlmClient stubs; no real VLM.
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

from validation_v22.e0 import DecisionLogger, RevisionConfig, RevisionEngine  # noqa: E402
from validation_v22.e0.scenarios import (  # noqa: E402
    ALL_UNIT_BUILDERS,
    EXTRA_BUILDERS,
    build_u12,
    build_u16,
    swapped_channel_context,
)

EVIDENCE_DIR = PROJECT_ROOT / "validation_v22" / "evidence" / "e0"
UNIT_ORDER = ["U01", "U02", "U03", "U04", "U05", "U06", "U07", "U08", "U09", "U10", "U11", "U12", "U13", "U14", "U15", "U16"]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _run(sc, outdir: Path, *, reverse: bool = False):
    """Run one scenario with a fresh logger; return (result, summary, log_bytes, run_dir)."""
    outdir.mkdir(parents=True, exist_ok=True)
    logger = DecisionLogger(outdir / "decisions.jsonl", mask_dir=outdir / "masks", save_masks=True)
    engine = RevisionEngine(sc.config, vlm_client=sc.vlm_client, logger=logger)
    try:
        if sc.proposer is not None:
            res = engine.run(sc.context, proposer=sc.proposer)
        else:
            proposals = list(reversed(sc.proposals)) if reverse else sc.proposals
            res = engine.run(sc.context, proposals=proposals)
    finally:
        logger.close()

    result_dict = res.to_dict(include_decisions=True)
    if result_dict.get("log_path"):
        result_dict["log_path"] = "decisions.jsonl"
    mask_dir = outdir / "masks"
    mask_files = sorted(p.name for p in mask_dir.glob("*.npz")) if mask_dir.exists() else []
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
        "result": result_dict,
        "decision_log": "decisions.jsonl",
        "mask_artifacts": mask_files,
    }
    write_json(outdir / "summary.json", summary)
    log_bytes = (outdir / "decisions.jsonl").read_bytes()
    return res, summary, log_bytes, outdir


def _index_entry(unit_id: str, sc, summary: dict, rel_dir: str) -> dict:
    rd = summary["result"]
    return {
        "unit_id": unit_id,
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
        "decisions_log": f"{rel_dir}/decisions.jsonl",
        "summary": f"{rel_dir}/summary.json",
        "mask_artifacts": summary["mask_artifacts"],
    }


def _clean_dir(path: Path, root: Path) -> None:
    resolved = path.resolve()
    root = root.resolve()
    if resolved == root or root not in resolved.parents:
        raise RuntimeError(f"refusing to clean outside evidence/e0: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate E0 scenario evidence artifacts")
    parser.add_argument("--out", default=str(EVIDENCE_DIR), help="evidence/e0 directory")
    args = parser.parse_args(argv)
    ev_dir = Path(args.out)
    ev_dir.mkdir(parents=True, exist_ok=True)
    scenarios_root = ev_dir / "scenarios"
    extras_root = ev_dir / "extras"
    _clean_dir(scenarios_root, ev_dir)
    _clean_dir(extras_root, ev_dir)
    scenarios_root.mkdir(parents=True, exist_ok=True)
    extras_root.mkdir(parents=True, exist_ok=True)

    index = {
        "schema": "v22.e0.decisions_index.v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "vlm_note": "No real VLM was called: U13/U14 and VLM extras use FakeVlmClient stubs only.",
        "units": [],
        "extras": [],
    }

    for unit_id in UNIT_ORDER:
        if unit_id == "U11":
            outdir = scenarios_root / "U11"
            runs = {}
            for label, reverse in (("run1", False), ("run2", False), ("run3_reversed", True)):
                sc = build_u16(case_id="U16")
                res, summary, log_bytes, run_dir = _run(sc, outdir / label, reverse=reverse)
                runs[label] = {"res": res, "summary": summary, "log": log_bytes, "dir": run_dir}

            def norm(res):
                d = res.to_dict()
                d.pop("log_path", None)
                return d

            r1, r2, r3 = runs["run1"], runs["run2"], runs["run3_reversed"]
            mask_names = {
                label: sorted(p.name for p in (runs[label]["dir"] / "masks").glob("*.npz"))
                for label in runs
            }
            determinism = {
                "unit_id": "U11",
                "description": "same input twice + once with reversed proposal order",
                "runs": list(runs),
                "identical_normalized_results": norm(r1["res"]) == norm(r2["res"]) == norm(r3["res"]),
                "identical_log_bytes": r1["log"] == r2["log"] == r3["log"],
                "identical_decision_hashes": (
                    [d.decision_hash for d in r1["res"].decisions]
                    == [d.decision_hash for d in r2["res"].decisions]
                    == [d.decision_hash for d in r3["res"].decisions]
                ),
                "decision_hashes": [d.decision_hash for d in r1["res"].decisions],
                "operation_hashes": [d.operation_hash for d in r1["res"].decisions],
                "before_state_hash": r1["res"].before_state_hash,
                "after_state_hash": r1["res"].after_state_hash,
                "config_hash": r1["res"].config_hash,
                "applied_operation_ids": list(r1["res"].applied_operation_ids),
                "ledger": r1["res"].ledger,
                "mask_artifact_names": mask_names,
                "mask_artifact_names_equal": mask_names["run1"] == mask_names["run2"] == mask_names["run3_reversed"],
            }
            write_json(outdir / "determinism.json", determinism)
            write_json(
                outdir / "summary.json",
                dict(r1["summary"], determinism=determinism, runs=list(runs)),
            )
            index["units"].append(
                {
                    "unit_id": "U11",
                    "title": r1["summary"]["title"],
                    "case_id": r1["summary"]["case_id"],
                    "status": r1["res"].status,
                    "iterations_run": r1["res"].iterations_run,
                    "stopped_reason": r1["res"].stopped_reason,
                    "n_decisions": len(r1["res"].decisions),
                    "decision_ids": [d.decision_id for d in r1["res"].decisions],
                    "decision_statuses": [d.status for d in r1["res"].decisions],
                    "applied_operation_ids": list(r1["res"].applied_operation_ids),
                    "alternatives": list(r1["res"].alternatives),
                    "unresolved_operation_ids": list(r1["res"].unresolved_operation_ids),
                    "before_state_hash": r1["res"].before_state_hash,
                    "after_state_hash": r1["res"].after_state_hash,
                    "decisions_log": "scenarios/U11/run1/decisions.jsonl",
                    "summary": "scenarios/U11/summary.json",
                    "determinism": "scenarios/U11/determinism.json",
                    "mask_artifacts": r1["summary"]["mask_artifacts"],
                }
            )
            print(f"[{unit_id}] determinism: results={determinism['identical_normalized_results']} "
                  f"logs={determinism['identical_log_bytes']} hashes={determinism['identical_decision_hashes']}")
            continue

        if unit_id == "U12":
            sc = build_u12()
            outdir = scenarios_root / "U12"
            res, summary, _, _ = _run(sc, outdir)
            ctx = sc.context
            swapped = swapped_channel_context(ctx)
            variants = {
                "rgb_use_original": {
                    "config": {"channel_order": "rgb", "color_semantics": "use"},
                    "status": res.decisions[0].status,
                    "reason_codes": list(res.decisions[0].reason_codes),
                    "geometry_sha256": res.decisions[0].evidence.geometry_sha256,
                    "tie_signature": res.decisions[0].evidence.tie_signature,
                    "identity_status": res.decisions[0].evidence.identity["status"],
                    "candidate_color": res.decisions[0].evidence.identity["candidate"]["color"],
                    "decision_hash": res.decisions[0].decision_hash,
                    "before_state_hash": res.before_state_hash,
                    "after_state_hash": res.after_state_hash,
                }
            }
            for label, cfg, c in (
                ("bgr_use_swapped", RevisionConfig(color_semantics="use", channel_order="bgr"), swapped),
                ("rgb_use_swapped", RevisionConfig(color_semantics="use", channel_order="rgb"), swapped),
                ("rgb_ignore_swapped", RevisionConfig(color_semantics="ignore", channel_order="rgb"), swapped),
            ):
                rr = RevisionEngine(cfg).run(c, proposals=sc.proposals)
                dd = rr.decisions[0]
                variants[label] = {
                    "config": {"channel_order": cfg.channel_order, "color_semantics": cfg.color_semantics},
                    "status": dd.status,
                    "reason_codes": list(dd.reason_codes),
                    "geometry_sha256": dd.evidence.geometry_sha256,
                    "tie_signature": dd.evidence.tie_signature,
                    "identity_status": dd.evidence.identity["status"],
                    "candidate_color": dd.evidence.identity["candidate"]["color"],
                    "decision_hash": dd.decision_hash,
                    "before_state_hash": rr.before_state_hash,
                    "after_state_hash": rr.after_state_hash,
                }
            geom = {v["geometry_sha256"] for v in variants.values()}
            variant_info = {
                "unit_id": "U12",
                "geometry_stable_across_variants": len(geom) == 1,
                "geometry_sha256": sorted(geom),
                "variants": variants,
            }
            write_json(outdir / "variants.json", variant_info)
            summary["colour_variants"] = variant_info
            write_json(outdir / "summary.json", summary)
            index["units"].append(_index_entry("U12", sc, summary, "scenarios/U12"))
            print(f"[U12] geometry_stable={variant_info['geometry_stable_across_variants']} "
                  f"statuses={[v['status'] for v in variants.values()]}")
            continue

        builder = ALL_UNIT_BUILDERS[unit_id]
        sc = builder()
        rel = f"scenarios/{unit_id}"
        outdir = scenarios_root / unit_id
        res, summary, _, _ = _run(sc, outdir)
        index["units"].append(_index_entry(unit_id, sc, summary, rel))
        print(f"[{unit_id}] status={res.status:11s} decisions={len(res.decisions)} "
              f"applied={len(res.applied_operation_ids)} stopped={res.stopped_reason}")

    for name, builder in EXTRA_BUILDERS.items():
        sc = builder()
        safe = name.lower().replace("x-", "x_")
        outdir = extras_root / safe
        res, summary, _, _ = _run(sc, outdir)
        index["extras"].append(_index_entry(name, sc, summary, f"extras/{safe}"))
        print(f"[{name}] status={res.status:11s} decisions={len(res.decisions)}")

    write_json(ev_dir / "decisions_index.json", index)
    print(f"\nwrote {ev_dir / 'decisions_index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
