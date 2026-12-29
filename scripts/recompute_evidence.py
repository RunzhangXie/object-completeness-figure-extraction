from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "validation_v22" / "evidence"
OUT = ROOT / "results" / "recomputed"
OUT.mkdir(parents=True, exist_ok=True)


def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(EV / rel)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def mean(df: pd.DataFrame, col: str) -> float:
    return float(pd.to_numeric(df[col], errors="coerce").mean())


results: dict[str, object] = {}

# OCL-20: all summaries below are means over the same 20 cases in each arm.
c4 = read("closed_loop_c4/per_case_arm_metrics.csv")
assert len(c4) == 80 and c4["case_id"].nunique() == 20
assert int(c4.groupby("arm")["n_regions"].sum().nunique()) == 1
assert set(c4.groupby("arm")["n_regions"].sum()) == {40}
ocl_rows = []
for arm, g in c4.groupby("arm", sort=False):
    row = {
        "arm": arm,
        "n_cases": int(g["case_id"].nunique()),
        "n_regions": int(g["n_regions"].sum()),
        "correct_contested": mean(g, "contested_correct_rate"),
        "unresolved": mean(g, "unresolved_rate"),
        "occluded_usurp": mean(g, "occluded_usurp_rate"),
        "ownership_F1": mean(g, "ownership_F1"),
        "coverage": mean(g, "coverage"),
    }
    ocl_rows.append(row)
ocl = pd.DataFrame(ocl_rows)
ocl.to_csv(OUT / "ocl20_recomputed_by_arm.csv", index=False)
results["ocl20_c4"] = ocl_rows

c12 = read("local_gap_full_arm/per_case_metrics.csv")
c12r = read("local_gap_full_arm/per_round.csv")
assert len(c12) == 20
c12_summary = {
    "n_cases": 20,
    "n_regions": 40,
    "correct_contested": mean(c12, "c12_contested"),
    "unresolved": mean(c12, "c12_unresolved"),
    "occluded_usurp": mean(c12, "c12_usurp"),
    "ownership_F1": mean(c12, "c12_F1"),
    "coverage": mean(c12, "c12_coverage"),
    "accepted": int(c12["n_accepted_ops"].sum()),
    "resolved_regions": int(c12["n_regions_resolved"].sum()),
    "overrides": int(c12["n_override_events"].sum()),
    "rollbacks": int(c12["n_rollback_events"].sum()),
    "step_rows": int((c12r["kind"] == "step").sum()),
}
assert c12_summary["accepted"] == 39
assert c12_summary["resolved_regions"] == 39
assert c12_summary["rollbacks"] == 1
results["ocl20_full_local_review"] = c12_summary

# Multi-round missing-ink revision: per-case final values, not the report summary.
c13 = read("e2_multidose_loop/per_case_final.csv")
c13r = read("e2_multidose_loop/per_round.csv")
c13t = read("e2_multidose_loop/per_tile.csv")
assert len(c13) == 30 and c13["scenario_seed"].nunique() == 6
steps = c13r[c13r["kind"] == "step"]
c13_summary = {
    "n_cases": len(c13),
    "n_scenarios": int(c13["scenario_seed"].nunique()),
    "doses": sorted(float(x) for x in c13["f"].unique()),
    "baseline_coverage": mean(c13, "baseline_coverage"),
    "final_coverage": mean(c13, "loop_final_coverage"),
    "baseline_F1": mean(c13, "baseline_F1"),
    "final_F1": mean(c13, "loop_final_F1"),
    "accepted": int(steps["accepted"].sum()),
    "structural_rejects": int(steps["candidates_e0_reject"].sum()),
    "revisions": int(steps["revisions"].sum()),
    "rollbacks": int(steps["rollback"].sum()),
    "reached_complete_target": int(c13["reached_oracle"].sum()),
}
assert c13_summary["accepted"] == 71
assert c13_summary["structural_rejects"] == 138
assert c13_summary["revisions"] == 72
assert c13_summary["rollbacks"] == 1
assert c13_summary["reached_complete_target"] == 29
results["multiround_missing_ink"] = c13_summary

c13_by_dose = c13.groupby("f", as_index=False).agg(
    n_cases=("case_id", "size"),
    baseline_coverage=("baseline_coverage", "mean"),
    final_coverage=("loop_final_coverage", "mean"),
    baseline_F1=("baseline_F1", "mean"),
    final_F1=("loop_final_F1", "mean"),
    reached_complete_target=("reached_oracle", "sum"),
)
c13_by_dose.to_csv(OUT / "multiround_missing_ink_by_dose.csv", index=False)

inspect = c13t[c13t["kind"] == "inspect"]
verify = c13t[c13t["kind"] == "verify"]
c13_vlm = {
    "inspect_n": len(inspect),
    "inspect_correct": int(inspect["correct_gap"].sum()),
    "inspect_accuracy": float(inspect["correct_gap"].mean()),
    "verify_n": len(verify),
    "verify_false_positive": int(((~verify["gt_gap"].astype(bool)) & verify["pred_gap"].astype(bool)).sum()),
    "all_n": len(c13t),
    "all_correct": int(c13t["correct_gap"].sum()),
    "all_accuracy": float(c13t["correct_gap"].mean()),
}
assert c13_vlm["inspect_n"] == 414 and c13_vlm["inspect_correct"] == 414
assert c13_vlm["verify_n"] == 216 and c13_vlm["verify_false_positive"] == 11
results["multiround_local_vlm"] = c13_vlm

# Independent local-tile continuity checks.
ts_tile = read("two_scale/per_tile.csv")
assert len(ts_tile) == 360
# The manuscript uses the binary gap test; q1c_correct additionally checks exact piece count.
tile_binary_correct = ((ts_tile["q1c_n_pieces"] > 1) == (~ts_tile["gt_continuous"].astype(bool)))
ts_gap = read("two_scale/gap_only_candidate.csv")
pred_gap = ts_gap["n_q1c_flagged"] >= 2
local_vlm = {
    "tile_n": len(ts_tile),
    "tile_correct": int(tile_binary_correct.sum()),
    "tile_accuracy": float(tile_binary_correct.mean()),
    "candidate_n": len(ts_gap),
    "candidate_correct": int((pred_gap == ts_gap["gap_gt"].astype(bool)).sum()),
    "candidate_accuracy": float((pred_gap == ts_gap["gap_gt"].astype(bool)).mean()),
}
assert local_vlm["tile_correct"] == 348 and local_vlm["tile_n"] == 360
assert local_vlm["candidate_correct"] == 59 and local_vlm["candidate_n"] == 60
results["local_vlm_continuity"] = local_vlm

# E1/E2/E3: recompute dose means directly from 432 per-case rows for each experiment.
e1 = read("E1_localization/e1_per_case_final.csv")
e1d = read("E1_localization/e1_per_dose_final.csv")
assert len(e1) == 432 and e1.groupby("dose_value").size().eq(72).all()
assert e1.groupby("dose_value")["scenario_seed"].nunique().eq(24).all()
e1_re = e1.groupby("dose_value", as_index=False).agg(
    n_cases=("case_id", "size"), n_scenes=("scenario_seed", "nunique"),
    integer=("base_median", "mean"), mle=("mle_median", "mean"),
    centroid=("centroid_median", "mean"), centroid7=("centroid7_median", "mean"),
)
for col, saved in [("integer", "base_median_mean"), ("mle", "mle_median_mean"),
                   ("centroid", "centroid_median_mean"), ("centroid7", "centroid7_median_mean")]:
    assert np.allclose(e1_re[col], e1d.sort_values("dose_value")[saved], atol=1e-12)
e1_re.to_csv(OUT / "synth3_E1_recomputed.csv", index=False)
results["synth3_E1"] = e1_re.to_dict(orient="records")

e2 = read("E2_residual/e2_per_case_final.csv")
e2d = read("E2_residual/e2_per_dose_final.csv")
assert len(e2) == 432 and e2.groupby("dose_value").size().eq(72).all()
assert e2.groupby("dose_value")["scenario_seed"].nunique().eq(24).all()
e2_re = e2.groupby("dose_value", as_index=False).agg(
    n_cases=("case_id", "size"), n_scenes=("scenario_seed", "nunique"),
    before_coverage=("before_coverage", "mean"), after_coverage=("after_coverage", "mean"),
    before_precision=("before_precision2", "mean"), after_precision=("after_precision2", "mean"),
    before_trajectory_F1=("before_F1", "mean"), after_trajectory_F1=("after_F1", "mean"),
    before_point_F1=("before_point_F1", "mean"), after_point_F1=("after_point_F1", "mean"),
    before_P95=("before_pt_err_p95_px", "mean"), after_P95=("after_pt_err_p95_px", "mean"),
    gap_after_P95=("gap_after_pt_err_p95_px", "mean"),
    gap_after_precision=("gap_after_precision2", "mean"),
)
for col, saved in [("after_coverage", "after_coverage_mean"), ("after_F1", "after_F1_mean")]:
    if col in e2_re:
        assert np.allclose(e2_re[col], e2d.sort_values("dose_value")[saved], atol=1e-12)
visible_cols = ["coverage", "recall2", "precision2", "F1", "point_F1",
                "wrong_branch_rate", "false_plateau_rate", "pt_err_median_px", "pt_err_p95_px"]
for col in visible_cols:
    a = pd.to_numeric(e2[f"vis_before_{col}"], errors="coerce")
    b = pd.to_numeric(e2[f"vis_after_{col}"], errors="coerce")
    assert np.allclose(a, b, equal_nan=True, atol=1e-12)
e2_re.to_csv(OUT / "synth3_E2_recomputed.csv", index=False)
results["synth3_E2"] = e2_re.to_dict(orient="records")
results["synth3_E2_visible_metrics_unchanged"] = True

e3 = read("E3_discrete/e3_per_case_final.csv")
e3d = read("E3_discrete/e3_per_dose_final.csv")
assert len(e3) == 432 and e3.groupby("branch_count").size().eq(72).all()
assert e3.groupby("branch_count")["scenario_seed"].nunique().eq(24).all()
e3_re = e3.groupby("branch_count", as_index=False).agg(
    n_cases=("case_id", "size"), n_scenes=("scenario_seed", "nunique"),
    baseline_identity_F1=("base_identity_F1", "mean"),
    guided_identity_F1=("guided_identity_F1", "mean"),
    baseline_P95=("base_pt_err_p95_px", "mean"), guided_P95=("guided_pt_err_p95_px", "mean"),
    baseline_resolved_P95=("base_pt_err_p95_resolved_px", "mean"),
    guided_resolved_P95=("guided_pt_err_p95_resolved_px", "mean"),
)
for col, saved in [("baseline_identity_F1", "base_identity_F1_mean"),
                   ("guided_identity_F1", "guided_identity_F1_mean"),
                   ("guided_P95", "guided_pt_err_p95_px_mean")]:
    assert np.allclose(e3_re[col], e3d.sort_values("branch_count")[saved], atol=1e-12)
assert np.allclose(e3_re["baseline_identity_F1"], 1 / e3_re["branch_count"], atol=1e-12)
e3_re.to_csv(OUT / "synth3_E3_recomputed.csv", index=False)
results["synth3_E3"] = e3_re.to_dict(orient="records")

# Real-caption field extraction by Qwen2.5-7B-Instruct.
c2 = read("c2_text/per_item_scores.csv")
c2i = read("c2_text/c2_item_summary.csv")
assert len(c2) == 110 and c2["paper_id"].nunique() == 11
k = int(c2["correct"].sum())
lo, hi = wilson(k, len(c2))
c2_summary = {
    "papers": int(c2["paper_id"].nunique()), "fields": len(c2), "correct": k,
    "accuracy": k / len(c2), "wilson95_low": lo, "wilson95_high": hi,
    "parse_success": int((c2i["n_parse_failure"] == 0).sum() * 3),
    "parse_calls": int(len(c2i) * 3),
    "gold_unknown": int(c2i["n_gold_unknown_sub"].sum()),
    "unknown_filled_specific": int(c2i["n_unknown_filled_specific"].sum()),
}
c2_summary["unknown_preserved"] = c2_summary["gold_unknown"] - c2_summary["unknown_filled_specific"]
c2_summary["unknown_filled_rate"] = c2_summary["unknown_filled_specific"] / c2_summary["gold_unknown"]
assert k == 79 and c2_summary["gold_unknown"] == 64 and c2_summary["unknown_filled_specific"] == 5
results["real_caption_fields"] = c2_summary

# v21 statistical corrections from frozen per-case rows.
loc = {}
for label in ["A", "B"]:
    d = read(f"v21_regression/localization_development_{label}_cases.csv")
    p = d.dropna(subset=["pt_err_median_px_before", "pt_err_median_px_after"]).copy()
    diff = p["pt_err_median_px_before"] - p["pt_err_median_px_after"]
    loc[label] = {
        "rows": len(d), "paired": len(p),
        "median_before": float(p["pt_err_median_px_before"].median()),
        "median_after": float(p["pt_err_median_px_after"].median()),
        "mean_paired_reduction": float(diff.mean()),
        "mean_paired_P95_change_after_minus_before": float((p["pt_err_p95_px_after"] - p["pt_err_p95_px_before"]).mean()),
        "n_median_improved": int((diff > 0).sum()),
    }
assert loc["A"]["paired"] == 23 and abs(loc["A"]["median_before"] - 0.458265) < 1e-9
assert abs(loc["A"]["median_after"] - 0.386493) < 1e-9
assert abs(loc["A"]["mean_paired_reduction"] - 0.0625946086956522) < 1e-12
results["v21_localization_corrected"] = loc

cov = read("v21_regression/coverage_development_B_paired_cases.csv")
assert len(cov) == 48
p95 = cov.dropna(subset=["pt_err_p95_px_before", "pt_err_p95_px_after"])
cov_summary = {
    "n_cases": len(cov),
    "coverage_before": mean(cov, "coverage_before"), "coverage_after": mean(cov, "coverage_after"),
    "TR_before": mean(cov, "TR_before"), "TR_after": mean(cov, "TR_after"),
    "PR_before": mean(cov, "PR_before"), "PR_after": mean(cov, "PR_after"),
    "F1_zero_denominator_before": mean(cov, "F1_v22_before"),
    "F1_zero_denominator_after": mean(cov, "F1_v22_after"),
    "point_precision_before": mean(cov, "point_precision_posthoc_tau2px_before"),
    "point_precision_after": mean(cov, "point_precision_posthoc_tau2px_after"),
    "point_F1_before": mean(cov, "point_F1_posthoc_before"),
    "point_F1_after": mean(cov, "point_F1_posthoc_after"),
    "wrong_branch_before": mean(cov, "wrong_branch_rate_before"),
    "wrong_branch_after": mean(cov, "wrong_branch_rate_after"),
    "false_plateau_before": mean(cov, "false_plateau_rate_before"),
    "false_plateau_after": mean(cov, "false_plateau_rate_after"),
    "P95_paired_n": len(p95),
    "P95_paired_reduction": float((p95["pt_err_p95_px_before"] - p95["pt_err_p95_px_after"]).mean()),
}
assert abs(cov_summary["F1_zero_denominator_before"] - 0.8152765833333333) < 1e-6
assert abs(cov_summary["F1_zero_denominator_after"] - 0.9141237591693013) < 1e-6
assert len(p95) == 47 and abs(cov_summary["P95_paired_reduction"] - 3.420936170212766) < 1e-6
s2370 = read("v21_regression/case_s2370_rows.csv")
cov_summary["excluded_case"] = "s2_te_degradation_L3_grayscale_scan_s2370"
cov_summary["excluded_case_after_P95"] = float(s2370.loc[s2370["variant"] == "ms32_res", "pt_err_p95_px"].iloc[0])
assert cov_summary["excluded_case_after_P95"] == 54.162
results["v21_coverage_corrected"] = cov_summary

# Compact machine-readable output for independent verification.
with (OUT / "independent_recalculation.json").open("w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps({
    "ocl20_full_local_review": c12_summary,
    "multiround_missing_ink": c13_summary,
    "local_vlm_continuity": local_vlm,
    "real_caption_fields": c2_summary,
    "v21_localization_corrected": loc,
    "v21_coverage_corrected": cov_summary,
}, ensure_ascii=False, indent=2))
print(f"Wrote {OUT}")
