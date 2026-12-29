"""E2_residual — missing-ink fraction dose-response, baseline vs residual-guided repair.

Controlled per-column diagnostic on synth3 E2 (semi-oracle: the local ±7 px search
window follows the GT target centreline, so detection/tracking are not under test;
the test is whether weak residual ink + continuity can restore a missing centre).

Baseline (before): weighted-centroid localizer accepted if peak darkness >= T_STRONG.
Repair (after): for columns with no accepted baseline point, PCHIP interpolation from
the accepted baseline points, gated by residual evidence (max darkness in a ±2 px
band around the interpolated y >= T_RES); accepted points are recorded as reconstructed.
No missing point is set to zero error.

Metrics (all on frozen target-column GT, slope<=2, endpoint margin removed):
  coverage = finite prediction fraction
  recall2 = fraction of GT columns with finite |err|<=2
  precision2 = fraction of predicted columns with |err|<=2
  F1 = harmonic(recall2, precision2) (0 if both zero)
  point_F1 = harmonic(precision2, coverage)
  wrong_branch_rate = fraction of predicted cols with |pred-y_gt|>2 and |pred-y_companion|<=2
  false_plateau_rate = among 9-col windows with all finite pred and GT range>3 px,
                       fraction with pred range<=1.5 px
  gap_recovery = finite fraction among GT-invisible (gap) eval columns (after only)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import PchipInterpolator

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
from validation_v22.scoring.score import cluster_bootstrap_ci  # noqa: E402

S3 = PROJ / "data" / "figs" / "synth3"
OUT = PROJ / "validation_v22" / "evidence" / "E2_residual"
T_FLOOR = 3.0  # darkness floor when computing centroids


def local_detect(w, rows, x):
    prof = w[rows, x].astype(float)
    j = int(np.argmax(prof))
    peak = float(prof[j])
    r = rows[max(0, j - 1): j + 2]
    p = np.clip(w[r, x] - T_FLOOR, 0, None)
    y = float((r * p).sum() / p.sum()) if p.sum() > 0 else float(rows[j])
    return peak, y


def repair_columns(w, x_all, y_base, t_res, band=2.0):
    """PCHIP interpolation + residual gate for columns where baseline is missing."""
    out = y_base.copy()
    good = np.isfinite(y_base)
    if good.sum() < 4:
        return out, {}
    xg = x_all[good].astype(float); yg = y_base[good]
    interp = PchipInterpolator(xg, yg, extrapolate=False)
    miss = ~good
    xm = x_all[miss].astype(float)
    ym = interp(xm)
    accepted = np.zeros(len(xm), bool)
    for i, (x, y) in enumerate(zip(xm, ym)):
        if not np.isfinite(y):
            continue
        rows = np.arange(max(0, int(np.floor(y - band))), min(w.shape[0], int(np.ceil(y + band)) + 1))
        if len(rows) == 0:
            continue
        peak = float(w[rows, int(x)].max())
        if peak >= t_res:
            accepted[i] = True
            # residual-guided local centroid within ±1.5 px of the interpolated y
            rr = np.arange(max(0, int(np.floor(y - 1.5))), min(w.shape[0], int(np.ceil(y + 1.5)) + 1))
            p = np.clip(w[rr, int(x)] - T_FLOOR, 0, None)
            if p.sum() > 0:
                yc = float((rr * p).sum() / p.sum())
                if abs(yc - y) <= 1.5:
                    y = yc
            out[np.flatnonzero(miss)[i]] = y
    return out, {"n_gap_cols": int(miss.sum()), "n_accepted": int(accepted.sum()),
                 "n_rejected": int((~accepted).sum())}


def false_plateau_rate(x_all, pred, gt):
    """9 consecutive eval columns, all finite, GT range>3, pred range<=1.5."""
    n = len(x_all)
    if n < 9:
        return float("nan"), 0
    n_den = 0; n_num = 0
    for i in range(n - 8):
        sl = np.arange(i, i + 9)
        if not np.all(np.isfinite(pred[sl])):
            continue
        g = gt[sl]; p = pred[sl]
        if (g.max() - g.min()) > 3.0:
            n_den += 1
            if (p.max() - p.min()) <= 1.5:
                n_num += 1
    return (n_num / n_den if n_den else float("nan")), n_den


def metrics_for(x_all, y_gt, y_comp, pred, eval_mask, visible, slope):
    sel = eval_mask
    xs = x_all[sel]; gt = y_gt[sel]; comp = y_comp[sel]
    p = pred[sel]
    fin = np.isfinite(p)
    err = np.abs(p - gt)
    err_f = err[fin]
    n = int(len(xs)); n_fin = int(fin.sum())
    coverage = float(n_fin / n) if n else float("nan")
    recall2 = float(np.mean(fin & (err <= 2.0))) if n else float("nan")
    precision2 = float(np.mean(err_f <= 2.0)) if n_fin else float("nan")
    f1 = float(2 * recall2 * precision2 / (recall2 + precision2)) if (recall2 + precision2) > 0 else 0.0
    point_f1 = float(2 * precision2 * coverage / (precision2 + coverage)) if (precision2 + coverage) > 0 else 0.0
    over = float(1.0 - precision2) if n_fin else float("nan")
    if n_fin:
        dcomp = np.abs(p[fin] - comp[fin])
        wrong = float(np.mean((err_f > 2.0) & (dcomp <= 2.0)))
    else:
        wrong = float("nan")
    plateau, nwin = false_plateau_rate(xs, p, gt)
    gap_mask = (~visible[sel])
    gap_recovery = float(np.mean(fin[gap_mask])) if gap_mask.any() else float("nan")
    return {
        "n_eval": n, "n_finite": n_fin, "coverage": coverage,
        "recall2": recall2, "precision2": precision2, "F1": f1, "point_F1": point_f1,
        "point_overextraction": over, "wrong_branch_rate": wrong,
        "false_plateau_rate": plateau, "n_plateau_windows": nwin,
        "gap_recovery": gap_recovery,
        "n_gap_eval": int(gap_mask.sum()),
        "pt_err_median_px": float(np.median(err_f)) if n_fin else float("nan"),
        "pt_err_p95_px": float(np.percentile(err_f, 95)) if n_fin else float("nan"),
        "pt_err_max_px": float(err_f.max()) if n_fin else float("nan"),
    }


def analyze_case(row, root, t_strong, t_res):
    d = root / row["path"]
    img = np.asarray(Image.open(d / "figure.png").convert("RGB")).astype(float)
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    w = 232.0 - gray
    arr = np.load(d / "gt.npz", allow_pickle=False)
    x_all = arr["target_col_x_px"].astype(int)
    y_gt = arr["target_col_y_px"].astype(float)
    visible = arr["target_col_visible"].astype(bool)
    slope = arr["target_col_slope_px"].astype(float)
    eval_mask = arr["target_col_eval_mask"].astype(bool)
    # include gap columns that satisfy endpoint/slope rules (eval_mask excludes them)
    xmin, xmax = x_all.min(), x_all.max()
    base_eval = (slope <= 2.0) & (x_all >= xmin + 6) & (x_all <= xmax - 6)
    eval_all = eval_mask | ((~visible) & base_eval)
    # companion y at all target columns
    comp = arr["companion_full_px"].astype(float)
    y_comp = np.interp(x_all.astype(float), comp[:, 0], comp[:, 1])

    base = np.full(len(x_all), np.nan)
    for k, x in enumerate(x_all):
        rows = np.arange(max(0, int(round(y_gt[k])) - 7), min(w.shape[0], int(round(y_gt[k])) + 8))
        peak, y = local_detect(w, rows, int(x))
        if peak >= t_strong:
            base[k] = y
    after, rep = repair_columns(w, x_all, base, t_res=t_res)
    mb = metrics_for(x_all, y_gt, y_comp, base, eval_all, visible, slope)
    ma = metrics_for(x_all, y_gt, y_comp, after, eval_all, visible, slope)
    # Paired visible-only subset (same support before/after); gap-only subset separately.
    vis_mask = eval_all & visible
    gap_mask = eval_all & (~visible)
    mbv = metrics_for(x_all, y_gt, y_comp, base, vis_mask, visible, slope)
    mav = metrics_for(x_all, y_gt, y_comp, after, vis_mask, visible, slope)
    mbg = metrics_for(x_all, y_gt, y_comp, base, gap_mask, visible, slope)
    mag = metrics_for(x_all, y_gt, y_comp, after, gap_mask, visible, slope)
    rec = {
        "case_id": row["case_id"], "split": row["split"], "dose_value": float(row["dose_value"]),
        "dose_name": row["dose_name"], "style": row["style"], "scenario_seed": int(row["scenario_seed"]),
        "scene_index": int(row["scene_index"]), "scenario_type": row["scenario_type"],
        "missing_fraction_actual": float(row["missing_fraction_actual"]),
        "n_eval": mb["n_eval"], "n_gap_eval": mb["n_gap_eval"],
        "n_visible_eval": mbv["n_eval"],
        "t_strong": t_strong, "t_res": t_res, **rep,
    }
    for k, v in mb.items():
        if k not in rec: rec["before_" + k] = v
    for k, v in ma.items():
        if k not in rec: rec["after_" + k] = v
    for pfx, mm in [("vis_before", mbv), ("vis_after", mav), ("gap_before", mbg), ("gap_after", mag)]:
        for k, v in mm.items():
            rec[pfx + "_" + k] = v
    return rec


def summarize(per):
    metrics = ["coverage", "recall2", "precision2", "F1", "point_F1", "point_overextraction",
               "wrong_branch_rate", "false_plateau_rate", "gap_recovery",
               "pt_err_median_px", "pt_err_p95_px", "pt_err_max_px"]
    rows = []
    for dose, grp in per.groupby("dose_value", sort=True):
        rec = {"dose_value": dose, "dose_name": grp["dose_name"].iloc[0],
               "n_cases": int(len(grp)), "n_scenes": int(grp["scenario_seed"].nunique()),
               "missing_fraction_actual_mean": float(grp["missing_fraction_actual"].mean())}
        for m in metrics:
            for cond in ["before", "after"]:
                v = grp[f"{cond}_{m}"].to_numpy(float)
                good = np.isfinite(v)
                est, lo, hi = cluster_bootstrap_ci(v[good], grp.loc[good, "scenario_seed"].to_numpy(), seed=20261226)
                rec[f"{cond}_{m}_mean"] = float(np.mean(v[good])) if good.any() else float("nan")
                rec[f"{cond}_{m}_n"] = int(good.sum())
                rec[f"{cond}_{m}_ci95_low"] = lo; rec[f"{cond}_{m}_ci95_high"] = hi
            # paired change on cases with both finite
            b = grp[f"before_{m}"].to_numpy(float); a = grp[f"after_{m}"].to_numpy(float)
            good = np.isfinite(b) & np.isfinite(a)
            if good.any():
                est, lo, hi = cluster_bootstrap_ci((a - b)[good], grp.loc[good, "scenario_seed"].to_numpy(), seed=20261226)
                rec[f"delta_{m}_mean"] = float(np.mean((a - b)[good]))
                rec[f"delta_{m}_n"] = int(good.sum())
                rec[f"delta_{m}_ci95_low"] = lo; rec[f"delta_{m}_ci95_high"] = hi
            else:
                rec[f"delta_{m}_mean"] = float("nan"); rec[f"delta_{m}_n"] = 0
                rec[f"delta_{m}_ci95_low"] = float("nan"); rec[f"delta_{m}_ci95_high"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], default="pilot")
    ap.add_argument("--t-strong", type=float, default=55.0)
    ap.add_argument("--t-res", type=float, default=10.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(S3 / "manifest.csv")
    man = man[(man.split == args.split) & (man.experiment == "E2_residual")].reset_index(drop=True)
    print(f"E2 {args.split}: {len(man)} cases; t_strong={args.t_strong} t_res={args.t_res}")
    recs = []
    for i, row in man.iterrows():
        recs.append(analyze_case(row, S3, args.t_strong, args.t_res))
        if (i + 1) % 24 == 0:
            print(f"  {i+1}/{len(man)}", flush=True)
    per = pd.DataFrame(recs)
    per.to_csv(OUT / f"e2_per_case_{args.split}.csv", index=False)
    summ = summarize(per)
    summ.to_csv(OUT / f"e2_per_dose_{args.split}.csv", index=False)
    print(summ[["dose_value", "n_cases", "missing_fraction_actual_mean", "before_coverage_mean", "after_coverage_mean",
                "before_F1_mean", "after_F1_mean", "before_wrong_branch_rate_mean", "after_wrong_branch_rate_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
