"""E1_localization — noise dose–response: integer baseline vs 5-column Gaussian-template MLE.

Controlled localization diagnostic on synth3 E1:
  * per-column ±7 px search window centred on the GT centreline (localization only;
    detection/tracking/calibration are not tested here),
  * eval columns from the frozen GT column mask (excludes endpoints / steep),
  * baseline: integer argmax row in the window (first pass over every curve column),
  * MLE: 5-column Gaussian line-template profile likelihood. Candidate centre grid is
    centred on the *baseline* row (±2 px), row window on the baseline (±7 px), local
    slope from neighbouring baseline argmax positions, and template width s estimated
    from the baseline profiles. GT is used only to place the initial search window and
    to score; it does not set the MLE candidate grid.

Run:
  python validation_v22/scripts/e1_localization.py --split pilot
  python validation_v22/scripts/e1_localization.py --split final
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
from validation_v22.scoring.score import cluster_bootstrap_ci  # noqa: E402

S3 = PROJ / "data" / "figs" / "synth3"
OUT = PROJ / "validation_v22" / "evidence" / "E1_localization"


def sample_eval_columns(mask, max_cols=60):
    idx = np.flatnonzero(mask)
    if len(idx) > max_cols:
        take = np.linspace(0, len(idx) - 1, max_cols).round().astype(int)
        idx = idx[take]
    return idx


def estimate_template_s(w, x_all, y_base, idx):
    """Robust per-case line-profile width from integer baseline profiles."""
    vals = []
    for k in idx:
        xc = int(x_all[k]); yc = int(round(y_base[k]))
        rows = np.arange(max(0, yc - 5), min(w.shape[0], yc + 6))
        prof = np.clip(w[rows, xc] - 4.0, 0, None)
        if prof.sum() <= 0:
            continue
        m = float((prof * rows).sum() / prof.sum())
        var = float((prof * (rows - m) ** 2).sum() / prof.sum())
        if var > 0:
            vals.append(var)
    if not vals:
        return 0.9
    return float(np.clip(np.sqrt(np.median(vals)), 0.45, 2.0))


def mle_center(w, xc, y_base, slope, s):
    """5-column Gaussian-template profile likelihood around column xc."""
    yb = float(y_base)
    rows = np.arange(max(0, int(np.floor(yb - 7))), min(w.shape[0], int(np.ceil(yb + 7)) + 1))
    cols = np.clip(np.arange(xc - 2, xc + 3), 0, w.shape[1] - 1)
    obs = np.stack([w[rows, c] for c in cols], axis=1)
    yv = obs.ravel().astype(float); yd = yv - yv.mean()
    cand = np.arange(yb - 2.0, yb + 2.0 + 1e-9, 0.05)
    G = np.exp(-0.5 * ((rows[None, :, None] - (cand[:, None, None] + slope * (cols[None, None, :] - xc))) / s) ** 2)
    Gf = G.reshape(len(cand), -1).astype(float)
    Gd = Gf - Gf.mean(axis=1, keepdims=True)
    den = (Gd * Gd).sum(axis=1)
    A = (Gd * yd[None, :]).sum(axis=1) / np.maximum(den, 1e-12)
    resid = yd[None, :] - A[:, None] * Gd
    sse = (resid * resid).sum(axis=1)
    j = int(np.argmin(sse))
    return float(cand[j]), float(sse[j]), float(A[j])


def analyze_case(row, root, max_cols=60):
    d = root / row["path"]
    img = np.asarray(Image.open(d / "figure.png").convert("RGB")).astype(float)
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    w = 232.0 - gray  # nominal background #E8E8E8
    arr = np.load(d / "gt.npz", allow_pickle=False)
    x_all = arr["column_eval_x_px"].astype(int)
    y_all = arr["column_eval_y_px"].astype(float)
    mask = arr["column_eval_mask"].astype(bool)
    idx = sample_eval_columns(mask, max_cols=max_cols)
    if len(idx) == 0:
        return None
    # first pass: integer baseline for every curve column (window follows GT centreline)
    base_all = np.empty(len(x_all), float)
    for k in range(len(x_all)):
        xc = int(x_all[k]); yg = float(y_all[k])
        rows = np.arange(max(0, int(np.floor(yg - 7))), min(w.shape[0], int(np.ceil(yg + 7)) + 1))
        base_all[k] = float(rows[int(np.argmax(w[rows, xc]))])
    x_to_k = {int(x): i for i, x in enumerate(x_all)}
    s = estimate_template_s(w, x_all, base_all, idx)
    base_err, mle_err, cen_err, cen7_err = [], [], [], []
    for k in idx:
        xc = int(x_all[k]); yg = float(y_all[k])
        yb = float(base_all[k])
        # local slope from baseline argmax at neighbouring columns
        sl_x, sl_y = [], []
        for dx in (-2, -1, 0, 1, 2):
            kk = x_to_k.get(xc + dx)
            if kk is not None:
                sl_x.append(dx); sl_y.append(base_all[kk])
        slope = float(np.polyfit(np.array(sl_x, float), np.array(sl_y, float), 1)[0]) if len(sl_x) >= 2 else 0.0
        slope = float(np.clip(slope, -2.0, 2.0))
        ym, _, _ = mle_center(w, xc, yb, slope, s)
        # post hoc reference: weighted centroid in a baseline-centred ±5 px window
        rc = np.arange(max(0, int(np.floor(yb - 5))), min(w.shape[0], int(np.ceil(yb + 5)) + 1))
        pc = np.clip(w[rc, xc] - 3.0, 0, None)
        ycen = float((rc * pc).sum() / pc.sum()) if pc.sum() > 0 else float("nan")
        # same-window reference: weighted centroid over the full baseline ±7 px window
        rc7 = np.arange(max(0, int(np.floor(yb - 7))), min(w.shape[0], int(np.ceil(yb + 7)) + 1))
        pc7 = np.clip(w[rc7, xc] - 3.0, 0, None)
        ycen7 = float((rc7 * pc7).sum() / pc7.sum()) if pc7.sum() > 0 else float("nan")
        base_err.append(abs(yb - yg)); mle_err.append(abs(ym - yg)); cen_err.append(abs(ycen - yg) if np.isfinite(ycen) else np.nan)
        cen7_err.append(abs(ycen7 - yg) if np.isfinite(ycen7) else np.nan)
    base_err = np.asarray(base_err); mle_err = np.asarray(mle_err); cen_err = np.asarray(cen_err); cen7_err = np.asarray(cen7_err)
    return {
        "case_id": row["case_id"], "split": row["split"], "dose_name": row["dose_name"],
        "dose_value": float(row["dose_value"]), "style": row["style"],
        "scenario_seed": int(row["scenario_seed"]), "scene_index": int(row["scene_index"]),
        "scenario_type": row.get("scenario_type", ""),
        "n_eval_columns": int(len(idx)), "s_est_px": s,
        "base_median": float(np.median(base_err)), "mle_median": float(np.median(mle_err)),
        "base_p95": float(np.percentile(base_err, 95)), "mle_p95": float(np.percentile(mle_err, 95)),
        "base_max": float(base_err.max()), "mle_max": float(mle_err.max()),
        "base_mean": float(base_err.mean()), "mle_mean": float(mle_err.mean()),
        "centroid_median": float(np.nanmedian(cen_err)), "centroid_p95": float(np.nanpercentile(cen_err, 95)),
        "centroid_max": float(np.nanmax(cen_err)),
        "centroid7_median": float(np.nanmedian(cen7_err)), "centroid7_p95": float(np.nanpercentile(cen7_err, 95)),
        "centroid7_max": float(np.nanmax(cen7_err)),
        "median_diff_mle_minus_base": float(np.median(mle_err) - np.median(base_err)),
        "median_diff_mle_minus_centroid": float(np.median(mle_err) - np.nanmedian(cen_err)),
        "median_diff_mle_minus_centroid7": float(np.median(mle_err) - np.nanmedian(cen7_err)),
        "median_diff_centroid7_minus_centroid5": float(np.nanmedian(cen7_err) - np.nanmedian(cen_err)),
    }


def summarize(per_case: pd.DataFrame):
    rows = []
    metrics = ["base_median", "mle_median", "base_p95", "mle_p95", "base_max", "mle_max", "centroid_median", "centroid_p95", "centroid7_median", "centroid7_p95"]
    for dose, grp in per_case.groupby("dose_value", sort=True):
        rec = {"dose_value": dose, "dose_name": grp["dose_name"].iloc[0],
               "n_cases": int(len(grp)), "n_scenes": int(grp["scenario_seed"].nunique())}
        for m in metrics:
            v = grp[m].to_numpy(float)
            est, lo, hi = cluster_bootstrap_ci(v, grp["scenario_seed"].to_numpy(), seed=20261226)
            rec[f"{m}_mean"] = float(np.mean(v))
            rec[f"{m}_median"] = float(np.median(v))
            rec[f"{m}_ci95_low"] = lo; rec[f"{m}_ci95_high"] = hi
        diff = (grp["mle_median"] - grp["base_median"]).to_numpy(float)
        est, lo, hi = cluster_bootstrap_ci(diff, grp["scenario_seed"].to_numpy(), seed=20261226)
        rec["delta_median_mean"] = float(np.mean(diff))
        rec["delta_median_ci95_low"] = lo; rec["delta_median_ci95_high"] = hi
        rec["n_mle_better"] = int(np.sum(diff < -1e-9)); rec["n_mle_worse"] = int(np.sum(diff > 1e-9))
        if "centroid7_median" in grp:
            d7 = (grp["mle_median"] - grp["centroid7_median"]).to_numpy(float)
            est, lo, hi = cluster_bootstrap_ci(d7, grp["scenario_seed"].to_numpy(), seed=20261226)
            rec["delta_mle_minus_centroid7_mean"] = float(np.mean(d7)); rec["delta_mle_minus_centroid7_ci95_low"] = lo; rec["delta_mle_minus_centroid7_ci95_high"] = hi
            rec["n_mle_better_than_centroid7"] = int(np.sum(d7 < -1e-9)); rec["n_mle_worse_than_centroid7"] = int(np.sum(d7 > 1e-9))
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], default="pilot")
    ap.add_argument("--max-cols", type=int, default=60)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(S3 / "manifest.csv")
    man = man[(man.split == args.split) & (man.experiment == "E1_localization")].reset_index(drop=True)
    print(f"E1 {args.split}: {len(man)} cases; max cols {args.max_cols}")
    recs = []
    for i, row in man.iterrows():
        r = analyze_case(row, S3, max_cols=args.max_cols)
        if r is not None:
            recs.append(r)
        if (i + 1) % 24 == 0:
            print(f"  {i+1}/{len(man)}", flush=True)
    per = pd.DataFrame(recs)
    per.to_csv(OUT / f"e1_per_case_{args.split}.csv", index=False)
    summ = summarize(per)
    summ.to_csv(OUT / f"e1_per_dose_{args.split}.csv", index=False)
    bystyle = per.groupby(["dose_value", "style"], as_index=False).agg(
        n_cases=("case_id", "size"), base_median_mean=("base_median", "mean"),
        mle_median_mean=("mle_median", "mean"), delta_median_mean=("median_diff_mle_minus_base", "mean"))
    bystyle.to_csv(OUT / f"e1_by_style_{args.split}.csv", index=False)
    print(summ[["dose_value", "n_cases", "n_scenes", "base_median_mean", "mle_median_mean", "centroid_median_mean", "centroid7_median_mean", "delta_median_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
