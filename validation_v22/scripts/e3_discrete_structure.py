"""E3_discrete — branch-count dose-response, single-owner tracker vs structure-guided shared references.

Controlled branch-identity diagnostic on synth3 E3 fan_shared_vertex.
Both conditions use the same image-derived per-column ink runs (thresholded darkness).
  * baseline (single-owner tracker): m tracks start from right endpoints; near a merged
    run a run can be owned by ONE track; the remaining tracks stop (no shared reference).
  * structure-guided: uses caption-allowed branch_count m and the shared apex; when a run
    is shared, multiple tracks may reference the same visible run (visible owner remains
    one primitive). Tracks continue through the shared trunk.
This is an ablation of the shared-reference representation, not a re-run of the historical
v21 extractor; the image is the only numeric input except caption branch_count.

Metrics (all on GT branch centerlines, every integer column from apex to each endpoint):
  coverage = fraction of GT branch-columns covered within 2 px by any predicted point
  precision = fraction of predicted points within 2 px of their matched GT branch
  F1 = harmonic(coverage, precision) (0 if both zero)
  identity_recall = fraction of GT branches with a predicted track covering >=90% of the branch
  identity_precision = fraction of predicted tracks that cover >=90% of a distinct GT branch
  wrong_branch_rate = among predicted points right of visible_merged_x_end, fraction whose
                      matched-branch error >2 px while another branch is within 2 px
  pt_err_p95 = 95th percentile |y - y_matched_branch| over predicted points
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
from validation_v22.scoring.score import cluster_bootstrap_ci  # noqa: E402

S3 = PROJ / "data" / "figs" / "synth3"
OUT = PROJ / "validation_v22" / "evidence" / "E3_discrete"


def runs_at_column(w, x, rows, t_ink, t_floor=3.0):
    prof = w[rows, x].astype(float)
    b = prof >= t_ink
    if not b.any():
        return []
    idx = np.flatnonzero(b)
    out = []
    s = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i > prev + 1:
            out.append((s, prev)); s = i
        prev = i
    out.append((s, prev))
    ys = []
    for a, b2 in out:
        if b2 - a + 1 < 1:
            continue
        r = rows[a:b2 + 1]
        p = np.clip(w[r, x] - t_floor, 0, None)
        y = float((r * p).sum() / p.sum()) if p.sum() > 0 else float(r.mean())
        ys.append(y)
    return ys


def track_fan(runs_by_x, xs_desc, m, guided):
    """Track peaks from right to left; guided allows shared runs, baseline does not."""
    tracks = []
    for x in xs_desc:
        runs = runs_by_x.get(x, [])
        if len(runs) == 0:
            continue
        if not tracks:
            for y in runs[:m]:
                tracks.append({"pts": [(x, y)], "active": True, "order": float(y)})
            continue
        active = [t for t in tracks if t["active"]]
        if not active:
            for y in runs[:m]:
                tracks.append({"pts": [(x, y)], "active": True, "order": float(y)})
            continue
        pred = []
        for t in active:
            p = t["pts"]
            if len(p) >= 2:
                y1 = p[-1][1]; y2 = p[-2][1]
                yp = y1 + (y1 - y2)
            else:
                yp = p[-1][1]
            pred.append(yp)
        pred = np.asarray(pred)
        cost = np.abs(pred[:, None] - np.asarray(runs)[None, :])
        if len(runs) == len(active):
            # fans do not cross: preserve vertical order to prevent identity swaps
            ord_t = np.argsort([t["order"] for t in active]); ord_r = np.argsort(np.asarray(runs))
            for i, j in zip(ord_t, ord_r):
                active[int(i)]["pts"].append((x, float(runs[int(j)])))
        elif len(runs) > len(active):
            ri, ci = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(ri, ci):
                active[i]["pts"].append((x, float(runs[j]))); used.add(j)
            for j, y in enumerate(runs):
                if j not in used and len(tracks) < m:
                    tracks.append({"pts": [(x, y)], "active": True, "order": float(y)})
        else:
            if guided:
                # each active track picks its nearest run; one visible run may be shared
                for i, t in enumerate(active):
                    j = int(np.argmin(cost[i]))
                    t["pts"].append((x, float(runs[j])))
            else:
                # single-owner: assign distinct runs; unmatched tracks stop.
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    active[i]["pts"].append((x, float(runs[j])))
                matched = set(int(i) for i in ri)
                for i, t in enumerate(active):
                    if i not in matched:
                        t["active"] = False
    return [np.array(sorted(t["pts"]), float) for t in tracks if len(t["pts"]) > 0]


def branch_centerline_at(branch_px, x):
    """interpolate branch y at integer x; NaN outside branch x range."""
    bx = branch_px[:, 0]; by = branch_px[:, 1]
    y = np.interp(x, bx, by, left=np.nan, right=np.nan)
    return y


def evaluate(tracks, branch_px, branch_eval_x, apex_x, vis_end):
    m = len(branch_px)
    # GT y per branch per x
    ys = np.empty((m, len(branch_eval_x)))
    for k in range(m):
        ys[k] = branch_centerline_at(branch_px[k], branch_eval_x)
    # predicted y on dense columns (dict)
    # resolved columns: all existing branches pairwise separated by > line width (3 px)
    resolved = np.zeros(len(branch_eval_x), bool)
    for i in range(len(branch_eval_x)):
        vv = np.sort(ys[:, i][np.isfinite(ys[:, i])])
        if len(vv) >= 2 and np.min(np.diff(vv)) > 3.0:
            resolved[i] = True
    # coverage: any track point within 2 px at that x
    covered = np.zeros_like(ys, dtype=bool)
    for tr in tracks:
        tx = tr[:, 0]; ty = tr[:, 1]
        # dict lookup exact columns
        for k in range(m):
            for i, x in enumerate(branch_eval_x):
                if np.isnan(ys[k, i]):
                    continue
                j = np.searchsorted(tx, x)
                if j < len(tx) and tx[j] == x:
                    if abs(ty[j] - ys[k, i]) <= 2.0:
                        covered[k, i] = True
    valid = np.isfinite(ys)
    coverage = float(covered[valid].mean()) if valid.any() else float("nan")

    # match each track to branch by mean abs error over its x-range points
    matches = []
    point_ok = 0; point_tot = 0
    wrong_n = 0; wrong_den = 0
    errs = []; errs_distinct = []; errs_resolved = []
    spans = []  # (branch, frac covered)
    for tr in tracks:
        tx = tr[:, 0]; ty = tr[:, 1]
        # consider points at intersection with branch x range
        best = None
        for k in range(m):
            bx = branch_px[k, :, 0]; by = branch_px[k, :, 1]
            sel = (tx >= bx.min()) & (tx <= bx.max())
            if sel.sum() < 5:
                continue
            yy = np.interp(tx[sel], bx, by)
            me = float(np.mean(np.abs(ty[sel] - yy)))
            if best is None or me < best[0]:
                best = (me, k, sel)
        if best is None:
            matches.append(None); continue
        me, k, sel = best
        matches.append(k)
        e = np.abs(ty[sel] - np.interp(tx[sel], branch_px[k, :, 0], branch_px[k, :, 1]))
        point_ok += int((e <= 2.0).sum()); point_tot += int(len(e)); errs.extend(e.tolist())
        for ii in np.flatnonzero(sel):
            if tx[ii] > vis_end:
                errs_distinct.append(float(e[ii]))
            jx = np.searchsorted(branch_eval_x, tx[ii])
            if jx < len(branch_eval_x) and branch_eval_x[jx] == tx[ii] and resolved[jx]:
                errs_resolved.append(float(e[ii]))
        # wrong branch: only right of visible merged end, when matched error >2 and another branch within 2
        for i in np.flatnonzero(sel):
            xx = tx[i]
            if xx <= vis_end:
                continue
            wrong_den += 1
            if e[i] > 2.0:
                others = []
                for kk in range(m):
                    if kk == k:
                        continue
                    bx = branch_px[kk, :, 0]
                    if bx.min() <= xx <= bx.max():
                        others.append(abs(ty[i] - np.interp(xx, bx, branch_px[kk, :, 1])))
                if others and min(others) <= 2.0:
                    wrong_n += 1
        # coverage span of this track on its matched branch
        bxk = branch_px[k, :, 0]
        ex = branch_eval_x[(branch_eval_x >= bxk.min()) & (branch_eval_x <= bxk.max())]
        if len(ex):
            yy = np.interp(ex, bxk, branch_px[k, :, 1])
            # predicted y at ex within this track range
            px = np.interp(ex, tx, ty, left=np.nan, right=np.nan)
            inrange = (ex >= tx.min()) & (ex <= tx.max())
            hits = inrange & np.isfinite(px) & (np.abs(px - yy) <= 2.0)
            spans.append((k, float(hits.mean()) if len(ex) else 0.0))
    precision = float(point_ok / point_tot) if point_tot else float("nan")
    f1 = float(2 * coverage * precision / (coverage + precision)) if (coverage + precision) > 0 else 0.0
    # identity recall/precision
    id_rec = []
    for k in range(m):
        bxk = branch_px[k, :, 0]
        ex = branch_eval_x[(branch_eval_x >= bxk.min()) & (branch_eval_x <= bxk.max())]
        if len(ex) == 0:
            id_rec.append(0.0); continue
        yy = np.interp(ex, bxk, branch_px[k, :, 1])
        bestc = 0.0
        for tr in tracks:
            tx = tr[:, 0]; ty = tr[:, 1]
            px = np.interp(ex, tx, ty, left=np.nan, right=np.nan)
            inrange = (ex >= tx.min()) & (ex <= tx.max())
            hits = inrange & np.isfinite(px) & (np.abs(px - yy) <= 2.0)
            bestc = max(bestc, float(hits.mean()) if len(ex) else 0.0)
        id_rec.append(bestc)
    id_recall = float(np.mean([x >= 0.9 for x in id_rec])) if id_rec else float("nan")
    # identity precision: track matched to distinct branch and covering >=90% of that branch
    good_tracks = 0
    for tr, k, sp in zip(tracks, matches, spans):
        # spans appended only for matched tracks in same order as tracks; rebuild robustly
        pass
    # simpler: for each track compute best branch coverage again
    for tr in tracks:
        tx = tr[:, 0]; ty = tr[:, 1]
        bestc = 0.0; bestk = None
        for k in range(m):
            bxk = branch_px[k, :, 0]; byk = branch_px[k, :, 1]
            ex = branch_eval_x[(branch_eval_x >= bxk.min()) & (branch_eval_x <= bxk.max())]
            if len(ex) == 0: continue
            px = np.interp(ex, tx, ty, left=np.nan, right=np.nan)
            yy = np.interp(ex, bxk, byk)
            inrange = (ex >= tx.min()) & (ex <= tx.max())
            hits = inrange & np.isfinite(px) & (np.abs(px - yy) <= 2.0)
            c = float(hits.mean()) if len(ex) else 0.0
            if c > bestc: bestc = c; bestk = k
        if bestc >= 0.9:
            good_tracks += 1
    id_precision = float(good_tracks / len(tracks)) if tracks else float("nan")
    id_f1 = float(2 * id_recall * id_precision / (id_recall + id_precision)) if (id_recall + id_precision) > 0 else 0.0
    return {
        "n_tracks": int(len(tracks)), "coverage": coverage, "precision": precision, "F1": f1,
        "identity_recall_090": id_recall, "identity_precision_090": id_precision, "identity_F1": id_f1,
        "wrong_branch_rate": float(wrong_n / wrong_den) if wrong_den else float("nan"),
        "pt_err_p95_px": float(np.percentile(errs, 95)) if errs else float("nan"),
        "pt_err_p95_distinct_px": float(np.percentile(errs_distinct, 95)) if errs_distinct else float("nan"),
        "pt_err_p95_resolved_px": float(np.percentile(errs_resolved, 95)) if errs_resolved else float("nan"),
        "n_resolved_points": int(len(errs_resolved)),
        "pt_err_median_px": float(np.median(errs)) if errs else float("nan"),
        "n_pred_points": point_tot,
    }


def analyze_case(row, root, t_ink=40.0, rows=None):
    d = root / row["path"]
    img = np.asarray(Image.open(d / "figure.png").convert("RGB")).astype(float)
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    w = 232.0 - gray
    arr = np.load(d / "gt.npz", allow_pickle=False)
    import json
    g = json.loads((d / "gt.json").read_text(encoding="utf-8"))
    rect = g["coordinate_system"]["axes_rect_px"]
    if rows is None:
        rows = np.arange(int(np.ceil(rect["y_min"] + 2)), int(np.floor(rect["y_max"] - 14)) + 1)
    bcenter = arr["branch_centerlines_px"].astype(float)
    m = bcenter.shape[0]
    apex_x = float(arr["apex_px"][0]); vis_end = float(arr["merged_visible_x_end_px"])
    x_hi = int(np.floor(arr["branch_endpoints_px"][:, 0].max())) - 1
    x_lo = int(np.ceil(apex_x)) + 1
    xs_desc = list(range(x_hi, x_lo - 1, -1))
    runs_by_x = {x: runs_at_column(w, x, rows, t_ink) for x in xs_desc}
    out = {"case_id": row["case_id"], "split": row["split"], "branch_count": int(m),
           "dose_value": float(m), "dose_name": row["dose_name"], "style": row["style"],
           "scenario_seed": int(row["scenario_seed"]), "scene_index": int(row["scene_index"]),
           "apex_x": apex_x, "vis_end": vis_end,
           "n_detected_runs_rightmost": len(runs_by_x.get(x_hi, []))}
    branch_eval_x = np.arange(x_lo, x_hi + 1)
    for guided in (False, True):
        tr = track_fan(runs_by_x, xs_desc, m, guided=guided)
        ev = evaluate(tr, bcenter, branch_eval_x, apex_x, vis_end)
        for k, v in ev.items():
            out[("guided_" if guided else "base_") + k] = v
    return out


def summarize(per):
    metrics = ["coverage", "precision", "F1", "identity_recall_090", "identity_precision_090",
               "identity_F1", "wrong_branch_rate", "pt_err_p95_px", "pt_err_p95_distinct_px",
               "pt_err_p95_resolved_px", "pt_err_median_px", "n_tracks"]
    rows = []
    for dose, grp in per.groupby("dose_value", sort=True):
        rec = {"dose_value": dose, "branch_count": int(dose), "n_cases": int(len(grp)),
               "n_scenes": int(grp["scenario_seed"].nunique())}
        for mm in metrics:
            for cond in ["base", "guided"]:
                v = grp[f"{cond}_{mm}"].to_numpy(float)
                good = np.isfinite(v)
                est, lo, hi = cluster_bootstrap_ci(v[good], grp.loc[good, "scenario_seed"].to_numpy(), seed=20261226)
                rec[f"{cond}_{mm}_mean"] = float(np.mean(v[good])) if good.any() else float("nan")
                rec[f"{cond}_{mm}_n"] = int(good.sum())
                rec[f"{cond}_{mm}_ci95_low"] = lo; rec[f"{cond}_{mm}_ci95_high"] = hi
            b = grp[f"base_{mm}"].to_numpy(float); a = grp[f"guided_{mm}"].to_numpy(float)
            good = np.isfinite(b) & np.isfinite(a)
            if good.any():
                est, lo, hi = cluster_bootstrap_ci((a - b)[good], grp.loc[good, "scenario_seed"].to_numpy(), seed=20261226)
                rec[f"delta_{mm}_mean"] = float(np.mean((a - b)[good]))
                rec[f"delta_{mm}_n"] = int(good.sum())
                rec[f"delta_{mm}_ci95_low"] = lo; rec[f"delta_{mm}_ci95_high"] = hi
            else:
                rec[f"delta_{mm}_mean"] = float("nan"); rec[f"delta_{mm}_n"] = 0
                rec[f"delta_{mm}_ci95_low"] = float("nan"); rec[f"delta_{mm}_ci95_high"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "final"], default="pilot")
    ap.add_argument("--t-ink", type=float, default=40.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(S3 / "manifest.csv")
    man = man[(man.split == args.split) & (man.experiment == "E3_discrete")].reset_index(drop=True)
    print(f"E3 {args.split}: {len(man)} cases; t_ink={args.t_ink}")
    recs = []
    for i, row in man.iterrows():
        recs.append(analyze_case(row, S3, t_ink=args.t_ink))
        if (i + 1) % 24 == 0:
            print(f"  {i+1}/{len(man)}", flush=True)
    per = pd.DataFrame(recs)
    per.to_csv(OUT / f"e3_per_case_{args.split}.csv", index=False)
    summ = summarize(per)
    summ.to_csv(OUT / f"e3_per_dose_{args.split}.csv", index=False)
    print(summ[["branch_count", "n_cases", "n_scenes", "base_identity_F1_mean", "guided_identity_F1_mean",
                "base_coverage_mean", "guided_coverage_mean",
                "base_pt_err_p95_resolved_px_mean", "guided_pt_err_p95_resolved_px_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
