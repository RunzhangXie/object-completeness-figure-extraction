"""Figure 7 v22 — six-panel dose–response (synth3 final, 24 scenes per dose).

Inputs: validation_v22/evidence/{E1_localization,E2_residual,E3_discrete}/*_per_dose_final.csv
Outputs: figures_v22/Fig07/Fig07_v22.{png,pdf,svg,tiff}, per-panel CSVs and caption.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PROJ = Path(__file__).resolve().parents[2]
EV = PROJ / "validation_v22" / "evidence"
OUT = PROJ / "results" / "figures" / "Fig07"
OUT.mkdir(parents=True, exist_ok=True)
SRC = OUT / "source_data"
SRC.mkdir(parents=True, exist_ok=True)

NAVY = "#17365D"
RED = "#9E2A2B"
GREY = "#5A5A5A"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def err_from_ci(df, mean_col, lo_col, hi_col):
    y = df[mean_col].to_numpy(float)
    lo = df[lo_col].to_numpy(float); hi = df[hi_col].to_numpy(float)
    return y, np.vstack([y - lo, hi - y])


def style_axes(ax, xlabel, ylabel, x=None, ylim=None):
    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.set_xlim(x[0], x[-1])
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(direction="in", length=3.2, width=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(0.8)
    ax.text(-0.135, 1.035, "", transform=ax.transAxes)  # placeholder


def add_panel_label(ax, letter):
    ax.text(-0.16, 1.035, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="left")


def plot_line(ax, x, y, yerr, color, ls="-", marker="o", ms=3.6, label=None, lw=1.35, mfc=None, alpha=1.0, zorder=3):
    ax.errorbar(x, y, yerr=yerr, color=color, linestyle=ls, linewidth=lw, marker=marker,
                markersize=ms, markerfacecolor=(mfc or color), markeredgewidth=0.9,
                capsize=2.0, capthick=0.8, elinewidth=0.9, label=label, alpha=alpha, zorder=zorder)


def main():
    e1 = pd.read_csv(EV / "E1_localization" / "e1_per_dose_final.csv").sort_values("dose_value")
    e2 = pd.read_csv(EV / "E2_residual" / "e2_per_dose_final.csv").sort_values("dose_value")
    e3 = pd.read_csv(EV / "E3_discrete" / "e3_per_dose_final.csv").sort_values("branch_count")

    # per-panel source tables
    p1 = e1[["dose_value", "n_cases", "n_scenes",
             "base_median_mean", "base_median_ci95_low", "base_median_ci95_high",
             "mle_median_mean", "mle_median_ci95_low", "mle_median_ci95_high",
             "centroid_median_mean", "centroid_median_ci95_low", "centroid_median_ci95_high"]].copy()
    p1.to_csv(SRC / "fig7a_E1_localization_source.csv", index=False)

    p2 = e2[["dose_value", "missing_fraction_actual_mean", "n_cases", "n_scenes",
             "before_coverage_mean", "before_coverage_ci95_low", "before_coverage_ci95_high",
             "after_coverage_mean", "after_coverage_ci95_low", "after_coverage_ci95_high",
             "before_precision2_mean", "before_precision2_ci95_low", "before_precision2_ci95_high",
             "after_precision2_mean", "after_precision2_ci95_low", "after_precision2_ci95_high"]].copy()
    p2.to_csv(SRC / "fig7b_E2_coverage_precision_source.csv", index=False)

    p3 = e2[["dose_value", "n_cases", "n_scenes",
             "before_F1_mean", "before_F1_ci95_low", "before_F1_ci95_high",
             "after_F1_mean", "after_F1_ci95_low", "after_F1_ci95_high",
             "before_point_F1_mean", "before_point_F1_ci95_low", "before_point_F1_ci95_high",
             "after_point_F1_mean", "after_point_F1_ci95_low", "after_point_F1_ci95_high"]].copy()
    p3.to_csv(SRC / "fig7c_E2_F1_source.csv", index=False)

    p4 = e2[["dose_value", "n_cases", "n_scenes",
             "before_pt_err_p95_px_mean", "before_pt_err_p95_px_ci95_low", "before_pt_err_p95_px_ci95_high",
             "after_pt_err_p95_px_mean", "after_pt_err_p95_px_ci95_low", "after_pt_err_p95_px_ci95_high",
             "delta_wrong_branch_rate_mean", "delta_wrong_branch_rate_ci95_low", "delta_wrong_branch_rate_ci95_high",
             "delta_false_plateau_rate_mean", "delta_false_plateau_rate_ci95_low", "delta_false_plateau_rate_ci95_high"]].copy()
    p4.to_csv(SRC / "fig7d_E2_cost_source.csv", index=False)

    p5 = e3[["branch_count", "n_cases", "n_scenes",
             "base_identity_F1_mean", "base_identity_F1_ci95_low", "base_identity_F1_ci95_high",
             "guided_identity_F1_mean", "guided_identity_F1_ci95_low", "guided_identity_F1_ci95_high"]].copy()
    p5.to_csv(SRC / "fig7e_E3_identity_F1_source.csv", index=False)

    p6 = e3[["branch_count", "n_cases", "n_scenes",
             "base_pt_err_p95_px_mean", "base_pt_err_p95_px_ci95_low", "base_pt_err_p95_px_ci95_high",
             "guided_pt_err_p95_px_mean", "guided_pt_err_p95_px_ci95_low", "guided_pt_err_p95_px_ci95_high",
             "base_pt_err_p95_resolved_px_mean", "guided_pt_err_p95_resolved_px_mean"]].copy()
    p6.to_csv(SRC / "fig7f_E3_P95_source.csv", index=False)

    fig, axes = plt.subplots(3, 2, figsize=(7.4, 9.6), dpi=300)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.955, bottom=0.075, hspace=0.45, wspace=0.30)

    # (a) E1 localization
    ax = axes[0, 0]
    x = e1["dose_value"].to_numpy(float)
    y, ye = err_from_ci(e1, "base_median_mean", "base_median_ci95_low", "base_median_ci95_high")
    plot_line(ax, x, y, ye, NAVY, "-", "o", label="integer argmax baseline")
    y, ye = err_from_ci(e1, "mle_median_mean", "mle_median_ci95_low", "mle_median_ci95_high")
    plot_line(ax, x, y, ye, RED, "-", "s", label="5-col Gaussian MLE")
    y, ye = err_from_ci(e1, "centroid_median_mean", "centroid_median_ci95_low", "centroid_median_ci95_high")
    plot_line(ax, x, y, ye, GREY, "--", "^", label="weighted centroid (reference)", mfc="white")
    style_axes(ax, "Gaussian noise σ (8-bit grey levels)", "per-case median |Δy| (px)", x=x, ylim=(-0.03, 0.68))
    add_panel_label(ax, "a")
    ax.legend(loc="upper left", fontsize=6.9, handlelength=2.2, borderaxespad=0.2)

    # (b) E2 coverage & precision
    ax = axes[0, 1]
    xb = e2["dose_value"].to_numpy(float)
    for col, colr, ls, mk, lab in [
        ("before_coverage", NAVY, "--", "o", "coverage, before"),
        ("after_coverage", NAVY, "-", "o", "coverage, repaired"),
    ]:
        y, ye = err_from_ci(e2, col + "_mean", col + "_ci95_low", col + "_ci95_high")
        plot_line(ax, xb, y, ye, colr, ls, mk, label=lab, mfc=("white" if ls == "--" else colr))
    for col, colr, ls, mk, lab in [
        ("before_precision2", RED, "--", "s", "vertex precision, before"),
        ("after_precision2", RED, "-", "s", "vertex precision, repaired"),
    ]:
        y, ye = err_from_ci(e2, col + "_mean", col + "_ci95_low", col + "_ci95_high")
        plot_line(ax, xb, y, ye, colr, ls, mk, label=lab, mfc=("white" if ls == "--" else colr))
    style_axes(ax, "missing-ink fraction f", "mean value", x=xb, ylim=(0.55, 1.02))
    add_panel_label(ax, "b")
    ax.legend(loc="lower left", fontsize=6.4, handlelength=2.0, borderaxespad=0.2, ncol=1)

    # (c) E2 F1s
    ax = axes[1, 0]
    for col, colr, ls, mk, lab in [
        ("before_F1", NAVY, "--", "o", "trajectory F1, before"),
        ("after_F1", NAVY, "-", "o", "trajectory F1, repaired"),
        ("before_point_F1", RED, "--", "s", "point F1, before"),
        ("after_point_F1", RED, "-", "s", "point F1, repaired"),
    ]:
        y, ye = err_from_ci(e2, col + "_mean", col + "_ci95_low", col + "_ci95_high")
        plot_line(ax, xb, y, ye, colr, ls, mk, label=lab, mfc=("white" if ls == "--" else colr))
    style_axes(ax, "missing-ink fraction f", "mean F1", x=xb, ylim=(0.70, 1.015))
    add_panel_label(ax, "c")
    ax.legend(loc="lower left", fontsize=6.4, handlelength=2.0, borderaxespad=0.2)

    # (d) E2 tail cost (P95) — pre-specified wrong-branch / false-plateau deltas are in source CSV
    ax = axes[1, 1]
    for col, colr, ls, mk, lab in [
        ("before_pt_err_p95_px", NAVY, "--", "o", "P95 error, before"),
        ("after_pt_err_p95_px", NAVY, "-", "o", "P95 error, repaired"),
    ]:
        y, ye = err_from_ci(e2, col + "_mean", col + "_ci95_low", col + "_ci95_high")
        plot_line(ax, xb, y, ye, colr, ls, mk, label=lab, mfc=("white" if ls == "--" else colr))
    style_axes(ax, "missing-ink fraction f", "P95 point error (px)", x=xb, ylim=(0.5, 4.2))
    add_panel_label(ax, "d")
    ax.legend(loc="upper left", fontsize=6.9, handlelength=2.2, borderaxespad=0.2)
    # annotate observed cost in text (no second scale)
    ax.text(0.03, 0.72, "tail cost of repair: 0.85 → 3.28 px\nΔwrong-branch / false-plateau ≈ 0",
            transform=ax.transAxes, fontsize=6.4, color="#333333")

    # (e) E3 identity F1
    ax = axes[2, 0]
    xe = e3["branch_count"].to_numpy(float)
    y, ye = err_from_ci(e3, "base_identity_F1_mean", "base_identity_F1_ci95_low", "base_identity_F1_ci95_high")
    plot_line(ax, xe, y, ye, NAVY, "-", "o", label="single-owner baseline")
    y, ye = err_from_ci(e3, "guided_identity_F1_mean", "guided_identity_F1_ci95_low", "guided_identity_F1_ci95_high")
    plot_line(ax, xe, y, ye, RED, "-", "s", label="structure-guided (shared references)")
    style_axes(ax, "number of branches m", "branch-identity F1", x=xe, ylim=(-0.03, 1.08))
    add_panel_label(ax, "e")
    ax.legend(loc="center right", fontsize=6.6, handlelength=2.0, borderaxespad=0.2)

    # (f) E3 tail P95 (all matched points; resolved-region P95 in source CSV)
    ax = axes[2, 1]
    y, ye = err_from_ci(e3, "base_pt_err_p95_px_mean", "base_pt_err_p95_px_ci95_low", "base_pt_err_p95_px_ci95_high")
    plot_line(ax, xe, y, ye, NAVY, "-", "o", label="single-owner baseline")
    y, ye = err_from_ci(e3, "guided_pt_err_p95_px_mean", "guided_pt_err_p95_px_ci95_low", "guided_pt_err_p95_px_ci95_high")
    plot_line(ax, xe, y, ye, RED, "-", "s", label="structure-guided (shared references)")
    ax.set_yscale("log")
    style_axes(ax, "number of branches m", "P95 |y − matched branch| (px, log)", x=xe, ylim=(0.25, 4.5))
    add_panel_label(ax, "f")
    ax.legend(loc="upper left", fontsize=6.6, handlelength=2.0, borderaxespad=0.2)
    ax.text(0.03, 0.54, "resolved-region P95: both ≈ 0.15 px", transform=ax.transAxes,
            fontsize=6.4, color="#333333")

    for ax in axes.ravel():
        ax.set_xticks(xe if ax in (axes[2, 0], axes[2, 1]) else (xb if ax in (axes[0, 1], axes[1, 0], axes[1, 1]) else x))
        ax.tick_params(labelsize=7.3)

    fig.savefig(OUT / "Fig07_v22.png", dpi=300)
    fig.savefig(OUT / "Fig07_v22.pdf")
    fig.savefig(OUT / "Fig07_v22.svg")
    try:
        fig.savefig(OUT / "Fig07_v22.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    except Exception as exc:  # noqa: BLE001
        print("TIFF save warning:", exc)
    plt.close(fig)

    cap = (
        "Figure 7 | Dose–response validation on the independent synth3 final split (24 scenes per dose, three styles; "
        "cluster-bootstrap 95% CIs over scene seeds, 10,000 resamples). a, Integer argmax baseline versus five-column "
        "Gaussian-template MLE for per-case median vertical error against the antialiased GT centreline under Gaussian "
        "noise σ. A post hoc weighted centroid is shown as a reference: it is best at low noise, while the template MLE "
        "overtakes it from σ≈4 and keeps the lower error at σ=9. b, Missing-ink repair: coverage and predicted-vertex "
        "precision before/repaired. c, trajectory F1 and point F1. d, P95 point error: the tail cost of reconstruction; "
        "the pre-specified wrong-branch and false-plateau deltas are ≈0 (source CSV). e, Branch-identity F1 in the "
        "same-colour fan: single-owner baseline vs structure-guided shared references. f, P95 error to the matched "
        "branch over all matched points; the rise for guided tracks comes from the visually unresolved transition "
        "region (resolved-region P95, pairwise separation >3 px, is ≈0.15 px for both; source CSV). "
        "All values are descriptive controlled-synthetic diagnostics, not real-figure accuracy."
    )
    (OUT / "Figure7_caption.txt").write_text(cap, encoding="utf-8")
    (OUT / "Figure7_source_manifest.json").write_text(json.dumps({
        "figure": "Fig07_v22",
        "source_dir": str(SRC),
        "panels": ["a", "b", "c", "d", "e", "f"],
        "n_final_cases": {"E1": int(e1.n_cases.sum()), "E2": int(e2.n_cases.sum()), "E3": int(e3.n_cases.sum())},
        "bootstrap": {"replicates": 10000, "seed": 20261226, "cluster": "scenario_seed"},
        "files": sorted(p.name for p in SRC.glob("fig7*.csv")),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
