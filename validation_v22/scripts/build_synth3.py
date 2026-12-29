#!/usr/bin/env python
"""synth3 generator (E1_localization / E2_residual / E3_discrete).

Standalone, deterministic synthetic dataset for the v22 single-factor
dose-response experiments.  Does not touch synth2 / v21 / manuscript.

Usage (from the project root):
    python validation_v22/scripts/build_synth3.py --root . --partition all
    python validation_v22/scripts/build_synth3.py --root . --partition pilot --clean
    python validation_v22/scripts/build_synth3.py --root . --partition final --case-id <case_id>

Every case directory contains:
    figure.png, gt.json, gt.npz, case_meta.json, scenario.json, spec.json, render_info.json

Only figure.png + case_meta.json are algorithm-visible inputs.  gt.*, scenario.json,
spec.json and render_info.json are evaluator / provenance files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402
from PIL.PngImagePlugin import PngInfo  # noqa: E402
from scipy.ndimage import gaussian_filter, label, map_coordinates  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

GENERATOR_VERSION = "1.0.0"
CONFIG_SCHEMA = "synth3.config/1.0"
GT_SCHEMA = "synth3.gt/1.0"
SCENARIO_SCHEMA = "synth3.scenario/1.0"
SPEC_SCHEMA = "synth3.spec/1.0"
RENDER_SCHEMA = "synth3.render_info/1.0"
EXP_ORDER = ["E1_localization", "E2_residual", "E3_discrete"]
SPLIT_ORDER = ["pilot", "final"]
REQUIRED_FILES = [
    "figure.png",
    "gt.json",
    "gt.npz",
    "case_meta.json",
    "scenario.json",
    "spec.json",
    "render_info.json",
]
MANIFEST_COLUMNS = [
    "case_id", "experiment", "split", "dose_name", "dose_value", "style",
    "case_seed", "scenario_seed", "scenario_rep", "scene_index", "scenario_type",
    "path", "sha256", "image_w", "image_h", "dpi", "line_width_px", "figure_bytes",
    "n_curves_gt", "n_gt_pts",
    # E1
    "curve_family", "noise_sigma_nominal", "noise_sigma_actual_bg",
    "noise_residual_sd_all", "noise_clip_low_frac", "noise_clip_high_frac",
    "n_eval_pts", "n_column_eval",
    # E2
    "missing_fraction_nominal", "missing_fraction_actual",
    "missing_fraction_actual_vertices", "missing_fraction_actual_ink",
    "residual_ink_fraction_in_gaps", "missing_vertex_count", "gap_count",
    "n_target_pts_visible", "legend_corner", "legend_bbox_px_x0",
    "legend_bbox_px_y0", "legend_bbox_px_x1", "legend_bbox_px_y1",
    # E3
    "branch_count", "n_branches_gt", "apex_px_x", "apex_px_y",
    "shared_interval_x0_px", "shared_interval_x1_px", "shared_interval_y_px",
    "merged_visible_x_end_px", "endpoint_min_sep_px", "branch_ink_support_min",
]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jdump(obj: Any, compact: bool = False) -> bytes:
    if compact:
        s = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    else:
        s = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    return (s + "\n").encode("utf-8")


def lr(arr: Any, nd: int) -> list:
    """Round a numpy array / nested list to nd decimals and return nested list."""
    a = np.round(np.asarray(arr, dtype=np.float64), nd)
    return a.tolist()


def il(arr: Any) -> list:
    return [int(x) for x in np.asarray(arr).ravel().tolist()]


def bl(arr: Any) -> list:
    return [bool(x) for x in np.asarray(arr).ravel().tolist()]


def hex_rgb(hex_str: str) -> np.ndarray:
    s = hex_str.lstrip("#")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def _u(rng: np.random.Generator, lo_hi: list) -> float:
    return float(rng.uniform(float(lo_hi[0]), float(lo_hi[1])))


# --------------------------------------------------------------------------- #
# geometry / config derived values
# --------------------------------------------------------------------------- #
def affine_from_config(cfg: dict) -> dict:
    c = cfg["canvas"]
    W, H = int(c["width"]), int(c["height"])
    l, b, w, h = [float(v) for v in c["axes_rect_fig"]]
    xlo, xhi = [float(v) for v in c["xlim"]]
    ylo, yhi = [float(v) for v in c["ylim"]]
    sx = (w * W) / (xhi - xlo)
    ox = l * W - 0.5 - sx * xlo
    sy = -(h * H) / (yhi - ylo)
    oy = (H - 0.5 - b * H) - sy * ylo
    aff = {
        "x_scale": round(float(sx), 10),
        "x_offset": round(float(ox), 10),
        "y_scale": round(float(sy), 10),
        "y_offset": round(float(oy), 10),
        "formula": "px_x = x_offset + x_scale * x; px_y = y_offset + y_scale * y",
    }
    aff["px_to_data"] = {
        "x_scale": round(1.0 / aff["x_scale"], 12),
        "x_offset": round(-aff["x_offset"] / aff["x_scale"], 10),
        "y_scale": round(1.0 / aff["y_scale"], 12),
        "y_offset": round(-aff["y_offset"] / aff["y_scale"], 10),
        "formula": "x = x_offset + x_scale * px_x; y = y_offset + y_scale * px_y",
    }
    aff["axes_rect_px"] = {
        "x_min": round(aff["x_offset"] + aff["x_scale"] * xlo, 6),
        "x_max": round(aff["x_offset"] + aff["x_scale"] * xhi, 6),
        "y_min": round(aff["y_offset"] + aff["y_scale"] * yhi, 6),  # top edge
        "y_max": round(aff["y_offset"] + aff["y_scale"] * ylo, 6),  # bottom edge
    }
    aff["image_w"] = W
    aff["image_h"] = H
    aff["px_bounds"] = {"x": [0, W - 1], "y": [0, H - 1]}
    aff["data_xlim"] = [xlo, xhi]
    aff["data_ylim"] = [ylo, yhi]
    return aff


def data_to_px(aff: dict, x: Any, y: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.stack(
        [aff["x_offset"] + aff["x_scale"] * x, aff["y_offset"] + aff["y_scale"] * y],
        axis=-1,
    )


PX_DEFINITION = (
    "px=[x_px,y_px] uses pixel-index coordinates: the pixel at array index (row,col) has its "
    "centre at (x_px,y_px)=(col,row). Nearest pixel: col=int(round(x_px)), row=int(round(y_px)); "
    "bilinear sampling uses (y_px,x_px) as array coordinates. px is continuous (3 decimals in GT)."
)


def coordinate_system(aff: dict) -> dict:
    """GT-facing coordinate-system block (README: gt.json.coordinate_system.data_to_px)."""
    return {
        "px_definition": PX_DEFINITION,
        "data_to_px": {
            "x_scale": aff["x_scale"], "x_offset": aff["x_offset"],
            "y_scale": aff["y_scale"], "y_offset": aff["y_offset"],
            "formula": aff["formula"],
        },
        "px_to_data": aff["px_to_data"],
        "axes_rect_px": aff["axes_rect_px"],
        "data_xlim": aff["data_xlim"],
        "data_ylim": aff["data_ylim"],
        "image_w": aff["image_w"],
        "image_h": aff["image_h"],
        "px_bounds": aff["px_bounds"],
    }


def scenario_type_for(cfg: dict, exp: str, scene_index: int) -> str:
    e = cfg["experiments"][exp]
    if exp == "E1_localization":
        return e["curve_types"][scene_index % len(e["curve_types"])]
    if exp == "E2_residual":
        return e["scenario_types"][scene_index % len(e["scenario_types"])]
    return e["structure"]


# --------------------------------------------------------------------------- #
# seed / task enumeration
# --------------------------------------------------------------------------- #
def enumerate_tasks(cfg: dict, splits: list[str] | None = None) -> list[dict]:
    splits = list(splits) if splits else list(SPLIT_ORDER)
    tasks: list[dict] = []
    for split in splits:
        nsc = int(cfg["splits"][split]["n_scenes_per_experiment"])
        base_case = int(cfg["seed_pools"][split]["case"][0])
        base_scen = int(cfg["seed_pools"][split]["scenario"][0])
        scen_map: dict[tuple[str, int], int] = {}
        k = 0
        for exp in EXP_ORDER:
            for s in range(nsc):
                scen_map[(exp, s)] = base_scen + k
                k += 1
        cc = 0
        for exp in EXP_ORDER:
            for dose in cfg["experiments"][exp]["doses"]:
                for s in range(nsc):
                    for rep, style in enumerate(cfg["style_order"]):
                        case_seed = base_case + cc
                        cc += 1
                        case_id = f"s3_{split}_{exp}_{dose['name']}_{style}_c{case_seed}"
                        tasks.append(
                            {
                                "case_id": case_id,
                                "split": split,
                                "experiment": exp,
                                "dose_name": dose["name"],
                                "dose_value": dose["value"],
                                "dose_index": int(
                                    [d["name"] for d in cfg["experiments"][exp]["doses"]].index(dose["name"])
                                ),
                                "style": style,
                                "style_index": rep,
                                "scenario_rep": rep,
                                "scene_index": s,
                                "scenario_seed": scen_map[(exp, s)],
                                "case_seed": case_seed,
                                "scenario_type": scenario_type_for(cfg, exp, s),
                                "path": f"cases/{split}/{exp}/{dose['name']}/{style}/{case_id}",
                            }
                        )
    return tasks


# --------------------------------------------------------------------------- #
# scenario construction (all randomness shared across doses/styles comes from
# scenario_seed; children: 0 = geometry, 1 = E1 noise Z, 2 = scan texture)
# --------------------------------------------------------------------------- #
def _spawn(scenario_seed: int):
    ss = np.random.SeedSequence(int(scenario_seed))
    return ss.spawn(3)


def _rng_children(scenario_seed: int):
    c = _spawn(scenario_seed)
    return (
        np.random.default_rng(c[0]),
        np.random.default_rng(c[1]),
        np.random.default_rng(c[2]),
    )


def _e1_curve(cfg: dict, rng: np.random.Generator, ctype: str, scene_index: int):
    e = cfg["experiments"]["E1_localization"]
    p = e["curve_params"][ctype]
    n = int(e["n_vertices"])
    x0, x1 = [float(v) for v in e["x_range"]]
    x = np.linspace(x0, x1, n)
    params: dict[str, Any] = {"family": ctype}
    if ctype == "sin":
        amp = _u(rng, p["amp"])
        freq = _u(rng, p["freq"])
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        off = _u(rng, p["offset"])
        y = off + amp * np.sin(freq * x + phase)
        params.update(amp=amp, freq=freq, phase=phase, offset=off)
    elif ctype == "exp":
        amp = _u(rng, p["amp"])
        decay = _u(rng, p["decay"])
        off = _u(rng, p["offset"])
        sign = 1.0 if rng.integers(0, 2) == 0 else -1.0
        flip = bool(rng.integers(0, 2) == 0)
        base_x = x0 if not flip else x1
        y = off + sign * amp * np.exp(-decay * np.abs(x - base_x))
        params.update(amp=sign * amp, decay=decay, offset=off, anchor_x=base_x, flip=flip)
    elif ctype == "poly":
        a1 = _u(rng, p["a1"]) * (1.0 if rng.integers(0, 2) == 0 else -1.0)
        a3 = _u(rng, p["a3"]) * (1.0 if rng.integers(0, 2) == 0 else -1.0)
        off = _u(rng, p["offset"])
        t = (x - 0.5 * (x0 + x1)) / (0.5 * (x1 - x0))
        y = off + a1 * t + a3 * t ** 3
        params.update(a1=a1, a3=a3, offset=off, t_center=0.5 * (x0 + x1), t_half=0.5 * (x1 - x0))
    elif ctype == "bump":
        amp1 = _u(rng, p["amp1"])
        w1 = _u(rng, p["w1"])
        off = _u(rng, p["offset"])
        s1 = 1.0 if rng.integers(0, 2) == 0 else -1.0
        mu1 = float(rng.uniform(p["mu_range"][0], p["mu_range"][1]))
        mu2 = float(rng.uniform(p["mu_range"][0], p["mu_range"][1]))
        ntry = 0
        while abs(mu1 - mu2) < float(p["mu_min_sep"]) and ntry < 100:
            mu2 = float(rng.uniform(p["mu_range"][0], p["mu_range"][1]))
            ntry += 1
        amp2 = _u(rng, p["amp2"])
        w2 = _u(rng, p["w2"])
        s2 = 1.0 if rng.integers(0, 2) == 0 else -1.0
        y = (
            off
            + s1 * amp1 * np.exp(-(((x - mu1) / w1) ** 2))
            + s2 * amp2 * np.exp(-(((x - mu2) / w2) ** 2))
        )
        params.update(
            amp1=s1 * amp1, w1=w1, mu1=mu1, amp2=s2 * amp2, w2=w2, mu2=mu2, offset=off
        )
    else:  # pragma: no cover
        raise ValueError(f"unknown E1 curve type {ctype}")
    ymax = float(e["y_abs_max"])
    m = float(np.max(np.abs(y)))
    if m > ymax:
        y = y * (ymax / m)
        params["rescaled_to_y_abs_max"] = ymax
    return x, y, params


def _e2_curves(cfg: dict, rng: np.random.Generator, stype: str, x: np.ndarray):
    e = cfg["experiments"]["E2_residual"]
    p = e["params"][stype]
    ymax = float(e["y_abs_max"])
    tau = 2.0 * np.pi
    params: dict[str, Any] = {"scenario_type": stype}
    if stype == "isolated":
        for _ in range(500):
            ot = _u(rng, p["target_offset"])
            at = _u(rng, p["target_a1"])
            kt = _u(rng, p["target_k1"])
            pt = float(rng.uniform(0.0, tau))
            at2 = _u(rng, p["target_a2"])
            kt2 = _u(rng, p["target_k2"])
            pt2 = float(rng.uniform(0.0, tau))
            oc = _u(rng, p["companion_offset"])
            ac = _u(rng, p["companion_a1"])
            kc = _u(rng, p["companion_k1"])
            pc = float(rng.uniform(0.0, tau))
            ac2 = _u(rng, p["companion_a2"])
            kc2 = _u(rng, p["companion_k2"])
            pc2 = float(rng.uniform(0.0, tau))
            yt = ot + at * np.sin(kt * x + pt) + at2 * np.sin(kt2 * x + pt2)
            yc = oc + ac * np.sin(kc * x + pc) + ac2 * np.sin(kc2 * x + pc2)
            sep = float(np.min(yc - yt))
            if (
                np.max(np.abs(yt)) <= ymax
                and np.max(np.abs(yc)) <= ymax
                and sep >= float(p["min_abs_separation_data"])
            ):
                params.update(
                    target=dict(offset=ot, a1=at, k1=kt, p1=pt, a2=at2, k2=kt2, p2=pt2),
                    companion=dict(offset=oc, a1=ac, k1=kc, p1=pc, a2=ac2, k2=kc2, p2=pc2),
                    min_abs_separation_data=sep,
                )
                return yt, yc, params
        raise RuntimeError("E2 isolated curve generation failed")
    if stype == "crossing":
        for _ in range(int(p["max_attempts"])):
            off1 = _u(rng, p["offset"])
            off2 = _u(rng, p["offset"])
            amp = _u(rng, p["amp"])
            freq = _u(rng, p["freq"])
            ph1 = float(rng.uniform(0.0, tau))
            delta = _u(rng, p["phase_delta"])
            ha = _u(rng, p["harm_amp"])
            hf = _u(rng, p["harm_freq"])
            ph2 = float(rng.uniform(0.0, tau))
            ph3 = float(rng.uniform(0.0, tau))
            yt = off1 + amp * np.sin(freq * x + ph1) + ha * np.sin(hf * x + ph2)
            yc = off2 + amp * np.sin(freq * x + ph1 + delta) + ha * np.sin(hf * x + ph3)
            diff = yt - yc
            sgn = np.sign(diff)
            sgn = sgn[sgn != 0]
            ncross = int(np.sum(np.diff(sgn) != 0))
            if (
                ncross >= int(p["min_crossings"])
                and np.max(np.abs(yt)) <= ymax
                and np.max(np.abs(yc)) <= ymax
            ):
                params.update(
                    target=dict(offset=off1, amp=amp, freq=freq, phase=ph1,
                                harm_amp=ha, harm_freq=hf, harm_phase=ph2),
                    companion=dict(offset=off2, amp=amp, freq=freq, phase=ph1 + delta,
                                   harm_amp=ha, harm_freq=hf, harm_phase=ph3, phase_delta=delta),
                    n_sign_changes=ncross,
                )
                return yt, yc, params
        raise RuntimeError("E2 crossing curve generation failed")
    if stype == "neighbor":
        for _ in range(500):
            ot = _u(rng, p["target_offset"])
            at = _u(rng, p["target_a1"])
            kt = _u(rng, p["target_k1"])
            pt = float(rng.uniform(0.0, tau))
            at2 = _u(rng, p["target_a2"])
            kt2 = _u(rng, p["target_k2"])
            pt2 = float(rng.uniform(0.0, tau))
            yt = ot + at * np.sin(kt * x + pt) + at2 * np.sin(kt2 * x + pt2)
            d0 = _u(rng, p["delta0"])
            d1 = _u(rng, p["delta1"])
            kd = _u(rng, p["delta_k"])
            pd = float(rng.uniform(0.0, tau))
            delta = d0 + d1 * np.cos(kd * x + pd)
            yc = yt + delta
            if (
                np.max(np.abs(yt)) <= ymax
                and np.max(np.abs(yc)) <= ymax
                and float(np.min(delta)) >= float(p["min_delta_data"])
                and float(np.max(delta)) <= float(p["max_delta_data"])
            ):
                params.update(
                    target=dict(offset=ot, a1=at, k1=kt, p1=pt, a2=at2, k2=kt2, p2=pt2),
                    companion=dict(delta0=d0, delta1=d1, delta_k=kd, delta_phase=pd),
                    min_delta_data=float(np.min(delta)),
                    max_delta_data=float(np.max(delta)),
                )
                return yt, yc, params
        raise RuntimeError("E2 neighbor curve generation failed")
    raise ValueError(f"unknown E2 scenario type {stype}")


def _e2_gap_plan(cfg: dict, rng: np.random.Generator, n: int) -> dict:
    e = cfg["experiments"]["E2_residual"]
    g = e["gap"]
    base = np.asarray(g["anchor_fracs"], dtype=np.float64)
    jit = rng.uniform(-float(g["anchor_jitter"]), float(g["anchor_jitter"]), size=len(base))
    anchors = base + jit
    centers = np.rint(anchors * (n - 1)).astype(int)
    plans: dict[str, list[dict]] = {}
    for dose in e["doses"]:
        name = dose["name"]
        f = float(dose["value"])
        k = int(g["active_counts"][name])
        if k == 0:
            plans[name] = []
            continue
        M = int(round(f * n))
        sizes = [M // k + (1 if i < M % k else 0) for i in range(k)]
        gaps = []
        for i, size in enumerate(sizes):
            c = int(centers[i])
            start = c - size // 2
            end = start + size - 1
            gaps.append(
                {
                    "gap_id": i,
                    "vertex_start": int(start),
                    "vertex_end": int(end),
                    "n_vertices": int(size),
                }
            )
        min_clear = int(g["min_clear_vertices"])
        for i in range(len(gaps)):
            a, b = gaps[i], gaps[i + 1] if i + 1 < len(gaps) else None
            assert a["vertex_start"] >= min_clear, (name, a)
            assert a["vertex_end"] <= n - 1 - min_clear, (name, a)
            if b is not None:
                assert a["vertex_end"] < b["vertex_start"], (name, a, b)
        assert sum(gg["n_vertices"] for gg in gaps) == M
        plans[name] = gaps
    return {
        "anchor_fracs_effective": [round(float(v), 6) for v in anchors],
        "anchor_centers_vertex": il(centers),
        "plans": plans,
    }


def _e3_fan(cfg: dict, rng: np.random.Generator) -> dict:
    e = cfg["experiments"]["E3_discrete"]
    x_apex = _u(rng, e["x_apex"])
    y_apex = _u(rng, e["y_apex"])
    x_split = x_apex + _u(rng, e["x_split_offset"])
    y_center = _u(rng, e["y_center"])
    mags = {k: _u(rng, v) for k, v in e["slot_magnitudes"].items()}
    a1, a2, a3, a4 = mags["a1"], mags["a2"], mags["a3"], mags["a4"]
    side0 = 1.0 if int(rng.integers(0, 2)) == 0 else -1.0
    offsets = [
        side0 * a1, -side0 * a1, side0 * a2, -side0 * a2,
        side0 * a3, -side0 * a3, side0 * a4, -side0 * a4,
    ]
    x_end = rng.uniform(float(e["x_end"][0]), float(e["x_end"][1]), size=8)
    jitter = rng.uniform(-float(e["slot_jitter"]), float(e["slot_jitter"]), size=8)
    y_end = y_center + np.asarray(offsets) + jitter
    ymax = float(e["y_abs_max"])
    if float(np.max(np.abs(y_end))) > ymax:  # defensive clip; should not trigger
        y_end = np.clip(y_end, -ymax, ymax)
    return {
        "x_apex": float(x_apex),
        "y_apex": float(y_apex),
        "x_split": float(x_split),
        "y_center": float(y_center),
        "slot_offsets": [float(v) for v in offsets],
        "slot_x_end": [float(v) for v in x_end],
        "slot_y_end": [float(v) for v in y_end],
        "start_side": float(side0),
        "mags": mags,
    }


def _e3_branch(x_apex: float, y_apex: float, x_split: float, x_end: float,
               y_end: float, n: int, ease: dict) -> tuple[np.ndarray, np.ndarray]:
    xx = np.linspace(x_apex, float(x_end), n)
    t = np.clip((xx - x_split) / (float(x_end) - x_split), 0.0, 1.0)
    g = float(ease["linear"]) * t + float(ease["smoothstep"]) * (3.0 * t ** 2 - 2.0 * t ** 3)
    yy = y_apex + (float(y_end) - y_apex) * g
    return xx, yy


def _e3_merged_interval(cfg: dict, sc: dict, branches: list[tuple[np.ndarray, np.ndarray]]):
    e = cfg["experiments"]["E3_discrete"]
    lw = float(cfg["canvas"]["line_width_px"])
    aff = affine_from_config(cfg)
    x_start, x_end_max = sc["x_apex"], float(np.max(sc["slot_x_end"][: len(branches)]))
    grid = np.linspace(x_start, x_end_max, 4001)
    ys = []
    for (bx, by) in branches:
        ys.append(np.interp(grid, bx, by))
    ys = np.asarray(ys)
    spread_data = ys.max(axis=0) - ys.min(axis=0)
    spread_px = spread_data * abs(aff["y_scale"])
    over = np.where(spread_px > lw)[0]
    if len(over) == 0:
        xm = x_end_max
    elif over[0] == 0:
        xm = x_start
    else:
        xm = float(grid[over[0] - 1])
    return xm, float(data_to_px(aff, xm, sc["y_apex"])[0])


def make_scenario(cfg: dict, task: dict) -> dict:
    """Build the scenario-level data (shared by all doses/styles of a scene)."""
    exp = task["experiment"]
    split = task["split"]
    s = int(task["scene_index"])
    seed = int(task["scenario_seed"])
    rng_geo, rng_noise, rng_scan = _rng_children(seed)
    aff = affine_from_config(cfg)
    W, H = int(cfg["canvas"]["width"]), int(cfg["canvas"]["height"])
    sc: dict[str, Any] = {
        "experiment": exp,
        "split": split,
        "scene_index": s,
        "scenario_seed": seed,
        "scenario_type": task["scenario_type"],
        "aff": aff,
        "rng": {
            "root": "SeedSequence(scenario_seed).spawn(3)",
            "children": {"0": "geometry", "1": "E1 noise Z", "2": "grayscale_scan texture"},
        },
    }
    if exp == "E1_localization":
        ctype = task["scenario_type"]
        x, y, params = _e1_curve(cfg, rng_geo, ctype, s)
        Z = rng_noise.standard_normal((H, W))
        z_sha = hashlib.sha256(np.ascontiguousarray(Z, dtype="<f8").tobytes()).hexdigest()
        sc.update(x=x, y=y, params=params, Z=Z, noise_z_sha256=z_sha)
        sc["json"] = {
            "schema_version": SCENARIO_SCHEMA,
            "dataset": "synth3",
            "scenario_seed": seed,
            "experiment": exp,
            "split": split,
            "scene_index": s,
            "scenario_type": ctype,
            "curve": {"family": ctype, "params": params, "x_range": [float(x[0]), float(x[-1])],
                      "n_vertices": int(len(x)), "sampling": "uniform in x"},
            "noise_field": {
                "seed_derivation": "SeedSequence(scenario_seed).spawn(3)[1]",
                "distribution": "standard_normal",
                "shape": [H, W],
                "usage": "image(sigma) = rint(clip(base + sigma*Z[...,None], 0, 255)); sigma=0 -> base",
                "shared_across": "all doses x all styles of this scenario",
                "noise_z_sha256": z_sha,
            },
            "rng": sc["rng"],
        }
        return sc
    if exp == "E2_residual":
        e = cfg["experiments"]["E2_residual"]
        n = int(e["n_vertices"])
        x = np.linspace(float(e["x_span"][0]), float(e["x_span"][1]), n)
        yt, yc, params = _e2_curves(cfg, rng_geo, task["scenario_type"], x)
        gap_plan = _e2_gap_plan(cfg, rng_geo, n)
        leg = e["legend"]
        corner = leg["corners"][s % len(leg["corners"])]
        sc.update(x=x, yt=yt, yc=yc, params=params, gap_plan=gap_plan, legend_corner=corner)
        sc["json"] = {
            "schema_version": SCENARIO_SCHEMA,
            "dataset": "synth3",
            "scenario_seed": seed,
            "experiment": exp,
            "split": split,
            "scene_index": s,
            "scenario_type": task["scenario_type"],
            "curves": {
                "target": {"role": "gapped_target", "n_vertices": n,
                           "x_span": [float(x[0]), float(x[-1])], "params": params["target"]},
                "companion": {"role": "companion", "n_vertices": n,
                              "x_span": [float(x[0]), float(x[-1])], "params": params["companion"]},
                "extra_info": {k: v for k, v in params.items() if k not in ("target", "companion")},
            },
            "gap_plan": gap_plan,
            "gap_rule": {
                "description": "fixed ordered anchor centres; total missing vertices M=round(f*n) split evenly over k active gaps; gaps grow from zero as f increases",
                "active_gap_counts": e["gap"]["active_counts"],
                "core_radius_px": float(e["gap"]["core_radius_px"]),
                "flank_radius_px": float(e["gap"]["flank_radius_px"]),
                "removal_rule": e["gap"]["removal_rule"],
            },
            "legend": {
                "corner": corner,
                "labels": leg["labels"],
                "kind": "foreign_ink",
                "is_ground_truth": False,
                "note": "legend box is fixed per scenario/style across all doses; it is NOT part of any GT trajectory",
            },
            "rng": sc["rng"],
        }
        return sc
    if exp == "E3_discrete":
        e = cfg["experiments"]["E3_discrete"]
        fan = _e3_fan(cfg, rng_geo)
        sc.update(fan)
        # slots (all 8) are stored in scenario.json; per-dose branches are a prefix
        sc["json"] = {
            "schema_version": SCENARIO_SCHEMA,
            "dataset": "synth3",
            "scenario_seed": seed,
            "experiment": exp,
            "split": split,
            "scene_index": s,
            "scenario_type": e["structure"],
            "fan": {
                "x_apex": fan["x_apex"],
                "y_apex": fan["y_apex"],
                "x_split": fan["x_split"],
                "y_center": fan["y_center"],
                "slot_offsets": fan["slot_offsets"],
                "slot_x_end": fan["slot_x_end"],
                "slot_y_end": fan["slot_y_end"],
                "start_side": fan["start_side"],
                "slot_order": "centre-outward, alternating sides; dose m uses slots 0..m-1 (prefix design)",
                "n_vertices_per_branch": int(e["n_vertices_per_branch"]),
                "fan_ease": e["fan_ease"],
                "formula": "for x<=x_split: y=y_apex; else t=(x-x_split)/(x_end-x_split), g=0.35*t+0.65*(3t^2-2t^3), y=y_apex+(y_end-y_apex)*g",
                "caption_condition": {
                    "template": e["caption"],
                    "allowed_fields": e["allowed_structure_fields"],
                },
            },
            "rng": sc["rng"],
        }
        return sc
    raise ValueError(exp)


# --------------------------------------------------------------------------- #
# rendering primitives
# --------------------------------------------------------------------------- #
def _rc(cfg: dict, style: str) -> dict:
    c = cfg["canvas"]
    s = cfg["styles"][style]
    return {
        "font.family": s["font_family"],
        "font.weight": s["font_weight"],
        "font.size": float(s["font_size_ticks"]),
        "axes.labelsize": float(s["font_size_labels"]),
        "xtick.labelsize": float(s["font_size_ticks"]),
        "ytick.labelsize": float(s["font_size_ticks"]),
        "axes.unicode_minus": False,
        "text.color": c["foreground_hex"],
        "axes.labelcolor": c["foreground_hex"],
        "xtick.color": c["foreground_hex"],
        "ytick.color": c["foreground_hex"],
        "axes.edgecolor": c["foreground_hex"],
        "lines.antialiased": True,
        "text.antialiased": True,
        "path.simplify": False,
        "figure.facecolor": c["background_hex"],
        "axes.facecolor": c["background_hex"],
        "savefig.facecolor": c["background_hex"],
    }


def _new_axes(figsize_px: tuple[int, int], dpi: int, rect: list, bg: str):
    W, H = figsize_px
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes(rect)
    ax.set_facecolor(bg)
    return fig, ax


def render_other_layer(cfg: dict, style: str, exp: str, sc: dict) -> tuple[np.ndarray, dict | None]:
    """Render everything except the target curve: axes, ticks, labels, (E2) companion + legend."""
    c = cfg["canvas"]
    s = cfg["styles"][style]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    bg = c["background_hex"]
    fg = c["foreground_hex"]
    lw_pt = float(c["line_width_px"]) * 72.0 / dpi
    legend_info = None
    with plt.rc_context(_rc(cfg, style)):
        fig, ax = _new_axes((W, H), dpi, c["axes_rect_fig"], bg)
        ax.set_xlim(*c["xlim"])
        ax.set_ylim(*c["ylim"])
        ax.set_xticks(c["xticks"])
        ax.set_xticklabels(c["xticklabels"])
        ax.set_yticks(c["yticks"])
        ax.set_yticklabels(c["yticklabels"])
        ax.grid(False)
        ax.tick_params(
            axis="both", which="major", direction=s["tick_direction"],
            length=float(s["tick_length_pt"]), width=float(s["tick_width_pt"]),
            colors=fg, pad=float(s["tick_pad_pt"]), labelsize=float(s["font_size_ticks"]),
        )
        for sp in ax.spines.values():
            sp.set_color(fg)
            sp.set_linewidth(float(s["spine_width_pt"]))
        ax.set_xlabel(c["xlabel"], labelpad=float(s["labelpad_pt"]),
                      fontsize=float(s["font_size_labels"]), color=fg)
        ax.set_ylabel(c["ylabel"], labelpad=float(s["labelpad_pt"]),
                      fontsize=float(s["font_size_labels"]), color=fg)
        if exp == "E2_residual":
            x = sc["x"]
            yc = sc["yc"]
            ax.plot(x, yc, color=c["ink_companion_hex"], lw=lw_pt,
                    solid_capstyle=c["solid_capstyle"], solid_joinstyle=c["solid_joinstyle"],
                    antialiased=True, clip_on=True, zorder=2)
            leg_cfg = cfg["experiments"]["E2_residual"]["legend"]
            loc_map = {
                "upper_left": "upper left", "upper_right": "upper right",
                "lower_left": "lower left", "lower_right": "lower right",
            }
            handles = [
                Line2D([0], [0], color=c["ink_target_hex"], lw=lw_pt,
                       solid_capstyle=c["solid_capstyle"]),
                Line2D([0], [0], color=c["ink_companion_hex"], lw=lw_pt,
                       solid_capstyle=c["solid_capstyle"]),
            ]
            leg = ax.legend(
                handles, list(leg_cfg["labels"]), loc=loc_map[sc["legend_corner"]],
                borderaxespad=float(leg_cfg["borderaxespad"]),
                handlelength=float(leg_cfg["handlelength"]),
                handletextpad=float(leg_cfg["handletextpad"]),
                labelspacing=float(leg_cfg["labelspacing"]),
                borderpad=float(leg_cfg["borderpad"]),
                frameon=True, fancybox=False, framealpha=float(leg_cfg["framealpha"]),
                facecolor=c["legend_face_hex"], edgecolor=c["legend_edge_hex"],
                fontsize=float(s["legend_fontsize"]),
            )
            leg.get_frame().set_linewidth(0.9)
        fig.canvas.draw()
        if exp == "E2_residual":
            leg = ax.get_legend()
            ext = leg.get_window_extent(renderer=fig.canvas.get_renderer())
            x0, x1 = float(ext.x0), float(ext.x1)
            y0, y1 = H - float(ext.y1), H - float(ext.y0)
            legend_info = {
                "corner": sc["legend_corner"],
                "bbox_px": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "labels": list(cfg["experiments"]["E2_residual"]["legend"]["labels"]),
                "is_gt": False,
                "note": "foreign ink (legend); NOT part of any GT trajectory",
            }
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf, legend_info


def render_target_alpha(cfg: dict, style: str, exp: str, sc: dict) -> np.ndarray:
    """Rasterise ONLY the target geometry (black on white) -> coverage uint8 (H,W)."""
    c = cfg["canvas"]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    lw_pt = float(c["line_width_px"]) * 72.0 / dpi
    cap = c["solid_capstyle"]
    join = c["solid_joinstyle"]
    with plt.rc_context({"path.simplify": False, "lines.antialiased": True}):
        fig, ax = _new_axes((W, H), dpi, c["axes_rect_fig"], "#ffffff")
        ax.set_xlim(*c["xlim"])
        ax.set_ylim(*c["ylim"])
        ax.axis("off")
        kw = dict(color="black", lw=lw_pt, solid_capstyle=cap, solid_joinstyle=join,
                  antialiased=True, clip_on=True)
        if exp == "E1_localization":
            ax.plot(sc["x"], sc["y"], **kw)
        elif exp == "E2_residual":
            ax.plot(sc["x"], sc["yt"], **kw)
        elif exp == "E3_discrete":
            # backbone drawn once (single-stroke shared interval) + m tails
            m = sc["_current_m"]
            e = cfg["experiments"]["E3_discrete"]
            n = int(e["n_vertices_per_branch"])
            ax.plot([sc["x_apex"], sc["x_split"]], [sc["y_apex"], sc["y_apex"]], **kw)
            for k in range(m):
                xx, yy = _e3_branch(sc["x_apex"], sc["y_apex"], sc["x_split"],
                                    sc["slot_x_end"][k], sc["slot_y_end"][k], n, e["fan_ease"])
                tail = xx >= sc["x_split"] - 1e-12
                ax.plot(xx[tail], yy[tail], **kw)  # tail only; shared part is the single backbone stroke
        else:
            raise ValueError(exp)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(np.float64).copy()
    plt.close(fig)
    gray = buf.mean(axis=2)  # channels are equal for black-on-white
    alpha = np.clip(255.0 - gray, 0.0, 255.0)
    return np.rint(alpha).astype(np.uint8)


def style_postprocess(comp: np.ndarray, cfg: dict, style: str, rng_scan: np.random.Generator) -> np.ndarray:
    """comp: float RGB (H,W,3) in 0..255. Returns uint8 RGB after style transform."""
    c = cfg["canvas"]
    s = cfg["styles"][style]
    H, W = comp.shape[:2]
    if not s["grayscale"]:
        return np.rint(np.clip(comp, 0.0, 255.0)).astype(np.uint8)
    scfg = s["scan"]
    coef = np.asarray(scfg["luma_coeffs"], dtype=np.float64)
    Y = comp @ coef
    Y = gaussian_filter(Y, sigma=float(scfg["blur_sigma_px"]), mode="nearest")
    phase = float(rng_scan.uniform(0.0, 2.0 * np.pi))
    g = int(scfg["lowfreq_grid_px"])
    ng_y = int(np.ceil(H / g)) + 2
    ng_x = int(np.ceil(W / g)) + 2
    low = rng_scan.standard_normal((ng_y, ng_x))
    gy = np.linspace(0.0, ng_y - 1.0, H)
    gx = np.linspace(0.0, ng_x - 1.0, W)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    tex = map_coordinates(low, [yy, xx], order=1, mode="nearest")
    tex = (tex - tex.mean()) / max(tex.std(), 1e-9)
    rows = np.arange(H, dtype=np.float64)
    row_mod = float(scfg["row_mod_amp"]) * np.sin(
        2.0 * np.pi * rows / float(scfg["row_period_px"]) + phase
    )
    slow = float(scfg["slow_gradient_amp"]) * (0.5 - rows / max(H - 1, 1))
    Y2 = Y + row_mod[:, None] + slow[:, None] + float(scfg["lowfreq_grain_amp"]) * tex
    Y2 = np.clip(Y2, float(scfg["clip"][0]), float(scfg["clip"][1]))
    y8 = np.rint(Y2).astype(np.uint8)
    return np.repeat(y8[:, :, None], 3, axis=2)


def composite_style(other_rgb: np.ndarray, alpha_u8: np.ndarray, cfg: dict,
                    style: str, rng_scan: np.random.Generator) -> np.ndarray:
    c = cfg["canvas"]
    a = alpha_u8.astype(np.float64) / 255.0
    ink = hex_rgb(c["ink_target_hex"])
    comp = other_rgb.astype(np.float64) * (1.0 - a[:, :, None]) + ink[None, None, :] * a[:, :, None]
    return style_postprocess(comp, cfg, style, rng_scan)


def encode_png_rgb(image: np.ndarray, cfg: dict, task: dict) -> bytes:
    c = cfg["canvas"]
    meta = f"{c['png_metadata_prefix']} | case_seed={task['case_seed']} | case_id={task['case_id']}"
    info = PngInfo()
    info.add_text("Software", meta)
    info.add_text("synth3_case_seed", str(task["case_seed"]))
    info.add_text("synth3_case_id", task["case_id"])
    buf = __import__("io").BytesIO()
    Image.fromarray(image, mode="RGB").save(
        buf, format="PNG", optimize=bool(c["png_optimize"]),
        compress_level=int(c["png_compress_level"]), pnginfo=info,
        dpi=(int(c["dpi"]), int(c["dpi"])),
    )
    return buf.getvalue()


def encode_npz(arrays: dict[str, np.ndarray]) -> bytes:
    buf = __import__("io").BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def image_stats(image: np.ndarray, center_px: np.ndarray | None = None) -> dict:
    img = image.astype(np.float64)
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    luma = 0.299 * R + 0.587 * G + 0.114 * B
    bg = luma[luma > 200.0]
    bg_med = float(np.median(bg)) if bg.size else float(np.median(luma))
    out = {
        "mean": round(float(img.mean()), 4),
        "std": round(float(img.std()), 4),
        "min": int(image.min()),
        "max": int(image.max()),
        "bg_luma_median": round(bg_med, 3),
        "dark_pixel_fraction": round(float(np.mean(luma < 160.0)), 6),
    }
    if center_px is not None and len(center_px):
        cols = np.clip(np.rint(center_px[:, 0]).astype(int), 0, image.shape[1] - 1)
        rows = np.clip(np.rint(center_px[:, 1]).astype(int), 0, image.shape[0] - 1)
        out["centerline_luma_median"] = round(float(np.median(luma[rows, cols])), 3)
        out["centerline_sample_count"] = int(len(center_px))
    return out


# --------------------------------------------------------------------------- #
# E1 case
# --------------------------------------------------------------------------- #
def _e1_case(cfg: dict, task: dict, sc: dict, gen_sha: str, cfg_sha: str) -> dict:
    c = cfg["canvas"]
    e = cfg["experiments"]["E1_localization"]
    aff = sc["aff"]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    style = task["style"]
    sigma = float(task["dose_value"])
    lw_px = float(c["line_width_px"])
    rng_scan = np.random.default_rng(_spawn(sc["scenario_seed"])[2])

    other, _ = render_other_layer(cfg, style, "E1_localization", sc)
    alpha = render_target_alpha(cfg, style, "E1_localization", sc)
    base = composite_style(other, alpha, cfg, style, rng_scan)
    Z = sc["Z"]
    if sigma > 0.0:
        raw = base.astype(np.float64) + sigma * Z[:, :, None]
        image = np.rint(np.clip(raw, 0.0, 255.0)).astype(np.uint8)
        clip_low = float(np.mean(raw < 0.0))
        clip_high = float(np.mean(raw > 255.0))
    else:
        raw = None
        image = base.copy()
        clip_low = 0.0
        clip_high = 0.0

    # ---- GT centerline ----
    x = np.asarray(sc["x"], dtype=np.float64)
    y = np.asarray(sc["y"], dtype=np.float64)
    data = np.stack([x, y], axis=1)
    px = data_to_px(aff, x, y)
    data_r = np.round(data, 6)
    px_r = np.round(px, 3)
    slope_data = np.gradient(data_r[:, 1]) / np.gradient(data_r[:, 0])
    slope_px = np.abs(np.gradient(px_r[:, 1]) / np.gradient(px_r[:, 0]))
    n = len(x)
    ev = e["eval"]
    excl_end = np.zeros(n, dtype=bool)
    excl_end[: int(ev["end_margin_vertices"])] = True
    excl_end[n - int(ev["end_margin_vertices"]):] = True
    excl_steep = slope_px > float(ev["max_abs_slope_px"])
    evaluable = ~(excl_end | excl_steep)

    # ---- column samples ----
    cols = np.arange(int(np.ceil(px_r[:, 0].min())), int(np.floor(px_r[:, 0].max())) + 1)
    cols = cols[(cols >= 0) & (cols < W)]
    col_y = np.interp(cols.astype(np.float64), px_r[:, 0], px_r[:, 1])
    col_x_data = (cols.astype(np.float64) - aff["x_offset"]) / aff["x_scale"]
    col_y_data = (col_y - aff["y_offset"]) / aff["y_scale"]
    col_slope = np.abs(np.gradient(col_y))
    col_eval = np.ones(len(cols), dtype=bool)
    mcol = int(ev["end_margin_columns"])
    col_eval[:mcol] = False
    col_eval[len(cols) - mcol:] = False
    col_eval &= col_slope <= float(ev["max_abs_slope_px"])

    # ---- noise stats ----
    base_f = base.astype(np.float64)
    R, G, B = base_f[:, :, 0], base_f[:, :, 1], base_f[:, :, 2]
    luma = 0.299 * R + 0.587 * G + 0.114 * B
    spread = np.maximum.reduce([R, G, B]) - np.minimum.reduce([R, G, B])
    bg_mask = (
        (luma >= float(e["noise"]["bg_luma_min"]))
        & (luma <= float(e["noise"]["bg_luma_max"]))
        & (spread <= float(e["noise"]["bg_channel_spread_max"]))
    )
    resid = image.astype(np.int16) - base.astype(np.int16)
    if sigma > 0.0:
        rb = resid[bg_mask]
        sd_bg = float(rb.std(ddof=0)) if rb.size else 0.0
        sd_all = float(resid.std(ddof=0))
    else:
        sd_bg = 0.0
        sd_all = 0.0
    bg_definition = (
        f"base luma in [{e['noise']['bg_luma_min']},{e['noise']['bg_luma_max']}] "
        f"and max-min channel spread <= {e['noise']['bg_channel_spread_max']}; "
        "residual = img_sigma.astype(int16) - img_0.astype(int16); sample sd over 3 channels (ddof=0)"
    )

    # ---- gt.json / npz ----
    gt = {
        "schema_version": GT_SCHEMA,
        "case_id": task["case_id"],
        "experiment": "E1_localization",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": sigma,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": task["scenario_type"],
        "image": {"file": "figure.png", "width": W, "height": H, "dpi": dpi},
        "coordinate_system": coordinate_system(sc["aff"]),
        "line_width_px": lw_px,
        "colors": {
            "target_ink_hex": c["ink_target_hex"],
            "background_hex": c["background_hex"],
            "note": "E1 has a single blue target curve; no companion, no legend, no occlusion",
        },
        "caption_claims": {"n_curves": 1},
        "foreign_ink": None,
        "experiment_gt": {
            "experiment": "E1_localization",
            "n_curves_gt": 1,
            "curve_type": task["scenario_type"],
            "n_vertices": n,
            "x_range": [float(x[0]), float(x[-1])],
            "centerline_data": lr(data_r, 6),
            "centerline_px": lr(px_r, 3),
            "slope_data": lr(slope_data, 6),
            "slope_px": lr(slope_px, 4),
            "evaluable_mask": bl(evaluable),
            "eval_exclude_endpoint": bl(excl_end),
            "eval_exclude_steep": bl(excl_steep),
            "eval_rule": {
                "end_margin_vertices": int(ev["end_margin_vertices"]),
                "end_margin_columns": int(ev["end_margin_columns"]),
                "max_abs_slope_px": float(ev["max_abs_slope_px"]),
                "definition": "evaluable = not endpoint (first/last K vertices) and |dy_px/dx_px| <= threshold; steep columns excluded from column-wise y error",
                "n_evaluable_vertices": int(evaluable.sum()),
                "n_excluded_endpoint": int(excl_end.sum()),
                "n_excluded_steep": int((excl_steep & ~excl_end).sum()),
            },
            "columns": {
                "n_columns": int(len(cols)),
                "n_evaluable": int(col_eval.sum()),
                "arrays_in_npz": [
                    "column_eval_x_px", "column_eval_y_px", "column_eval_x_data",
                    "column_eval_y_data", "column_eval_slope_px", "column_eval_mask",
                ],
                "definition": "one sample per integer image column spanned by the curve; y is linearly interpolated from centerline_px; evaluable excludes first/last end_margin_columns and slope>max_abs_slope_px",
            },
            "noise": {
                "sigma_nominal": sigma,
                "sigma_actual_bg": round(sd_bg, 6),
                "residual_sd_all": round(sd_all, 6),
                "clip_low_frac": round(clip_low, 8),
                "clip_high_frac": round(clip_high, 8),
                "noise_z_sha256": sc["noise_z_sha256"],
                "rule": "image(sigma)=rint(clip(base+sigma*Z[...,None],0,255)); sigma=0 -> base; Z shared across all doses and styles of the scenario",
            },
            "evaluation_hint": {
                "primary": "localization error in px (median / P95 / max / finite-n)",
                "column_wise": "for each evaluable column: |y_pred_px - column_eval_y_px|; use column_eval_mask",
                "point_wise": "nearest distance from predicted points to centerline_px polyline; optionally restrict to evaluable_mask vertices",
                "do_not_use": "target_alpha pixel centroids as a substitute for centerline; steep columns for column-wise y error",
            },
        },
    }
    npz_arrays = {
        "centerline_data": data_r.astype(np.float64),
        "centerline_px": px_r.astype(np.float64),
        "slope_data": np.asarray(slope_data, dtype=np.float64),
        "slope_px": np.asarray(slope_px, dtype=np.float64),
        "evaluable_mask": evaluable.astype(bool),
        "exclude_endpoint": excl_end.astype(bool),
        "exclude_steep": excl_steep.astype(bool),
        "column_eval_x_px": cols.astype(np.int32),
        "column_eval_y_px": np.round(col_y, 3).astype(np.float64),
        "column_eval_x_data": np.round(col_x_data, 6).astype(np.float64),
        "column_eval_y_data": np.round(col_y_data, 6).astype(np.float64),
        "column_eval_slope_px": np.round(col_slope, 4).astype(np.float64),
        "column_eval_mask": col_eval.astype(bool),
        "target_alpha": alpha.astype(np.uint8),
    }

    # ---- render_info ----
    st = image_stats(image, px_r)
    render_info = {
        "schema_version": RENDER_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "source_sha256": gen_sha,
        "config_sha256": cfg_sha,
        "case_id": task["case_id"],
        "experiment": "E1_localization",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": sigma,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scenario_rep": int(task["scenario_rep"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": task["scenario_type"],
        "image_shape": [H, W, 3],
        "image_w": W,
        "image_h": H,
        "dpi": dpi,
        "downscale": float(c["downscale"]),
        "line_width_px": lw_px,
        "background_hex": c["background_hex"],
        "noise_sigma": sigma,
        "missing_fraction_nominal": None,
        "missing_fraction_actual": None,
        "branch_count": None,
        "figure_sha256": None,  # filled by caller after PNG encoding
        "figure_bytes": None,
        "png_mode": "RGB",
        "noise": {
            "sigma_nominal": sigma,
            "sigma_actual_bg": round(sd_bg, 6),
            "residual_sd_all": round(sd_all, 6),
            "bg_pixel_count": int(bg_mask.sum()),
            "bg_mask_definition": bg_definition,
            "clip_low_frac": round(clip_low, 8),
            "clip_high_frac": round(clip_high, 8),
            "noise_z_sha256": sc["noise_z_sha256"],
            "rule": "image(sigma)=rint(clip(base+sigma*Z[...,None],0,255)); sigma=0 -> base; Z = rng(SeedSequence(scenario_seed).spawn(3)[1]).standard_normal((640,960)); shared by all doses x styles",
        },
        "missing": None,
        "fan": None,
        "image_stats": st,
    }
    return _assemble_case(cfg, task, sc, gt, npz_arrays, render_info, image, gen_sha, cfg_sha)


# --------------------------------------------------------------------------- #
# E2 case
# --------------------------------------------------------------------------- #
def _e2_removal(cfg: dict, sc: dict, alpha_full: np.ndarray, gaps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return removal float (H,W) in [0,1] and removal uint8 for active gaps."""
    aff = sc["aff"]
    H, W = alpha_full.shape
    px_full = data_to_px(aff, sc["x"], sc["yt"])
    gapcfg = cfg["experiments"]["E2_residual"]["gap"]
    rc = float(gapcfg["core_radius_px"])
    rf = float(gapcfg["flank_radius_px"])
    removal = np.zeros((H, W), dtype=np.float64)
    step_px = float(px_full[-1, 0] - px_full[0, 0]) / (len(px_full) - 1)
    for g in gaps:
        i0, i1 = int(g["vertex_start"]), int(g["vertex_end"])
        # gap column band extends half a vertex step beyond both end vertices so that
        # the missing x-span = n_vertices * dx (actual column fraction ~= nominal f)
        c0 = int(round(px_full[i0, 0] - 0.5 * step_px))
        c1 = int(round(px_full[i1, 0] + 0.5 * step_px))
        c0 = max(c0, 0)
        c1 = min(c1, W - 1)
        # dense target polyline over the gap x-range (extended a few px)
        dense_x = np.linspace(px_full[max(i0 - 2, 0), 0] - 3.0, px_full[min(i1 + 2, len(px_full) - 1), 0] + 3.0, 600)
        dense_y = np.interp(dense_x, px_full[:, 0], px_full[:, 1])
        tree = cKDTree(np.stack([dense_x, dense_y], axis=1))
        rows_lo = int(np.floor(dense_y.min())) - 4
        rows_hi = int(np.ceil(dense_y.max())) + 4
        rows_lo = max(rows_lo, 0)
        rows_hi = min(rows_hi, H - 1)
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(rows_lo, rows_hi + 1))
        pts = np.stack([cc.ravel().astype(np.float64), rr.ravel().astype(np.float64)], axis=1)
        d, _ = tree.query(pts, k=1)
        rem = np.where(d <= rc, 1.0, np.where(d < rf, (rf - d) / (rf - rc), 0.0))
        rem = rem.reshape(rr.shape)
        sub = removal[rows_lo:rows_hi + 1, c0:c1 + 1]
        removal[rows_lo:rows_hi + 1, c0:c1 + 1] = np.maximum(sub, rem)
    removal_u8 = np.rint(removal * 255.0).astype(np.uint8)
    return removal, removal_u8


def _e2_case(cfg: dict, task: dict, sc: dict, gen_sha: str, cfg_sha: str) -> dict:
    c = cfg["canvas"]
    e = cfg["experiments"]["E2_residual"]
    aff = sc["aff"]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    style = task["style"]
    f_nom = float(task["dose_value"])
    lw_px = float(c["line_width_px"])
    rng_scan = np.random.default_rng(_spawn(sc["scenario_seed"])[2])
    n = int(e["n_vertices"])

    other, legend_info = render_other_layer(cfg, style, "E2_residual", sc)
    alpha_full = render_target_alpha(cfg, style, "E2_residual", sc)

    x = np.asarray(sc["x"], dtype=np.float64)
    yt = np.asarray(sc["yt"], dtype=np.float64)
    yc = np.asarray(sc["yc"], dtype=np.float64)
    px_t = data_to_px(aff, x, yt)
    px_c = data_to_px(aff, x, yc)
    target_data = np.round(np.stack([x, yt], axis=1), 6)
    target_px = np.round(px_t, 3)
    comp_data = np.round(np.stack([x, yc], axis=1), 6)
    comp_px = np.round(px_c, 3)

    plan = sc["gap_plan"]["plans"][task["dose_name"]]
    step_px = float(px_t[-1, 0] - px_t[0, 0]) / (n - 1)
    dx_data = float(x[1] - x[0])

    def _delta(px: np.ndarray) -> list[dict]:
        out = []
        for g in plan:
            i0, i1 = int(g["vertex_start"]), int(g["vertex_end"])
            c0 = int(round(px[i0, 0] - 0.5 * step_px))
            c1 = int(round(px[i1, 0] + 0.5 * step_px))
            ys = px[i0:i1 + 1, 1]
            out.append(
                {
                    "gap_id": int(g["gap_id"]),
                    "vertex_start": i0,
                    "vertex_end": i1,
                    "n_vertices": int(i1 - i0 + 1),
                    "x_data_start": round(float(x[i0] - 0.5 * dx_data), 6),
                    "x_data_end": round(float(x[i1] + 0.5 * dx_data), 6),
                    "px_col_start": c0,
                    "px_col_end": c1,
                    "bbox_px": [c0, int(max(np.floor(ys.min()) - 3, 0)), c1, int(min(np.ceil(ys.max()) + 3, H - 1))],
                }
            )
        return out

    gaps_info = _delta(px_t)
    missing_idx = np.concatenate(
        [np.arange(g["vertex_start"], g["vertex_end"] + 1) for g in plan]
    ).astype(np.int32) if plan else np.zeros(0, dtype=np.int32)
    missing_idx = np.sort(missing_idx).astype(np.int32)
    vis_mask = np.ones(n, dtype=bool)
    if len(missing_idx):
        vis_mask[missing_idx] = False

    removal, removal_u8 = _e2_removal(cfg, sc, alpha_full, plan)
    alpha_visible = np.rint(
        alpha_full.astype(np.float64) * (1.0 - removal_u8.astype(np.float64) / 255.0)
    ).astype(np.uint8)
    if not plan:
        alpha_visible = alpha_full.copy()
    gap_mask = (removal_u8 >= 128) & (alpha_full >= 16)
    image = composite_style(other, alpha_visible, cfg, style, rng_scan)

    # ---- column GT ----
    col_has = np.where(alpha_full.max(axis=0) >= 32)[0]
    col_has = col_has[(col_has >= 0) & (col_has < W)]
    rows_idx = np.arange(H, dtype=np.float64)
    col_y = np.empty(len(col_has), dtype=np.float64)
    for j, cc in enumerate(col_has):
        w = alpha_full[:, cc].astype(np.float64)
        s = float(w.sum())
        col_y[j] = float((rows_idx * w).sum() / s) if s > 0 else float(px_t[:, 1].min())
    col_y = np.round(col_y, 3)
    gap_cols = np.zeros(W, dtype=bool)
    for g in plan:
        c0 = int(round(px_t[int(g["vertex_start"]), 0] - 0.5 * step_px))
        c1 = int(round(px_t[int(g["vertex_end"]), 0] + 0.5 * step_px))
        gap_cols[max(c0, 0):min(c1, W - 1) + 1] = True
    col_visible = ~gap_cols[col_has]
    col_slope = np.abs(np.gradient(col_y))
    col_eval = col_visible & (col_slope <= 2.0)
    mcol = 6
    if len(col_eval) > 2 * mcol:
        col_eval[:mcol] = False
        col_eval[len(col_eval) - mcol:] = False
    n_cols = int(len(col_has))
    n_missing_cols = int((~col_visible).sum())
    frac_cols = float(n_missing_cols / n_cols) if n_cols else 0.0
    missing_vertices = int(len(missing_idx))
    frac_vertices = float(missing_vertices / n)
    sum_full = float(alpha_full.astype(np.float64).sum())
    sum_vis = float(alpha_visible.astype(np.float64).sum())
    frac_ink = float(1.0 - sum_vis / sum_full) if sum_full > 0 else 0.0
    band = np.zeros((H, W), dtype=bool)
    for g in plan:
        c0 = int(round(px_t[int(g["vertex_start"]), 0] - 0.5 * step_px))
        c1 = int(round(px_t[int(g["vertex_end"]), 0] + 0.5 * step_px))
        band[:, max(c0, 0):min(c1, W - 1) + 1] = True
    sel = band & (alpha_full >= 16)
    resid_ink = float(alpha_visible[sel].astype(np.float64).sum() / alpha_full[sel].astype(np.float64).sum()) if sel.any() else 0.0

    # column center checks (target-only alpha)
    col_center_full = np.empty(n_cols, dtype=np.float64)
    col_center_vis = np.empty(n_cols, dtype=np.float64)
    rows_c = np.clip(np.rint(col_y).astype(int), 0, H - 1)
    col_center_full = alpha_full[rows_c, col_has].astype(np.float64)
    col_center_vis = alpha_visible[rows_c, col_has].astype(np.float64)
    ratio = col_center_vis / np.maximum(col_center_full, 1.0)
    col_removed_frac_missing = float(np.mean(ratio[~col_visible] < 0.1)) if (~col_visible).any() else None
    col_preserved_frac_visible = float(np.mean(ratio[col_visible] > 0.9)) if col_visible.any() else None

    # target-vertex center checks
    rv = np.clip(np.rint(target_px[:, 0]).astype(int), 0, W - 1)
    cv = np.clip(np.rint(target_px[:, 1]).astype(int), 0, H - 1)
    a_full_v = alpha_full[cv, rv].astype(np.float64)
    a_vis_v = alpha_visible[cv, rv].astype(np.float64)
    vertex_center_vis_ok = float(np.mean(a_vis_v[vis_mask] >= 128)) if vis_mask.any() else None
    vertex_center_missing_removed = float(np.mean(a_vis_v[~vis_mask] <= 5)) if (~vis_mask).any() else None

    # companion ink support in final image (non-overlapped samples only)
    rc_idx = np.clip(np.rint(comp_px[:, 0]).astype(int), 0, W - 1)
    cc_idx = np.clip(np.rint(comp_px[:, 1]).astype(int), 0, H - 1)
    a_comp_v = alpha_full[cc_idx, rc_idx].astype(np.float64)
    ov = a_comp_v >= 16  # target ink present at companion sample -> comparison ambiguous
    luma = 0.299 * image[:, :, 0].astype(float) + 0.587 * image[:, :, 1].astype(float) + 0.114 * image[:, :, 2].astype(float)
    if (~ov).any():
        comp_ink_support = float(np.mean(luma[cc_idx[~ov], rc_idx[~ov]] < 180.0))
    else:
        comp_ink_support = None

    legend_bbox = legend_info["bbox_px"]
    # legend must not overlap target ink
    lx0, ly0, lx1, ly1 = [int(round(v)) for v in legend_bbox]
    legend_overlap_target_px = int(alpha_full[max(ly0, 0):min(ly1, H - 1) + 1, max(lx0, 0):min(lx1, W - 1) + 1].sum())
    legend_overlap_curves_px = legend_overlap_target_px
    for arr in (px_t, px_c):
        inside = (
            (arr[:, 0] >= lx0 - 1) & (arr[:, 0] <= lx1 + 1)
            & (arr[:, 1] >= ly0 - 1) & (arr[:, 1] <= ly1 + 1)
        )
        legend_overlap_curves_px += int(inside.sum())
    # bbox data coordinates
    bx0 = (legend_bbox[0] - aff["x_offset"]) / aff["x_scale"]
    bx1 = (legend_bbox[2] - aff["x_offset"]) / aff["x_scale"]
    by0 = (legend_bbox[1] - aff["y_offset"]) / aff["y_scale"]
    by1 = (legend_bbox[3] - aff["y_offset"]) / aff["y_scale"]

    gt = {
        "schema_version": GT_SCHEMA,
        "case_id": task["case_id"],
        "experiment": "E2_residual",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": f_nom,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": task["scenario_type"],
        "image": {"file": "figure.png", "width": W, "height": H, "dpi": dpi},
        "coordinate_system": coordinate_system(aff),
        "line_width_px": lw_px,
        "colors": {
            "target_ink_hex": c["ink_target_hex"],
            "companion_ink_hex": c["ink_companion_hex"],
            "background_hex": c["background_hex"],
        },
        "caption_claims": {"n_curves": 2},
        "foreign_ink": {"legend": dict(legend_info, bbox_data=[round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)])},
        "experiment_gt": {
            "experiment": "E2_residual",
            "primary_target_curve_id": "target",
            "n_curves_gt": 2,
            "scenario_type": task["scenario_type"],
            "target": {
                "curve_id": "target",
                "role": "gapped_target",
                "n_vertices": n,
                "x_span": [float(x[0]), float(x[-1])],
                "full_data": lr(target_data, 6),
                "full_px": lr(target_px, 3),
                "visible_data": lr(target_data[vis_mask], 6),
                "visible_px": lr(target_px[vis_mask], 3),
                "visible_mask": bl(vis_mask),
                "missing_vertex_indices": il(missing_idx),
                "missing_vertex_count": missing_vertices,
                "n_visible_vertices": int(vis_mask.sum()),
            },
            "companion": {
                "curve_id": "companion",
                "role": "companion",
                "n_vertices": n,
                "x_span": [float(x[0]), float(x[-1])],
                "full_data": lr(comp_data, 6),
                "full_px": lr(comp_px, 3),
                "visible_is_full": True,
                "note": "never removed; at crossings the target is drawn on top in the full image and may cover companion pixels",
            },
            "gaps": gaps_info,
            "gap_count": int(len(gaps_info)),
            "missing_fraction_nominal": f_nom,
            "missing_fraction_actual": round(frac_cols, 6),
            "missing_fraction_actual_columns": round(frac_cols, 6),
            "missing_fraction_actual_vertices": round(frac_vertices, 6),
            "missing_fraction_actual_ink": round(frac_ink, 6),
            "residual_ink_fraction_in_gaps": round(resid_ink, 6),
            "removal_rule": {
                "core_radius_px": float(e["gap"]["core_radius_px"]),
                "flank_radius_px": float(e["gap"]["flank_radius_px"]),
                "rule": e["gap"]["removal_rule"],
                "gap_band_definition": "integer pixel columns c0..c1 where c0 = round(px_x(vertex_start) - 0.5*dx_px), c1 = round(px_x(vertex_end) + 0.5*dx_px), dx_px = uniform vertex spacing in px (band covers n_vertices * dx so actual column fraction ~= nominal f); removal is applied only inside these column bands and only near the target centerline; alpha_visible=rint(alpha_full*(1-removal))",
                "f0_rule": "f=0 -> no gaps, removal all zero, alpha_visible == alpha_full",
            },
            "columns": {
                "n_columns": n_cols,
                "n_missing_columns": n_missing_cols,
                "n_visible_columns": int(col_visible.sum()),
                "n_evaluable_columns": int(col_eval.sum()),
                "arrays_in_npz": [
                    "target_col_x_px", "target_col_y_px", "target_col_visible",
                    "target_col_eval_mask", "target_col_slope_px",
                ],
                "definition": "one sample per image column where target_alpha_full has ink; y = alpha-weighted centroid row of target_alpha_full in that column; visible = column not in any gap pixel-column band; eval = visible & slope<=2.0 & not in first/last 6 columns",
            },
            "legend": dict(legend_info, bbox_data=[round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)]),
            "evaluation_hint": {
                "coverage": "visible columns: target_col_visible==True; gap recovery: target_col_visible==False",
                "point_error": "use target.visible_px / target.visible_mask (or target_col_eval_mask); missing_vertex_indices are NA for point error, not 0",
                "companion": "second valid trajectory -> companion.full_px; legend is foreign ink, exclude via foreign_ink.legend.bbox_px",
                "residual_flank": "target_alpha_visible retains partially removed anti-aliased flank ink inside gaps; it is NOT GT centerline; residual repair is expected to exploit it",
                "ink_fraction_caveat": "missing_fraction_actual_ink is computed from total alpha mass and is lower than nominal f because flanks are retained; use column/vertex fractions as the dose",
            },
        },
    }
    npz_arrays = {
        "target_full_data": target_data.astype(np.float64),
        "target_full_px": target_px.astype(np.float64),
        "target_visible_data": target_data[vis_mask].astype(np.float64),
        "target_visible_px": target_px[vis_mask].astype(np.float64),
        "target_visible_mask": vis_mask.astype(bool),
        "missing_vertex_indices": missing_idx.astype(np.int32),
        "companion_full_data": comp_data.astype(np.float64),
        "companion_full_px": comp_px.astype(np.float64),
        "target_col_x_px": col_has.astype(np.int32),
        "target_col_y_px": col_y.astype(np.float64),
        "target_col_visible": col_visible.astype(bool),
        "target_col_eval_mask": col_eval.astype(bool),
        "target_col_slope_px": np.round(col_slope, 4).astype(np.float64),
        "target_alpha_full": alpha_full.astype(np.uint8),
        "target_alpha_visible": alpha_visible.astype(np.uint8),
        "removal_alpha": removal_u8.astype(np.uint8),
        "gap_mask": gap_mask.astype(bool),
    }

    st = image_stats(image, target_px[vis_mask])
    render_info = {
        "schema_version": RENDER_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "source_sha256": gen_sha,
        "config_sha256": cfg_sha,
        "case_id": task["case_id"],
        "experiment": "E2_residual",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": f_nom,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scenario_rep": int(task["scenario_rep"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": task["scenario_type"],
        "image_shape": [H, W, 3],
        "image_w": W,
        "image_h": H,
        "dpi": dpi,
        "downscale": float(c["downscale"]),
        "line_width_px": lw_px,
        "background_hex": c["background_hex"],
        "noise_sigma": None,
        "missing_fraction_nominal": f_nom,
        "missing_fraction_actual": round(frac_cols, 6),
        "branch_count": None,
        "figure_sha256": None,
        "figure_bytes": None,
        "png_mode": "RGB",
        "noise": None,
        "missing": {
            "fraction_nominal": f_nom,
            "fraction_actual_columns": round(frac_cols, 6),
            "fraction_actual_vertices": round(frac_vertices, 6),
            "fraction_actual_ink": round(frac_ink, 6),
            "residual_ink_fraction_in_gaps": round(resid_ink, 6),
            "gap_count": int(len(gaps_info)),
            "missing_vertex_count": missing_vertices,
            "n_target_vertices": n,
            "core_radius_px": float(e["gap"]["core_radius_px"]),
            "flank_radius_px": float(e["gap"]["flank_radius_px"]),
            "rule": e["gap"]["removal_rule"],
            "column_center_removed_fraction_missing": None if col_removed_frac_missing is None else round(col_removed_frac_missing, 6),
            "column_center_preserved_fraction_visible": None if col_preserved_frac_visible is None else round(col_preserved_frac_visible, 6),
            "vertex_center_visible_ink_fraction": None if vertex_center_vis_ok is None else round(vertex_center_vis_ok, 6),
            "vertex_center_missing_removed_fraction": None if vertex_center_missing_removed is None else round(vertex_center_missing_removed, 6),
            "companion_ink_support": None if comp_ink_support is None else round(comp_ink_support, 6),
            "legend_overlap_curves_px": int(legend_overlap_curves_px),
        },
        "fan": None,
        "image_stats": st,
    }
    return _assemble_case(cfg, task, sc, gt, npz_arrays, render_info, image, gen_sha, cfg_sha)


# --------------------------------------------------------------------------- #
# E3 case
# --------------------------------------------------------------------------- #
def _e3_case(cfg: dict, task: dict, sc: dict, gen_sha: str, cfg_sha: str) -> dict:
    c = cfg["canvas"]
    e = cfg["experiments"]["E3_discrete"]
    aff = sc["aff"]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    style = task["style"]
    m = int(task["dose_value"])
    n = int(e["n_vertices_per_branch"])
    lw_px = float(c["line_width_px"])
    rng_scan = np.random.default_rng(_spawn(sc["scenario_seed"])[2])
    sc["_current_m"] = m  # used by render_target_alpha

    other, _ = render_other_layer(cfg, style, "E3_discrete", sc)
    alpha = render_target_alpha(cfg, style, "E3_discrete", sc)
    image = composite_style(other, alpha, cfg, style, rng_scan)

    branches_data = []
    branches_px = []
    for k in range(m):
        xx, yy = _e3_branch(sc["x_apex"], sc["y_apex"], sc["x_split"],
                            sc["slot_x_end"][k], sc["slot_y_end"][k], n, e["fan_ease"])
        d = np.round(np.stack([xx, yy], axis=1), 6)
        p = np.round(data_to_px(aff, xx, yy), 3)
        branches_data.append(d)
        branches_px.append(p)
    branches_data = np.stack(branches_data, axis=0)  # (m,n,2)
    branches_px = np.stack(branches_px, axis=0)
    endpoints_data = np.round(np.stack([sc["slot_x_end"][:m], sc["slot_y_end"][:m]], axis=1), 6)
    endpoints_px = np.round(data_to_px(aff, endpoints_data[:, 0], endpoints_data[:, 1]), 3)
    apex_data = np.round([sc["x_apex"], sc["y_apex"]], 6)
    apex_px = np.round(data_to_px(aff, apex_data[0], apex_data[1]), 3)
    shared_x = [float(sc["x_apex"]), float(sc["x_split"])]
    shared_px = np.round(
        np.stack([data_to_px(aff, np.array([shared_x[0], shared_x[1]]),
                             np.array([sc["y_apex"], sc["y_apex"]]))], axis=0)[0], 3
    )
    # merged visible interval
    brs = [(branches_data[k][:, 0], branches_data[k][:, 1]) for k in range(m)]
    xm, xm_px = _e3_merged_interval(cfg, sc, brs)

    # pairwise endpoint min distance
    ep = endpoints_px
    dmin = float("inf")
    for i in range(m):
        for j in range(i + 1, m):
            d = float(np.hypot(ep[i, 0] - ep[j, 0], ep[i, 1] - ep[j, 1]))
            dmin = min(dmin, d)
    # branch ink support + lengths
    rc_idx = np.clip(np.rint(branches_px[:, :, 0]).astype(int), 0, W - 1)
    cc_idx = np.clip(np.rint(branches_px[:, :, 1]).astype(int), 0, H - 1)
    ink_support = float(256)
    supports = []
    lengths = []
    for k in range(m):
        a = alpha[cc_idx[k], rc_idx[k]].astype(np.float64)
        supports.append(float(np.mean(a >= 128)))
        d = branches_px[k]
        lengths.append(float(np.sum(np.hypot(np.diff(d[:, 0]), np.diff(d[:, 1])))))
    ink_support = float(min(supports))

    gt = {
        "schema_version": GT_SCHEMA,
        "case_id": task["case_id"],
        "experiment": "E3_discrete",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": m,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": e["structure"],
        "image": {"file": "figure.png", "width": W, "height": H, "dpi": dpi},
        "coordinate_system": coordinate_system(aff),
        "line_width_px": lw_px,
        "colors": {
            "target_ink_hex": c["ink_target_hex"],
            "background_hex": c["background_hex"],
            "note": "E3 uses one colour for all branches; no companion, no legend, no occlusion",
        },
        "caption_claims": {"branch_count": m},
        "foreign_ink": None,
        "experiment_gt": {
            "experiment": "E3_discrete",
            "structure": e["structure"],
            "branch_count": m,
            "n_branches_gt": m,
            "n_vertices_per_branch": n,
            "apex_data": lr(apex_data, 6),
            "apex_px": lr(apex_px, 3),
            "shared_interval_x_data": [round(shared_x[0], 6), round(shared_x[1], 6)],
            "shared_interval_px": lr(shared_px, 3),
            "visible_merged_x_end_data": round(float(xm), 6),
            "visible_merged_x_end_px": round(float(xm_px), 3),
            "merged_rule": "largest x such that max_y(branch,x)-min_y(branch,x) <= line_width_px for all x'<=x; spread computed on branch centerlines",
            "branch_centerlines_data": lr(branches_data, 6),
            "branch_centerlines_px": lr(branches_px, 3),
            "branch_visible": [True] * m,
            "branch_ink_support": [round(v, 6) for v in supports],
            "branch_endpoints_data": lr(endpoints_data, 6),
            "branch_endpoints_px": lr(endpoints_px, 3),
            "branch_slot": list(range(m)),
            "branch_length_px": [round(v, 3) for v in lengths],
            "endpoint_min_sep_px": round(dmin, 3),
            "prefix_property": "slots are ordered centre-outward alternating sides; dose m uses slots 0..m-1, so for m1<m2 the first m1 branch centerlines, apex, shared interval and endpoints are identical (only branches are added)",
            "shared_interval_rule": "all branches coincide exactly with y=y_apex for x<=x_split; backbone drawn once so the shared interval is a single 3px stroke; tails (x>x_split) fan out",
            "evaluation_hint": {
                "branch_count": "m; allow unresolved / missing branches / extra branches",
                "identity": "match predicted trajectories to branch_centerlines_px (per-branch coverage / nearest distance); shared segment x<=x_split is shared visible ink for m data trajectories -> do not double-count visible pixels or treat shared pixels as extra branches",
                "merged_visible": "left of visible_merged_x_end_px branches are not visually separable (spread<=3px); to the right they separate",
                "tail_error": "per-endpoint nearest predicted endpoint error and branch point-to-polyline errors; report median/P95/max px",
                "m8": "m=8 probes behaviour outside the main 2-6 working region; report separately",
            },
        },
    }
    npz_arrays = {
        "branch_centerlines_data": branches_data.astype(np.float64),
        "branch_centerlines_px": branches_px.astype(np.float64),
        "branch_visible": np.ones(m, dtype=bool),
        "branch_ink_support": np.asarray(supports, dtype=np.float64),
        "branch_endpoints_data": endpoints_data.astype(np.float64),
        "branch_endpoints_px": endpoints_px.astype(np.float64),
        "branch_slot": np.arange(m, dtype=np.int32),
        "apex_data": apex_data.astype(np.float64),
        "apex_px": apex_px.astype(np.float64),
        "shared_interval_px": shared_px.astype(np.float64),
        "shared_interval_x_data": np.asarray(shared_x, dtype=np.float64),
        "merged_visible_x_end_data": np.asarray(xm, dtype=np.float64),
        "merged_visible_x_end_px": np.asarray(xm_px, dtype=np.float64),
        "branch_length_px": np.asarray(lengths, dtype=np.float64),
        "target_alpha": alpha.astype(np.uint8),
    }

    st = image_stats(image, branches_px.reshape(-1, 2))
    render_info = {
        "schema_version": RENDER_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "source_sha256": gen_sha,
        "config_sha256": cfg_sha,
        "case_id": task["case_id"],
        "experiment": "E3_discrete",
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": m,
        "style": style,
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "scenario_rep": int(task["scenario_rep"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": e["structure"],
        "image_shape": [H, W, 3],
        "image_w": W,
        "image_h": H,
        "dpi": dpi,
        "downscale": float(c["downscale"]),
        "line_width_px": lw_px,
        "background_hex": c["background_hex"],
        "noise_sigma": None,
        "missing_fraction_nominal": None,
        "missing_fraction_actual": None,
        "branch_count": m,
        "figure_sha256": None,
        "figure_bytes": None,
        "png_mode": "RGB",
        "noise": None,
        "missing": None,
        "fan": {
            "branch_count": m,
            "n_branches_gt": m,
            "apex_px": [round(float(v), 3) for v in apex_px],
            "shared_interval_x_data": [round(shared_x[0], 6), round(shared_x[1], 6)],
            "shared_interval_px": lr(shared_px, 3),
            "merged_visible_x_end_px": round(float(xm_px), 3),
            "endpoint_min_pairwise_distance_px": round(dmin, 3),
            "branch_ink_support_min": round(ink_support, 6),
        },
        "image_stats": st,
    }
    return _assemble_case(cfg, task, sc, gt, npz_arrays, render_info, image, gen_sha, cfg_sha)


# --------------------------------------------------------------------------- #
# assembly of all 7 files for one case
# --------------------------------------------------------------------------- #
def _assemble_case(cfg: dict, task: dict, sc: dict, gt: dict, npz_arrays: dict,
                   render_info: dict, image: np.ndarray, gen_sha: str, cfg_sha: str) -> dict:
    c = cfg["canvas"]
    W, H, dpi = int(c["width"]), int(c["height"]), int(c["dpi"])
    exp = task["experiment"]
    e = cfg["experiments"][exp]
    style = task["style"]
    # --- scenario.json (identical bytes for every case of a scenario) ---
    scen_bytes = jdump(sc["json"], compact=False)
    scen_sha = sha256_bytes(scen_bytes)
    # --- case_meta.json (algorithm-visible inputs only; strict whitelist) ---
    caption = None
    allowed_fields: list[str] = []
    structure_prior: dict = {}
    if exp == "E3_discrete":
        m = int(task["dose_value"])
        caption = e["caption"].format(branch_count=m)
        allowed_fields = list(e["allowed_structure_fields"])
        structure_prior = {"branch_count": m}
    elif exp == "E2_residual":
        caption = "Two curves on linear axes, with a legend in the corner."
    else:
        caption = "A single smooth curve on linear axes."
    case_meta = {
        "case_id": task["case_id"],
        "experiment": exp,
        "task": e["task"],
        "split": task["split"],
        "style": style,
        "dose_name": task["dose_name"],
        "dose_value": task["dose_value"],
        "image": {"file": "figure.png", "width": W, "height": H, "dpi": dpi},
        "caption": caption,
        "allowed_structure_fields": allowed_fields,
        "structure_prior": structure_prior,
    }
    # --- spec.json ---
    spec = {
        "schema_version": SPEC_SCHEMA,
        "dataset": "synth3",
        "case_id": task["case_id"],
        "experiment": exp,
        "task": e["task"],
        "split": task["split"],
        "dose_name": task["dose_name"],
        "dose_value": task["dose_value"],
        "style": style,
        "style_index": int(task["style_index"]),
        "scenario_rep": int(task["scenario_rep"]),
        "scene_index": int(task["scene_index"]),
        "scenario_type": task["scenario_type"],
        "case_seed": int(task["case_seed"]),
        "scenario_seed": int(task["scenario_seed"]),
        "seed_pools": cfg["seed_pools"],
        "seed_assignment": cfg["seed_assignment"],
        "generator": {
            "script": cfg["generator"]["script"],
            "version": GENERATOR_VERSION,
            "source_sha256": gen_sha,
        },
        "config": {
            "path": "validation_v22/configs/synth3_config.json",
            "sha256": cfg_sha,
        },
        "scenario_json_sha256": scen_sha,
        "render": {
            "canvas_w": W, "canvas_h": H, "dpi": dpi, "downscale": float(c["downscale"]),
            "axes_rect_fig": c["axes_rect_fig"], "xlim": c["xlim"], "ylim": c["ylim"],
            "xticks": c["xticks"], "yticks": c["yticks"],
            "xlabel": c["xlabel"], "ylabel": c["ylabel"],
            "line_width_px": float(c["line_width_px"]),
            "line_width_pt": round(float(c["line_width_px"]) * 72.0 / dpi, 6),
            "solid_capstyle": c["solid_capstyle"], "solid_joinstyle": c["solid_joinstyle"],
            "background_hex": c["background_hex"],
            "target_ink_hex": c["ink_target_hex"], "companion_ink_hex": c["ink_companion_hex"],
            "foreground_hex": c["foreground_hex"],
            "png_mode": "RGB", "compression": "PNG lossless (PIL optimize=True, compress_level=9)",
            "affine": sc["aff"],
        },
        "style_config": cfg["styles"][style],
        "experiment_design": {
            "doses": e["doses"],
            "n_scenes_pilot": int(cfg["splits"]["pilot"]["n_scenes_per_experiment"]),
            "n_scenes_final": int(cfg["splits"]["final"]["n_scenes_per_experiment"]),
            "n_styles": len(cfg["style_order"]),
            "scenario_types": e.get("scenario_types", e.get("curve_types", [e.get("structure")])),
            "type_rule": e.get("type_rule", "fixed structure"),
        },
        "caption_condition": {
            "caption": caption,
            "allowed_structure_fields": allowed_fields,
            "structure_prior": structure_prior,
        },
        "evaluation_visibility": cfg["evaluation_visibility"],
        "required_files": REQUIRED_FILES,
    }
    # --- render_info ---
    png = encode_png_rgb(image, cfg, task)
    png_sha = sha256_bytes(png)
    render_info = dict(render_info)
    render_info["figure_sha256"] = png_sha
    render_info["figure_bytes"] = len(png)
    # --- npz ---
    npz = encode_npz(npz_arrays)
    files = {
        "figure.png": png,
        "gt.json": jdump(gt, compact=True),
        "gt.npz": npz,
        "case_meta.json": jdump(case_meta, compact=False),
        "scenario.json": scen_bytes,
        "spec.json": jdump(spec, compact=False),
        "render_info.json": jdump(render_info, compact=False),
    }
    return {"task": task, "files": files, "render_info": render_info}


# --------------------------------------------------------------------------- #
# worker wrapper
# --------------------------------------------------------------------------- #
_WORKER_CFG: dict | None = None
_WORKER_GEN_SHA = ""
_WORKER_CFG_SHA = ""


def _worker_init(cfg: dict, gen_sha: str, cfg_sha: str):
    global _WORKER_CFG, _WORKER_GEN_SHA, _WORKER_CFG_SHA
    _WORKER_CFG = cfg
    _WORKER_GEN_SHA = gen_sha
    _WORKER_CFG_SHA = cfg_sha


def _build_case_payload(task: dict, cfg: dict, gen_sha: str, cfg_sha: str) -> dict:
    sc = make_scenario(cfg, task)
    exp = task["experiment"]
    if exp == "E1_localization":
        return _e1_case(cfg, task, sc, gen_sha, cfg_sha)
    if exp == "E2_residual":
        return _e2_case(cfg, task, sc, gen_sha, cfg_sha)
    if exp == "E3_discrete":
        return _e3_case(cfg, task, sc, gen_sha, cfg_sha)
    raise ValueError(exp)


def build_case_payload(task: dict, cfg: dict, gen_sha: str, cfg_sha: str) -> dict:
    """Public deterministic API used by build and by validate_synth3.py repro checks."""
    return _build_case_payload(task, cfg, gen_sha, cfg_sha)


def _worker(task: dict) -> dict:
    cfg = _WORKER_CFG
    payload = _build_case_payload(task, cfg, _WORKER_GEN_SHA, _WORKER_CFG_SHA)
    out_dir = Path(_WORKER_OUT)
    case_dir = out_dir / task["path"]
    case_dir.mkdir(parents=True, exist_ok=True)
    for name, data in payload["files"].items():
        (case_dir / name).write_bytes(data)
    return {
        "case_id": task["case_id"],
        "path": task["path"],
        "sha256": payload["render_info"]["figure_sha256"],
        "figure_bytes": payload["render_info"]["figure_bytes"],
    }


_WORKER_OUT = ""


def _worker_init_out(out_dir: str, cfg: dict, gen_sha: str, cfg_sha: str):
    global _WORKER_OUT
    _WORKER_OUT = out_dir
    _worker_init(cfg, gen_sha, cfg_sha)


# --------------------------------------------------------------------------- #
# manifest / split lock collection
# --------------------------------------------------------------------------- #
def _fmt_px_pair(v: list) -> tuple:
    return v[0], v[1]


def manifest_row_from_case(out_dir: Path, case_dir: Path) -> dict:
    ri = json.loads((case_dir / "render_info.json").read_text(encoding="utf-8"))
    cm = json.loads((case_dir / "case_meta.json").read_text(encoding="utf-8"))
    gt = json.loads((case_dir / "gt.json").read_text(encoding="utf-8"))
    exp = ri["experiment"]
    eg = gt["experiment_gt"]
    rel = case_dir.relative_to(out_dir).as_posix()
    n_gt_pts = None
    n_eval = None
    n_col_eval = None
    curve_family = None
    if exp == "E1_localization":
        n_gt_pts = int(eg["n_vertices"])
        n_eval = int(eg["eval_rule"]["n_evaluable_vertices"])
        n_col_eval = int(eg["columns"]["n_evaluable"])
        curve_family = eg["curve_type"]
    elif exp == "E2_residual":
        n_gt_pts = int(eg["target"]["n_vertices"] + eg["companion"]["n_vertices"])
    elif exp == "E3_discrete":
        n_gt_pts = int(eg["n_branches_gt"] * eg["n_vertices_per_branch"])
    row: dict[str, Any] = {k: None for k in MANIFEST_COLUMNS}
    row.update(
        {
            "case_id": cm["case_id"],
            "experiment": exp,
            "split": ri["split"],
            "dose_name": ri["dose_name"],
            "dose_value": ri["dose_value"],
            "style": ri["style"],
            "case_seed": int(ri["case_seed"]),
            "scenario_seed": int(ri["scenario_seed"]),
            "scenario_rep": int(ri["scenario_rep"]),
            "scene_index": int(ri["scene_index"]),
            "scenario_type": ri["scenario_type"],
            "path": rel,
            "sha256": ri["figure_sha256"],
            "image_w": int(ri["image_w"]),
            "image_h": int(ri["image_h"]),
            "dpi": int(ri["dpi"]),
            "line_width_px": float(ri["line_width_px"]),
            "figure_bytes": int(ri["figure_bytes"]),
            "n_curves_gt": (1 if exp == "E1_localization" else (2 if exp == "E2_residual" else int(eg["branch_count"]))),
            "n_gt_pts": n_gt_pts,
            "curve_family": curve_family,
            "n_eval_pts": n_eval,
            "n_column_eval": n_col_eval,
        }
    )
    if exp == "E1_localization":
        nz = eg["noise"]
        row.update(
            noise_sigma_nominal=float(nz["sigma_nominal"]),
            noise_sigma_actual_bg=float(nz["sigma_actual_bg"]),
            noise_residual_sd_all=float(nz["residual_sd_all"]),
            noise_clip_low_frac=float(nz["clip_low_frac"]),
            noise_clip_high_frac=float(nz["clip_high_frac"]),
        )
    elif exp == "E2_residual":
        leg = eg["legend"]
        bb = leg["bbox_px"]
        row.update(
            missing_fraction_nominal=float(eg["missing_fraction_nominal"]),
            missing_fraction_actual=float(eg["missing_fraction_actual"]),
            missing_fraction_actual_vertices=float(eg["missing_fraction_actual_vertices"]),
            missing_fraction_actual_ink=float(eg["missing_fraction_actual_ink"]),
            residual_ink_fraction_in_gaps=float(eg["residual_ink_fraction_in_gaps"]),
            missing_vertex_count=int(eg["target"]["missing_vertex_count"]),
            gap_count=int(eg["gap_count"]),
            n_target_pts_visible=int(eg["target"]["n_visible_vertices"]),
            legend_corner=leg["corner"],
            legend_bbox_px_x0=float(bb[0]),
            legend_bbox_px_y0=float(bb[1]),
            legend_bbox_px_x1=float(bb[2]),
            legend_bbox_px_y1=float(bb[3]),
        )
    elif exp == "E3_discrete":
        row.update(
            branch_count=int(eg["branch_count"]),
            n_branches_gt=int(eg["n_branches_gt"]),
            apex_px_x=float(eg["apex_px"][0]),
            apex_px_y=float(eg["apex_px"][1]),
            shared_interval_x0_px=float(eg["shared_interval_px"][0][0]),
            shared_interval_x1_px=float(eg["shared_interval_px"][1][0]),
            shared_interval_y_px=float(eg["shared_interval_px"][0][1]),
            merged_visible_x_end_px=float(eg["visible_merged_x_end_px"]),
            endpoint_min_sep_px=float(eg["endpoint_min_sep_px"]),
            branch_ink_support_min=float(min(eg["branch_ink_support"])),
        )
    return row


def collect_manifest_rows(out_dir: Path) -> list[dict]:
    rows = []
    cases_root = out_dir / "cases"
    if not cases_root.exists():
        return rows
    for split in SPLIT_ORDER:
        sdir = cases_root / split
        if not sdir.exists():
            continue
        for exp in EXP_ORDER:
            edir = sdir / exp
            if not edir.exists():
                continue
            for dose_dir in sorted([d for d in edir.iterdir() if d.is_dir()], key=lambda p: p.name):
                for style_dir in sorted([d for d in dose_dir.iterdir() if d.is_dir()], key=lambda p: p.name):
                    for case_dir in sorted([d for d in style_dir.iterdir() if d.is_dir()], key=lambda p: p.name):
                        if not (case_dir / "render_info.json").exists():
                            continue
                        rows.append(manifest_row_from_case(out_dir, case_dir))
    # canonical order: split -> experiment -> dose table order -> scene_index -> style index
    return rows


def write_manifest_and_splits(out_dir: Path, cfg: dict, gen_sha: str, cfg_sha: str) -> dict:
    import csv

    rows = collect_manifest_rows(out_dir)
    # sort in canonical order (case_seed is sequential in canonical order within a split)
    split_idx = {s: i for i, s in enumerate(SPLIT_ORDER)}
    rows.sort(key=lambda r: (split_idx[r["split"]], int(r["case_seed"])))
    man_path = out_dir / "manifest.csv"
    with open(man_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in MANIFEST_COLUMNS})
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {}
    for split in SPLIT_ORDER:
        sub = [r for r in rows if r["split"] == split]
        p = splits_dir / f"{split}_cases.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in sub:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in MANIFEST_COLUMNS})
        split_paths[split] = p
    # --- split lock ---
    lock: dict[str, Any] = {
        "schema_version": "synth3.split_lock/1.0",
        "dataset": "synth3",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partitions": {},
        "global": {},
        "config": {
            "path": "validation_v22/configs/synth3_config.json",
            "sha256": cfg_sha,
            "dataset_copy": "configs/synth3_config.json",
            "dataset_copy_sha256": sha256_file(out_dir / "configs" / "synth3_config.json")
            if (out_dir / "configs" / "synth3_config.json").exists() else None,
        },
        "generator": {
            "path": "validation_v22/scripts/build_synth3.py",
            "version": GENERATOR_VERSION,
            "sha256": gen_sha,
        },
        "manifest": {"path": "manifest.csv", "sha256": sha256_file(man_path), "n_rows": len(rows)},
        "splits": {},
        "style_order": list(cfg["style_order"]),
        "seed_assignment": cfg["seed_assignment"],
        "seed_pools": cfg["seed_pools"],
    }
    for split in SPLIT_ORDER:
        sub = [r for r in rows if r["split"] == split]
        exps = {}
        for exp in EXP_ORDER:
            esub = [r for r in sub if r["experiment"] == exp]
            doses = {}
            for d in cfg["experiments"][exp]["doses"]:
                dsub = [r for r in esub if r["dose_name"] == d["name"]]
                doses[d["name"]] = {
                    "n_cases": len(dsub),
                    "n_scenarios": len(set(r["scenario_seed"] for r in dsub)),
                    "n_styles": len(set(r["style"] for r in dsub)),
                }
            exps[exp] = {
                "n_cases": len(esub),
                "n_scenarios": len(set(r["scenario_seed"] for r in esub)),
                "doses": doses,
            }
        case_seeds = [r["case_seed"] for r in sub]
        scen_seeds = sorted(set(r["scenario_seed"] for r in sub))
        lock["partitions"][split] = {
            "n_cases": len(sub),
            "n_scenarios": len(scen_seeds),
            "n_scenes_per_experiment": int(cfg["splits"][split]["n_scenes_per_experiment"]),
            "case_seed_range": [min(case_seeds), max(case_seeds)] if case_seeds else None,
            "scenario_seed_range": [min(scen_seeds), max(scen_seeds)] if scen_seeds else None,
            "case_seed_pool": cfg["seed_pools"][split]["case"],
            "scenario_seed_pool": cfg["seed_pools"][split]["scenario"],
            "counts_by_experiment": exps,
            "cases_csv": f"splits/{split}_cases.csv",
            "cases_csv_sha256": sha256_file(split_paths[split]),
        }
    # global invariants
    all_case = [r["case_seed"] for r in rows]
    all_scen = [r["scenario_seed"] for r in rows]
    lock["global"] = {
        "n_cases": len(rows),
        "n_unique_case_seeds": len(set(all_case)),
        "n_unique_scenario_seeds": len(set(all_scen)),
        "case_seeds_unique": len(set(all_case)) == len(all_case),
        "scenario_seeds_unique": len(set(all_scen)) == len(all_scen),
        "n_unique_scenarios": len(set(all_scen)),
        "case_seed_pools_disjoint": True,
        "scenario_seed_pools_disjoint": True,
        "duplicate_figure_sha256": int(len(rows) - len(set(r["sha256"] for r in rows))),
    }
    (splits_dir / "split_lock.json").write_text(
        json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return lock


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _load_config(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), sha256_bytes(raw)


def _copy_config_to_dataset(cfg_path: Path, out_dir: Path):
    dest = out_dir / "configs" / "synth3_config.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(cfg_path.read_bytes())


def _write_build_meta(out_dir: Path, cfg: dict, cfg_path: Path, gen_sha: str, cfg_sha: str,
                      args: argparse.Namespace, elapsed: float, n_built: int, root: Path):
    ev = root / "validation_v22" / "evidence" / "synth3"
    ev.mkdir(parents=True, exist_ok=True)
    import matplotlib as _mpl
    import PIL
    import scipy
    import pandas as _pd
    synth2_manifest = root / "data" / "figs" / "synth2" / "manifest.csv"
    meta = {
        "schema_version": "synth3.build_meta/1.0",
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "synth3",
        "generator_version": GENERATOR_VERSION,
        "generator": {"script": "validation_v22/scripts/build_synth3.py", "sha256": gen_sha},
        "config": {"path": str(cfg_path), "sha256": cfg_sha},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "elapsed_seconds": round(elapsed, 3),
        "n_cases_built_this_run": int(n_built),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": _mpl.__version__,
            "PIL": PIL.__version__,
            "scipy": scipy.__version__,
            "pandas": _pd.__version__,
            "cpu_count": os.cpu_count(),
        },
        "read_only_reference": {
            "synth2_manifest": "data/figs/synth2/manifest.csv",
            "synth2_manifest_sha256": sha256_file(synth2_manifest) if synth2_manifest.exists() else None,
            "note": "synth2 is read-only reference and was not modified by synth3 build",
        },
    }
    (ev / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Build the synth3 dataset (E1/E2/E3).")
    ap.add_argument("--root", type=Path, default=default_root,
                    help="project root (contains validation_v22/ and data/figs/)")
    ap.add_argument("--partition", choices=["pilot", "final", "all"], default="all")
    ap.add_argument("--config", type=Path, default=None,
                    help="frozen config (default <root>/validation_v22/configs/synth3_config.json)")
    ap.add_argument("--workers", type=int, default=min(24, max(1, (os.cpu_count() or 4) - 4)))
    ap.add_argument("--clean", action="store_true", help="remove the selected partition case dirs before building")
    ap.add_argument("--case-limit", type=int, default=0, help="debug: build only the first N cases of the selection")
    ap.add_argument("--case-id", type=str, default=None, help="rebuild one existing case in place (no manifest rewrite)")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    cfg_path = (args.config if args.config is not None else root / "validation_v22" / "configs" / "synth3_config.json").resolve()
    cfg, cfg_sha = _load_config(cfg_path)
    if cfg.get("dataset") != "synth3":
        raise SystemExit("not a synth3 config")
    gen_path = Path(__file__).resolve()
    gen_sha = sha256_file(gen_path)
    out_dir = root / "data" / "figs" / "synth3"
    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_config_to_dataset(cfg_path, out_dir)

    # --- single-case rebuild mode ---
    if args.case_id:
        man = out_dir / "manifest.csv"
        import pandas as pd
        df = pd.read_csv(man)
        hit = df[df["case_id"] == args.case_id]
        if hit.empty:
            raise SystemExit(f"case_id not found in manifest: {args.case_id}")
        r = hit.iloc[0]
        split = str(r["split"])
        nsc = int(cfg["splits"][split]["n_scenes_per_experiment"])
        tasks = enumerate_tasks(cfg, [split])
        task = next(t for t in tasks if t["case_id"] == args.case_id)
        payload = _build_case_payload(task, cfg, gen_sha, cfg_sha)
        case_dir = out_dir / task["path"]
        case_dir.mkdir(parents=True, exist_ok=True)
        for name, data in payload["files"].items():
            (case_dir / name).write_bytes(data)
        print(f"rebuilt {task['case_id']} -> {payload['render_info']['figure_sha256']}")
        return 0

    splits = SPLIT_ORDER if args.partition == "all" else [args.partition]
    tasks = enumerate_tasks(cfg, splits)
    if args.case_limit and args.case_limit > 0:
        tasks = tasks[: int(args.case_limit)]
    # --- clean ---
    if args.clean:
        import shutil
        for sp in splits:
            d = out_dir / "cases" / sp
            if d.exists():
                shutil.rmtree(d)
        for f in ["manifest.csv"]:
            p = out_dir / f
            if p.exists():
                p.unlink()
        for sp in SPLIT_ORDER:
            p = out_dir / "splits" / f"{sp}_cases.csv"
            if p.exists():
                p.unlink()
    print(f"[synth3] config={cfg_path} sha256={cfg_sha[:12]} generator_sha={gen_sha[:12]}")
    print(f"[synth3] partition={args.partition} tasks={len(tasks)} workers={args.workers} out={out_dir}")
    t0 = time.time()
    failures: list[dict] = []
    results = []

    def _run_pool():
        nonlocal results, failures
        with ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            initializer=_worker_init_out,
            initargs=(str(out_dir), cfg, gen_sha, cfg_sha),
        ) as ex:
            futs = {ex.submit(_worker, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    results.append(fut.result())
                    done += 1
                except Exception:
                    failures.append({"case_id": t["case_id"], "traceback": traceback.format_exc()})
                    done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f"[synth3] {done}/{len(tasks)} done, {len(failures)} failed, {time.time()-t0:.1f}s", flush=True)

    if len(tasks) > 4 and args.workers > 1:
        _run_pool()
    else:
        # sequential (debug / smoke)
        for i, t in enumerate(tasks):
            try:
                payload = _build_case_payload(t, cfg, gen_sha, cfg_sha)
                case_dir = out_dir / t["path"]
                case_dir.mkdir(parents=True, exist_ok=True)
                for name, data in payload["files"].items():
                    (case_dir / name).write_bytes(data)
                results.append({"case_id": t["case_id"], "path": t["path"],
                                "sha256": payload["render_info"]["figure_sha256"]})
            except Exception:
                failures.append({"case_id": t["case_id"], "traceback": traceback.format_exc()})
            if (i + 1) % 25 == 0 or i + 1 == len(tasks):
                print(f"[synth3] {i+1}/{len(tasks)} done, {len(failures)} failed, {time.time()-t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    if failures:
        ev = root / "validation_v22" / "evidence" / "synth3"
        ev.mkdir(parents=True, exist_ok=True)
        (ev / "build_failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[synth3] FAILED cases: {len(failures)}; see evidence/synth3/build_failures.json")
        for f in failures[:5]:
            print(f"[synth3] FAIL {f['case_id']}:\n{f['traceback']}")
        return 2
    n_built = len(results)
    lock = write_manifest_and_splits(out_dir, cfg, gen_sha, cfg_sha)
    _write_build_meta(out_dir, cfg, cfg_path, gen_sha, cfg_sha, args, elapsed, n_built, root)
    print(f"[synth3] built {n_built} cases in {elapsed:.1f}s; manifest rows={lock['manifest']['n_rows']}; "
          f"manifest sha={lock['manifest']['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
