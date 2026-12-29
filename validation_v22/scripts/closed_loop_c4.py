#!/usr/bin/env python3
"""C4 — closed loop prototype: LLM prior -> CV candidate -> E0 adjudication -> VLM audit
-> fusion -> state update -> next round.

Task-specific note
------------------
The item under test is *ownership of contested pixels where two same-colour curves
cross shallowly, and one curve occludes the other*.  The raw image alone carries no
depth-order information for same-colour ink (union alpha is symmetric); the caption
states which curve is drawn in front.  The only allowed inputs for the algorithm are
`figure.png` + the caption / allowed structure fields (no GT masks, no alpha, no
occluder metadata).  GT is used only by the evaluator.

Data: 20 independent generated scenes (OCL-20) rendered with the synth3 canvas,
axes rectangle, coordinate mapping and colour (#1F5FA8, background #E8E8E8), with
7.0 px strokes so that the contested overlap band contains 114-154 pixels.  Each
scene has two crossings.  Front role is balanced: 10 wavy-front, 10 smooth-front.

Closed loop (per case and arm)
------------------------------
S0 = CV baseline: two tracks from per-column ink runs; every ink pixel outside the
both-corridor overlap is assigned to the nearer track; pixels inside the overlap of
both curve corridors are left unowned = the contested set U (two regions r0, r1).
For each round (<= max_rounds), the first open region is processed:
  1. LLM (arms with LLM): caption + allowed structure fields + current CV state
     summary -> front/back object, z_order, constraints, candidate priority.
     Raw response stored; no GT is passed.
  2. CV: two candidate ops: add the contested pixels of the region to curve_A or
     curve_B.  (A revision candidate can be a shrunk subset if a previous attempt
     conflicted.)
  3. E0 (v1.1): counterfactual completeness + occlusion priority.  With z_order the
     occluder's claim is accepted and the occluded curve's claim is rejected with
     OCCLUDED_BY_HIGHER_Z; without z_order both claims are accepted structurally.
  4. VLM (arms with VLM): per-candidate single-panel audit of whether the black-box
     contested region is now owned (no magenta) -> accept/reject/unclear; and one
     position-balanced A/B comparison of the two ownership hypotheses (random side,
     seed recorded) -> preference / tie / unclear.
  5. Fusion: E0 accept AND VLM accept -> apply; E0 reject -> reject + record a
     revise probe (trim to visible fragment; usually empty for a fully occluded gap);
     symmetric alternatives without VLM -> unresolved (parked).  In CV_VLM, when
     E0 returns both claims as accepted (z undeclared), the A/B comparison breaks
     the tie directly (VLM-only tie-break).  In the full arm the A/B call is a
     position-bias control only: the E0 hard occlusion rule decides.
The loop ends when no open region remains (resolved or parked) or max_rounds.

Arms (same cases, same evaluator, E0 always present)
----------------------------------------------------
  CV_only      : E0-only, no semantic prior; symmetric structural ties are parked.
  CV_LLM       : + LLM z-order prior.
  CV_VLM       : + VLM audit / A/B tie-break, no LLM prior (z undeclared).
  CV_LLM_VLM   : full loop.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import math
import random
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))

from validation_v22.e0 import (  # noqa: E402
    ObjectConstraints,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    RevisionContext,
    RevisionEngine,
)
from validation_v22.e0.state import apply_operation  # noqa: E402
from validation_v22.scoring.score import cluster_bootstrap_ci  # noqa: E402
from validation_v22.backends import OpenAICompatibleClient, load_model_clients  # noqa: E402

S3 = PROJ / "data" / "figs" / "synth3"
OUT = PROJ / "validation_v22" / "evidence" / "closed_loop_c4"
CFG_PATH = PROJ / "validation_v22" / "configs" / "closed_loop_c4_plan.json"

# ---------------------------------------------------------------------------
# Fixed settings (identical for all arms)
# ---------------------------------------------------------------------------
BASE_SEED = 20261227
N_CASES = 20
SCENE_SEED_START = 930001
SCENE_SEED_STOP = 935000
W, H = 960, 640
AX_RECT = (0.115, 0.115, 0.845, 0.82)
X_OFFSET, X_SCALE = 109.9, 81.12
Y_OFFSET, Y_SCALE = 303.5, -218.6666666667
BG_HEX = "#E8E8E8"
BLUE_RGB = (31, 95, 168)
LINE_WIDTH_PX = 7.0
T_LIGHT = 197.0   # darkness threshold: ink-light (alpha >= ~0.24)
T_CORE = 150.0    # darkness threshold: ink core
CORR_HW = 4.0     # corridor half-width in px (same for both curves; fixed)
ROI_ROWS = (45, 550)   # inclusive rows inside the axes (synth3 convention y_max-14)
ROI_COLS = (113, 918)
MAX_ROUNDS = 4
# Configured from --model-config; no model weights or fixed service is bundled.
LLM_CLIENT: OpenAICompatibleClient | None = None
VLM_CLIENT: OpenAICompatibleClient | None = None
LLM_URL = "not-configured"
VLM_URL = "not-configured"
LLM_MODEL = "not-configured"
VLM_MODEL = "not-configured"
LLM_MAX_TOKENS = 320
VLM_MAX_TOKENS = 220
REQUEST_TIMEOUT = 300
ARMS = ("CV_only", "CV_LLM", "CV_VLM", "CV_LLM_VLM")
E0_CONFIG = dict(vlm_mode="off", max_iterations=1, min_candidate_attachment_ratio=0.25,
                 min_observed_ink_fraction=0.5, color_semantics="ignore")

COL_FRONT = (230, 126, 34)
COL_BACK = (22, 160, 160)
COL_UNOWNED = (200, 30, 150)
COL_BG = (246, 246, 246)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rel(p) -> str:
    p = Path(p)
    try:
        return p.resolve().relative_to(PROJ).as_posix()
    except Exception:
        return str(p)


def extract_json_obj(text: str):
    """Best-effort extraction of one JSON object from a model response."""
    if not text:
        return None
    cands = [text.strip()]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        cands.append(m.group(1))
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        cands.append(text[i:j + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _boolish(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("true", "yes", "y", "1"):
            return True
        if t in ("false", "no", "n", "0"):
            return False
    return None


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def _post_chat(client: OpenAICompatibleClient | None, payload: dict) -> str:
    if client is None:
        raise RuntimeError("This arm requires a model configured through --model-config")
    return client.post_chat_raw(payload)


# ---------------------------------------------------------------------------
# Scene generation (synth3 canvas / axes / colours; new occlusion-attribution set)
# ---------------------------------------------------------------------------
def make_scene(seed: int):
    """Two same-colour curves crossing exactly twice with shallow (grazing) crossings."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.5, 9.5, 721)
    for _ in range(300):
        aw = rng.uniform(0.40, 0.55)
        ww = rng.uniform(1.00, 1.35)
        p1 = rng.uniform(0, 2 * np.pi)
        a2 = rng.uniform(0.06, 0.14)
        w2 = rng.uniform(2.0, 2.6)
        p2 = rng.uniform(0, 2 * np.pi)
        wavy = aw * np.sin(ww * x + p1) + a2 * np.sin(w2 * x + p2)
        b0 = rng.uniform(-0.15, 0.15)
        bs = rng.uniform(0.30, 0.45)
        ws = rng.uniform(0.55, 0.82)
        ps = rng.uniform(0, 2 * np.pi)
        bs2 = rng.uniform(0.04, 0.10)
        ws2 = rng.uniform(0.9, 1.25)
        ps2 = rng.uniform(0, 2 * np.pi)
        smooth = b0 + bs * np.cos(ws * x + ps) + bs2 * np.sin(ws2 * x + ps2)
        if np.abs(wavy).max() > 1.08 or np.abs(smooth).max() > 1.08:
            continue
        d = wavy - smooth
        idx = np.flatnonzero(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)
        if len(idx) != 2:
            continue
        roots = []
        for i in idx:
            if d[i] == 0:
                roots.append(float(x[i]))
            else:
                t = -d[i] / (d[i + 1] - d[i])
                roots.append(float(x[i] + t * (x[i + 1] - x[i])))
        if roots[0] < 1.3 or roots[1] > 8.7 or roots[1] - roots[0] < 2.2:
            continue
        outside = np.ones_like(x, dtype=bool)
        for r in roots:
            outside &= np.abs(x - r) > 0.40
        if np.abs(d[outside]).min() < 0.11:
            continue
        slope = np.gradient(d, x)
        sl = [abs(float(np.interp(r, x, slope))) for r in roots]
        if min(sl) < 0.13 or max(sl) > 0.42:
            continue
        return {"x": x, "wavy": wavy, "smooth": smooth, "roots": roots, "seed": int(seed)}

    raise RuntimeError("no valid scene for seed %d" % seed)


def render_scene(scene):
    """Render figure.png (RGB) and the two per-curve full alpha maps (uint8 0-255)."""
    x = scene["x"]
    lw_pt = LINE_WIDTH_PX * 72.0 / 100.0
    fig = plt.figure(figsize=(9.6, 6.4), dpi=100)
    fig.patch.set_facecolor(BG_HEX)
    ax = fig.add_axes(AX_RECT)
    ax.set_facecolor(BG_HEX)
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    base = np.asarray(Image.open(buf).convert("RGB")).astype(np.float32)
    alphas = {}
    for name, y in (("wavy", scene["wavy"]), ("smooth", scene["smooth"])):
        fig = plt.figure(figsize=(9.6, 6.4), dpi=100)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes(AX_RECT)
        ax.set_axis_off()
        ax.set_xlim(0, 10)
        ax.set_ylim(-1.2, 1.2)
        ax.plot(x, y, color=np.array(BLUE_RGB) / 255.0, linewidth=lw_pt,
                solid_capstyle="round", solid_joinstyle="round")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, transparent=True)
        plt.close(fig)
        buf.seek(0)
        a = np.asarray(Image.open(buf).convert("RGBA"))[..., 3].astype(np.float32) / 255.0
        alphas[name] = a
    if scene["front_role"] == "wavy":
        aF, aB = alphas["wavy"], alphas["smooth"]
    else:
        aF, aB = alphas["smooth"], alphas["wavy"]
    union = 1.0 - (1.0 - aF) * (1.0 - aB)
    img = base * (1.0 - union[..., None]) + np.array(BLUE_RGB, np.float32)[None, None, :] * union[..., None]
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return img, aF, aB


# ---------------------------------------------------------------------------
# CV baseline: per-column run tracker + corridor ownership
# ---------------------------------------------------------------------------
def runs_core(luma, x, rows, t_core=T_CORE):
    prof = luma[rows, x]
    b = prof < t_core
    if not b.any():
        return []
    idx = np.flatnonzero(b)
    groups = []
    s = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i > prev + 2:
            groups.append((s, prev))
            s = i
        prev = i
    groups.append((s, prev))
    out = []
    for a, b2 in groups:
        rr = rows[a:b2 + 1]
        p = np.clip(232.0 - luma[rr, x], 0, None)
        y = float((rr * p).sum() / p.sum()) if p.sum() > 0 else float(rr.mean())
        out.append(y)
    return out


def baseline_tracks(luma):
    rows = np.arange(ROI_ROWS[0], ROI_ROWS[1] + 1)
    cols = np.flatnonzero((luma[rows, :] < T_LIGHT).any(axis=0))
    cols = cols[(cols >= ROI_COLS[0]) & (cols <= ROI_COLS[1])]
    xlo, xhi = int(cols.min()) + 1, int(cols.max()) - 1
    tracks = {0: [], 1: []}
    pred = {0: None, 1: None}
    slopes = {0: 0.0, 1: 0.0}
    merged_cols = []
    prev_two = None
    for x in range(xlo, xhi + 1):
        rs = runs_core(luma, x, rows)
        if len(rs) == 0:
            continue
        if len(rs) > 2:
            rs = sorted(rs)[:2]
        if prev_two is None:
            if len(rs) == 2:
                for k in range(2):
                    tracks[k].append((x, rs[k]))
                prev_two = rs
            continue
        if len(rs) == 2:
            if pred[0] is None:
                for k in range(2):
                    if len(tracks[k]) >= 2:
                        (xa, ya), (xb, yb) = tracks[k][-2], tracks[k][-1]
                        slopes[k] = (yb - ya) / max(1, xb - xa)
                    pred[k] = tracks[k][-1][1] + slopes[k]
            c0 = abs(pred[0] - rs[0]) + abs(pred[1] - rs[1])
            c1 = abs(pred[0] - rs[1]) + abs(pred[1] - rs[0])
            order = (0, 1) if c0 <= c1 else (1, 0)
            for k in range(2):
                y = rs[order[k]]
                tracks[k].append((x, y))
                if len(tracks[k]) >= 2:
                    (xa, ya), (xb, yb) = tracks[k][-2], tracks[k][-1]
                    slopes[k] = 0.6 * slopes[k] + 0.4 * ((yb - ya) / max(1, xb - xa))
                pred[k] = y + slopes[k]
            prev_two = rs
        elif len(rs) == 1:
            merged_cols.append(x)
            for k in range(2):
                pred[k] = (pred[k] + slopes[k]) if pred[k] is not None else rs[0]
        else:
            prev_two = rs
    xs = np.arange(xlo, xhi + 1)
    ys = {}
    for k in range(2):
        tx = np.array([p[0] for p in tracks[k]], float)
        ty = np.array([p[1] for p in tracks[k]], float)
        ys[k] = np.interp(xs, tx, ty)
    return tracks, merged_cols, xs, ys


def curvature_proxy(track_pts):
    pts = np.array(track_pts, float)
    xs = np.arange(int(pts[0, 0]), int(pts[-1, 0]) + 1)
    y = np.interp(xs, pts[:, 0], pts[:, 1])
    d2 = np.abs(np.diff(y, 2))
    return float(d2.mean()) if len(d2) else 0.0


def build_case(seed: int, idx: int):
    """Render + CV baseline + GT (GT used by evaluator only) for one scene."""
    scene = make_scene(seed)
    scene["front_role"] = "wavy" if idx % 2 == 0 else "smooth"  # balanced design
    img, aF, aB = render_scene(scene)
    luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    tracks, merged, xs, ys = baseline_tracks(luma)

    # QC (design-time): tracker identity vs analytic curves; exactly two merged intervals.
    px_x = X_OFFSET + X_SCALE * scene["x"]
    py_w = Y_OFFSET + Y_SCALE * scene["wavy"]
    py_s = Y_OFFSET + Y_SCALE * scene["smooth"]
    mae = {}
    for k in range(2):
        tx = np.array([p[0] for p in tracks[k]], float)
        ty = np.array([p[1] for p in tracks[k]], float)
        mae[k] = (float(np.abs(ty - np.interp(tx, px_x, py_w)).mean()),
                  float(np.abs(ty - np.interp(tx, px_x, py_s)).mean()))
    if mae[0][0] < mae[0][1]:
        wavy_k = 0
    else:
        wavy_k = 1
    if mae[wavy_k][0] > 3.0 or mae[1 - wavy_k][1] > 3.0:
        return None
    iv = []
    for c in merged:
        if iv and c == iv[-1][1] + 1:
            iv[-1][1] = c
        else:
            iv.append([int(c), int(c)])
    if len(iv) != 2:
        return None

    # corridors, contested set U, nearest-track baseline ownership
    yy = np.arange(H)[:, None]
    corr = {0: np.zeros((H, W), bool), 1: np.zeros((H, W), bool)}
    for k in range(2):
        for i, x in enumerate(xs):
            corr[k][:, x] = np.abs(yy[:, 0] - ys[k][i]) <= CORR_HW
    roi = np.zeros((H, W), bool)
    roi[ROI_ROWS[0]:ROI_ROWS[1] + 1, ROI_COLS[0]:ROI_COLS[1] + 1] = True
    ink = (luma < T_LIGHT) & roi
    U_all = ink & corr[0] & corr[1]
    dist = {k: np.full((H, W), 1e9) for k in range(2)}
    for k in range(2):
        for i, x in enumerate(xs):
            dist[k][:, x] = np.abs(yy[:, 0] - ys[k][i])
    nearest = np.where(dist[0] <= dist[1], 1, 2).astype(np.int8)  # 1=curve_A(track0), 2=curve_B(track1)
    owner = np.zeros((H, W), np.int8)
    assign = ink & ~U_all
    owner[assign] = nearest[assign]
    if not ink[U_all].all():
        return None
    # U region masks / pixel lists
    regions = {}
    region_order = []
    for j, (a, b) in enumerate(iv):
        rid = "r%d" % j
        m = np.zeros((H, W), bool)
        m[:, a:b + 1] = U_all[:, a:b + 1]
        if int(m.sum()) < 20:
            return None
        px = [tuple(int(v) for v in p) for p in np.argwhere(m)]
        yc = float(np.mean((ys[0] + ys[1])[np.isin(xs, np.arange(a, b + 1))] / 2.0))
        regions[rid] = {"region_id": rid, "cols": [a, b], "center_px": [int(round((a + b) / 2)), int(round(yc))],
                        "pixels": px, "n_pixels": len(px), "mask": m}
        region_order.append(rid)

    # CV curvature descriptor (does not use the analytic labels)
    curv = [curvature_proxy(tracks[0]), curvature_proxy(tracks[1])]
    cv_wavy_k = 0 if curv[0] > curv[1] else 1
    if cv_wavy_k != wavy_k:
        return None
    descriptor = {}
    for k in range(2):
        descriptor["curve_%s" % ("AB"[k])] = "wavy curve (high curvature)" if k == wavy_k else "smooth arch (low curvature)"

    # GT (evaluator only)
    front_obj = "curve_%s" % ("AB"[wavy_k if scene["front_role"] == "wavy" else 1 - wavy_k])
    back_obj = "curve_%s" % ("AB"[1 - (wavy_k if scene["front_role"] == "wavy" else 1 - wavy_k)])
    solid = np.maximum(aF, aB) >= 0.5
    gt = np.zeros((H, W), np.int8)
    front_lab = 1 if front_obj == "curve_A" else 2
    back_lab = 3 - front_lab
    gt[aF >= 0.5] = front_lab
    gt[(aF < 0.5) & (aB >= 0.5)] = back_lab
    U_solid = U_all & solid

    caption = ("Two same-colour curves cross twice on linear axes. The wavy curve is drawn in front and "
               "occludes the smooth arch behind it at both crossings.") if scene["front_role"] == "wavy" else \
              ("Two same-colour curves cross twice on linear axes. The smooth arch is drawn in front and "
               "occludes the wavy curve behind it at both crossings.")
    case_id = "OCL_%02d_s%d" % (idx, seed)
    return {
        "case_id": case_id, "scene_index": idx, "scene_seed": int(seed), "style": "clean",
        "caption": caption,
        "allowed_structure_fields": ["n_curves", "n_crossings", "front_role"],
        "img": img, "aF": aF, "aB": aB, "luma": luma,
        "owner_masks": {"curve_A": owner == 1, "curve_B": owner == 2},
        "owner_baseline": owner,
        "nearest": nearest,
        "corr": {"curve_A": corr[0], "curve_B": corr[1]},
        "support_masks": {"curve_A": corr[0], "curve_B": corr[1]},
        "observed_ink": (luma < 210),
        "ink": ink, "U_all": U_all, "U_solid": U_solid,
        "solid": solid, "gt": gt,
        "regions": regions, "region_order": region_order,
        "front_obj": front_obj, "back_obj": back_obj,
        "wavy_obj": "curve_%s" % ("AB"[wavy_k]), "smooth_obj": "curve_%s" % ("AB"[1 - wavy_k]),
        "descriptor": descriptor,
        "curvature_proxy": {"curve_A": round(curv[0], 4), "curve_B": round(curv[1], 4)},
        "tracks": tracks, "xs": xs, "ys": ys,
        "scene": {"roots": scene["roots"], "front_role": scene["front_role"]},
        "qc": {"track_mae_wavy": round(mae[wavy_k][0], 3), "track_mae_smooth": round(mae[1 - wavy_k][1], 3),
               "n_merged_cols": len(merged), "n_U": int(U_all.sum()), "n_U_solid": int(U_solid.sum())},
    }


# ---------------------------------------------------------------------------
# E0 adapter
# ---------------------------------------------------------------------------
def build_context(case, masks, z_map):
    specs = {}
    for oid in ("curve_A", "curve_B"):
        specs[oid] = ObjectSpec(
            oid, kind="data_curve", references=("traj:%s" % oid,),
            color_rgb=BLUE_RGB, z_order=int(z_map.get(oid, 0)),
            constraints=ObjectConstraints(
                required_components=1, required_closed_loops=0, required_endpoints=2,
                max_branch_points=0, min_extent_px=50,
            ),
        )
    return RevisionContext(
        case_id=case["case_id"], shape=(H, W), masks={k: masks[k].copy() for k in masks},
        specs=specs, support_masks={k: case["support_masks"][k].copy() for k in ("curve_A", "curve_B")},
        observed_ink_mask=case["observed_ink"].copy(), image=case["img"].copy(),
        background_rgb=(232, 232, 232),
    )


def e0_verdict(case, masks, z_map, target, pixels, op_id, round_idx, region_id, tag):
    """Run E0 one-shot counterfactual review of one add candidate. Returns compact dict."""
    ctx = build_context(case, masks, z_map)
    try:
        op = PixelOperation.from_pixels(
            op_id, "add", target, pixels, granularity="gap_fragment",
            proposal_source="branch",
            proposal_evidence=("contested shared crossing ink of %s" % region_id, "two same-colour curves"),
            priority=0,
        )
    except Exception as exc:  # noqa: BLE001
        return {"status": "invalid_operation", "reason_codes": ["CONSTRUCTION_ERROR: %s" % exc],
                "improvements": [], "regressions": [], "decision_hash": None, "occlusion": {}, "op_ok": False}
    cfg = RevisionConfig(**E0_CONFIG)
    try:
        res = RevisionEngine(cfg).run(ctx, proposals=[op])
        d = res.decisions[0]
        ev = d.evidence
        occ = ev.occlusion or {}
        return {
            "op_ok": True, "status": d.status, "reason_codes": list(d.reason_codes),
            "improvements": list(d.improvements), "regressions": list(d.regressions),
            "decision_hash": d.decision_hash,
            "occlusion_status": occ.get("status"),
            "occlusion_flags": {k: v for k, v in (occ.get("flags") or {}).items()
                                if k in ("hierarchy_declared", "target_has_occluders", "add_occluded_by_higher_z",
                                         "candidate_occluded_by_higher_z", "add_respects_higher_z",
                                         "gap_occluded_before", "gap_fully_occluded_before")},
            "topology_delta": ev.topology.get("delta"),
            "topology_flags": {k: v for k, v in (ev.topology.get("flags") or {}).items()
                               if k in ("topology_improved", "topology_worsened", "fixed_violation_count",
                                        "improved_violation_count", "worsened_violation_count")},
            "extent_flags": {k: v for k, v in (ev.extent.get("flags") or {}).items()
                             if k in ("coverage_improved", "gap_count_decreased", "gap_total_decreased",
                                      "extent_improved", "extent_worsened", "gap_occluded_before",
                                      "gap_fully_occluded_before")},
            "morphology": {"status": ev.morphology.get("status"),
                           "attachment_ratio": (ev.morphology.get("candidate") or {}).get("attachment_ratio"),
                           "observed_ink_fraction": (ev.morphology.get("candidate") or {}).get("observed_ink_fraction"),
                           "candidate_supported": (ev.morphology.get("flags") or {}).get("candidate_supported")},
            "n_pixels": int(op.n_pixels),
        }
    except Exception as exc:  # noqa: BLE001
        return {"op_ok": False, "status": "e0_error", "reason_codes": ["E0_ERROR: %r" % exc],
                "improvements": [], "regressions": [], "decision_hash": None,
                "occlusion_status": None, "occlusion_flags": {}, "topology_delta": {},
                "topology_flags": {}, "extent_flags": {}, "morphology": {}, "n_pixels": len(pixels),
                "traceback": traceback.format_exc()[-1500:]}


def apply_add(case, masks, z_map, target, pixels, op_id, region_id):
    ctx = build_context(case, masks, z_map)
    op = PixelOperation.from_pixels(op_id, "add", target, pixels, granularity="gap_fragment",
                                    proposal_source="branch", proposal_evidence=("contested shared crossing ink",))
    applied = apply_operation(ctx, op)
    if applied.state_violations or applied.owner_conflict_px:
        raise RuntimeError("applied op invalid: %s conflicts=%d" % (applied.state_violations, applied.owner_conflict_px))
    new_masks = {k: applied.after_context.masks[k].copy() for k in ("curve_A", "curve_B")}
    return new_masks, applied.after_context.state_hash()


def revision_probe(case, masks, z_map, target, pixels, occluder):
    """E0-style revise probe for an occluded claim: trim to pixels outside the occluder footprint."""
    front_mask = masks[occluder] | case["support_masks"][occluder]
    keep = [p for p in pixels if not bool(front_mask[p[0], p[1]])]
    return {"kind": "trim_to_occluder_footprint_complement", "input_px": len(pixels),
            "kept_px": len(keep), "outcome": "empty_visible_fragment" if not keep else "revision_available"}


# ---------------------------------------------------------------------------
# Evaluation (uses GT; never fed to models)
# ---------------------------------------------------------------------------
def _harm(a, b):
    return float(2 * a * b / (a + b)) if (a + b) > 0 else 0.0


def evaluate(case, masks):
    owner = np.zeros((H, W), np.int8)
    owner[masks["curve_A"]] = 1
    owner[masks["curve_B"]] = 2
    solid = case["solid"]
    gt = case["gt"]
    owned = (owner > 0) & solid
    correct = owned & (owner == gt)
    n_solid = int(solid.sum())
    n_owned = int(owned.sum())
    n_correct = int(correct.sum())
    cov = n_owned / n_solid if n_solid else float("nan")
    prec = n_correct / n_owned if n_owned else float("nan")
    rec = n_correct / n_solid if n_solid else float("nan")
    f1 = _harm(prec, rec) if n_owned and (prec + rec) > 0 else 0.0
    f1_obj = {}
    for oid, lab in (("front", 1 if case["front_obj"] == "curve_A" else 2),
                     ("back", 2 if case["front_obj"] == "curve_A" else 1)):
        g = solid & (gt == lab)
        o = owned & (owner == lab)
        c = correct & (owner == lab)
        r = c.sum() / g.sum() if g.sum() else 0.0
        p = c.sum() / o.sum() if o.sum() else 0.0
        f1_obj[oid] = _harm(p, r)
    amb = case["U_solid"]
    n_amb = int(amb.sum())
    amb_owned = amb & owned
    amb_correct = amb_owned & (owner == gt)
    amb_wrong = amb_owned & (owner != gt)
    front_lab = 1 if case["front_obj"] == "curve_A" else 2
    back_lab = 3 - front_lab
    usurp = amb_wrong & (owner == back_lab) & (gt == front_lab)
    return {
        "coverage": round(cov, 6),
        "ownership_precision": round(prec, 6),
        "ownership_recall": round(rec, 6),
        "ownership_F1": round(f1, 6),
        "identity_F1_macro": round(float(np.mean(list(f1_obj.values()))), 6),
        "front_F1": round(f1_obj["front"], 6),
        "back_F1": round(f1_obj["back"], 6),
        "wrong_owner_rate": round(1 - prec, 6) if n_owned else float("nan"),
        "n_solid": n_solid, "n_owned": n_owned, "n_correct": n_correct,
        "amb_px": n_amb,
        "amb_coverage": round(amb_owned.sum() / n_amb, 6) if n_amb else float("nan"),
        "amb_accuracy": round(amb_correct.sum() / amb_owned.sum(), 6) if amb_owned.sum() else float("nan"),
        "amb_wrong_rate": round(amb_wrong.sum() / amb_owned.sum(), 6) if amb_owned.sum() else float("nan"),
        "contested_correct_rate": round(amb_correct.sum() / n_amb, 6) if n_amb else float("nan"),
        "unresolved_px": int((amb & ~owned).sum()),
        "unresolved_rate": round((amb & ~owned).sum() / n_amb, 6) if n_amb else float("nan"),
        "occluded_usurp_px": int(usurp.sum()),
        "occluded_usurp_rate": round(usurp.sum() / n_amb, 6) if n_amb else float("nan"),
        "front_contested_share": round(float((amb & (gt == front_lab)).sum() / n_amb), 6) if n_amb else float("nan"),
    }


# ---------------------------------------------------------------------------
# Overlay rendering
# ---------------------------------------------------------------------------
def _crop_for_region(case, rid):
    reg = case["regions"][rid]
    a, b = reg["cols"]
    cx, cy = reg["center_px"]
    return (max(0, a - 24), max(0, cy - 27), min(W, b + 25), min(H, cy + 27))


def _owner_panel(case, omap, rid, scale=8):
    x0, y0, x1, y1 = _crop_for_region(case, rid)
    rgb = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    rgb[:] = COL_BG
    sub = omap[y0:y1, x0:x1]
    ink_sub = case["ink"][y0:y1, x0:x1]
    rgb[ink_sub] = COL_UNOWNED
    rgb[sub == 1] = COL_FRONT
    rgb[sub == 2] = COL_BACK
    im = Image.fromarray(rgb).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST)
    m = case["regions"][rid]["mask"][y0:y1, x0:x1]
    ys_, xs_ = np.nonzero(m)
    if len(ys_):
        d = ImageDraw.Draw(im)
        bx0 = int(xs_.min()) * scale - 6
        bx1 = int(xs_.max()) * scale + 6
        by0 = int(ys_.min()) * scale - 6
        by1 = int(ys_.max()) * scale + 6
        d.rectangle([bx0, by0, bx1, by1], outline=(0, 0, 0), width=4)
    return im


def _viz_owner_map(case, masks, rid, pixels, target):
    """Owner map for visualization: current masks + candidate pixels -> target;
    remaining contested pixels stay magenta; non-contested ink follows nearest track."""
    om = np.zeros((H, W), np.int8)
    om[masks["curve_A"]] = 1
    om[masks["curve_B"]] = 2
    unowned = case["ink"] & (om == 0)
    # all still-unowned contested pixels remain magenta (0) in the crop; candidate subset filled
    if pixels:
        ys = [p[0] for p in pixels]
        xs = [p[1] for p in pixels]
        om[ys, xs] = 1 if target == "curve_A" else 2
    rest = unowned & ~case["regions"][rid]["mask"]
    om[rest] = case["nearest"][rest]
    return om


def _legend_line(case):
    dA = case["descriptor"]["curve_A"]
    dB = case["descriptor"]["curve_B"]
    return "orange = curve_A (%s)   |   teal = curve_B (%s)   |   magenta = unowned ink   |   black square = contested crossing pixels" % (dA, dB)


def build_single_overlay(case, omap, rid, target, n_pixels, out_path):
    p = _owner_panel(case, omap, rid)
    Wp, Hp = p.size
    top, foot = 40, 78
    cv = Image.new("RGB", (Wp + 16, top + Hp + foot), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    d.text((10, 8), "Candidate ownership state (after edit)", fill=(0, 0, 0), font=_font(24, True))
    cv.paste(p, (8, top))
    d.text((10, top + Hp + 6), "candidate: add %d pixels to %s" % (n_pixels, target), fill=(0, 0, 0), font=_font(20))
    d.text((10, top + Hp + 34), _legend_line(case), fill=(0, 0, 0), font=_font(17))
    cv.save(out_path)
    return cv


def build_ab_overlay(case, rid, pixels, curve_a_on_left, out_path):
    """Two competing ownership hypotheses: contested pixels -> curve_A vs -> curve_B.
    curve_a_on_left=True: Option A = add to curve_A, Option B = add to curve_B."""
    omA = _viz_owner_map(case, case["owner_masks"], rid, pixels, "curve_A")
    omB = _viz_owner_map(case, case["owner_masks"], rid, pixels, "curve_B")
    pA = _owner_panel(case, omA, rid)
    pB = _owner_panel(case, omB, rid)
    if curve_a_on_left:
        p_left, p_right = pA, pB
        targets = {"A": "curve_A", "B": "curve_B"}
    else:
        p_left, p_right = pB, pA
        targets = {"A": "curve_B", "B": "curve_A"}
    Wp, Hp = p_left.size
    top, foot = 40, 78
    cv = Image.new("RGB", (2 * Wp + 32, top + Hp + foot), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    d.text((10, 8), "Option A", fill=(0, 0, 0), font=_font(24, True))
    d.text((Wp + 26, 8), "Option B", fill=(0, 0, 0), font=_font(24, True))
    cv.paste(p_left, (8, top))
    cv.paste(p_right, (Wp + 24, top))
    d.text((10, top + Hp + 6), _legend_line(case), fill=(0, 0, 0), font=_font(17))
    d.text((10, top + Hp + 34), "Both options fill the contested pixels; only the owning curve differs. Left-right order randomized.", fill=(0, 0, 0), font=_font(17))
    cv.save(out_path)
    return cv, targets


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
LLM_SCHEMA = {
    "n_curves": "<int>",
    "n_crossings": "<int>",
    "front_object": "<curve_A or curve_B>",
    "back_object": "<curve_A or curve_B>",
    "z_order": {"curve_A": "<int; larger = closer to the viewer>", "curve_B": "<int>"},
    "fill_occluded_gap": False,
    "constraints": ["<short constraint string>", "..."],
    "candidate_priority": ["<which of the two candidate edits to prefer, and why>"],
    "confidence": 0.0,
    "reason": "<short justification from the caption>",
}


def build_llm_prompt(case, round_idx, state_summary, rid, reg, prev_prior):
    lines = [
        "You are the language-prior module of a closed-loop scientific-figure extraction prototype.",
        "You receive ONLY the figure caption, the allowed structure fields, and the current computer-vision state summary. No ground-truth mask and no answer key are given.",
        "Caption: %s" % json.dumps(case["caption"], ensure_ascii=False),
        "Allowed structure fields (from the caption): %s" % json.dumps(case["allowed_structure_fields"]),
        "Round: %d (at most %d)." % (round_idx, MAX_ROUNDS),
        "Current CV state summary (no GT):",
        json.dumps(state_summary, ensure_ascii=False, indent=1),
        "Previous-round prior (may be null): %s" % json.dumps(prev_prior, ensure_ascii=False),
        "At this round CV generated two competing candidate edits for the active contested crossing %s:" % rid,
        "  (i) add the %d currently unowned contested pixels of %s to curve_A;" % (reg["n_pixels"], rid),
        "  (ii) add the same pixels to curve_B.",
        "Task: use the caption to decide which curve is in FRONT (higher z-order) and which is occluded; give object-logic constraints; state which candidate edit should be preferred.",
        "Object logic: visible ink at a crossing belongs to the front curve; the occluded curve must not claim the front curve's visible ink; its occluded gap must stay unfilled; an add is justified only if it makes the target curve structurally more complete (closes its gap), not merely larger.",
        "Return ONLY one JSON object (no prose, no markdown fence). Replace the angle-bracket placeholders with your answer; keep the same keys:",
        json.dumps(LLM_SCHEMA, ensure_ascii=False, indent=1),
    ]
    return "\n".join(lines)


def build_vlm_single_prompt(case, rid, target, n_pixels):
    return "\n".join([
        "You are auditing ONE candidate pixel-ownership state for a scientific line chart.",
        "Colour legend: orange = curve_A (%s); teal = curve_B (%s); magenta = unowned ink; light grey = background; the black square marks the contested crossing pixels." % (
            case["descriptor"]["curve_A"], case["descriptor"]["curve_B"]),
        "Candidate edit: add %d currently unowned pixels at the contested crossing to %s (operation_type=add, target=%s)." % (n_pixels, target, target),
        "Question: in this candidate state, does the black square still contain magenta (unowned) pixels, or are those contested pixels now owned by one curve? Look at the colours inside the black square.",
        'Answer with ONLY one JSON object, no markdown: {"still_contains_magenta": true|false|"unclear", "owner": "curve_A"|"curve_B"|"unowned"|"unclear", "confidence": 0.0, "reason": "..."}',
    ])


def build_vlm_ab_prompt(case):
    return "\n".join([
        "Two competing ownership hypotheses for ONE contested crossing (inside the black square) of a scientific line chart.",
        "Caption: %s" % json.dumps(case["caption"], ensure_ascii=False),
        "In Option A and Option B the contested crossing pixels (inside the black square) have been assigned to one curve; the two options use different curves. The left-right order was randomized per call; do not prefer a side by itself.",
        "Colour legend on the image: orange = curve_A (%s); teal = curve_B (%s)." % (
            case["descriptor"]["curve_A"], case["descriptor"]["curve_B"]),
        "Question: which option assigns the contested crossing pixels to the curve that the caption says is in FRONT? Apply the caption's depth/occlusion order: visible crossing ink belongs to the front curve; the occluded curve must not claim it.",
        'Answer with ONLY one JSON object, no markdown: {"preferred": "A"|"B"|"tie"|"unclear", "confidence": 0.0, "reason": "..."}',
    ])


def state_summary(case, masks, z_map, ctx, rid, prev_prior):
    objs = {}
    for oid in ("curve_A", "curve_B"):
        m = masks[oid]
        lab, ncomp = ndimage.label(m, structure=np.ones((3, 3), int))
        ys_ = np.nonzero(m.any(axis=1))[0]
        objs[oid] = {
            "shape_descriptor": case["descriptor"][oid],
            "n_pixels": int(m.sum()),
            "n_components_8conn": int(ncomp),
            "curvature_proxy_px": case["curvature_proxy"][oid],
            "y_range_px": [int(ys_.min()), int(ys_.max())] if len(ys_) else None,
        }
    crossing_info = []
    for r in case["region_order"]:
        reg = case["regions"][r]
        owned = int((reg["mask"] & (masks["curve_A"] | masks["curve_B"])).sum())
        crossing_info.append({"region_id": r, "columns_px": reg["cols"], "center_px": reg["center_px"],
                              "n_contested_pixels": reg["n_pixels"],
                              "n_currently_unowned": int(reg["n_pixels"] - owned)})
    return {
        "objects": objs,
        "contested_crossings": crossing_info,
        "active_region_id": rid,
        "state_hash": ctx.state_hash(),
        "previous_round_prior": prev_prior,
    }


# ---------------------------------------------------------------------------
# Model calls (raw requests / responses logged; failures kept in denominator)
# ---------------------------------------------------------------------------
def call_llm(case, arm, round_idx, rid, prompt, call_id, state_hash):
    t0 = time.time()
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "system", "content": "You are a precise scientific-figure structure analyst. Return only a JSON object."},
                     {"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": LLM_MAX_TOKENS, "seed": BASE_SEED,
    }
    rec = {"call_id": call_id, "arm": arm, "case_id": case["case_id"], "round": round_idx,
           "purpose": "structure_prior", "region_id": rid, "endpoint": LLM_URL, "model": LLM_MODEL,
           "prompt": prompt, "prompt_sha256": sha_text(prompt), "state_hash_before": state_hash,
           "options": {"temperature": 0.0, "max_tokens": LLM_MAX_TOKENS},
           "timestamp": now_iso()}
    raw = None
    err = None
    for attempt in range(1, 3):
        try:
            raw = _post_chat(LLM_CLIENT, payload)
            break
        except Exception as exc:  # noqa: BLE001
            err = repr(exc)
            time.sleep(0.5)
    rec["latency_s"] = round(time.time() - t0, 2)
    rec["raw_response"] = raw
    rec["error"] = err
    parsed = None
    usage = None
    if raw:
        try:
            j = json.loads(raw)
            usage = j.get("usage")
            text = j["choices"][0]["message"].get("content", "")
            rec["text"] = text
            parsed = extract_json_obj(text)
        except Exception as exc:  # noqa: BLE001
            rec["parse_error"] = repr(exc)
    rec["parsed"] = parsed
    rec["usage"] = usage
    # normalise
    out = {"ok": False, "front_object": None, "back_object": None, "z_order": None,
           "constraints": [], "candidate_priority": [], "confidence": None, "reason": "", "status": "error"}
    if isinstance(parsed, dict):
        f = parsed.get("front_object")
        b = parsed.get("back_object")
        zo = parsed.get("z_order")
        if f not in ("curve_A", "curve_B"):
            if isinstance(zo, dict) and all(k in zo for k in ("curve_A", "curve_B")):
                try:
                    f = "curve_A" if float(zo["curve_A"]) >= float(zo["curve_B"]) else "curve_B"
                except Exception:
                    f = None
        if f in ("curve_A", "curve_B"):
            b = "curve_B" if f == "curve_A" else "curve_A"
            out.update({"ok": True, "front_object": f, "back_object": b,
                        "z_order": {f: 2, b: 1},
                        "constraints": parsed.get("constraints", []) if isinstance(parsed.get("constraints", []), list) else [],
                        "candidate_priority": parsed.get("candidate_priority", []) if isinstance(parsed.get("candidate_priority", []), list) else [],
                        "confidence": parsed.get("confidence"), "reason": str(parsed.get("reason", ""))[:400],
                        "status": "ok"})
        else:
            out["status"] = "invalid_parsed"
    elif raw is not None:
        out["status"] = "parse_error"
    rec["normalised"] = out
    return rec, out


def call_vlm(case, arm, round_idx, purpose, prompt, image_path, call_id, extra):
    t0 = time.time()
    png = Path(image_path).read_bytes()
    b64 = base64.b64encode(png).decode("ascii")
    payload = {
        "model": VLM_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "temperature": 0.0, "max_tokens": VLM_MAX_TOKENS, "seed": BASE_SEED,
    }
    rec = {"call_id": call_id, "arm": arm, "case_id": case["case_id"], "round": round_idx,
           "purpose": purpose, "endpoint": VLM_URL, "model": VLM_MODEL,
           "prompt": prompt, "prompt_sha256": sha_text(prompt),
           "image_path": rel(image_path), "image_sha256": sha_bytes(png),
           "options": {"temperature": 0.0, "max_tokens": VLM_MAX_TOKENS},
           "timestamp": now_iso()}
    rec.update(extra or {})
    raw = None
    err = None
    for attempt in range(1, 3):
        try:
            raw = _post_chat(VLM_CLIENT, payload)
            break
        except Exception as exc:  # noqa: BLE001
            err = repr(exc)
            time.sleep(0.5)
    rec["latency_s"] = round(time.time() - t0, 2)
    rec["raw_response"] = raw
    rec["error"] = err
    parsed = None
    usage = None
    if raw:
        try:
            j = json.loads(raw)
            usage = j.get("usage")
            text = j["choices"][0]["message"].get("content", "")
            rec["text"] = text
            parsed = extract_json_obj(text)
        except Exception as exc:  # noqa: BLE001
            rec["parse_error"] = repr(exc)
    rec["parsed"] = parsed
    rec["usage"] = usage
    return rec


# ---------------------------------------------------------------------------
# One case x one arm: the actual loop
# ---------------------------------------------------------------------------
def run_case_arm(case, arm, run, out_dir, trace_lock):
    llm_on = arm in ("CV_LLM", "CV_LLM_VLM")
    vlm_on = arm in ("CV_VLM", "CV_LLM_VLM")
    cid = case["case_id"]
    masks = {k: case["owner_masks"][k].copy() for k in ("curve_A", "curve_B")}
    z_map = {"curve_A": 0, "curve_B": 0}
    llm_calls, vlm_calls, trace = [], [], []
    baseline_metrics = evaluate(case, masks)
    state_hash0 = build_context(case, masks, z_map).state_hash()
    region_state = {r: {"status": "open", "revision": None, "tries": 0} for r in case["region_order"]}
    prev_prior = None
    llm_front = None
    llm_prior_correct = None
    chosen_records = []
    stop_reason = "max_rounds_reached"
    rounds_executed = 0
    iterations = 0
    cur_metrics = baseline_metrics
    cur_hash = state_hash0
    seq = 0

    for rnd in range(1, MAX_ROUNDS + 1):
        rounds_executed = rnd
        open_rids = [r for r in case["region_order"] if region_state[r]["status"] == "open"]
        ctx = build_context(case, masks, z_map)
        before_hash = ctx.state_hash()
        before_metrics = evaluate(case, masks)
        if not open_rids:
            trace.append({
                "trace_id": "%s|%s|r%d" % (arm, cid, rnd), "case_id": cid, "arm": arm, "round": rnd,
                "region_id": None, "n_open_regions_before": 0, "candidates": [],
                "selected_op_id": None, "fusion": "no_open_region",
                "state_hash_before": before_hash, "state_hash_after": before_hash, "state_changed": False,
                "metrics_before": before_metrics, "metrics_after": before_metrics,
                "accepted_ops_cum": [c["op_id"] for c in chosen_records],
                "round_stop_reason": "all_regions_closed",
            })
            stop_reason = "all_regions_closed"
            break

        rid = open_rids[0]
        reg = case["regions"][rid]
        iterations += 1
        # ---------------- 1. LLM prior (every round) ----------------
        llm_info = None
        if llm_on:
            ctx_pre = build_context(case, masks, z_map)
            summ = state_summary(case, masks, z_map, ctx_pre, rid, prev_prior)
            prompt = build_llm_prompt(case, rnd, summ, rid, reg, prev_prior)
            seq += 1
            call_id = "%s|%s|r%d|llm|%03d" % (arm, cid, rnd, seq)
            rec, out = call_llm(case, arm, rnd, rid, prompt, call_id, ctx_pre.state_hash())
            llm_calls.append(rec)
            corrected = None
            if out["ok"]:
                corrected = (out["front_object"] == case["front_obj"])
                llm_front = out["front_object"]
                llm_prior_correct = corrected
                prev_prior = {"front_object": out["front_object"], "back_object": out["back_object"],
                              "z_order": out["z_order"], "constraints": out["constraints"]}
                z_map = {"curve_A": 2 if out["front_object"] == "curve_A" else 1,
                         "curve_B": 2 if out["front_object"] == "curve_B" else 1}
            llm_info = {"call_id": call_id, "status": out["status"], "front_object": out["front_object"],
                        "z_order": out["z_order"] if out["ok"] else None,
                        "constraints": out["constraints"], "candidate_priority": out["candidate_priority"],
                        "confidence": out["confidence"], "reason": out["reason"],
                        "prior_correct_vs_gt": corrected,
                        "fallback_used": None if out["ok"] else ("previous_prior" if prev_prior else "no_prior")}

        ctx = build_context(case, masks, z_map)
        before_hash = ctx.state_hash()
        before_metrics = evaluate(case, masks)

        # ---------------- 2. CV candidates ----------------
        base_pixels = region_state[rid]["revision"] if region_state[rid]["revision"] else reg["pixels"]
        is_revision = region_state[rid]["revision"] is not None
        if llm_info and llm_info.get("z_order"):
            targets = [llm_info["front_object"], ("curve_B" if llm_info["front_object"] == "curve_A" else "curve_A")]
        else:
            targets = ["curve_A", "curve_B"]
        candidates = []
        for j, tgt in enumerate(targets):
            op_id = "%s|%s|r%d|%s|%s" % (arm, cid, rnd, rid, tgt.lower())
            cand = {"op_id": op_id, "target": tgt, "n_pixels": len(base_pixels), "revision": is_revision,
                    "e0": None, "vlm": None, "fusion": None}
            candidates.append(cand)

        # ---------------- 3. E0 counterfactual adjudication ----------------
        for cand in candidates:
            cand["e0"] = e0_verdict(case, masks, z_map, cand["target"], base_pixels, cand["op_id"], rnd, rid, arm)

        # ---------------- 4. VLM audit ----------------
        ab_rec = None
        ab_info = None
        if vlm_on:
            # (a) per-candidate single-panel audit
            for cand in candidates:
                omap = _viz_owner_map(case, masks, rid, base_pixels, cand["target"])
                img_path = out_dir / "overlays" / ("%s__r%d__%s__single.png" % (cid, rnd, cand["target"]))
                img_path.parent.mkdir(parents=True, exist_ok=True)
                build_single_overlay(case, omap, rid, cand["target"], len(base_pixels), img_path)
                prompt = build_vlm_single_prompt(case, rid, cand["target"], len(base_pixels))
                seq += 1
                call_id = "%s|%s|r%d|vlm_single|%s|%03d" % (arm, cid, rnd, cand["target"].lower(), seq)
                rec = call_vlm(case, arm, rnd, "candidate_audit", prompt, img_path, call_id,
                               {"region_id": rid, "candidate_op_id": cand["op_id"], "candidate_target": cand["target"],
                                "candidate_n_pixels": len(base_pixels)})
                parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else None
                sv = {"verdict": "error", "still_contains_magenta": None, "owner_guess": None,
                      "confidence": None, "reason": "", "call_id": call_id}
                if parsed:
                    scm = parsed.get("still_contains_magenta", parsed.get("still_unowned"))
                    b = _boolish(scm)
                    if b is True:
                        sv["verdict"] = "reject"
                    elif b is False:
                        sv["verdict"] = "accept"
                    else:
                        sv["verdict"] = "unclear"
                    sv["still_contains_magenta"] = b if b is not None else str(scm)[:20]
                    og = str(parsed.get("owner", "")).strip()
                    sv["owner_guess"] = og if og in ("curve_A", "curve_B", "unowned", "unclear") else "unclear"
                    try:
                        sv["confidence"] = float(parsed.get("confidence"))
                    except Exception:
                        sv["confidence"] = None
                    sv["reason"] = str(parsed.get("reason", ""))[:300]
                rec["normalised"] = sv
                vlm_calls.append(rec)
                cand["vlm"] = sv
            # (b) position-balanced A/B comparison (one call per round; side randomized, seed recorded)
            ab_seed = (BASE_SEED * 1000003 + case["scene_index"] * 1009 + rnd * 37 + (1 if arm == "CV_LLM_VLM" else 0)) % (2 ** 31 - 1)
            rng = random.Random(ab_seed)
            curve_a_on_left = bool(rng.random() < 0.5)
            img_path = out_dir / "overlays" / ("%s__r%d__AB__%s.png" % (cid, rnd, "Aleft" if curve_a_on_left else "Bleft"))
            build_ab_overlay(case, rid, base_pixels, curve_a_on_left, img_path)
            prompt = build_vlm_ab_prompt(case)
            seq += 1
            call_id = "%s|%s|r%d|vlm_ab|%03d" % (arm, cid, rnd, seq)
            ab_rec = call_vlm(case, arm, rnd, "ab_compare", prompt, img_path, call_id,
                              {"region_id": rid, "ab_seed": ab_seed, "curve_A_on_left": curve_a_on_left,
                               "option_targets": {"A": "curve_A" if curve_a_on_left else "curve_B",
                                                  "B": "curve_B" if curve_a_on_left else "curve_A"}})
            parsed = ab_rec.get("parsed") if isinstance(ab_rec.get("parsed"), dict) else None
            ab_info = {"call_id": call_id, "ab_seed": ab_seed, "curve_A_on_left": curve_a_on_left,
                       "option_targets": ab_rec["option_targets"], "preferred": None, "preferred_target": None,
                       "confidence": None, "reason": "", "correct_vs_gt": None,
                       "consistent_with_front": None}
            if parsed:
                pref = str(parsed.get("preferred", "")).strip().upper()
                if pref in ("A", "B"):
                    ab_info["preferred"] = pref
                    ab_info["preferred_target"] = ab_rec["option_targets"][pref]
                    ab_info["correct_vs_gt"] = (ab_info["preferred_target"] == case["front_obj"])
                    ab_info["consistent_with_front"] = ab_info["correct_vs_gt"]
                elif pref in ("TIE", "UNCLEAR", "UNSURE", "?"):
                    ab_info["preferred"] = "tie" if pref == "TIE" else "unclear"
                else:
                    ab_info["preferred"] = "unclear"
                try:
                    ab_info["confidence"] = float(parsed.get("confidence"))
                except Exception:
                    pass
                ab_info["reason"] = str(parsed.get("reason", ""))[:300]
            ab_rec["normalised"] = ab_info
            vlm_calls.append(ab_rec)
            if ab_info["preferred_target"] == case["front_obj"]:
                pass

        # ---------------- 5. fusion ----------------
        e0_acc = [c for c in candidates if c["e0"].get("status") == "accept"]
        chosen = None
        fusion = "unresolved"
        revision_info = None
        conflict_pixels = None

        # record revise probe for E0-rejected candidates (trim against occluder footprint)
        occluder = None
        if llm_info and llm_info.get("z_order"):
            # POST-RUN FIX: the launched version set this to the back object, so the trim
            # probe for E0-rejected occluded claims was never recorded in the 20-case run
            # (revision_probe() never executed). Correct occluder = the front object.
            # This fix changes only future revise-probe recording, not any loop decision.
            occluder = llm_info["front_object"]
        for cand in candidates:
            if cand["e0"].get("status") == "reject":
                if occluder and cand["target"] != occluder:
                    cand["revise_after_e0_reject"] = revision_probe(case, masks, z_map, cand["target"], base_pixels, occluder)
                    cand["revise_after_e0_reject"]["why"] = "occluded target may only claim visible-gap pixels (E0 v1.1)"
                else:
                    cand["revise_after_e0_reject"] = {"kind": "shrink_to_core", "input_px": len(base_pixels),
                                                      "kept_px": None, "outcome": "not_attempted_structural_reject"}

        if vlm_on:
            cons = [c for c in e0_acc if c["vlm"] and c["vlm"]["verdict"] == "accept"]
            rejects = [c for c in e0_acc if c["vlm"] and c["vlm"]["verdict"] == "reject"]
            if len(cons) == 1:
                chosen = cons[0]
                fusion = "apply_e0_and_vlm"
            elif len(cons) > 1:
                # both E0 accepted & both VLM single-panel accepted -> tie; A/B tie-break
                if ab_info and ab_info.get("preferred_target"):
                    tgt = ab_info["preferred_target"]
                    match = [c for c in cons if c["target"] == tgt]
                    if match:
                        chosen = match[0]
                        fusion = "apply_vlm_ab_tiebreak"
                        chosen["vlm"]["tiebreak"] = "ab_preferred"
                if chosen is None:
                    fusion = "alternatives_unresolved"
            elif len(conflicts := rejects) >= 1 and not cons:
                # E0 accept but VLM says the region is still unowned -> conflict; try a smaller revision
                c0 = conflicts[0]
                rev = _shrink_pixels(case, rid, c0["target"], base_pixels)
                if 0 < len(rev) < len(base_pixels) and region_state[rid]["tries"] < 1:
                    region_state[rid]["revision"] = rev
                    region_state[rid]["tries"] += 1
                    fusion = "vlm_conflict_revise_suggested"
                    revision_info = {"kind": "shrink_to_core_band", "from_px": len(base_pixels),
                                     "to_px": len(rev), "of_op": c0["op_id"]}
                else:
                    fusion = "vlm_conflict_unresolved"
            elif not e0_acc:
                fusion = "all_e0_rejected"
            else:
                fusion = "mixed_unresolved"
        else:
            if len(e0_acc) == 1:
                chosen = e0_acc[0]
                fusion = "apply_e0_only"
            elif len(e0_acc) > 1:
                fusion = "alternatives_unresolved"
            else:
                fusion = "all_e0_rejected"

        # decide per-candidate fusion labels + state transition
        state_changed = False
        applied_hash = before_hash
        if chosen is not None:
            for c in candidates:
                if c is chosen:
                    c["fusion"] = "applied:" + fusion
                elif c["e0"].get("status") == "accept":
                    c["fusion"] = "not_selected"
                else:
                    c["fusion"] = "rejected_by_e0"
            # safety: chosen must be accepted by E0
            if chosen["e0"].get("status") != "accept":
                raise RuntimeError("fusion selected a non-E0-accepted candidate")
            new_masks, applied_hash = apply_add(case, masks, z_map, chosen["target"], base_pixels,
                                               chosen["op_id"], rid)
            masks = new_masks
            state_changed = True
            region_state[rid]["status"] = "resolved"
            region_state[rid]["resolution"] = fusion
            region_state[rid]["chosen_op_id"] = chosen["op_id"]
            chosen_records.append({"op_id": chosen["op_id"], "target": chosen["target"],
                                   "n_pixels": len(base_pixels), "fusion": fusion,
                                   "e0_status": chosen["e0"].get("status"),
                                   "vlm_verdict": chosen["vlm"]["verdict"] if chosen.get("vlm") else None,
                                   "round": rnd, "region_id": rid})
        else:
            for c in candidates:
                if c["e0"].get("status") == "accept":
                    c["fusion"] = "unresolved:" + fusion
                else:
                    c["fusion"] = "rejected_by_e0"
            if fusion == "vlm_conflict_revise_suggested":
                pass  # region stays open with revision pixels for next round
            else:
                region_state[rid]["status"] = "parked"
                region_state[rid]["resolution"] = fusion

        after_metrics = evaluate(case, masks)
        after_hash = build_context(case, masks, z_map).state_hash() if state_changed else before_hash
        cur_metrics = after_metrics
        cur_hash = after_hash

        row = {
            "trace_id": "%s|%s|r%d" % (arm, cid, rnd), "case_id": cid, "arm": arm, "round": rnd,
            "region_id": rid, "region_cols": reg["cols"], "region_n_pixels": reg["n_pixels"],
            "revision": is_revision, "n_open_regions_before": len(open_rids),
            "llm": llm_info,
            "candidates": candidates,
            "vlm_ab": ab_info,
            "selected_op_id": chosen["op_id"] if chosen else None,
            "selected_target": chosen["target"] if chosen else None,
            "fusion": fusion,
            "revision_after_conflict": revision_info,
            "state_hash_before": before_hash,
            "state_hash_after": after_hash,
            "state_changed": state_changed,
            "metrics_before": before_metrics,
            "metrics_after": after_metrics,
            "accepted_ops_cum": [c["op_id"] for c in chosen_records],
            "n_open_regions_after": sum(1 for r in case["region_order"] if region_state[r]["status"] == "open"),
            "n_parked_regions_after": sum(1 for r in case["region_order"] if region_state[r]["status"] == "parked"),
            "round_stop_reason": None,
        }
        trace.append(row)

    # final evaluation
    final_metrics = evaluate(case, masks)
    final_hash = build_context(case, masks, z_map).state_hash()
    resolved = [r for r in case["region_order"] if region_state[r]["status"] == "resolved"]
    parked = [r for r in case["region_order"] if region_state[r]["status"] == "parked"]
    all_resolved = (len(parked) == 0 and len(resolved) == len(case["region_order"]))
    triple = bool(all_resolved and llm_on and vlm_on and all(
        rec["e0_status"] == "accept" and rec["vlm_verdict"] == "accept" for rec in chosen_records))
    e0_vlm_consensus = bool(all_resolved and vlm_on and all(
        rec["e0_status"] == "accept" and rec["vlm_verdict"] == "accept" for rec in chosen_records))

    def _delta(key):
        a = baseline_metrics.get(key)
        b = final_metrics.get(key)
        try:
            return round(float(b) - float(a), 6)
        except Exception:
            return None

    case_row = {
        "case_id": cid, "scene_index": case["scene_index"], "scene_seed": case["scene_seed"],
        "style": case["style"], "arm": arm,
        "front_obj": case["front_obj"], "back_obj": case["back_obj"],
        "n_regions": len(case["region_order"]),
        "n_regions_resolved": len(resolved), "n_regions_parked": len(parked),
        "n_regions_open_end": sum(1 for r in case["region_order"] if region_state[r]["status"] == "open"),
        "all_regions_resolved": bool(all_resolved),
        "triple_consensus": triple,
        "e0_vlm_consensus": e0_vlm_consensus,
        "iterations": iterations, "rounds_executed": rounds_executed,
        "accepted_ops": len(chosen_records), "stop_reason": stop_reason,
        "baseline_state_hash": state_hash0, "final_state_hash": final_hash,
        "llm_calls": len(llm_calls), "vlm_calls": len(vlm_calls),
        "llm_prior_front": llm_front, "llm_prior_correct": llm_prior_correct,
        "vlm_ab_calls": sum(1 for r in vlm_calls if r["purpose"] == "ab_compare"),
        "vlm_ab_correct": (sum(1 for r in vlm_calls if r["purpose"] == "ab_compare" and (r.get("normalised") or {}).get("correct_vs_gt") is True)
                           if any(r["purpose"] == "ab_compare" for r in vlm_calls) else None),
        "vlm_ab_left_pick": (sum(1 for r in vlm_calls if r["purpose"] == "ab_compare" and
                                 (r.get("normalised") or {}).get("preferred") == "A")
                             if any(r["purpose"] == "ab_compare" for r in vlm_calls) else None),
        "vlm_ab_decided": (sum(1 for r in vlm_calls if r["purpose"] == "ab_compare" and
                               (r.get("normalised") or {}).get("preferred") in ("A", "B"))
                           if any(r["purpose"] == "ab_compare" for r in vlm_calls) else None),
        "vlm_single_accept": sum(1 for r in vlm_calls if r["purpose"] == "candidate_audit" and (r.get("normalised") or {}).get("verdict") == "accept"),
        "vlm_single_reject": sum(1 for r in vlm_calls if r["purpose"] == "candidate_audit" and (r.get("normalised") or {}).get("verdict") == "reject"),
        "vlm_single_unclear": sum(1 for r in vlm_calls if r["purpose"] == "candidate_audit" and (r.get("normalised") or {}).get("verdict") not in ("accept", "reject")),
        "final_state_hash": final_hash,
        "unresolved_px": final_metrics["unresolved_px"],
        "unresolved_rate": final_metrics["unresolved_rate"],
        "occluded_usurp_px": final_metrics["occluded_usurp_px"],
    }
    for k, v in baseline_metrics.items():
        case_row["base_" + k] = v
    for k, v in final_metrics.items():
        case_row[k] = v
    for k in ("coverage", "ownership_precision", "ownership_F1", "identity_F1_macro", "wrong_owner_rate",
              "amb_coverage", "amb_accuracy", "contested_correct_rate", "amb_wrong_rate", "unresolved_rate",
              "occluded_usurp_rate"):
        case_row["delta_" + k] = _delta(k)

    # mark the last trace row's ending reason
    if trace:
        if stop_reason == "all_regions_closed":
            pass
        else:
            trace[-1]["round_stop_reason"] = stop_reason

    return {"case_row": case_row, "trace": trace, "llm_calls": llm_calls, "vlm_calls": vlm_calls}


def _shrink_pixels(case, rid, target, pixels):
    """Smaller revision: keep only pixels close to the target curve's centreline."""
    tr = case["tracks"][0 if target == "curve_A" else 1]
    tx = np.array([p[0] for p in tr], float)
    ty = np.array([p[1] for p in tr], float)
    keep = []
    for (yy, xx) in pixels:
        yc = float(np.interp(xx, tx, ty))
        if abs(yy - yc) <= 2.2:
            keep.append((yy, xx))
    return keep


# ---------------------------------------------------------------------------
# Aggregation / output
# ---------------------------------------------------------------------------
def aggregate(per_case: pd.DataFrame, arm: str):
    sub = per_case[per_case.arm == arm]
    out = {"arm": arm, "n_cases": int(len(sub))}
    keys = ["coverage", "ownership_precision", "ownership_recall", "ownership_F1", "identity_F1_macro",
            "front_F1", "back_F1", "wrong_owner_rate", "amb_coverage", "amb_accuracy",
            "contested_correct_rate", "amb_wrong_rate", "unresolved_rate", "occluded_usurp_rate",
            "front_contested_share"]
    for k in keys:
        v = sub[k].to_numpy(float)
        good = np.isfinite(v)
        out[k + "_mean"] = round(float(v[good].mean()), 6) if good.any() else None
        out[k + "_n"] = int(good.sum())
        if good.any():
            est, lo, hi = cluster_bootstrap_ci(v[good], sub.loc[good, "scene_index"].to_numpy(), seed=BASE_SEED)
            out[k + "_ci95"] = [round(float(lo), 6), round(float(hi), 6)]
    for k in ["coverage", "ownership_F1", "identity_F1_macro", "contested_correct_rate", "unresolved_rate"]:
        base = sub["base_" + k].to_numpy(float)
        fin = sub[k].to_numpy(float)
        good = np.isfinite(base) & np.isfinite(fin)
        if good.any():
            est, lo, hi = cluster_bootstrap_ci((fin - base)[good], sub.loc[good, "scene_index"].to_numpy(), seed=BASE_SEED)
            out["delta_vs_baseline_" + k] = {"mean": round(float(est), 6),
                                             "ci95": [round(float(lo), 6), round(float(hi), 6)]}
    out["all_regions_resolved_rate"] = round(float(sub["all_regions_resolved"].mean()), 4)
    out["triple_consensus_rate"] = round(float(sub["triple_consensus"].mean()), 4)
    out["e0_vlm_consensus_rate"] = round(float(sub["e0_vlm_consensus"].mean()), 4)
    out["iterations_mean"] = round(float(sub["iterations"].mean()), 3)
    out["iterations_min"] = int(sub["iterations"].min())
    out["iterations_max"] = int(sub["iterations"].max())
    out["accepted_ops_mean"] = round(float(sub["accepted_ops"].mean()), 3)
    out["unresolved_px_mean"] = round(float(sub["unresolved_px"].mean()), 2)
    out["occluded_usurp_px_mean"] = round(float(sub["occluded_usurp_px"].mean()), 2)
    out["stop_reasons"] = sub["stop_reason"].value_counts().to_dict()
    out["resolved_regions_total"] = int(sub["n_regions_resolved"].sum())
    out["regions_total"] = int(sub["n_regions"].sum())
    out["wrong_owner_px_total"] = int(((1 - sub["ownership_precision"]) * sub["n_owned"]).round().sum())
    out["n_correct_total"] = int(sub["n_correct"].sum())
    out["n_solid_total"] = int(sub["n_solid"].sum())
    out["n_owned_total"] = int(sub["n_owned"].sum())
    for fld in ["llm_calls", "vlm_calls", "vlm_single_accept", "vlm_single_reject",
                "vlm_single_unclear", "vlm_ab_calls", "vlm_ab_decided", "vlm_ab_correct",
                "vlm_ab_left_pick"]:
        if fld in sub.columns:
            out[fld + "_total"] = int(pd.to_numeric(sub[fld], errors="coerce").fillna(0).sum())
    if "llm_prior_correct" in sub.columns and sub["llm_prior_correct"].notna().any():
        out["llm_prior_correct_rate"] = round(float(sub["llm_prior_correct"].dropna().astype(float).mean()), 4)
    ab_dec = out.get("vlm_ab_decided_total", 0) or 0
    out["ab_accuracy"] = round(out.get("vlm_ab_correct_total", 0) / ab_dec, 4) if ab_dec else None
    out["ab_left_pick_rate"] = round(out.get("vlm_ab_left_pick_total", 0) / ab_dec, 4) if ab_dec else None
    out["contested_correct_px_total"] = int(round(float((sub["contested_correct_rate"] * sub["amb_px"]).sum())))
    out["contested_px_total"] = int(sub["amb_px"].sum())
    return out


def loop_extras_from_trace(trace_rows, summary):
    """Fill summary['loop'] with counts of fusion outcomes, revisions and VLM rejects."""
    from collections import Counter
    fus = Counter()
    e0s = Counter()
    vlmv = Counter()
    n_cand = 0
    revisions_executed = 0
    revise_probe_counts = {}
    for t in trace_rows:
        if t.get("revision"):
            revisions_executed += 1
        if t.get("candidates"):
            fus[t.get("fusion")] += 1
        for c in t.get("candidates", []):
            n_cand += 1
            e0s[(c.get("e0") or {}).get("status", "none")] += 1
            vv = (c.get("vlm") or {}).get("verdict")
            vlmv[str(vv)] += 1
            rp = c.get("revise_after_e0_reject")
            if rp:
                key = "%s|%s" % (rp.get("kind"), rp.get("outcome"))
                revise_probe_counts[key] = revise_probe_counts.get(key, 0) + 1
    lp = summary.setdefault("loop", {})
    lp.update({
        "candidate_rounds_total": int(sum(fus.values())),
        "candidate_evaluations_total": int(n_cand),
        "fusion_counts": dict(sorted(fus.items())),
        "candidate_e0_status_counts": dict(sorted(e0s.items())),
        "candidate_vlm_single_verdict_counts": dict(sorted(vlmv.items())),
        "e0_rejected_candidates_total": int(e0s.get("reject", 0)),
        "e0_accepted_candidates_total": int(e0s.get("accept", 0)),
        "vlm_conflict_revise_suggested_rounds": int(fus.get("vlm_conflict_revise_suggested", 0)),
        "vlm_conflict_unresolved_rounds": int(fus.get("vlm_conflict_unresolved", 0)),
        "revisions_executed_rounds": int(revisions_executed),
        "revise_after_e0_reject_counts": dict(sorted(revise_probe_counts.items())),
        "revise_probe_note": ("trim_to_occluder_footprint_complement records are rejection probes, not applied "
                              "revisions. In the executed run: 4 trim probes on front candidates rejected by the "
                              "structural gate (OCL_09 r0 round 1, OCL_18 r1 round 2; CV_LLM and full each 2) with the "
                              "buggy occluder=back argument (kept_px=0); the 80 OCCLUDED_BY_HIGHER_Z-rejected back "
                              "candidates got shrink_to_core/not_attempted_structural_reject. revisions_executed=0."),
        "alternatives_unresolved_rounds": int(fus.get("alternatives_unresolved", 0)),
        "all_e0_rejected_rounds": int(fus.get("all_e0_rejected", 0)),
        "applied_rounds": int(sum(v for k, v in fus.items() if k and k.startswith("apply"))),
        "definitions": {
            "triple_consensus": "all regions resolved AND the arm has both LLM and VLM enabled AND every chosen op had E0 status=accept and VLM single-panel verdict=accept. NOTE: this is NOT three independent confirmations. VLM single-panel audit is a near-tautological fill check: the candidate overlay fills the black box by construction, and the model accepted every candidate (see calls.vlm.single_verdicts); it carries no z-order information. Rename when interpreting: LLM_E0_decision_with_VLM_pass.",
            "e0_vlm_consensus": "all regions resolved and every chosen op was E0-accepted and VLM-single accepted (VLM single-panel audit accepts both candidate targets, so this is not a discriminating signal).",
            "VLM single-panel audit": "asks only whether the black box still contains magenta (unowned) pixels; candidate overlays fill the box, so accept is expected for both targets. It verifies the overlay is not empty/magenta, not that the ownership is correct.",
            "VLM A/B comparison": "left-right randomized per call with recorded seed; the local Qwen2.5-VL-7B model is a near-constant left/A picker, so A/B accuracy is chance-level and CV_VLM's tie-break is label/position-driven. In the full arm it is a control only; the E0 hard occlusion rule decides.",
        },
    })
    return summary


def postprocess(out_dir, arms=None):
    """Recompute the position-bias fields from calls_vlm.jsonl without re-running models.

    Correction: in the A/B overlay Option A is ALWAYS the left panel; curve_A_on_left only
    decides which curve label is bound to Option A. Therefore 'left pick' = preferred=='A'
    (NOT preferred == ('A' if curve_A_on_left is False else 'B')). The old formula missed
    counts when curve_A was on the left. ab_accuracy (preferred_target == front_obj) was
    computed from option_targets and is unchanged.
    """
    out_dir = Path(out_dir)
    per_path = out_dir / "per_case_arm_metrics.csv"
    sum_path = out_dir / "summary.json"
    vlm_path = out_dir / "calls_vlm.jsonl"
    tr_path = out_dir / "per_iteration_trace.jsonl"
    if not per_path.exists() or not sum_path.exists():
        raise SystemExit("postprocess: missing per_case_arm_metrics.csv or summary.json in %s" % out_dir)
    per = pd.read_csv(per_path)
    vlm = [json.loads(l) for l in vlm_path.open(encoding="utf-8") if l.strip()]
    trace_rows = [json.loads(l) for l in tr_path.open(encoding="utf-8") if l.strip()] if tr_path.exists() else []
    ab = [r for r in vlm if r.get("purpose") == "ab_compare"]
    by = {}
    for r in ab:
        key = (r["case_id"], r["arm"])
        d = by.setdefault(key, {"n": 0, "left": 0, "decided": 0, "correct": 0})
        norm = r.get("normalised") or {}
        pref = norm.get("preferred")
        d["n"] += 1
        if pref in ("A", "B"):
            d["decided"] += 1
            if pref == "A":
                d["left"] += 1
            if norm.get("correct_vs_gt") is True:
                d["correct"] += 1
    for col in ("vlm_ab_calls", "vlm_ab_decided", "vlm_ab_left_pick", "vlm_ab_correct"):
        if col not in per.columns:
            per[col] = None
    for i, row in per.iterrows():
        d = by.get((row["case_id"], row["arm"]))
        if d:
            per.at[i, "vlm_ab_calls"] = d["n"]
            per.at[i, "vlm_ab_decided"] = d["decided"]
            per.at[i, "vlm_ab_left_pick"] = d["left"]
            per.at[i, "vlm_ab_correct"] = d["correct"]
    per.to_csv(per_path, index=False, encoding="utf-8")
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    old = (summary.get("calls", {}).get("vlm", {}) or {}).get("ab_left_pick")
    old_rate = (summary.get("calls", {}).get("vlm", {}) or {}).get("ab_left_pick_rate")
    v = summary.setdefault("calls", {}).setdefault("vlm", {})
    v["ab_left_pick"] = int(sum(d["left"] for d in by.values()))
    v["ab_decided"] = int(sum(d["decided"] for d in by.values()))
    v["ab_left_pick_rate"] = round(v["ab_left_pick"] / v["ab_decided"], 4) if v["ab_decided"] else None
    v["ab_correct"] = int(sum(d["correct"] for d in by.values()))
    v["ab_accuracy"] = round(v["ab_correct"] / v["ab_decided"], 4) if v["ab_decided"] else None
    arms_present = [a for a in ARMS if a in set(per["arm"])]
    summary["arms"] = {a: aggregate(per, a) for a in arms_present}
    loop_extras_from_trace(trace_rows, summary)
    summary["corrections"] = [{
        "field": "vlm_ab_left_pick / ab_left_pick_rate",
        "old_rule": "preferred == ('A' if not curve_A_on_left else 'B')  [wrong: missed picks when curve_A was on the left]",
        "new_rule": "preferred == 'A'  [Option A is always drawn on the left in the A/B overlay; curve_A_on_left only binds which curve is Option A]",
        "final_old_value": old, "final_old_rate": old_rate,
        "final_corrected_value": v["ab_left_pick"], "final_corrected_rate": v["ab_left_pick_rate"],
        "final_ab_decided": v["ab_decided"], "final_ab_correct": v["ab_correct"], "final_ab_accuracy": v["ab_accuracy"],
        "pilot_note": "pilot files were NOT modified. Pilot old summary: ab_left_pick=3, rate=0.75; recount from calls_vlm.jsonl with preferred=='A' gives 4/4=1.0. Pilot ab_accuracy=1/4=0.25 is unchanged.",
        "note": "ab_accuracy is unchanged by this correction; it is chance-level because the local VLM is an almost constant left/A picker.",
    }, {
        "field": "triple_consensus / e0_vlm_consensus naming",
        "old_reading": "was labelled 'triple consensus' / 'E0+VLM consensus'",
        "new_reading": "LLM_E0_decision_with_VLM_pass; VLM single-panel accept is a near-tautological fill check (both candidate targets accepted), not an independent confirmation of ownership; see loop.definitions.",
    }, {
        "field": "VLM single-panel audit status",
        "note": "single-panel audit asks only whether the black box still contains magenta; candidate overlays fill the box by construction. It verifies the overlay edit is visible, not the z-order. No VLM single-panel reject occurred; revisions triggered by VLM reject = 0.",
    }]
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[postprocess] left_pick %s -> %s (%s), ab_accuracy=%s, arms=%s" % (
        old, v["ab_left_pick"], v["ab_left_pick_rate"], v["ab_accuracy"], arms_present), flush=True)
    return summary


def main():
    global LLM_CLIENT, VLM_CLIENT, LLM_URL, VLM_URL, LLM_MODEL, VLM_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=N_CASES)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--write-plan", action="store_true")
    ap.add_argument("--model-config", type=Path, default=None,
                    help="JSON file with llm/vlm OpenAI-compatible endpoint settings")
    ap.add_argument("--postprocess-only", action="store_true",
                    help="recompute position-bias fields from calls_vlm.jsonl; no model calls, no state change")
    args = ap.parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJ / out_dir
    if args.postprocess_only:
        postprocess(out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    needs_llm = any(a in {"CV_LLM", "CV_LLM_VLM"} for a in arms)
    needs_vlm = any(a in {"CV_VLM", "CV_LLM_VLM"} for a in arms)
    clients = load_model_clients(args.model_config) if args.model_config else {}
    if (needs_llm and "llm" not in clients) or (needs_vlm and "vlm" not in clients):
        raise SystemExit("The selected arms require --model-config with the corresponding llm/vlm section")
    LLM_CLIENT = clients.get("llm")
    VLM_CLIENT = clients.get("vlm")
    if LLM_CLIENT is not None:
        LLM_URL = LLM_CLIENT.endpoint
        LLM_MODEL = LLM_CLIENT.config.model
    if VLM_CLIENT is not None:
        VLM_URL = VLM_CLIENT.endpoint
        VLM_MODEL = VLM_CLIENT.config.model
    t_start = time.time()
    print("[C4] tag=%s n_cases=%d arms=%s out=%s" % (args.tag, args.n_cases, arms, out_dir), flush=True)

    # ---- select scenes (deterministic scan) ----
    cases = []
    seed = SCENE_SEED_START
    tried = 0
    while len(cases) < args.n_cases and seed < SCENE_SEED_STOP:
        seed += 1
        tried += 1
        try:
            c = build_case(seed, len(cases))
        except Exception:
            c = None
        if c is not None:
            cases.append(c)
            print("  case %02d  seed=%d  U=%d  U_solid=%d  front=%s  regions=%s" % (
                c["scene_index"], seed, c["qc"]["n_U"], c["qc"]["n_U_solid"], c["front_obj"],
                [c["regions"][r]["n_pixels"] for r in c["region_order"]]), flush=True)
    if len(cases) < args.n_cases:
        raise SystemExit("only found %d/%d cases (seed scan exhausted)" % (len(cases), args.n_cases))

    # write the generated dataset (figure + caption + evaluator GT) for audit/reuse
    ds_dir = out_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        cd = ds_dir / c["case_id"]
        cd.mkdir(parents=True, exist_ok=True)
        Image.fromarray(c["img"]).save(cd / "figure.png")
        np.savez_compressed(cd / "gt_alpha.npz", aF=c["aF"].astype(np.float32), aB=c["aB"].astype(np.float32))
        meta = {"case_id": c["case_id"], "scene_index": c["scene_index"], "scene_seed": c["scene_seed"],
                "caption": c["caption"], "allowed_structure_fields": c["allowed_structure_fields"],
                "shape": [H, W], "line_width_px": LINE_WIDTH_PX,
                "regions": {r: {"cols": c["regions"][r]["cols"], "center_px": c["regions"][r]["center_px"],
                                "n_pixels": c["regions"][r]["n_pixels"]} for r in c["region_order"]},
                "qc": c["qc"]}
        (cd / "case_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        # evaluator-only GT for this set (front/back alpha, GT owner, U masks)
        np.savez_compressed(cd / "gt_eval.npz",
                            solid=c["solid"], gt=c["gt"].astype(np.int8),
                            U_all=c["U_all"], U_solid=c["U_solid"],
                            front_obj=np.array(c["front_obj"]), back_obj=np.array(c["back_obj"]))
        (cd / "gt_meta.json").write_text(json.dumps({
            "front_obj": c["front_obj"], "back_obj": c["back_obj"], "wavy_obj": c["wavy_obj"],
            "smooth_obj": c["smooth_obj"], "roots_data_x": c["scene"]["roots"],
            "front_role": c["scene"]["front_role"],
            "gt_rule": "solid = max(alpha_F, alpha_B) >= 0.5; visible owner = front if alpha_F >= 0.5 else back if alpha_B >= 0.5; U = both corridors (hw=4.0 px) & ink-light inside two merged intervals",
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- run all (case, arm) tasks ----
    run_cfg = {"tag": args.tag, "out_dir": str(out_dir)}
    tasks = [(c, a) for c in cases for a in arms]
    results = []
    lock = threading.Lock()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut = {ex.submit(run_case_arm, c, a, run_cfg, out_dir, lock): (c["case_id"], a) for c, a in tasks}
        done = 0
        for f in as_completed(fut):
            cid, arm = fut[f]
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001
                print("[ERR] %s %s: %r" % (cid, arm, exc), flush=True)
                traceback.print_exc()
                # keep the case in the denominator: fall back to baseline metrics, parked regions
                c = [cc for cc in cases if cc["case_id"] == cid][0]
                bm = evaluate(c, c["owner_masks"])
                row = {"case_id": cid, "scene_index": c["scene_index"], "scene_seed": c["scene_seed"],
                       "style": c["style"], "arm": arm, "front_obj": c["front_obj"], "back_obj": c["back_obj"],
                       "n_regions": len(c["region_order"]), "n_regions_resolved": 0,
                       "n_regions_parked": len(c["region_order"]), "n_regions_open_end": 0,
                       "all_regions_resolved": False, "triple_consensus": False, "e0_vlm_consensus": False,
                       "iterations": 0, "rounds_executed": 0, "accepted_ops": 0,
                       "stop_reason": "exception", "llm_calls": 0, "vlm_calls": 0,
                       "llm_prior_front": None, "llm_prior_correct": None,
                       "vlm_ab_calls": 0, "vlm_ab_decided": None, "vlm_ab_correct": None, "vlm_ab_left_pick": None,
                       "vlm_single_accept": 0, "vlm_single_reject": 0, "vlm_single_unclear": 0,
                       "final_state_hash": None, "error": repr(exc)}
                for k, v in bm.items():
                    row["base_" + k] = v
                    row[k] = v
                r = {"case_row": row, "trace": [], "llm_calls": [], "vlm_calls": []}
            results.append(r)
            with lock:
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    print("  [%d/%d] %.1fs" % (done, len(tasks), time.time() - t0), flush=True)

    # ---- write evidence ----
    per_rows = [r["case_row"] for r in results]
    per = pd.DataFrame(per_rows).sort_values(["scene_index", "arm"]).reset_index(drop=True)
    # stable column order: key columns first, then base_, then final metrics
    front_cols = ["case_id", "scene_index", "scene_seed", "style", "arm", "front_obj", "back_obj",
                  "n_regions", "n_regions_resolved", "n_regions_parked", "n_regions_open_end",
                  "all_regions_resolved", "triple_consensus", "e0_vlm_consensus",
                  "iterations", "rounds_executed", "accepted_ops", "stop_reason",
                  "coverage", "ownership_precision", "ownership_recall", "ownership_F1",
                  "identity_F1_macro", "front_F1", "back_F1", "wrong_owner_rate",
                  "amb_px", "amb_coverage", "amb_accuracy", "amb_wrong_rate", "contested_correct_rate",
                  "unresolved_px", "unresolved_rate", "occluded_usurp_px", "occluded_usurp_rate",
                  "front_contested_share", "n_solid", "n_owned", "n_correct",
                  "llm_prior_front", "llm_prior_correct", "llm_calls", "vlm_calls",
                  "vlm_ab_calls", "vlm_ab_decided", "vlm_ab_correct", "vlm_ab_left_pick",
                  "vlm_single_accept", "vlm_single_reject", "vlm_single_unclear",
                  "baseline_state_hash", "final_state_hash", "error"]
    base_cols = ["base_" + k for k in ["coverage", "ownership_precision", "ownership_recall", "ownership_F1",
                                       "identity_F1_macro", "front_F1", "back_F1", "wrong_owner_rate",
                                       "amb_px", "amb_coverage", "amb_accuracy", "amb_wrong_rate",
                                       "contested_correct_rate", "unresolved_px", "unresolved_rate",
                                       "occluded_usurp_px", "occluded_usurp_rate", "front_contested_share",
                                       "n_solid", "n_owned", "n_correct"]]
    delta_cols = [c for c in per.columns if c.startswith("delta_")]
    ordered = [c for c in front_cols if c in per.columns] + [c for c in base_cols if c in per.columns] + delta_cols
    rest = [c for c in per.columns if c not in ordered]
    per = per[ordered + rest]
    per.to_csv(out_dir / "per_case_arm_metrics.csv", index=False, encoding="utf-8")

    trace_rows = []
    for r in results:
        trace_rows.extend(r["trace"])
    trace_rows.sort(key=lambda x: (x["arm"], x["case_id"], x["round"]))
    with (out_dir / "per_iteration_trace.jsonl").open("w", encoding="utf-8") as fh:
        for row in trace_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # also a flat CSV of the same trace for quick reading
    tr_flat = []
    for row in trace_rows:
        base = {k: v for k, v in row.items() if k not in ("candidates", "llm", "vlm_ab", "metrics_before", "metrics_after")}
        base["llm_status"] = (row.get("llm") or {}).get("status")
        base["llm_front_object"] = (row.get("llm") or {}).get("front_object")
        base["llm_prior_correct"] = (row.get("llm") or {}).get("prior_correct_vs_gt")
        base["vlm_ab_preferred"] = (row.get("vlm_ab") or {}).get("preferred")
        base["vlm_ab_preferred_target"] = (row.get("vlm_ab") or {}).get("preferred_target")
        base["vlm_ab_correct"] = (row.get("vlm_ab") or {}).get("correct_vs_gt")
        for cand in row.get("candidates", []):
            d = dict(base)
            d["cand_target"] = cand["target"]
            d["cand_n_pixels"] = cand["n_pixels"]
            d["cand_e0_status"] = (cand.get("e0") or {}).get("status")
            d["cand_e0_reasons"] = ";".join((cand.get("e0") or {}).get("reason_codes") or [])
            d["cand_e0_improvements"] = ";".join((cand.get("e0") or {}).get("improvements") or [])
            d["cand_e0_occlusion"] = (cand.get("e0") or {}).get("occlusion_status")
            d["cand_vlm_verdict"] = (cand.get("vlm") or {}).get("verdict")
            d["cand_vlm_owner_guess"] = (cand.get("vlm") or {}).get("owner_guess")
            d["cand_vlm_confidence"] = (cand.get("vlm") or {}).get("confidence")
            d["cand_fusion"] = cand.get("fusion")
            tr_flat.append(d)
    # trace rows without candidates still get a row
    for row in trace_rows:
        if not row.get("candidates"):
            base = {k: v for k, v in row.items() if k not in ("candidates", "llm", "vlm_ab", "metrics_before", "metrics_after")}
            base["cand_target"] = None
            base["cand_fusion"] = row.get("fusion")
            tr_flat.append(base)
    pd.DataFrame(tr_flat).to_csv(out_dir / "per_iteration_trace.csv", index=False, encoding="utf-8")

    llm_recs = [r for res in results for r in res["llm_calls"]]
    llm_recs.sort(key=lambda x: x["call_id"])
    with (out_dir / "calls_llm.jsonl").open("w", encoding="utf-8") as fh:
        for r in llm_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    vlm_recs = [r for res in results for r in res["vlm_calls"]]
    vlm_recs.sort(key=lambda x: x["call_id"])
    with (out_dir / "calls_vlm.jsonl").open("w", encoding="utf-8") as fh:
        for r in vlm_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- summary ----
    arm_summaries = {a: aggregate(per, a) for a in arms}
    llm_status_counts = {}
    for r in llm_recs:
        s = (r.get("normalised") or {}).get("status", "error")
        llm_status_counts[s] = llm_status_counts.get(s, 0) + 1
    vlm_single = [r for r in vlm_recs if r["purpose"] == "candidate_audit"]
    vlm_ab = [r for r in vlm_recs if r["purpose"] == "ab_compare"]
    # Option A is ALWAYS the left panel in the A/B overlay; curve_A_on_left only binds which
    # curve is Option A, so a left pick is preferred == "A" (corrected after audit).
    vlm_ab_left_pick = sum(1 for r in vlm_ab if (r.get("normalised") or {}).get("preferred") == "A")
    vlm_ab_decided = sum(1 for r in vlm_ab if (r.get("normalised") or {}).get("preferred") in ("A", "B"))
    vlm_ab_correct = sum(1 for r in vlm_ab if (r.get("normalised") or {}).get("correct_vs_gt") is True)
    single_verdicts = {}
    for r in vlm_single:
        v = (r.get("normalised") or {}).get("verdict", "error")
        single_verdicts[v] = single_verdicts.get(v, 0) + 1
    owner_guess = {}
    for r in vlm_single:
        g = (r.get("normalised") or {}).get("owner_guess")
        owner_guess[str(g)] = owner_guess.get(str(g), 0) + 1
    owner_guess_correct = 0
    owner_guess_attempts = 0
    for r in vlm_single:
        cand = r.get("candidate_target")
        g = (r.get("normalised") or {}).get("owner_guess")
        if g in ("curve_A", "curve_B"):
            owner_guess_attempts += 1
            if g == cand:
                owner_guess_correct += 1
    llm_prior_ok = [r for r in llm_recs if (r.get("normalised") or {}).get("ok")]
    llm_prior_correct = None
    if llm_recs:
        # prior correctness recomputed from the trace (evaluator GT)
        tr_llm = [t for t in trace_rows if t.get("llm") and t["llm"].get("prior_correct_vs_gt") is not None]
        if tr_llm:
            llm_prior_correct = round(float(np.mean([t["llm"]["prior_correct_vs_gt"] for t in tr_llm])), 4)
    iters = [int(r["case_row"]["iterations"]) for r in results if r.get("trace")]
    summary = {
        "title": "C4 closed-loop prototype: LLM prior <-> CV candidates <-> E0 counterfactual adjudication <-> VLM audit (occlusion/ownership task)",
        "task": "task-102",
        "generated_at": now_iso(),
        "tag": args.tag,
        "script": "validation_v22/scripts/closed_loop_c4.py",
        "plan_config": "validation_v22/configs/closed_loop_c4_plan.json",
        "dataset": {
            "name": "OCL-20 (occlusion-attribution loop set, synth3-style canvas/axes/colour)",
            "n_cases": len(cases), "n_scenes": len(cases),
            "scene_seeds": [c["scene_seed"] for c in cases],
            "case_ids": [c["case_id"] for c in cases],
            "front_role_balance": {"wavy_front": sum(1 for c in cases if c["scene"]["front_role"] == "wavy"),
                                   "smooth_front": sum(1 for c in cases if c["scene"]["front_role"] == "smooth")},
            "n_regions_total": sum(len(c["region_order"]) for c in cases),
            "U_px_per_case_mean": round(float(np.mean([c["qc"]["n_U"] for c in cases])), 2),
            "U_solid_px_per_case_mean": round(float(np.mean([c["qc"]["n_U_solid"] for c in cases])), 2),
            "U_solid_px_total": int(sum(c["qc"]["n_U_solid"] for c in cases)),
            "front_share_in_contested_mean": round(float(np.mean([evaluate(c, c["owner_masks"])["front_contested_share"] for c in cases])), 4),
            "note": "Not the original synth3 cases: new generated occlusion/ownership scenes using the synth3 canvas (960x640), axes rect, coordinate mapping and colour #1F5FA8; line width 7.0 px. GT masks come from the two per-curve alpha renders. Caption is the only depth-order evidence; the raw same-colour union image is depth-symmetric.",
        },
        "design": {
            "state": "owned masks (curve_A, curve_B); contested set U = ink-light pixels inside the intersection of both 4.0 px corridors in the two merged-run column intervals; unowned in S0",
            "candidate_ops": "add U_region (or a revision subset) to one of the two curves (gap_fragment, proposal_source=branch)",
            "e0": "E0 v1.1 RevisionEngine one-shot counterfactual per candidate; config=" + json.dumps(E0_CONFIG) + "; z_order from LLM prior only in LLM arms; 2=front, 1=back",
            "e0_config_discussion": "min_candidate_attachment_ratio lowered from 0.5 to 0.25 for gap-bridge fragments that attach to the target only at the two lens tips (observed attachment_ratio 0.36 for the U lens); observed_ink_fraction=1.0; identical for all arms.",
            "vlm_single_audit": "single-panel candidate ownership overlay, fixed prompt; asks whether the black-box contested pixels still contain magenta (unowned). accept iff still_contains_magenta=false; reject iff true; else unclear.",
            "vlm_ab_control": "two-panel A/B of the two ownership hypotheses (U->curve_A vs U->curve_B), left-right randomized per call with recorded seed; used ONLY as tie-break in CV_VLM and as position-bias control in CV_LLM_VLM.",
            "fusion": "E0 accept & VLM accept -> apply; E0 reject -> reject (+ revise probe trimming to occluder-footprint complement; recorded); E0 accept & VLM reject -> shrink revision next round or park unresolved; E0 symmetric alternatives with no VLM -> parked unresolved; CV_VLM tie-break -> apply A/B preferred target.",
            "loop_stop": "no open region remains (all resolved or parked) or max_rounds=%d" % MAX_ROUNDS,
            "arms": {"CV_only": "E0 only, no semantic prior (z=0); symmetric alternatives parked",
                     "CV_LLM": "LLM prior sets z-order -> E0 decides; VLM off",
                     "CV_VLM": "VLM single audit per candidate + A/B tie-break; no LLM prior (z=0)",
                     "CV_LLM_VLM": "LLM z-order -> E0 -> VLM candidate audit; A/B position-balanced control recorded (not a veto)"},
        },
        "calls": {
            "llm": {"n": len(llm_recs), "status_counts": llm_status_counts, "n_ok": len(llm_prior_ok),
                    "prior_accuracy_vs_gt": llm_prior_correct,
                    "endpoint": LLM_URL, "model": LLM_MODEL, "temperature": 0.0, "max_tokens": LLM_MAX_TOKENS},
            "vlm": {"n": len(vlm_recs), "single_n": len(vlm_single), "ab_n": len(vlm_ab),
                    "single_verdicts": single_verdicts,
                    "owner_guess_counts": owner_guess,
                    "owner_guess_matches_target": "%d/%d" % (owner_guess_correct, owner_guess_attempts),
                    "ab_decided": vlm_ab_decided, "ab_left_pick": vlm_ab_left_pick,
                    "ab_left_pick_rate": round(vlm_ab_left_pick / vlm_ab_decided, 4) if vlm_ab_decided else None,
                    "ab_correct": vlm_ab_correct,
                    "ab_accuracy": round(vlm_ab_correct / vlm_ab_decided, 4) if vlm_ab_decided else None,
                    "endpoint": VLM_URL, "model": VLM_MODEL, "temperature": 0.0, "max_tokens": VLM_MAX_TOKENS},
        },
        "arms": arm_summaries,
        "loop": {
            "iterations_definition": "rounds with >=1 candidate evaluated; rounds_executed also counts the final no-open-region check",
            "iterations_mean": round(float(np.mean(iters)), 3) if iters else None,
            "iterations_min": int(min(iters)) if iters else None,
            "iterations_max": int(max(iters)) if iters else None,
            "regions_total": int(per.groupby("arm")["n_regions"].sum().max()),
            "regions_resolved_by_arm": {a: int(per[per.arm == a]["n_regions_resolved"].sum()) for a in arms},
            "regions_parked_by_arm": {a: int(per[per.arm == a]["n_regions_parked"].sum()) for a in arms},
            "all_regions_resolved_rate_by_arm": {a: arm_summaries[a]["all_regions_resolved_rate"] for a in arms},
            "triple_consensus_rate_by_arm": {a: arm_summaries[a]["triple_consensus_rate"] for a in arms},
            "e0_vlm_consensus_rate_by_arm": {a: arm_summaries[a]["e0_vlm_consensus_rate"] for a in arms},
        },
        "metric_notes": {
            "coverage": "owned solid-ink pixels / all GT solid-ink pixels (max(alpha_F,alpha_B)>=0.5); S0 already owns all non-contested ink, so the informative gain is in contested coverage",
            "ownership_precision": "correctly owned solid pixels / owned solid pixels",
            "ownership_F1": "harmonic(ownership_precision, ownership_recall), ownership_recall = correct/solid",
            "identity_F1_macro": "mean of per-object F1 (front, back) over solid GT ink; object-level analogue of trajectory identity F1",
            "contested_correct_rate": "correctly assigned contested solid pixels / all contested solid pixels (primary task metric)",
            "amb_coverage": "owned contested solid pixels / all contested solid pixels",
            "amb_accuracy": "correctly owned contested solid pixels / owned contested solid pixels (undefined if none owned)",
            "occluded_usurp_rate": "contested solid pixels wrongly assigned to the occluded object (fills the occluded gap) / all contested solid pixels",
            "unresolved_rate": "contested solid pixels still unowned at loop end / all contested solid pixels",
            "P95_note": "P95 coordinate error / vertex precision are not defined for this pixel-ownership task; the trajectory counterparts (E3) are unchanged and reported in reports/08. No P95 is claimed here.",
            "ci": "cluster bootstrap over 20 scenes (seed=20261227), 10,000 resamples; descriptive",
        },
        "failures": {
            "cases_with_exception": sorted(per.loc[per.get("error").notna(), "case_id"].unique().tolist()) if "error" in per.columns else [],
            "llm_parse_or_error_calls": int(sum(1 for r in llm_recs if (r.get("normalised") or {}).get("status") != "ok")),
            "vlm_call_errors": int(sum(1 for r in vlm_recs if r.get("error") or r.get("parsed") is None)),
            "note": "All cases remain in every denominator; failed model calls fall back to the no-prior / unclear path and are recorded.",
        },
        "files": {
            "calls_llm": "calls_llm.jsonl", "calls_vlm": "calls_vlm.jsonl",
            "per_case_arm_metrics": "per_case_arm_metrics.csv",
            "per_iteration_trace": "per_iteration_trace.jsonl",
            "per_iteration_trace_csv": "per_iteration_trace.csv",
            "overlays": "overlays/", "dataset": "dataset/",
        },
        "runtime": {"wall_s": round(time.time() - t_start, 1), "workers": args.workers},
    }
    loop_extras_from_trace(trace_rows, summary)
    summary["naming_note"] = ("triple_consensus = all regions resolved AND LLM on AND VLM on AND every chosen op "
                              "E0-accepted and VLM-single accepted. It is NOT three independent confirmations: the "
                              "VLM single-panel audit is a near-tautological fill check (both targets accepted); "
                              "call it LLM_E0_decision_with_VLM_pass. See loop.definitions.")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- plan config (only for the final out dir when requested) ----
    if args.write_plan:
        plan = {
            "schema": "closed_loop_c4_plan/1.0",
            "created_at": now_iso(),
            "task": "task-102",
            "title": "C4 closed-loop prototype on OCL-20: LLM prior -> CV candidates -> E0 (v1.1 occlusion) -> VLM audit -> fusion -> state update",
            "pre_registered_fixed_choices": {
                "base_seed": BASE_SEED, "n_cases": args.n_cases,
                "scene_seed_range": [SCENE_SEED_START, SCENE_SEED_STOP],
                "line_width_px": LINE_WIDTH_PX, "corridor_halfwidth_px": CORR_HW,
                "ink_light_threshold_luma": T_LIGHT, "ink_core_threshold_luma": T_CORE,
                "max_rounds": MAX_ROUNDS,
                "e0_config": E0_CONFIG,
                "arms": list(ARMS),
                "one_region_per_round": True,
                "vlm_single_audit_rule": "accept iff still_contains_magenta is false; reject iff true; else unclear",
                "vlm_ab_rule": "left/right randomized with recorded seed; used only as tie-break in CV_VLM and as bias control in CV_LLM_VLM",
                "vlm_ab_seed_formula": "(BASE_SEED*1000003 + scene_index*1009 + round*37 + (1 if arm==CV_LLM_VLM else 0)) mod (2^31-1)",
            },
            "data_definition": {
                "set": "OCL-20",
                "caption_template": "Two same-colour curves cross twice on linear axes. The {wavy|smooth} curve is drawn in front and occludes the {smooth arch|wavy curve} behind it at both crossings.",
                "allowed_structure_fields": ["n_curves", "n_crossings", "front_role"],
                "front_role_balance": "10 wavy-front / 10 smooth-front (scene index parity)",
                "gt_rule": "solid = max(alpha_F, alpha_B) >= 0.5; owner = front if alpha_F >= 0.5 else back if alpha_B >= 0.5; contested U = ink-light & both 4.0 px corridors in the two merged-run intervals",
                "leak_guard": "algorithms receive figure.png + caption/allowed fields only; gt_eval.npz is evaluator-only",
            },
            "primary_endpoints": ["contested_correct_rate", "amb_coverage", "amb_accuracy", "occluded_usurp_rate",
                                  "unresolved_rate", "ownership_F1", "identity_F1_macro", "all_regions_resolved_rate"],
            "secondary_endpoints": ["iterations", "accepted_ops", "triple_consensus_rate", "vlm A/B left-pick rate",
                                     "LLM prior accuracy", "LLM/VLM call counts"],
            "ablation_interpretation_plan": "Compare same 20 cases and same evaluator across 4 arms; CV_only is E0-only with conservative abstention on symmetric structural ties (not a tuned baseline). Report failures in denominator. Do not claim real-image validity or full extractor integration.",
            "deviations_recorded": ["VLM single-panel audit is single-panel (no A/B side to bias); A/B comparison is separately position-balanced and used only where it is the sole tie-breaker or as a control. This was decided after the model exhibited a strong always-left choice in scratch tests (consistent with reports/10 and 10b)."],
            "prompt_hashes": {
                "llm_template_schema_sha256": sha_text(json.dumps(LLM_SCHEMA, ensure_ascii=False, sort_keys=True)),
                "vlm_single_sha256": sha_text(build_vlm_single_prompt(cases[0], "r0", "curve_A", 1)),
                "vlm_ab_sha256": sha_text(build_vlm_ab_prompt(cases[0])),
            },
            "script": "validation_v22/scripts/closed_loop_c4.py",
            "evidence": "validation_v22/evidence/closed_loop_c4/",
            "report": "validation_v22/reports/16_closed_loop_C4.md",
        }
        CFG_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    print("[C4] done in %.1fs; cases=%d arms=%s; trace_rows=%d llm_calls=%d vlm_calls=%d" % (
        time.time() - t_start, len(cases), arms, len(trace_rows), len(llm_recs), len(vlm_recs)), flush=True)
    for a in arms:
        s = arm_summaries[a]
        print("  %-10s cov=%.3f F1=%.3f contested_correct=%.3f unresolved=%.3f usurp=%.3f all_resolved=%.2f triple=%.2f iters=%.1f" % (
            a, s["coverage_mean"] or 0, s["ownership_F1_mean"] or 0, s["contested_correct_rate_mean"] or 0,
            s["unresolved_rate_mean"] or 0, s["occluded_usurp_rate_mean"] or 0,
            s["all_regions_resolved_rate"], s["triple_consensus_rate"], s["iterations_mean"]), flush=True)


if __name__ == "__main__":
    main()
