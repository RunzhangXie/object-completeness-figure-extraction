#!/usr/bin/env python
"""validate_synth3.py -- automated acceptance validation of the synth3 dataset.

Checks (see reports/03_synth3_dataset_validation.md):
  * layout / 7 required files / counts / 6 doses x (8|24) scenes x 3 styles
  * seed pools, uniqueness, scenario sharing, exact task assignment
  * manifest <-> figure SHA256 / PNG readability / scalar consistency
  * split csvs, split_lock, config copy, README schema, build_meta, synth2 untouched
  * GT arrays: shapes, finite, bounds, affine round trip, JSON<->NPZ, readback vs figure
  * case_meta.json strict whitelist / leak scan
  * E1: shared Z across doses & styles, exact noise model, actual sigma vs nominal,
        sigma=0 no-noise, evaluable/column GT rules
  * E2: gap plan fixed & growing, f=0 no removal, legend invariant, only target ink
        changes, actual missing vs nominal, flank residual, center removal, companion ink
  * E3: branch count == dose, shared interval, apex, separability, prefix invariance,
        only m changes, caption object count
  * reproducibility: re-render sampled/all cases and compare all 7 files byte-for-byte

Outputs:
  validation_v22/evidence/synth3/validation_summary.json
  validation_v22/evidence/synth3/dose_quality_E1_noise.csv
  validation_v22/evidence/synth3/dose_quality_E2_missing.csv
  validation_v22/evidence/synth3/dose_quality_E3_branches.csv
  validation_v22/evidence/synth3/dose_quality_summary.csv
  validation_v22/evidence/synth3/reproducibility_checks.csv

Exit code 0 iff overall_status == PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label, gaussian_filter, binary_dilation
from scipy.spatial import cKDTree

EXP_ORDER = ["E1_localization", "E2_residual", "E3_discrete"]
SPLIT_ORDER = ["pilot", "final"]
REQUIRED_FILES = [
    "figure.png", "gt.json", "gt.npz", "case_meta.json",
    "scenario.json", "spec.json", "render_info.json",
]
STYLES = ["clean", "serif_inward", "grayscale_scan"]
GT_SCHEMA = "synth3.gt/1.0"
SCENARIO_SCHEMA = "synth3.scenario/1.0"
SPEC_SCHEMA = "synth3.spec/1.0"
RENDER_SCHEMA = "synth3.render_info/1.0"
VALIDATION_SCHEMA = "synth3.validation/1.0"

E1_KEYS = {
    "centerline_data", "centerline_px", "slope_data", "slope_px",
    "evaluable_mask", "exclude_endpoint", "exclude_steep",
    "column_eval_x_px", "column_eval_y_px", "column_eval_x_data", "column_eval_y_data",
    "column_eval_slope_px", "column_eval_mask", "target_alpha",
}
E2_KEYS = {
    "target_full_data", "target_full_px", "target_visible_data", "target_visible_px",
    "target_visible_mask", "missing_vertex_indices", "companion_full_data", "companion_full_px",
    "target_col_x_px", "target_col_y_px", "target_col_visible", "target_col_eval_mask",
    "target_col_slope_px", "target_alpha_full", "target_alpha_visible", "removal_alpha", "gap_mask",
}
E3_KEYS = {
    "branch_centerlines_data", "branch_centerlines_px", "branch_visible", "branch_ink_support",
    "branch_endpoints_data", "branch_endpoints_px", "branch_slot", "apex_data", "apex_px",
    "shared_interval_px", "shared_interval_x_data", "merged_visible_x_end_data",
    "merged_visible_x_end_px", "branch_length_px", "target_alpha",
}
META_KEYS = {
    "case_id", "experiment", "task", "split", "style", "dose_name", "dose_value",
    "image", "caption", "allowed_structure_fields", "structure_prior",
}
META_IMAGE_KEYS = {"file", "width", "height", "dpi"}
TASK_BY_EXP = {
    "E1_localization": "localization",
    "E2_residual": "residual_repair",
    "E3_discrete": "discrete_structure",
}
E1_DOSES = [("sigma_0", 0.0), ("sigma_1", 1.0), ("sigma_2", 2.0), ("sigma_4", 4.0), ("sigma_6", 6.0), ("sigma_9", 9.0)]
E2_DOSES = [("missing_000", 0.0), ("missing_005", 0.05), ("missing_010", 0.10),
            ("missing_020", 0.20), ("missing_030", 0.30), ("missing_040", 0.40)]
E3_DOSES = [("branches_2", 2), ("branches_3", 3), ("branches_4", 4),
            ("branches_5", 5), ("branches_6", 6), ("branches_8", 8)]
MISSING_VERTEX_EXPECT = {"missing_000": 0, "missing_005": 8, "missing_010": 16,
                         "missing_020": 32, "missing_030": 48, "missing_040": 64}
GAP_COUNT_EXPECT = {"missing_000": 0, "missing_005": 1, "missing_010": 2,
                    "missing_020": 2, "missing_030": 3, "missing_040": 4}


# --------------------------------------------------------------------------- #
# utilities
# --------------------------------------------------------------------------- #
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_builder(root: Path):
    path = root / "validation_v22" / "scripts" / "build_synth3.py"
    spec = importlib.util.spec_from_file_location("synth3_build_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def luma_of(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float64)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def bg_mask_for_noise(base_img: np.ndarray) -> np.ndarray:
    """Same background mask definition as build_synth3.py (E1 noise sd measurement)."""
    f = base_img.astype(np.float64)
    R, G, B = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    l = 0.299 * R + 0.587 * G + 0.114 * B
    spread = np.maximum.reduce([R, G, B]) - np.minimum.reduce([R, G, B])
    return (l >= 220.0) & (l <= 242.0) & (spread <= 6.0)


def json_finite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, int) or isinstance(obj, bool) or obj is None or isinstance(obj, str):
        pass
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if len(bad) > 12:
                break
            bad.extend(json_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if len(bad) > 12:
                break
            bad.extend(json_finite(v, f"{path}.{k}"))
    return bad


def dense_polyline(px: np.ndarray, n: int = 3000) -> np.ndarray:
    d = np.hypot(np.diff(px[:, 0]), np.diff(px[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 0:
        return px.copy()
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, px[:, 0]), np.interp(t, s, px[:, 1])], axis=1)


def in_bounds_px(px: np.ndarray, W: int = 960, H: int = 640, pad: float = 0.0) -> bool:
    px = np.asarray(px, dtype=np.float64)
    return bool(np.all(px[:, 0] >= -pad) and np.all(px[:, 0] <= W - 1 + pad)
                and np.all(px[:, 1] >= -pad) and np.all(px[:, 1] <= H - 1 + pad))


def aff_from_gt(coord: dict) -> dict:
    d = coord["data_to_px"]
    return {
        "x_scale": float(d["x_scale"]), "x_offset": float(d["x_offset"]),
        "y_scale": float(d["y_scale"]), "y_offset": float(d["y_offset"]),
    }


def to_px(aff: dict, data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    return np.stack([aff["x_offset"] + aff["x_scale"] * data[:, 0],
                     aff["y_offset"] + aff["y_scale"] * data[:, 1]], axis=1)


class Reporter:
    def __init__(self):
        self.titles: dict[str, str] = {}
        self.reqs: dict[str, str] = {}
        self.fails: dict[str, dict] = {}
        self.order: list[str] = []

    def define(self, cid: str, title: str, requirement: str = ""):
        if cid not in self.titles:
            self.order.append(cid)
        self.titles[cid] = title
        self.reqs[cid] = requirement

    def fail(self, cid: str, msg: str):
        d = self.fails.setdefault(cid, {"n": 0, "examples": []})
        d["n"] += 1
        if len(d["examples"]) < 25:
            d["examples"].append(str(msg)[:500])

    def check(self, cid: str, cond: Any, msg: str) -> bool:
        ok = bool(cond)
        if not ok:
            self.fail(cid, msg)
        return ok

    def n_fail(self, cid: str) -> int:
        return int(self.fails.get(cid, {}).get("n", 0))

    def status(self, cid: str) -> str:
        return "PASS" if self.n_fail(cid) == 0 else "FAIL"

    def summary(self) -> dict:
        items = []
        for cid in self.order:
            f = self.fails.get(cid, {"n": 0, "examples": []})
            items.append({
                "id": cid,
                "title": self.titles[cid],
                "requirement": self.reqs[cid],
                "status": "PASS" if f["n"] == 0 else "FAIL",
                "n_failures": int(f["n"]),
                "examples": f["examples"],
            })
        return {
            "overall_status": "PASS" if all(i["status"] == "PASS" for i in items) else "FAIL",
            "n_checks": len(items),
            "n_pass": sum(1 for i in items if i["status"] == "PASS"),
            "n_fail": sum(1 for i in items if i["status"] == "FAIL"),
            "checks": items,
        }


def define_checks(rep: Reporter):
    rep.define("G01_layout_files", "目录结构、每 case 7 个文件齐全且无多余",
                "cases/<split>/<exp>/<dose>/<style>/<case_id>/ 恰好含 7 个必需文件；manifest.path 与磁盘一致")
    rep.define("G02_counts_dose_grid", "规模与剂量网格",
                "pilot=432, final=1296；每实验 6 档；final 每档 24 scene×3 style；pilot 每档 8 scene×3 style")
    rep.define("G03_seeds_assignment", "seed 唯一性、范围、场景共享与赋值规则",
                "pilot case 900000–909999/scenario 910000–919999；final case 920000–929999/scenario 930000–939999；唯一；同场景 18 case 共用 scenario_seed；与 enumerator 完全一致")
    rep.define("G04_figure_sha_png", "图 SHA256 / PNG 可读性 / 尺寸 DPI",
                "figure.png SHA256 与 manifest 一致；可解码、RGB、960×640、dpi=100、PNG Software 含 case_id/case_seed；SHA 无重复")
    rep.define("G05_manifest_consistency", "manifest 列与 GT/render_info 标量一致",
                "manifest 列集合固定；sha/bytes/dims/seeds/dose/实验特有列与 gt/render_info 一致；dose 值在配置网格中")
    rep.define("G06_splits_lock_config", "split CSV、split_lock、config 副本哈希一致",
                "pilot/final CSV = manifest 子集；split_lock 的计数/seed/哈希与文件一致；config 副本字节相同")
    rep.define("G07_readme_build_meta", "README schema、build_meta 与 synth2 只读",
                "README 存在且含关键 schema 字段；build_meta 的 generator/config/synth2 哈希一致")
    rep.define("C01_gt_schema_bounds", "GT 数组形状、有限性、边界与坐标映射",
                "npz 键集合/形状/dtype 正确；全部有限；px 在画布内；data 在轴范围；px==affine(data)；JSON 无 NaN/Inf")
    rep.define("C02_gt_cross_consistency", "GT JSON↔NPZ、派生计数与 manifest 一致",
                "JSON 坐标与 npz 逐元素一致；mask/计数/gap 定义与 npz 自洽；manifest n_gt_pts/n_curves_gt/实验列正确")
    rep.define("C03_gt_render_readback", "GT 回读：figure 中目标墨迹与 GT 一致",
                "GT 中心线处目标 alpha≥128（≥99.9%）；目标 alpha 像素到中心线 ≤2.8px；线宽≈3.0px；中心线亮度<130；中心线采样像素墨迹暗")
    rep.define("C04_case_meta_no_leak", "case_meta.json 仅允许输入、无 GT 泄漏",
                "键白名单；caption/structure_prior 与 E3 计数一致；递归无 mask/visible/occluded/GT/centerline 等泄漏字段或引用")
    rep.define("C05_image_readability", "图像最小尺寸、有效分辨率与可读性",
                "960×640 RGB、dpi=100、PNG 8KB–1.2MB；目标墨迹像素≥1000；暗像素比例 0.008–0.06；背景亮度 225–240；对比度；image_stats 与重算一致")
    rep.define("C06_spec_render_info", "spec.json / render_info.json 完整与一致",
                "schema/版本/seed/剂量/线宽/画布/source+config SHA/scenario SHA 与 config、git 文件、manifest 一致；必含字段齐全")
    rep.define("E1A_scenario_invariance", "E1 同场景 GT/几何/噪声场跨剂量与 style 不变",
                "18 个 case 的 centerline/evaluable/column GT/target_alpha 逐元素相同；scenario.json 字节相同；Z sha 相同")
    rep.define("E1B_noise_dose", "E1 噪声剂量实现（共享 Z、精确预测、实际 sd、裁切、σ=0）",
                "img(σ)==rint(clip(base+σZ)) 逐像素成立；实际 bg sd 与名义偏差≤max(0.25,6%)；跨剂量/跨 style 残差高相关；σ=0 无噪声")
    rep.define("E1C_evaluable_columns", "E1 可评点/列规则与最低数量",
                "exclude=首尾 6 顶点+斜率>2.0；列 GT 规则与 mask 一致；n_eval≥100、n_col_eval≥300；列 y 与中心线插值一致")
    rep.define("E2A_scenario_invariance_gaps", "E2 场景固定：full/伴随/alpha/缺口计划不变；图例不变；仅目标墨迹变化",
                "18 case 的 target full/companion/alpha_full/列 GT 相同；缺口锚点固定且嵌套增长；f=0 无移除；legend 不随剂量变；变化像素列⊆缺口带±4px")
    rep.define("E2B_missing_dose", "E2 缺失剂量实现：实际列/顶点/墨量缺失、缺口数、单调性",
                "actual columns ≈ nominal (|Δ|≤0.02)；vertices |Δ|≤0.01；gap_count 0,1,2,2,3,4；M=0,8,16,32,48,64；actual ink 单调且=1−Σalpha_vis/Σalpha_full")
    rep.define("E2C_gap_residual_readback", "E2 缺口几何：中心移除、可见顶点保留、gap_mask、flank residual、伴随/图例回读",
                "missing 顶点中心 alpha_visible≤5 且 full≥128；visible 顶点 full=visible≥128；gap_mask=(removal≥128)&(full≥16)；flank 保留比例 0.10–0.60；伴随中心墨迹暗")
    rep.define("E3A_scenario_invariance_prefix", "E3 同场景仅 m 变：scenario 相同、分支前缀嵌套、style 间 GT 相同",
                "18 case scenario.json 字节相同；m 增大时前 m 支/apex/共享区间/端点逐点不变；同 (scene,dose) 三 style 的 GT/target_alpha 相同")
    rep.define("E3B_branch_separability", "E3 分支数剂量实现与端点可分辨性",
                "branch_count==dose m==n_branches_gt；端点两两最小距≥15px；右端连通域数==m；branch_slot=0..m−1；分支墨迹支持≥0.99")
    rep.define("E3C_shared_interval_ink_caption", "E3 共享 apex/共享区间/可见合并区间/墨迹回读/caption 计数",
                "每支首点==apex_px、末点==endpoint_px；shared_interval 内所有分支 y==y_apex；merged 区间重算一致；GT 回读一致；caption_claims.branch_count==m 且与 case_meta/caption 一致")
    rep.define("R01_reproducibility", "生成器可重复：同 case 重生成全部 7 文件哈希一致",
                "按 manifest 的 case_seed/scenario_seed 重渲染，figure SHA 与 7 文件字节全部一致")
    rep.define("X01_uniqueness_misc", "图哈希唯一性、dataset 文件统计与其他",
                "1728 张图 SHA 无重复；文件大小统计合理；总大小记录")


# --------------------------------------------------------------------------- #
# static per-case validation
# --------------------------------------------------------------------------- #
def ink_readback(alpha: np.ndarray, centerlines: list[np.ndarray], aff: dict) -> dict:
    W, H = 960, 640
    center_alpha = []
    interior_parts = []
    for px in centerlines:
        c = np.clip(np.rint(px[:, 0]).astype(int), 0, W - 1)
        r = np.clip(np.rint(px[:, 1]).astype(int), 0, H - 1)
        ca = alpha[r, c].astype(np.float64)
        center_alpha.append(ca)
        if len(ca) > 2:
            interior_parts.append(ca[1:-1])
    ca = np.concatenate(center_alpha)
    ci = np.concatenate(interior_parts) if interior_parts else ca
    ys, xs = np.where(alpha >= 16)
    poly = np.concatenate([dense_polyline(p, 3000 if len(p) < 400 else 2000) for p in centerlines], axis=0)
    dist_max = float("nan")
    if len(xs):
        d, _ = cKDTree(poly).query(np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1))
        dist_max = float(d.max())
    return {
        "center_min": float(ca.min()) if len(ca) else 0.0,
        "center_median": float(np.median(ca)) if len(ca) else 0.0,
        "center_frac_ge128": float(np.mean(ca >= 128)) if len(ca) else 0.0,
        "center_frac_ge64": float(np.mean(ca >= 64)) if len(ca) else 0.0,
        "center_frac_ge200": float(np.mean(ca >= 200)) if len(ca) else 0.0,
        "center_min_interior": float(ci.min()) if len(ci) else 0.0,
        "center_frac_ge128_interior": float(np.mean(ci >= 128)) if len(ci) else 0.0,
        "ink_dist_max": dist_max,
        "ink_px_ge128": int((alpha >= 128).sum()),
        "ink_px_ge16": int(len(xs)),
    }


def measure_lw_near_horizontal(alpha: np.ndarray, px: np.ndarray, slope_max: float = 0.35) -> float:
    slope = np.abs(np.gradient(px[:, 1]) / np.gradient(px[:, 0]))
    horiz = slope < slope_max
    cols = np.unique(np.clip(np.rint(px[horiz, 0]).astype(int), 0, 959))
    vals = []
    for c in cols:
        col = alpha[:, c].astype(np.float64)
        if col.max() > 0:
            vals.append(col.sum() / col.max())
    return float(np.median(vals)) if vals else float("nan")


def check_case_meta(row: dict, cm: dict, rep: Reporter, cfg: dict) -> None:
    cid = "C04_case_meta_no_leak"
    exp = row["experiment"]
    rep.check(cid, set(cm.keys()) == META_KEYS, f"{row['case_id']}: case_meta keys={sorted(cm.keys())}")
    rep.check(cid, isinstance(cm.get("image"), dict) and set(cm["image"].keys()) == META_IMAGE_KEYS,
              f"{row['case_id']}: image keys")
    ok_scalars = (
        cm.get("case_id") == row["case_id"] and cm.get("experiment") == exp
        and cm.get("task") == TASK_BY_EXP[exp] and cm.get("split") == row["split"]
        and cm.get("style") == row["style"] and cm.get("dose_name") == row["dose_name"]
        and abs(float(cm.get("dose_value", -1e9)) - float(row["dose_value"])) < 1e-9
    )
    rep.check(cid, ok_scalars, f"{row['case_id']}: case_meta scalar mismatch")
    im = cm.get("image", {})
    rep.check(cid, im.get("file") == "figure.png" and im.get("width") == 960 and im.get("height") == 640
              and im.get("dpi") == 100, f"{row['case_id']}: case_meta image metadata")
    rep.check(cid, isinstance(cm.get("caption"), str) and len(cm["caption"]) > 0, f"{row['case_id']}: caption")
    rep.check(cid, isinstance(cm.get("allowed_structure_fields"), list) and isinstance(cm.get("structure_prior"), dict),
              f"{row['case_id']}: structure fields types")
    if exp == "E3_discrete":
        m = int(row["dose_value"])
        rep.check(cid, cm.get("allowed_structure_fields") == ["branch_count"],
                  f"{row['case_id']}: E3 allowed_structure_fields")
        rep.check(cid, cm.get("structure_prior") == {"branch_count": m},
                  f"{row['case_id']}: E3 structure_prior != branch_count")
        rep.check(cid, f"of {m} branches" in str(cm.get("caption", "")),
                  f"{row['case_id']}: E3 caption count mismatch")
        rep.check(cid, cfg["experiments"]["E3_discrete"]["caption"].format(branch_count=m) == cm.get("caption"),
                  f"{row['case_id']}: E3 caption template mismatch")
    else:
        rep.check(cid, cm.get("allowed_structure_fields") == [] and cm.get("structure_prior") == {},
                  f"{row['case_id']}: non-E3 structure fields should be empty")
        expected_cap = ("A single smooth curve on linear axes." if exp == "E1_localization"
                        else "Two curves on linear axes, with a legend in the corner.")
        rep.check(cid, cm.get("caption") == expected_cap, f"{row['case_id']}: caption mismatch")
    # value-level leak scan (caption is allowed to mention legend / branches / apex when describing the visible scene)
    raw = json.dumps(cm, ensure_ascii=False).lower()
    for tok in ["gt.json", "gt.npz", "gap_mask", "visible", "occluded", "occlusion", "caption_claims",
                "centerline", "target_alpha", "removal_alpha", "branch_centerlines", "noise_z",
                "missing_vertex", "legend_bbox", "shared_interval"]:
        rep.check(cid, tok not in raw, f"{row['case_id']}: forbidden leak token {tok!r} in case_meta")
    # key scan: no key other than whitelisted 'branch_count' / 'allowed_structure_fields' etc. contains forbidden names
    def walk_keys(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield f"{prefix}.{k}" if prefix else k
                yield from walk_keys(v, f"{prefix}.{k}")
    for kp in walk_keys(cm):
        low = kp.lower()
        if low.split(".")[-1] == "branch_count":
            continue
        for tok in ["gt", "mask", "visible", "occlud", "caption_claim", "centerline", "noise", "seed",
                    "gap", "removal", "alpha", "apex", "shared", "missing", "legend", "branch"]:
            if tok in low:
                rep.fail(cid, f"{row['case_id']}: suspicious key {kp!r} (token {tok!r})")
                break


def evaluate_static_case(row: dict, ctx: dict, rep: Reporter) -> dict:
    """Load one case, run all per-case static checks, return loaded objects + metrics."""
    root = ctx["root"]
    out = ctx["out"]
    cfg = ctx["cfg"]
    b = ctx["builder"]
    aff_exp = ctx["aff"]
    exp = row["experiment"]
    cid_case = row["case_id"]
    d = out / row["path"]
    W, H, DPI = 960, 640, 100
    L: dict[str, Any] = {"row": row, "issues": []}

    # ---------- read files ----------
    files = {}
    for f in REQUIRED_FILES:
        p = d / f
        if not p.exists():
            rep.fail("G01_layout_files", f"{cid_case}: missing {f}")
            break
        files[f] = p
    png_bytes = files["figure.png"].read_bytes() if "figure.png" in files else b""
    L["png_bytes"] = png_bytes
    L["png_sha"] = sha256_bytes(png_bytes)

    # ---------- figure sha / png readability ----------
    cid = "G04_figure_sha_png"
    rep.check(cid, L["png_sha"] == row["sha256"], f"{cid_case}: figure sha != manifest")
    rep.check(cid, len(png_bytes) == int(row["figure_bytes"]), f"{cid_case}: figure_bytes mismatch")
    try:
        im = Image.open(d / "figure.png")
        im.load()
        L["png_size"] = im.size
        L["png_mode"] = im.mode
        L["png_dpi"] = tuple(float(v) for v in im.info.get("dpi", (0, 0)))
        sw = str(im.info.get("Software", ""))
        L["png_software"] = sw
        img = np.asarray(im.convert("RGB"))
    except Exception as e:  # pragma: no cover
        rep.fail(cid, f"{cid_case}: PNG decode error {e}")
        img = np.zeros((H, W, 3), dtype=np.uint8)
        L["png_size"] = (0, 0)
        L["png_mode"] = "?"
        L["png_dpi"] = (0.0, 0.0)
        sw = ""
    L["img"] = img
    rep.check(cid, L["png_size"] == (W, H), f"{cid_case}: PNG size {L['png_size']}")
    rep.check(cid, L["png_mode"] == "RGB", f"{cid_case}: PNG mode {L['png_mode']}")
    rep.check(cid, abs(L["png_dpi"][0] - DPI) < 0.6 and abs(L["png_dpi"][1] - DPI) < 0.6,
              f"{cid_case}: PNG dpi {L['png_dpi']}")
    rep.check(cid, row["case_id"] in sw and str(row["case_seed"]) in sw,
              f"{cid_case}: PNG Software metadata missing case_id/case_seed ({sw[:80]!r})")
    rep.check(cid, img.shape == (H, W, 3), f"{cid_case}: decoded shape {img.shape}")

    # ---------- JSON loads ----------
    gt = json.loads((d / "gt.json").read_text(encoding="utf-8"))
    sc = json.loads((d / "scenario.json").read_text(encoding="utf-8"))
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    ri = json.loads((d / "render_info.json").read_text(encoding="utf-8"))
    cm = json.loads((d / "case_meta.json").read_text(encoding="utf-8"))
    with np.load(d / "gt.npz", allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    L.update(gt=gt, sc=sc, spec=spec, ri=ri, cm=cm, arr=arr, dir=d)

    # ---------- JSON finite ----------
    for nm, obj in [("gt", gt), ("scenario", sc), ("spec", spec), ("render_info", ri), ("case_meta", cm)]:
        bad = json_finite(obj)
        rep.check("C01_gt_schema_bounds", not bad, f"{cid_case}: non-finite JSON in {nm}: {bad[:4]}")

    # ---------- C04 meta ----------
    check_case_meta(row, cm, rep, cfg)

    # ---------- C06 spec / render_info consistency ----------
    cid = "C06_spec_render_info"
    rep.check(cid, spec.get("schema_version") == SPEC_SCHEMA, f"{cid_case}: spec schema")
    rep.check(cid, ri.get("schema_version") == RENDER_SCHEMA, f"{cid_case}: render_info schema")
    rep.check(cid, ri.get("generator_version") == b.GENERATOR_VERSION, f"{cid_case}: render_info generator version")
    for key in ["case_id", "experiment", "split", "dose_name", "style", "scenario_type"]:
        rep.check(cid, spec.get(key) == row[key] and ri.get(key) == row[key] and gt.get(key) == row[key],
                  f"{cid_case}: scalar {key} mismatch across spec/render_info/gt/manifest")
    for key in ["case_seed", "scenario_seed", "scene_index"]:
        rep.check(cid, int(spec.get(key)) == int(row[key]) and int(ri.get(key)) == int(row[key])
                  and int(gt.get(key)) == int(row[key]), f"{cid_case}: int scalar {key} mismatch")
    rep.check(cid, int(ri.get("scenario_rep", -1)) == int(row["scenario_rep"])
              and int(spec.get("scenario_rep", -1)) == int(row["scenario_rep"]),
              f"{cid_case}: scenario_rep mismatch")
    rep.check(cid, abs(float(spec.get("dose_value", -9e9)) - float(row["dose_value"])) < 1e-9
              and abs(float(ri.get("dose_value", -9e9)) - float(row["dose_value"])) < 1e-9
              and abs(float(gt.get("dose_value", -9e9)) - float(row["dose_value"])) < 1e-9,
              f"{cid_case}: dose_value mismatch")
    rep.check(cid, spec.get("generator", {}).get("source_sha256") == ctx["gen_sha"],
              f"{cid_case}: spec generator source_sha256 != current build_synth3.py")
    rep.check(cid, spec.get("config", {}).get("sha256") == ctx["cfg_sha"],
              f"{cid_case}: spec config sha != frozen config")
    rep.check(cid, ri.get("source_sha256") == ctx["gen_sha"] and ri.get("config_sha256") == ctx["cfg_sha"],
              f"{cid_case}: render_info source/config sha mismatch")
    scen_sha = sha256_bytes((d / "scenario.json").read_bytes())
    rep.check(cid, spec.get("scenario_json_sha256") == scen_sha, f"{cid_case}: scenario_json_sha256 mismatch")
    rend = spec.get("render", {})
    rep.check(cid, rend.get("canvas_w") == W and rend.get("canvas_h") == H and rend.get("dpi") == DPI,
              f"{cid_case}: spec render canvas")
    rep.check(cid, abs(float(rend.get("line_width_px", -1)) - 3.0) < 1e-9 and abs(float(row["line_width_px"]) - 3.0) < 1e-9,
              f"{cid_case}: line width != 3.0")
    rep.check(cid, spec.get("style") == row["style"] and spec.get("style_config") == cfg["styles"].get(row["style"]),
              f"{cid_case}: spec style / style_config != config")
    rep.check(cid, spec.get("case_seed") == row["case_seed"] and int(spec.get("style_index", -1)) == int(row["scenario_rep"]),
              f"{cid_case}: spec style_index/seed")
    rep.check(cid, spec.get("evaluation_visibility") == cfg["evaluation_visibility"], f"{cid_case}: visibility block")
    rep.check(cid, spec.get("caption_condition", {}).get("caption") == cm.get("caption"), f"{cid_case}: caption condition")
    # render_info required keys
    req_ri = ["case_id", "experiment", "dose_name", "dose_value", "style", "case_seed", "scenario_seed",
              "image_shape", "dpi", "line_width_px", "noise_sigma", "missing_fraction_nominal",
              "missing_fraction_actual", "branch_count", "figure_sha256", "figure_bytes", "downscale",
              "image_w", "image_h", "png_mode", "scenario_rep", "scene_index", "scenario_type", "image_stats"]
    miss_ri = [k for k in req_ri if k not in ri]
    rep.check(cid, not miss_ri, f"{cid_case}: render_info missing keys {miss_ri}")
    rep.check(cid, ri.get("image_shape") == [H, W, 3] and ri.get("image_w") == W and ri.get("image_h") == H,
              f"{cid_case}: render_info image_shape")
    rep.check(cid, ri.get("dpi") == DPI and abs(float(ri.get("downscale", -1)) - 1.0) < 1e-9,
              f"{cid_case}: render_info dpi/downscale")
    rep.check(cid, ri.get("figure_sha256") == row["sha256"] and ri.get("figure_bytes") == int(row["figure_bytes"]),
              f"{cid_case}: render_info figure sha/bytes != manifest")
    rep.check(cid, ri.get("png_mode") == "RGB", f"{cid_case}: render_info png mode")
    spec_sc = sc.get("scenario_seed")
    rep.check(cid, sc.get("schema_version") == SCENARIO_SCHEMA and spec_sc == row["scenario_seed"],
              f"{cid_case}: scenario schema/seed")
    rep.check(cid, sc.get("experiment") == exp and sc.get("split") == row["split"]
              and sc.get("scene_index") == int(row["scene_index"]) and sc.get("scenario_type") == row["scenario_type"],
              f"{cid_case}: scenario metadata mismatch")

    # ---------- GT common scalars & coordinate system ----------
    cid = "C01_gt_schema_bounds"
    rep.check(cid, gt.get("schema_version") == GT_SCHEMA, f"{cid_case}: gt schema")
    rep.check(cid, gt.get("experiment") == exp and gt.get("split") == row["split"]
              and gt.get("dose_name") == row["dose_name"] and gt.get("style") == row["style"]
              and abs(float(gt.get("dose_value", -9e9)) - float(row["dose_value"])) < 1e-9,
              f"{cid_case}: gt scalar mismatch")
    rep.check(cid, int(gt.get("case_seed", -1)) == int(row["case_seed"])
              and int(gt.get("scenario_seed", -1)) == int(row["scenario_seed"])
              and int(gt.get("scene_index", -1)) == int(row["scene_index"]),
              f"{cid_case}: gt seeds/scene_index mismatch")
    rep.check(cid, gt.get("image", {}).get("width") == W and gt.get("image", {}).get("height") == H
              and gt.get("image", {}).get("dpi") == DPI, f"{cid_case}: gt image dims")
    rep.check(cid, abs(float(gt.get("line_width_px", -1)) - 3.0) < 1e-9, f"{cid_case}: gt line_width_px")
    coord = gt.get("coordinate_system", {})
    aff = aff_from_gt(coord) if "data_to_px" in coord else None
    rep.check(cid, aff is not None, f"{cid_case}: coordinate_system.data_to_px missing")
    if aff is None:
        aff = aff_exp
    for k in ["x_scale", "x_offset", "y_scale", "y_offset"]:
        rep.check(cid, abs(aff[k] - aff_exp[k]) < 1e-7, f"{cid_case}: affine {k} {aff[k]} != {aff_exp[k]}")
    rep.check(cid, coord.get("data_xlim") == [0.0, 10.0] and coord.get("data_ylim") == [-1.2, 1.2],
              f"{cid_case}: gt data limits")
    rep.check(cid, coord.get("px_bounds") == {"x": [0, 959], "y": [0, 639]}, f"{cid_case}: px_bounds")
    L["aff"] = aff
    eg = gt.get("experiment_gt", {})
    rep.check(cid, eg.get("experiment") == exp, f"{cid_case}: experiment_gt.experiment")
    rep.check(cid, "caption_claims" in gt and isinstance(gt["caption_claims"], dict), f"{cid_case}: caption_claims missing")
    expected_alpha_keys = {"E1_localization": {"target_alpha"},
                           "E2_residual": {"target_alpha_full", "target_alpha_visible"},
                           "E3_discrete": {"target_alpha"}}[exp]
    rep.check(cid, expected_alpha_keys.issubset(set(arr.keys())), f"{cid_case}: missing alpha arrays")

    # ---------- readability & image_stats (common) ----------
    cid = "C05_image_readability"
    luma = luma_of(img)
    bg_vals = luma[luma > 200.0]
    bg_med = float(np.median(bg_vals)) if bg_vals.size else float(np.median(luma))
    dark_frac = float(np.mean(luma < 160.0))
    rep.check(cid, 8000 <= len(png_bytes) <= 1_200_000, f"{cid_case}: PNG size {len(png_bytes)} outside [8KB,1.2MB]")
    rep.check(cid, 225.0 <= bg_med <= 240.0, f"{cid_case}: bg luma median {bg_med:.2f}")
    rep.check(cid, 0.008 <= dark_frac <= 0.06, f"{cid_case}: dark pixel fraction {dark_frac:.4f}")
    rep.check(cid, int(img.max()) - int(img.min()) >= 80, f"{cid_case}: image dynamic range too small")
    st = ri.get("image_stats", {})
    rep.check(cid, abs(float(st.get("mean", -1)) - float(img.mean())) < 2e-3,
              f"{cid_case}: image_stats.mean mismatch")
    rep.check(cid, abs(float(st.get("std", -1)) - float(img.std())) < 2e-3,
              f"{cid_case}: image_stats.std mismatch")
    rep.check(cid, int(st.get("min", -1)) == int(img.min()) and int(st.get("max", -1)) == int(img.max()),
              f"{cid_case}: image_stats min/max mismatch")
    rep.check(cid, abs(float(st.get("bg_luma_median", -1)) - bg_med) < 0.05,
              f"{cid_case}: image_stats.bg_luma_median mismatch")
    rep.check(cid, abs(float(st.get("dark_pixel_fraction", -1)) - dark_frac) < 2e-5,
              f"{cid_case}: image_stats.dark_pixel_fraction mismatch")
    L["luma"] = luma
    L["bg_med"] = bg_med
    L["dark_frac"] = dark_frac

    # ================= experiment-specific static checks =================
    metrics: dict[str, Any] = {}
    if exp == "E1_localization":
        keys_ok = set(arr.keys()) == E1_KEYS
        rep.check(cid, keys_ok, f"{cid_case}: E1 npz keys {sorted(set(arr.keys()) ^ E1_KEYS)}")
        cl_d = np.asarray(eg.get("centerline_data", []), dtype=np.float64)
        cl_p = np.asarray(eg.get("centerline_px", []), dtype=np.float64)
        rep.check(cid, cl_d.shape == (241, 2) and cl_p.shape == (241, 2), f"{cid_case}: E1 centerline shapes {cl_d.shape} {cl_p.shape}")
        for nm, a in [("centerline_data", cl_d), ("centerline_px", cl_p)]:
            rep.check(cid, np.isfinite(a).all(), f"{cid_case}: E1 {nm} not finite")
        rep.check(cid, in_bounds_px(cl_p), f"{cid_case}: E1 centerline px out of bounds")
        rep.check(cid, cl_d[:, 0].min() >= 0 and cl_d[:, 0].max() <= 10 and cl_d[:, 1].min() >= -1.2 and cl_d[:, 1].max() <= 1.2,
                  f"{cid_case}: E1 centerline data out of axis range")
        rep.check(cid, np.max(np.abs(cl_p - to_px(aff, cl_d))) < 0.01, f"{cid_case}: E1 px != affine(data)")
        # npz json equality
        rep.check(cid, np.array_equal(arr["centerline_data"], np.round(cl_d, 6))
                  and np.array_equal(arr["centerline_px"], np.round(cl_p, 3)),
                  f"{cid_case}: E1 JSON/npz centerline mismatch")
        rep.check(cid, np.array_equal(arr["evaluable_mask"], np.asarray(eg["evaluable_mask"], bool)),
                  f"{cid_case}: E1 evaluable mask json/npz mismatch")
        rep.check(cid, len(eg.get("slope_data", [])) == 241 and len(eg.get("slope_px", [])) == 241,
                  f"{cid_case}: E1 slope lengths")
        # flags & evaluable
        slope_px = np.abs(np.gradient(arr["centerline_px"][:, 1]) / np.gradient(arr["centerline_px"][:, 0]))
        rep.check("E1C_evaluable_columns", np.array_equal(slope_px > 2.0, arr["exclude_steep"]),
                  f"{cid_case}: E1 exclude_steep != |slope_px|>2.0")
        rep.check("E1C_evaluable_columns", np.array_equal(np.asarray(eg["eval_exclude_endpoint"], bool), arr["exclude_endpoint"]),
                  f"{cid_case}: E1 exclude_endpoint json/npz mismatch")
        ex_end = np.zeros(241, bool); ex_end[:6] = True; ex_end[-6:] = True
        rep.check("E1C_evaluable_columns", np.array_equal(ex_end, arr["exclude_endpoint"]),
                  f"{cid_case}: E1 exclude_endpoint != first/last 6")
        rep.check("E1C_evaluable_columns", np.array_equal(arr["evaluable_mask"], ~(arr["exclude_endpoint"] | arr["exclude_steep"])),
                  f"{cid_case}: E1 evaluable != ~(endpoint|steep)")
        rep.check("E1C_evaluable_columns", np.array_equal(np.asarray(eg["evaluable_mask"], bool), arr["evaluable_mask"]),
                  f"{cid_case}: E1 evaluable json/npz mismatch")
        rep.check("E1C_evaluable_columns", int(eg["eval_rule"]["n_evaluable_vertices"]) == int(arr["evaluable_mask"].sum()),
                  f"{cid_case}: E1 JSON n_evaluable_vertices mismatch")
        # column GT
        cc = arr["column_eval_x_px"]; cy = arr["column_eval_y_px"]; cxl = arr["column_eval_mask"]
        rep.check("E1C_evaluable_columns", len(cc) == len(cy) == len(cxl) == len(arr["column_eval_slope_px"]),
                  f"{cid_case}: E1 column arrays length mismatch")
        rep.check("E1C_evaluable_columns", len(cc) == int(eg["columns"]["n_columns"]), f"{cid_case}: E1 n_columns mismatch")
        rep.check("E1C_evaluable_columns", np.all(np.diff(cc.astype(int)) > 0), f"{cid_case}: E1 column x not increasing")
        rep.check("E1C_evaluable_columns", 0 <= cy.min() and cy.max() <= H - 1, f"{cid_case}: E1 column y out of bounds")
        rep.check("E1C_evaluable_columns", int(cxl.sum()) == int(eg["columns"]["n_evaluable"]),
                  f"{cid_case}: E1 n_evaluable columns mismatch")
        exp_mask = (arr["column_eval_slope_px"] <= 2.0)
        exp_mask[:8] = False; exp_mask[-8:] = False
        rep.check("E1C_evaluable_columns", np.array_equal(exp_mask, cxl), f"{cid_case}: E1 column_eval_mask rule mismatch")
        interp_y = np.interp(cc.astype(np.float64), cl_p[:, 0], cl_p[:, 1])
        rep.check("E1C_evaluable_columns", float(np.max(np.abs(interp_y - cy))) < 0.5,
                  f"{cid_case}: E1 column y vs centerline interp diff {np.max(np.abs(interp_y - cy)):.3f}")
        rep.check("E1C_evaluable_columns", int(arr["evaluable_mask"].sum()) >= 100,
                  f"{cid_case}: E1 n_evaluable vertices {int(arr['evaluable_mask'].sum())} < 100")
        rep.check("E1C_evaluable_columns", int(cxl.sum()) >= 300, f"{cid_case}: E1 n_column_eval {int(cxl.sum())} < 300")
        # alpha readback
        alpha = arr["target_alpha"]
        rep.check(cid, alpha.shape == (H, W) and alpha.dtype == np.uint8, f"{cid_case}: E1 target_alpha shape/dtype")
        rb = ink_readback(alpha, [arr["centerline_px"]], aff)
        rep.check("C03_gt_render_readback", rb["center_frac_ge128"] >= 0.999,
                  f"{cid_case}: E1 centerline alpha<128 fraction {1-rb['center_frac_ge128']:.4f}")
        rep.check("C03_gt_render_readback", rb["ink_dist_max"] <= 2.8,
                  f"{cid_case}: E1 ink distance to centerline {rb['ink_dist_max']:.3f} > 2.8")
        lw_eff = measure_lw_near_horizontal(alpha, arr["centerline_px"])
        rep.check("C03_gt_render_readback", 2.4 <= lw_eff <= 3.6, f"{cid_case}: E1 effective line width {lw_eff:.3f}")
        # final image at GT centerline
        c = np.clip(np.rint(arr["centerline_px"][:, 0]).astype(int), 0, W - 1)
        r = np.clip(np.rint(arr["centerline_px"][:, 1]).astype(int), 0, H - 1)
        cl_l = luma[r, c]
        rep.check("C03_gt_render_readback", float(np.median(cl_l)) <= 130.0 and float(np.mean(cl_l < 180.0)) >= 0.999,
                  f"{cid_case}: E1 centerline luma median {np.median(cl_l):.2f}")
        # manifest experiment columns
        nz = eg.get("noise", {})
        rep.check("G05_manifest_consistency", abs(float(row["noise_sigma_nominal"]) - float(nz.get("sigma_nominal", -1))) < 1e-9,
                  f"{cid_case}: manifest noise_sigma_nominal mismatch")
        rep.check("G05_manifest_consistency", abs(float(row["noise_sigma_actual_bg"]) - float(nz.get("sigma_actual_bg", -1))) < 1e-6,
                  f"{cid_case}: manifest noise_sigma_actual_bg mismatch")
        rep.check("G05_manifest_consistency", abs(float(row["noise_residual_sd_all"]) - float(nz.get("residual_sd_all", -1))) < 1e-6,
                  f"{cid_case}: manifest noise_residual_sd_all mismatch")
        rep.check("G05_manifest_consistency", abs(float(row["noise_clip_high_frac"]) - float(nz.get("clip_high_frac", -1))) < 1e-8,
                  f"{cid_case}: manifest noise_clip_high_frac mismatch")
        rep.check("G05_manifest_consistency", row["curve_family"] == eg.get("curve_type")
                  and int(row["n_gt_pts"]) == 241 and int(row["n_curves_gt"]) == 1
                  and int(row["n_eval_pts"]) == int(arr["evaluable_mask"].sum())
                  and int(row["n_column_eval"]) == int(cxl.sum()),
                  f"{cid_case}: E1 manifest counts mismatch")
        rep.check("G05_manifest_consistency", gt.get("caption_claims") == {"n_curves": 1},
                  f"{cid_case}: E1 caption_claims")
        rep.check("C01_gt_schema_bounds", gt.get("foreign_ink") is None, f"{cid_case}: E1 foreign_ink should be null")
        metrics.update(center_alpha_min=rb["center_min"], center_alpha_med=rb["center_median"],
                       ink_dist_max=rb["ink_dist_max"], lw_eff=lw_eff,
                       centerline_luma=float(np.median(cl_l)), n_eval=int(arr["evaluable_mask"].sum()),
                       n_col_eval=int(cxl.sum()), ink_px=int(rb["ink_px_ge128"]))
        L["metrics"] = metrics
        return L

    if exp == "E2_residual":
        keys_ok = set(arr.keys()) == E2_KEYS
        rep.check(cid, keys_ok, f"{cid_case}: E2 npz keys {sorted(set(arr.keys()) ^ E2_KEYS)}")
        tf_d = np.asarray(eg["target"]["full_data"], dtype=np.float64)
        tf_p = np.asarray(eg["target"]["full_px"], dtype=np.float64)
        tv_d = np.asarray(eg["target"]["visible_data"], dtype=np.float64)
        tv_p = np.asarray(eg["target"]["visible_px"], dtype=np.float64)
        co_d = np.asarray(eg["companion"]["full_data"], dtype=np.float64)
        co_p = np.asarray(eg["companion"]["full_px"], dtype=np.float64)
        vis_mask = np.asarray(eg["target"]["visible_mask"], dtype=bool)
        miss_idx = np.asarray(eg["target"]["missing_vertex_indices"], dtype=np.int64)
        rep.check(cid, tf_d.shape == (161, 2) and tf_p.shape == (161, 2) and co_d.shape == (161, 2)
                  and co_p.shape == (161, 2), f"{cid_case}: E2 full shapes")
        rep.check(cid, tv_p.shape == (int(vis_mask.sum()), 2) and len(vis_mask) == 161,
                  f"{cid_case}: E2 visible shapes")
        rep.check(cid, vis_mask.sum() == 161 - len(miss_idx), f"{cid_case}: E2 visible count")
        rep.check(cid, np.array_equal(tv_p, np.round(tf_p[vis_mask], 3)) and np.array_equal(tv_d, np.round(tf_d[vis_mask], 6)),
                  f"{cid_case}: E2 visible arrays != full[mask]")
        for nm, a in [("target_full_data", tf_d), ("target_full_px", tf_p), ("companion_full_data", co_d),
                      ("companion_full_px", co_p), ("target_visible_data", tv_d), ("target_visible_px", tv_p)]:
            rep.check(cid, np.isfinite(a).all(), f"{cid_case}: E2 {nm} non-finite")
        rep.check(cid, in_bounds_px(tf_p) and in_bounds_px(co_p) and in_bounds_px(tv_p),
                  f"{cid_case}: E2 px out of bounds")
        rep.check(cid, tf_d[:, 0].min() >= 0 and tf_d[:, 0].max() <= 10 and tf_d[:, 1].min() >= -1.2 and tf_d[:, 1].max() <= 1.2
                  and co_d[:, 1].min() >= -1.2 and co_d[:, 1].max() <= 1.2,
                  f"{cid_case}: E2 data out of axis range")
        rep.check(cid, np.max(np.abs(tf_p - to_px(aff, tf_d))) < 0.01 and np.max(np.abs(co_p - to_px(aff, co_d))) < 0.01,
                  f"{cid_case}: E2 px != affine(data)")
        rep.check(cid, np.array_equal(arr["target_full_data"], np.round(tf_d, 6))
                  and np.array_equal(arr["target_full_px"], np.round(tf_p, 3))
                  and np.array_equal(arr["target_visible_px"], np.round(tv_p, 3))
                  and np.array_equal(arr["companion_full_px"], np.round(co_p, 3))
                  and np.array_equal(arr["target_visible_mask"], vis_mask)
                  and np.array_equal(arr["missing_vertex_indices"], miss_idx),
                  f"{cid_case}: E2 JSON/npz mismatch")
        # gaps vs missing indices
        gaps = eg.get("gaps", [])
        rep.check(cid, len(gaps) == int(eg.get("gap_count", -1)), f"{cid_case}: E2 gap_count != len(gaps)")
        from_gaps = []
        for g in gaps:
            from_gaps.extend(range(int(g["vertex_start"]), int(g["vertex_end"]) + 1))
        rep.check(cid, sorted(from_gaps) == miss_idx.tolist(), f"{cid_case}: E2 gaps vertex ranges != missing indices")
        rep.check(cid, np.array_equal(tf_p[miss_idx], np.round(tf_p, 3)[miss_idx]) if len(miss_idx) else True,
                  f"{cid_case}: E2 missing px check")
        # actual fractions
        tcol_vis = arr["target_col_visible"].astype(bool)
        tcol_eval = arr["target_col_eval_mask"].astype(bool)
        n_cols = int(len(arr["target_col_x_px"]))
        actual_cols = float(1.0 - tcol_vis.mean()) if n_cols else 0.0
        rep.check(cid, n_cols == int(eg["columns"]["n_columns"]) and n_cols == int(len(tcol_eval)),
                  f"{cid_case}: E2 column GT count mismatch")
        rep.check(cid, abs(actual_cols - float(eg["missing_fraction_actual_columns"])) < 1e-6
                  and abs(actual_cols - float(eg["missing_fraction_actual"])) < 1e-6
                  and abs(actual_cols - float(ri["missing_fraction_actual"])) < 1e-6
                  and abs(actual_cols - float(row["missing_fraction_actual"])) < 1e-6,
                  f"{cid_case}: E2 actual columns mismatch {actual_cols}")
        rep.check(cid, abs(float(eg["missing_fraction_actual_vertices"]) - len(miss_idx) / 161.0) < 1e-6,
                  f"{cid_case}: E2 actual vertices mismatch")
        alpha_full = arr["target_alpha_full"]; alpha_vis = arr["target_alpha_visible"]
        rem = arr["removal_alpha"]; gmask = arr["gap_mask"].astype(bool)
        rep.check(cid, alpha_full.shape == (H, W) and alpha_vis.shape == (H, W) and rem.shape == (H, W)
                  and gmask.shape == (H, W), f"{cid_case}: E2 alpha shapes")
        rep.check(cid, alpha_full.dtype == np.uint8 and alpha_vis.dtype == np.uint8 and rem.dtype == np.uint8,
                  f"{cid_case}: E2 alpha dtypes")
        rep.check(cid, np.array_equal(alpha_vis, np.rint(alpha_full.astype(np.float64) * (1.0 - rem.astype(np.float64) / 255.0)).astype(np.uint8)),
                  f"{cid_case}: E2 alpha_visible != alpha_full*(1-removal)")
        rep.check(cid, np.array_equal(gmask, (rem >= 128) & (alpha_full >= 16)),
                  f"{cid_case}: E2 gap_mask != (removal>=128)&(alpha_full>=16)")
        f_nom = float(row["dose_value"])
        if f_nom == 0.0:
            rep.check(cid, int(gmask.sum()) == 0 and int(rem.sum()) == 0 and np.array_equal(alpha_full, alpha_vis)
                      and bool(vis_mask.all()), f"{cid_case}: E2 f=0 has removal")
        else:
            rep.check(cid, int(gmask.sum()) > 0 and int(rem.sum()) > 0, f"{cid_case}: E2 f>0 has no gap mask")
        sum_full = float(alpha_full.sum()); sum_vis = float(alpha_vis.sum())
        frac_ink = 1.0 - sum_vis / sum_full if sum_full > 0 else 0.0
        rep.check(cid, abs(frac_ink - float(eg["missing_fraction_actual_ink"])) < 1e-6,
                  f"{cid_case}: E2 actual ink mismatch {frac_ink:.6f}")
        # band & residual
        band = np.zeros((H, W), dtype=bool)
        for g in gaps:
            band[:, int(g["px_col_start"]):int(g["px_col_end"]) + 1] = True
        selb = band & (alpha_full >= 16)
        resid = float(alpha_vis[selb].astype(np.float64).sum() / alpha_full[selb].astype(np.float64).sum()) if selb.any() else 0.0
        rep.check(cid, abs(resid - float(eg["residual_ink_fraction_in_gaps"])) < 1e-6,
                  f"{cid_case}: E2 residual ink fraction mismatch {resid:.6f}")
        flank_pix_frac = float((alpha_vis[selb] >= 16).mean()) if selb.any() else 0.0
        if f_nom == 0.0:
            rep.check("E2C_gap_residual_readback", resid == 0.0 and flank_pix_frac == 0.0,
                      f"{cid_case}: E2 f=0 residual nonzero ({resid:.3f})")
        else:
            rep.check("E2C_gap_residual_readback", 0.10 <= resid <= 0.60,
                      f"{cid_case}: E2 residual ink fraction {resid:.3f} outside [0.10,0.60]")
        rep.check("E2C_gap_residual_readback", 0.25 <= flank_pix_frac <= 0.90 or f_nom == 0.0,
                  f"{cid_case}: E2 flank pixel fraction {flank_pix_frac:.3f}")
        # gap geometry: vertex_start/end col + x data
        x_all = tf_d[:, 0]; px_x_all = tf_p[:, 0]
        dx = float(x_all[1] - x_all[0]); step_px = float(px_x_all[-1] - px_x_all[0]) / 160.0
        for g in gaps:
            i0, i1 = int(g["vertex_start"]), int(g["vertex_end"])
            c0 = int(round(px_x_all[i0] - 0.5 * step_px)); c1 = int(round(px_x_all[i1] + 0.5 * step_px))
            rep.check("E2C_gap_residual_readback", int(g["px_col_start"]) == c0 and int(g["px_col_end"]) == c1,
                      f"{cid_case}: gap col band mismatch {g['gap_id']}")
            rep.check("E2C_gap_residual_readback",
                      abs(float(g["x_data_start"]) - (x_all[i0] - 0.5 * dx)) < 1e-5
                      and abs(float(g["x_data_end"]) - (x_all[i1] + 0.5 * dx)) < 1e-5,
                      f"{cid_case}: gap x data mismatch {g['gap_id']}")
        # column visible mask matches gap bands
        cols_all = arr["target_col_x_px"].astype(int)
        gap_cols = np.zeros(W, bool)
        for g in gaps:
            gap_cols[int(g["px_col_start"]):int(g["px_col_end"]) + 1] = True
        rep.check(cid, np.array_equal(tcol_vis, ~gap_cols[cols_all]), f"{cid_case}: target_col_visible != ~gap_cols")
        exp_eval = tcol_vis & (arr["target_col_slope_px"] <= 2.0)
        exp_eval[:6] = False; exp_eval[-6:] = False
        rep.check(cid, np.array_equal(exp_eval, tcol_eval), f"{cid_case}: target_col_eval_mask rule mismatch")
        rep.check(cid, int(tcol_eval.sum()) == int(eg["columns"]["n_evaluable_columns"]),
                  f"{cid_case}: E2 n_evaluable_columns mismatch")
        rep.check(cid, 0 <= arr["target_col_y_px"].min() and arr["target_col_y_px"].max() <= H - 1,
                  f"{cid_case}: E2 column y out of bounds")
        # center removal / visible preservation
        alpha_center_full = alpha_full[np.clip(np.rint(tf_p[:, 1]).astype(int), 0, H - 1),
                                       np.clip(np.rint(tf_p[:, 0]).astype(int), 0, W - 1)].astype(float)
        alpha_center_vis = alpha_vis[np.clip(np.rint(tf_p[:, 1]).astype(int), 0, H - 1),
                                     np.clip(np.rint(tf_p[:, 0]).astype(int), 0, W - 1)].astype(float)
        full_ok = float(np.mean(alpha_center_full >= 128))
        vis_ok = float(np.mean(alpha_center_vis[vis_mask] >= 128)) if vis_mask.any() else 1.0
        miss_removed = float(np.mean(alpha_center_vis[~vis_mask] <= 5)) if (~vis_mask).any() else 1.0
        rep.check("E2C_gap_residual_readback", full_ok >= 0.999, f"{cid_case}: E2 full target center alpha<128 frac {1-full_ok:.4f}")
        rep.check("E2C_gap_residual_readback", vis_ok >= 0.999, f"{cid_case}: E2 visible center alpha<128 frac {1-vis_ok:.4f}")
        rep.check("E2C_gap_residual_readback", miss_removed >= 0.999, f"{cid_case}: E2 missing centers not removed frac {1-miss_removed:.4f}")
        rep.check("E2C_gap_residual_readback", abs(float(eg["missing_fraction_actual_vertices"]) - (1 - vis_mask.mean())) < 1e-6,
                  f"{cid_case}: E2 vertex fraction mismatch")
        # column center checks
        rc = np.clip(np.rint(arr["target_col_y_px"]).astype(int), 0, H - 1)
        cc = cols_all
        cfull = alpha_full[rc, cc].astype(float); cvis = alpha_vis[rc, cc].astype(float)
        ratio = cvis / np.maximum(cfull, 1.0)
        if (~tcol_vis).any():
            rep.check("E2C_gap_residual_readback", float(np.mean(ratio[~tcol_vis] < 0.1)) >= 0.999,
                      f"{cid_case}: E2 missing columns centre not removed")
        if tcol_vis.any():
            rep.check("E2C_gap_residual_readback", float(np.mean(ratio[tcol_vis] > 0.9)) >= 0.999,
                      f"{cid_case}: E2 visible columns centre altered")
        # alpha readback geometry
        rb = ink_readback(alpha_full, [arr["target_full_px"]], aff)
        rep.check("C03_gt_render_readback", rb["center_frac_ge128"] >= 0.999,
                  f"{cid_case}: E2 target full centre alpha<128 frac {1-rb['center_frac_ge128']:.4f}")
        rep.check("C03_gt_render_readback", rb["ink_dist_max"] <= 2.8,
                  f"{cid_case}: E2 ink distance {rb['ink_dist_max']:.3f} > 2.8")
        lw_eff = measure_lw_near_horizontal(alpha_full, arr["target_full_px"])
        rep.check("C03_gt_render_readback", 2.4 <= lw_eff <= 3.6, f"{cid_case}: E2 effective lw {lw_eff:.3f}")
        # legend
        leg = eg.get("legend", {})
        rep.check("C01_gt_schema_bounds", leg == gt.get("foreign_ink", {}).get("legend"),
                  f"{cid_case}: legend block != foreign_ink.legend")
        bb = leg.get("bbox_px", [0, 0, 0, 0])
        rep.check("E2A_scenario_invariance_gaps", len(bb) == 4 and 0 <= bb[0] < bb[2] <= W and 0 <= bb[1] < bb[3] <= H,
                  f"{cid_case}: legend bbox invalid {bb}")
        rep.check("E2A_scenario_invariance_gaps", leg.get("is_gt") is False and leg.get("corner") == row["legend_corner"],
                  f"{cid_case}: legend is_gt/corner mismatch")
        if all(isinstance(v, (int, float)) for v in bb):
            x0, y0, x1, y1 = [int(round(v)) for v in bb]
            x0 = max(x0, 0); y0 = max(y0, 0); x1 = min(x1, W - 1); y1 = min(y1, H - 1)
            rep.check("E2A_scenario_invariance_gaps", int(alpha_full[y0:y1 + 1, x0:x1 + 1].sum()) == 0,
                      f"{cid_case}: target ink overlaps legend bbox")
            L["legend_box"] = (x0, y0, x1, y1)
        rep.check("E2C_gap_residual_readback", int(ri.get("missing", {}).get("legend_overlap_curves_px", -1)) == 0,
                  f"{cid_case}: legend_overlap_curves_px != 0")
        # companion ink support at non-overlapped companion samples
        comp_px = arr["companion_full_px"]
        rc_ = np.clip(np.rint(comp_px[:, 0]).astype(int), 0, W - 1)
        rr_ = np.clip(np.rint(comp_px[:, 1]).astype(int), 0, H - 1)
        comp_ov = alpha_full[rr_, rc_] >= 16
        if (~comp_ov).any():
            supp = float(np.mean(luma[rr_[~comp_ov], rc_[~comp_ov]] < 180.0))
        else:
            supp = 1.0
        rep.check("C03_gt_render_readback", supp >= 0.99, f"{cid_case}: E2 companion ink support {supp:.4f}")
        rep.check("C03_gt_render_readback", abs(supp - float(ri.get("missing", {}).get("companion_ink_support", -1))) < 1e-3,
                  f"{cid_case}: E2 companion support != render_info")
        # target visible centre luma in final image
        tvr = np.clip(np.rint(tv_p[:, 1]).astype(int), 0, H - 1)
        tvc = np.clip(np.rint(tv_p[:, 0]).astype(int), 0, W - 1)
        t_l = luma[tvr, tvc]
        rep.check("C03_gt_render_readback", float(np.median(t_l)) <= 130.0 and float(np.mean(t_l < 180.0)) >= 0.999,
                  f"{cid_case}: E2 target visible luma median {np.median(t_l):.2f}")
        # manifest columns
        rep.check("G05_manifest_consistency", int(row["gap_count"]) == len(gaps)
                  and int(row["missing_vertex_count"]) == len(miss_idx)
                  and int(row["n_target_pts_visible"]) == int(vis_mask.sum())
                  and row["legend_corner"] == leg.get("corner"),
                  f"{cid_case}: E2 manifest gap/vertex/legend columns mismatch")
        rep.check("G05_manifest_consistency", abs(float(row["missing_fraction_actual_vertices"]) - float(eg["missing_fraction_actual_vertices"])) < 1e-6
                  and abs(float(row["missing_fraction_actual_ink"]) - float(eg["missing_fraction_actual_ink"])) < 1e-6
                  and abs(float(row["residual_ink_fraction_in_gaps"]) - float(eg["residual_ink_fraction_in_gaps"])) < 1e-6
                  and int(row["n_gt_pts"]) == 322 and int(row["n_curves_gt"]) == 2,
                  f"{cid_case}: E2 manifest numeric columns mismatch")
        rep.check("G05_manifest_consistency", abs(float(row["legend_bbox_px_x0"]) - bb[0]) < 1e-6
                  and abs(float(row["legend_bbox_px_y0"]) - bb[1]) < 1e-6
                  and abs(float(row["legend_bbox_px_x1"]) - bb[2]) < 1e-6
                  and abs(float(row["legend_bbox_px_y1"]) - bb[3]) < 1e-6,
                  f"{cid_case}: E2 manifest legend bbox mismatch")
        rep.check("G05_manifest_consistency", gt.get("caption_claims") == {"n_curves": 2}
                  and eg.get("n_curves_gt") == 2, f"{cid_case}: E2 caption_claims/n_curves")
        metrics.update(actual_columns=actual_cols, actual_vertices=len(miss_idx) / 161.0,
                       actual_ink=frac_ink, residual_ink=resid, flank_pix_frac=flank_pix_frac,
                       ink_dist_max=rb["ink_dist_max"], lw_eff=lw_eff,
                       centerline_luma=float(np.median(t_l)), companion_support=supp,
                       ink_px=int(rb["ink_px_ge128"]), gap_count=len(gaps), missing_vertices=len(miss_idx))
        L["metrics"] = metrics
        return L

    # ---------------- E3 ----------------
    keys_ok = set(arr.keys()) == E3_KEYS
    rep.check(cid, keys_ok, f"{cid_case}: E3 npz keys {sorted(set(arr.keys()) ^ E3_KEYS)}")
    m = int(row["dose_value"])
    bpx = arr["branch_centerlines_px"]; bdata = arr["branch_centerlines_data"]
    epx = arr["branch_endpoints_px"]; edata = arr["branch_endpoints_data"]
    rep.check(cid, bpx.shape == (m, 121, 2) and bdata.shape == (m, 121, 2) and epx.shape == (m, 2) and edata.shape == (m, 2),
              f"{cid_case}: E3 branch shapes {bpx.shape} {epx.shape}")
    rep.check(cid, int(eg.get("branch_count", -1)) == m and int(eg.get("n_branches_gt", -1)) == m
              and int(eg.get("n_vertices_per_branch", -1)) == 121, f"{cid_case}: E3 branch count headers")
    for nm, a in [("branch_centerlines_px", bpx), ("branch_centerlines_data", bdata),
                  ("branch_endpoints_px", epx), ("branch_endpoints_data", edata),
                  ("apex_px", arr["apex_px"]), ("shared_interval_px", arr["shared_interval_px"])]:
        rep.check(cid, np.isfinite(a).all(), f"{cid_case}: E3 {nm} non-finite")
    rep.check(cid, in_bounds_px(bpx.reshape(-1, 2)) and in_bounds_px(epx) and in_bounds_px(arr["apex_px"].reshape(1, 2)),
              f"{cid_case}: E3 px out of bounds")
    rep.check(cid, bdata[:, :, 0].min() >= 0 and bdata[:, :, 0].max() <= 10 and bdata[:, :, 1].min() >= -1.2 and bdata[:, :, 1].max() <= 1.2,
              f"{cid_case}: E3 branch data out of axis range")
    rep.check(cid, np.max(np.abs(bpx - to_px(aff, bdata.reshape(-1, 2)).reshape(bpx.shape))) < 0.01,
              f"{cid_case}: E3 px != affine(data)")
    rep.check(cid, np.array_equal(arr["branch_centerlines_px"], np.round(bpx, 3))
              and np.array_equal(arr["branch_centerlines_data"], np.round(bdata, 6))
              and np.array_equal(arr["branch_endpoints_px"], np.round(epx, 3))
              and np.array_equal(arr["branch_endpoints_data"], np.round(edata, 6)),
              f"{cid_case}: E3 JSON/npz branch mismatch")
    jb = np.asarray(eg["branch_centerlines_px"], dtype=np.float64)
    jd = np.asarray(eg["branch_centerlines_data"], dtype=np.float64)
    rep.check(cid, np.array_equal(jb, np.round(bpx, 3)) and np.array_equal(jd, np.round(bdata, 6)),
              f"{cid_case}: E3 JSON/npz branch mismatch (json round)")
    rep.check(cid, np.array_equal(np.asarray(eg["branch_visible"], bool), arr["branch_visible"].astype(bool))
              and bool(arr["branch_visible"].all()), f"{cid_case}: E3 branch_visible")
    rep.check(cid, np.array_equal(np.asarray(eg["branch_slot"], int), arr["branch_slot"].astype(int))
              and arr["branch_slot"].tolist() == list(range(m)), f"{cid_case}: E3 branch_slot")
    apex_px = arr["apex_px"].astype(float); apex_d = arr["apex_data"].astype(float)
    rep.check(cid, np.allclose(apex_d, np.round(apex_d, 6)) and np.allclose(apex_px, np.round(apex_px, 3)),
              f"{cid_case}: E3 apex rounding")
    rep.check(cid, np.array_equal(np.asarray(eg["apex_px"], float), apex_px)
              and np.array_equal(np.asarray(eg["apex_data"], float), apex_d), f"{cid_case}: E3 apex json/npz")
    rep.check("E3C_shared_interval_ink_caption",
              np.allclose(bpx[:, 0, :], apex_px[None, :], atol=3e-3),
              f"{cid_case}: E3 branch first point != apex_px")
    rep.check("E3C_shared_interval_ink_caption",
              np.allclose(bpx[:, -1, :], epx, atol=3e-3), f"{cid_case}: E3 branch last point != endpoint_px")
    rep.check("E3C_shared_interval_ink_caption", np.allclose(epx, np.round(to_px(aff, edata), 3), atol=3e-3),
              f"{cid_case}: E3 endpoint px != affine(endpoint data)")
    # shared interval
    sh_x = arr["shared_interval_x_data"].astype(float); sh_px = arr["shared_interval_px"].astype(float)
    rep.check("E3C_shared_interval_ink_caption", len(sh_x) == 2 and abs(sh_x[0] - apex_d[0]) < 1e-6,
              f"{cid_case}: E3 shared x start != apex x")
    rep.check("E3C_shared_interval_ink_caption", sh_x[1] > sh_x[0] and sh_x[1] < 5.0,
              f"{cid_case}: E3 shared x range invalid")
    rep.check("E3C_shared_interval_ink_caption",
              np.allclose(sh_px[0], apex_px, atol=3e-3) and abs(sh_px[1][1] - apex_px[1]) < 3e-3
              and abs(sh_px[1][0] - (aff["x_offset"] + aff["x_scale"] * sh_x[1])) < 0.01,
              f"{cid_case}: E3 shared interval px inconsistent")
    # shared interval coincidence: all branches y == y_apex for x <= split
    gx = np.linspace(sh_x[0], sh_x[1], 25)
    all_y = np.stack([np.interp(gx, bdata[k, :, 0], bdata[k, :, 1]) for k in range(m)], axis=0)
    shared_dev_px = float(np.max(np.abs(all_y - apex_d[1]))) * abs(aff["y_scale"])
    rep.check("E3C_shared_interval_ink_caption", shared_dev_px <= 0.5,
              f"{cid_case}: E3 branches not coincident on shared interval (max dev {shared_dev_px:.3f} px)")
    # endpoint separability
    dmin = float("inf")
    for i in range(m):
        for j in range(i + 1, m):
            dmin = min(dmin, float(np.hypot(epx[i, 0] - epx[j, 0], epx[i, 1] - epx[j, 1])))
    rep.check("E3B_branch_separability", dmin >= 15.0, f"{cid_case}: E3 endpoint min sep {dmin:.2f} < 15")
    rep.check("E3B_branch_separability", abs(dmin - float(eg["endpoint_min_sep_px"])) < 0.01,
              f"{cid_case}: E3 endpoint_min_sep_px != recomputed {dmin:.3f}")
    # lengths
    bl = np.asarray(eg["branch_length_px"], float)
    ln = np.array([float(np.sum(np.hypot(np.diff(bpx[k, :, 0]), np.diff(bpx[k, :, 1])))) for k in range(m)])
    rep.check("E3B_branch_separability", np.allclose(bl, np.round(ln, 3), atol=2e-3),
              f"{cid_case}: E3 branch_length_px mismatch")
    # ink support
    alpha = arr["target_alpha"]
    rep.check(cid, alpha.shape == (H, W) and alpha.dtype == np.uint8, f"{cid_case}: E3 target_alpha shape/dtype")
    rc_ = np.clip(np.rint(bpx[:, :, 0]).astype(int), 0, W - 1)
    rr_ = np.clip(np.rint(bpx[:, :, 1]).astype(int), 0, H - 1)
    supp = np.array([float(np.mean(alpha[rr_[k], rc_[k]] >= 128)) for k in range(m)])
    rep.check("E3B_branch_separability", np.all(supp >= 0.99), f"{cid_case}: E3 branch ink support min {supp.min():.3f}")
    rep.check("E3B_branch_separability", np.allclose(np.asarray(eg["branch_ink_support"], float), np.round(supp, 6), atol=1e-6)
              and np.allclose(arr["branch_ink_support"], supp, atol=1e-6),
              f"{cid_case}: E3 branch_ink_support mismatch")
    # merged visible interval recompute
    grid = np.linspace(apex_d[0], float(bdata[:, -1, 0].max()), 4001)
    ys = np.stack([np.interp(grid, bdata[k, :, 0], bdata[k, :, 1]) for k in range(m)], axis=0)
    spread_px = (ys.max(axis=0) - ys.min(axis=0)) * abs(aff["y_scale"])
    over = np.where(spread_px > 3.0)[0]
    if len(over) == 0:
        xm = float(grid[-1])
    elif over[0] == 0:
        xm = float(grid[0])
    else:
        xm = float(grid[over[0] - 1])
    rep.check("E3C_shared_interval_ink_caption", abs(xm - float(eg["visible_merged_x_end_data"])) <= 0.05,
              f"{cid_case}: E3 merged x end mismatch recompute {xm:.4f} vs {eg['visible_merged_x_end_data']}")
    rep.check("E3C_shared_interval_ink_caption",
              abs((aff["x_offset"] + aff["x_scale"] * xm) - float(eg["visible_merged_x_end_px"])) <= 0.5,
              f"{cid_case}: E3 merged x end px mismatch")
    rep.check("E3C_shared_interval_ink_caption", xm >= sh_x[1] - 1e-6, f"{cid_case}: E3 merged end < split")
    # alpha readback
    rb = ink_readback(alpha, [bpx[k] for k in range(m)], aff)
    # apex/endpoint round caps can leave the exact rounded apex pixel with partial alpha (e.g. 115/255):
    # require interior samples >=128 and ALL samples >=64.
    rep.check("C03_gt_render_readback", rb["center_frac_ge128_interior"] >= 0.999 and rb["center_frac_ge64"] >= 0.999,
              f"{cid_case}: E3 branch centre alpha too low (interior>=128 frac {rb['center_frac_ge128_interior']:.4f}, all>=64 frac {rb['center_frac_ge64']:.4f})")
    rep.check("C03_gt_render_readback", rb["ink_dist_max"] <= 2.8,
              f"{cid_case}: E3 ink distance {rb['ink_dist_max']:.3f} > 2.8")
    # trunk width at shared interval centre
    ctr = int(round((sh_px[0][0] + sh_px[1][0]) / 2.0))
    col = alpha[:, ctr].astype(float)
    trunk_lw = float(col.sum() / col.max()) if col.max() > 0 else float("nan")
    rep.check("C03_gt_render_readback", 2.6 <= trunk_lw <= 3.4, f"{cid_case}: E3 trunk effective width {trunk_lw:.3f}")
    cl = luma[rr_.reshape(-1), rc_.reshape(-1)]
    rep.check("C03_gt_render_readback", float(np.median(cl)) <= 130.0 and float(np.mean(cl < 180.0)) >= 0.999,
              f"{cid_case}: E3 centreline luma median {np.median(cl):.2f}")
    # caption / manifest
    rep.check("E3C_shared_interval_ink_caption", gt.get("caption_claims") == {"branch_count": m},
              f"{cid_case}: E3 caption_claims != branch_count")
    rep.check("G05_manifest_consistency", int(row["branch_count"]) == m and int(row["n_branches_gt"]) == m
              and int(row["n_curves_gt"]) == m and int(row["n_gt_pts"]) == m * 121,
              f"{cid_case}: E3 manifest branch columns mismatch")
    rep.check("G05_manifest_consistency", abs(float(row["endpoint_min_sep_px"]) - dmin) < 0.01
              and abs(float(row["branch_ink_support_min"]) - float(supp.min())) < 1e-5
              and abs(float(row["apex_px_x"]) - apex_px[0]) < 1e-3 and abs(float(row["apex_px_y"]) - apex_px[1]) < 1e-3
              and abs(float(row["shared_interval_x0_px"]) - sh_px[0][0]) < 1e-3
              and abs(float(row["shared_interval_x1_px"]) - sh_px[1][0]) < 1e-3
              and abs(float(row["shared_interval_y_px"]) - sh_px[0][1]) < 1e-3
              and abs(float(row["merged_visible_x_end_px"]) - float(eg["visible_merged_x_end_px"])) < 1e-3,
              f"{cid_case}: E3 manifest geometry columns mismatch")
    rep.check("G05_manifest_consistency", int(ri.get("branch_count", -1)) == m, f"{cid_case}: render_info branch_count != m")
    metrics.update(branch_count=m, endpoint_min_sep=dmin, ink_support_min=float(supp.min()),
                   trunk_lw=trunk_lw, center_alpha_min=rb["center_min"], ink_dist_max=rb["ink_dist_max"],
                   centerline_luma=float(np.median(cl)), ink_px=int(rb["ink_px_ge128"]),
                   merged_x_end_px=float(eg["visible_merged_x_end_px"]), shared_x_end_px=float(sh_px[1][0]))
    L["metrics"] = metrics
    return L


# --------------------------------------------------------------------------- #
# scenario-level passes
# --------------------------------------------------------------------------- #
def _group_by_scenario(df: pd.DataFrame) -> dict[int, list[dict]]:
    groups = {}
    for seed, g in df.groupby("scenario_seed", sort=True):
        groups[int(seed)] = g.to_dict("records")
    return groups


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 100 or float(a.std()) == 0 or float(b.std()) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pass_e1(rows: list[dict], ctx: dict, rep: Reporter, csv_rows: list, corr_stats: dict):
    groups = _group_by_scenario(pd.DataFrame(rows))
    exact_bad = 0
    n_exact = 0
    corr_dose_min = 1.0
    corr_style_min = 1.0
    zsha_bad = 0
    s0_bg_std = {"clean": [], "serif_inward": [], "grayscale_scan": []}
    s0_hf = {"clean": [], "serif_inward": [], "grayscale_scan": []}
    s0_exact = {"clean": [], "serif_inward": [], "grayscale_scan": []}
    for seed, grp in groups.items():
        Ls = [evaluate_static_case(r, ctx, rep) for r in grp]
        L0 = Ls[0]
        gt0 = L0["gt"]; arr0 = L0["arr"]
        scen_sha = sha256_bytes((L0["dir"] / "scenario.json").read_bytes())
        scen_inputs = [r["style"] for r in grp]
        # scenario byte equality & GT invariance
        for L in Ls:
            rep.check("E1A_scenario_invariance", sha256_bytes((L["dir"] / "scenario.json").read_bytes()) == scen_sha,
                      f"{L['row']['case_id']}: scenario.json not identical within scenario")
            rep.check("E1A_scenario_invariance", np.array_equal(L["arr"]["centerline_px"], arr0["centerline_px"])
                      and np.array_equal(L["arr"]["centerline_data"], arr0["centerline_data"]),
                      f"{L['row']['case_id']}: E1 centerline differs across doses/styles")
            rep.check("E1A_scenario_invariance", np.array_equal(L["arr"]["evaluable_mask"], arr0["evaluable_mask"])
                      and np.array_equal(L["arr"]["exclude_steep"], arr0["exclude_steep"]),
                      f"{L['row']['case_id']}: E1 evaluable flags differ across doses/styles")
            rep.check("E1A_scenario_invariance", np.array_equal(L["arr"]["column_eval_x_px"], arr0["column_eval_x_px"])
                      and np.array_equal(L["arr"]["column_eval_y_px"], arr0["column_eval_y_px"])
                      and np.array_equal(L["arr"]["column_eval_mask"], arr0["column_eval_mask"]),
                      f"{L['row']['case_id']}: E1 column GT differs across doses/styles")
            rep.check("E1A_scenario_invariance", np.array_equal(L["arr"]["target_alpha"], arr0["target_alpha"]),
                      f"{L['row']['case_id']}: E1 target_alpha differs across doses/styles")
            rep.check("E1A_scenario_invariance", L["gt"]["experiment_gt"]["noise"]["noise_z_sha256"] == gt0["experiment_gt"]["noise"]["noise_z_sha256"],
                      f"{L['row']['case_id']}: noise_z_sha differs")
            rep.check("E1A_scenario_invariance", L["ri"]["noise"]["noise_z_sha256"] == L["gt"]["experiment_gt"]["noise"]["noise_z_sha256"],
                      f"{L['row']['case_id']}: render_info noise_z_sha mismatch")
        # reconstruct Z
        Z = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[1]).standard_normal((640, 960))
        zsha = sha256_bytes(np.ascontiguousarray(Z, dtype="<f8").tobytes())
        if zsha != gt0["experiment_gt"]["noise"]["noise_z_sha256"]:
            zsha_bad += 1
        rep.check("E1B_noise_dose", zsha == gt0["experiment_gt"]["noise"]["noise_z_sha256"],
                  f"scenario {seed}: reconstructed noise Z sha mismatch")
        # index by style/dose
        idx = {(L["row"]["style"], L["row"]["dose_name"]): L for L in Ls}
        # sigma=0 no noise: bg constancy
        region = np.zeros((640, 960), dtype=bool)
        region[60:550, 130:900] = True
        for style in STYLES:
            Lb = idx[(style, "sigma_0")]
            base = Lb["img"]
            near = binary_dilation(Lb["arr"]["target_alpha"] > 0, iterations=3)
            reg = region & ~near
            sd0 = float(luma_of(base)[reg].std()) if reg.any() else 0.0
            hf = base[:, :, 0].astype(np.float64) - gaussian_filter(base[:, :, 0].astype(np.float64), sigma=1.0, mode="nearest")
            hf_sd = float(hf[reg].std()) if reg.any() else 0.0
            exact_frac = float(np.mean((base[reg] == 232).all(axis=1))) if reg.any() else 0.0
            s0_bg_std[style].append(sd0)
            s0_hf[style].append(hf_sd)
            s0_exact[style].append(exact_frac)
            rep.check("E1B_noise_dose", abs(float(Lb["ri"]["noise"]["sigma_actual_bg"]) - 0.0) < 1e-9
                      and float(Lb["ri"]["noise"]["residual_sd_all"]) == 0.0,
                      f"{Lb['row']['case_id']}: sigma=0 suggests noise present in metadata")
            if style in ("clean", "serif_inward"):
                rep.check("E1B_noise_dose", exact_frac >= 0.9999 and sd0 < 1e-9,
                          f"{Lb['row']['case_id']}: sigma=0 background not noise-free (exact232 frac={exact_frac:.5f}, sd={sd0:.4f})")
            else:
                rep.check("E1B_noise_dose", 0.8 <= sd0 <= 2.2 and hf_sd <= 0.65,
                          f"{Lb['row']['case_id']}: sigma=0 scan bg texture looks wrong (sd={sd0:.3f}, hf_sd={hf_sd:.3f})")
        # per style noise checks
        res_by_style: dict[str, dict[str, np.ndarray]] = {}
        for style in STYLES:
            base = idx[(style, "sigma_0")]["img"]
            bg = bg_mask_for_noise(base)
            res_by_style[style] = {}
            prev_sd = 0.0
            for dose_name, sigma in E1_DOSES[1:]:
                Ld = idx[(style, dose_name)]
                img = Ld["img"]
                raw = base.astype(np.float64) + sigma * Z[:, :, None]
                pred = np.rint(np.clip(raw, 0.0, 255.0)).astype(np.uint8)
                mismatch = int(np.sum(pred != img))
                n_exact += img.size
                exact_bad += int(np.any(pred != img))
                rep.check("E1B_noise_dose", mismatch == 0,
                          f"{Ld['row']['case_id']}: exact noise model mismatch pixels={mismatch}")
                resid = img.astype(np.int16) - base.astype(np.int16)
                rb = resid[bg]
                sd_bg = float(rb.std(ddof=0)) if rb.size else 0.0
                sd_all = float(resid.std(ddof=0))
                rec = Ld["ri"]["noise"]; gt_n = Ld["gt"]["experiment_gt"]["noise"]
                rep.check("E1B_noise_dose", abs(sd_bg - float(rec["sigma_actual_bg"])) < 5e-4,
                          f"{Ld['row']['case_id']}: recomputed bg sd {sd_bg:.5f} != recorded {rec['sigma_actual_bg']}")
                rep.check("E1B_noise_dose", abs(sd_all - float(rec["residual_sd_all"])) < 5e-4,
                          f"{Ld['row']['case_id']}: recomputed all sd != recorded")
                rep.check("E1B_noise_dose", abs(sd_bg - float(gt_n["sigma_actual_bg"])) < 1e-6
                          and abs(sd_bg - float(Ld["row"]["noise_sigma_actual_bg"])) < 5e-4,
                          f"{Ld['row']['case_id']}: noise_sigma_actual_bg inconsistent across files")
                rep.check("E1B_noise_dose", abs(sd_bg - sigma) <= max(0.25, 0.06 * sigma),
                          f"{Ld['row']['case_id']}: actual bg sd {sd_bg:.4f} vs nominal {sigma} out of tolerance")
                clip_lo = float(np.mean(raw < 0.0)); clip_hi = float(np.mean(raw > 255.0))
                rep.check("E1B_noise_dose", abs(clip_lo - float(rec["clip_low_frac"])) < 1e-7
                          and abs(clip_hi - float(rec["clip_high_frac"])) < 1e-7,
                          f"{Ld['row']['case_id']}: clip fractions mismatch recomputed")
                rep.check("E1B_noise_dose", abs(float(rec["sigma_nominal"]) - sigma) < 1e-9,
                          f"{Ld['row']['case_id']}: sigma_nominal mismatch")
                rep.check("E1B_noise_dose", sd_bg > prev_sd, f"{Ld['row']['case_id']}: actual sd not increasing ({sd_bg} <= {prev_sd})")
                prev_sd = sd_bg
                res_by_style[style][dose_name] = resid[:, :, 0][bg].astype(np.float64)
                csv_rows.append({
                    "case_id": Ld["row"]["case_id"], "split": Ld["row"]["split"], "experiment": "E1_localization",
                    "dose_name": dose_name, "dose_value": sigma, "style": style,
                    "scenario_seed": seed, "scenario_type": Ld["row"]["scenario_type"],
                    "noise_sigma_nominal": sigma, "noise_sigma_actual_bg": round(sd_bg, 6),
                    "noise_residual_sd_all": round(sd_all, 6),
                    "noise_clip_low_frac": float(rec["clip_low_frac"]),
                    "noise_clip_high_frac": float(rec["clip_high_frac"]),
                    "bg_pixel_count": int(bg.sum()),
                    "centerline_luma_median": Ld["metrics"]["centerline_luma"],
                    "ink_px_ge128": Ld["metrics"]["ink_px"],
                    "n_eval_pts": Ld["metrics"]["n_eval"], "n_column_eval": Ld["metrics"]["n_col_eval"],
                    "figure_sha256": Ld["row"]["sha256"], "png_bytes": Ld["row"]["figure_bytes"],
                })
            # also sigma=0 row in csv
            Lz = idx[(style, "sigma_0")]
            csv_rows.append({
                "case_id": Lz["row"]["case_id"], "split": Lz["row"]["split"], "experiment": "E1_localization",
                "dose_name": "sigma_0", "dose_value": 0.0, "style": style, "scenario_seed": seed,
                "scenario_type": Lz["row"]["scenario_type"], "noise_sigma_nominal": 0.0,
                "noise_sigma_actual_bg": 0.0, "noise_residual_sd_all": 0.0, "noise_clip_low_frac": 0.0,
                "noise_clip_high_frac": 0.0, "bg_pixel_count": int(bg.sum()),
                "centerline_luma_median": Lz["metrics"]["centerline_luma"],
                "ink_px_ge128": Lz["metrics"]["ink_px"],
                "n_eval_pts": Lz["metrics"]["n_eval"], "n_column_eval": Lz["metrics"]["n_col_eval"],
                "figure_sha256": Lz["row"]["sha256"], "png_bytes": Lz["row"]["figure_bytes"],
            })
        # correlation across doses (same style)
        for style in STYLES:
            r = res_by_style[style]
            for a, b in [("sigma_2", "sigma_4"), ("sigma_4", "sigma_6"), ("sigma_6", "sigma_9"),
                         ("sigma_4", "sigma_9"), ("sigma_2", "sigma_9")]:
                cv = _corr(r[a], r[b])
                corr_dose_min = min(corr_dose_min, cv)
                rep.check("E1B_noise_dose", np.isfinite(cv) and cv >= 0.98,
                          f"scenario {seed}/{style}: Z corr {a}-{b} = {cv:.4f} < 0.98")
            cv1 = _corr(r["sigma_1"], r["sigma_4"])
            rep.check("E1B_noise_dose", np.isfinite(cv1) and cv1 >= 0.94,
                      f"scenario {seed}/{style}: Z corr sigma_1-sigma_4 = {cv1:.4f} < 0.94")
        # correlation across styles at sigma_4 (common bg mask)
        p4 = {}
        for style in STYLES:
            L4 = idx[(style, "sigma_4")]
            b4 = idx[(style, "sigma_0")]["img"]
            p4[style] = (L4["img"].astype(np.int16) - b4.astype(np.int16))[:, :, 0], bg_mask_for_noise(b4)
        for a, b in [("clean", "serif_inward"), ("clean", "grayscale_scan"), ("serif_inward", "grayscale_scan")]:
            ra, ma = p4[a]; rb_, mb = p4[b]
            common = ma & mb
            cv = _corr(ra[common].astype(float), rb_[common].astype(float))
            corr_style_min = min(corr_style_min, cv)
            rep.check("E1B_noise_dose", np.isfinite(cv) and cv >= 0.995,
                      f"scenario {seed}: cross-style Z corr {a}-{b} = {cv:.4f} < 0.995")
    corr_stats.update({"e1_z_corr_dose_min": round(float(corr_dose_min), 6),
                       "e1_z_corr_style_min": round(float(corr_style_min), 6),
                       "e1_exact_model_mismatch_cases": int(exact_bad),
                       "e1_exact_model_pixels_checked": int(n_exact),
                       "e1_zsha_bad_scenarios": int(zsha_bad),
                       "e1_sigma0_bg_std": {k: [round(float(min(v)), 6), round(float(max(v)), 6)] for k, v in s0_bg_std.items()},
                       "e1_sigma0_hf_std": {k: [round(float(min(v)), 6), round(float(max(v)), 6)] for k, v in s0_hf.items()},
                       "e1_sigma0_exact_bg_fraction": {k: [round(float(min(v)), 6), round(float(max(v)), 6)] for k, v in s0_exact.items()}})


def pass_e2(rows: list[dict], ctx: dict, rep: Reporter, csv_rows: list, stats: dict):
    groups = _group_by_scenario(pd.DataFrame(rows))
    legend_bbox_var = 0
    changed_outside = 0
    legend_crop_var = 0
    gap_growth_ok = True
    for seed, grp in groups.items():
        Ls = [evaluate_static_case(r, ctx, rep) for r in grp]
        L0 = Ls[0]
        arr0 = L0["arr"]
        scen_sha = sha256_bytes((L0["dir"] / "scenario.json").read_bytes())
        stype = L0["row"]["scenario_type"]
        for L in Ls:
            rep.check("E2A_scenario_invariance_gaps", sha256_bytes((L["dir"] / "scenario.json").read_bytes()) == scen_sha,
                      f"{L['row']['case_id']}: scenario.json differs within scenario")
            rep.check("E2A_scenario_invariance_gaps",
                      np.array_equal(L["arr"]["target_full_px"], arr0["target_full_px"])
                      and np.array_equal(L["arr"]["target_full_data"], arr0["target_full_data"])
                      and np.array_equal(L["arr"]["companion_full_px"], arr0["companion_full_px"]),
                      f"{L['row']['case_id']}: E2 full/companion geometry differs across doses/styles")
            rep.check("E2A_scenario_invariance_gaps", np.array_equal(L["arr"]["target_alpha_full"], arr0["target_alpha_full"]),
                      f"{L['row']['case_id']}: E2 target_alpha_full differs across doses/styles")
            rep.check("E2A_scenario_invariance_gaps", np.array_equal(L["arr"]["target_col_x_px"], arr0["target_col_x_px"])
                      and np.array_equal(L["arr"]["target_col_y_px"], arr0["target_col_y_px"]),
                      f"{L['row']['case_id']}: E2 column GT differs across doses/styles")
        idx = {(L["row"]["dose_name"], L["row"]["style"]): L for L in Ls}
        dose_names = [d for d, _ in E2_DOSES]
        # --- per dose/style: alpha_visible, gaps etc identical across styles ---
        for dn in dose_names:
            a3 = [idx[(dn, st)] for st in STYLES]
            for L in a3[1:]:
                rep.check("E2A_scenario_invariance_gaps",
                          np.array_equal(L["arr"]["target_alpha_visible"], a3[0]["arr"]["target_alpha_visible"])
                          and np.array_equal(L["arr"]["target_visible_px"], a3[0]["arr"]["target_visible_px"])
                          and np.array_equal(L["arr"]["missing_vertex_indices"], a3[0]["arr"]["missing_vertex_indices"])
                          and np.array_equal(L["arr"]["gap_mask"], a3[0]["arr"]["gap_mask"]),
                          f"{L['row']['case_id']}: E2 dose {dn} GT/alpha differs across styles")
                rep.check("E2A_scenario_invariance_gaps",
                          np.array_equal(L["arr"]["target_col_visible"], a3[0]["arr"]["target_col_visible"]),
                          f"{L['row']['case_id']}: target_col_visible differs across styles")
                rep.check("E2A_scenario_invariance_gaps", L["gt"]["experiment_gt"]["gaps"] == a3[0]["gt"]["experiment_gt"]["gaps"],
                          f"{L['row']['case_id']}: gaps differ across styles")
        # --- gap plan growth & fixed anchors ---
        plan = {}
        for dn in dose_names:
            g = idx[(dn, "clean")]["gt"]["experiment_gt"]["gaps"]
            plan[dn] = [(int(x["vertex_start"]), int(x["vertex_end"])) for x in g]
        exp_cnt = [GAP_COUNT_EXPECT[d] for d in dose_names]
        got_cnt = [len(plan[d]) for d in dose_names]
        rep.check("E2A_scenario_invariance_gaps", got_cnt == exp_cnt, f"scenario {seed}: gap counts {got_cnt} != {exp_cnt}")
        rep.check("E2B_missing_dose", got_cnt == exp_cnt, f"scenario {seed}: gap counts {got_cnt} != {exp_cnt}")
        exp_mv = [MISSING_VERTEX_EXPECT[d] for d in dose_names]
        got_mv = [int(idx[(dn, "clean")]["arr"]["missing_vertex_indices"].size) for dn in dose_names]
        rep.check("E2B_missing_dose", got_mv == exp_mv, f"scenario {seed}: missing vertices {got_mv} != {exp_mv}")
        # nested growth: each gap at dose i contained in a gap at dose i+1 with same centre
        for i in range(len(dose_names) - 1):
            a = plan[dose_names[i]]; b = plan[dose_names[i + 1]]
            for (s0, e0) in a:
                match = False
                for (s1, e1) in b:
                    c0 = 0.5 * (s0 + e0); c1 = 0.5 * (s1 + e1)
                    if abs(c0 - c1) <= 0.5 + 1e-9 and s1 <= s0 and e1 >= e0:
                        match = True
                        break
                if not match:
                    gap_growth_ok = False
                    rep.fail("E2A_scenario_invariance_gaps",
                             f"scenario {seed}: gap {(s0,e0)} at {dose_names[i]} not contained in {dose_names[i+1]} plan {b}")
        # --- per dose & style: metrics, monotonic actual fractions, f=0 ---
        frac_by_dose = {}
        ink_by_dose = {}
        for dn, f_nom in E2_DOSES:
            for st in STYLES:
                L = idx[(dn, st)]
                m = L["metrics"]; eg = L["gt"]["experiment_gt"]
                rep.check("E2B_missing_dose", abs(m["actual_columns"] - f_nom) <= 0.02,
                          f"{L['row']['case_id']}: actual columns {m['actual_columns']:.4f} vs nominal {f_nom} > 0.02")
                rep.check("E2B_missing_dose", abs(m["actual_vertices"] - f_nom) <= 0.01,
                          f"{L['row']['case_id']}: actual vertices {m['actual_vertices']:.4f} vs nominal {f_nom} > 0.01")
                rep.check("E2B_missing_dose", int(m["gap_count"]) == GAP_COUNT_EXPECT[dn]
                          and int(m["missing_vertices"]) == MISSING_VERTEX_EXPECT[dn],
                          f"{L['row']['case_id']}: gap_count/missing_vertices != expected")
                rep.check("E2B_missing_dose", abs(float(L["ri"]["missing"]["fraction_actual_columns"]) - m["actual_columns"]) < 1e-6
                          and abs(float(L["ri"]["missing"]["fraction_actual_vertices"]) - m["actual_vertices"]) < 1e-6
                          and abs(float(L["ri"]["missing"]["fraction_actual_ink"]) - m["actual_ink"]) < 1e-6,
                          f"{L['row']['case_id']}: render_info missing block mismatch")
                rep.check("E2B_missing_dose", abs(float(L["row"]["missing_fraction_nominal"]) - f_nom) < 1e-9
                          and abs(float(L["row"]["missing_fraction_actual"]) - m["actual_columns"]) < 1e-6,
                          f"{L['row']['case_id']}: manifest missing columns mismatch")
                frac_by_dose.setdefault(dn, []).append(m["actual_columns"])
                ink_by_dose.setdefault(dn, []).append(m["actual_ink"])
                csv_rows.append({
                    "case_id": L["row"]["case_id"], "split": L["row"]["split"], "experiment": "E2_residual",
                    "dose_name": dn, "dose_value": f_nom, "style": st, "scenario_seed": seed,
                    "scenario_type": stype, "missing_fraction_nominal": f_nom,
                    "missing_fraction_actual_columns": round(m["actual_columns"], 6),
                    "missing_fraction_actual_vertices": round(m["actual_vertices"], 6),
                    "missing_fraction_actual_ink": round(m["actual_ink"], 6),
                    "residual_ink_fraction_in_gaps": round(m["residual_ink"], 6),
                    "flank_pixel_fraction": round(m["flank_pix_frac"], 6),
                    "gap_count": int(m["gap_count"]), "missing_vertex_count": int(m["missing_vertices"]),
                    "companion_ink_support": round(m["companion_support"], 6),
                    "centerline_luma_median": m["centerline_luma"], "ink_px_ge128": int(m["ink_px"]),
                    "figure_sha256": L["row"]["sha256"], "png_bytes": L["row"]["figure_bytes"],
                })
        # strict monotonicity of actual columns and ink across doses (per style)
        for st in STYLES:
            seq = [idx[(dn, st)]["metrics"]["actual_columns"] for dn in dose_names]
            rep.check("E2B_missing_dose", all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)),
                      f"scenario {seed}/{st}: actual columns not strictly increasing {seq}")
            seqi = [idx[(dn, st)]["metrics"]["actual_ink"] for dn in dose_names]
            rep.check("E2B_missing_dose", all(seqi[i] < seqi[i + 1] for i in range(len(seq) - 1)),
                      f"scenario {seed}/{st}: actual ink not strictly increasing {seqi}")
            # f=0
            Lz = idx[("missing_000", st)]
            rep.check("E2A_scenario_invariance_gaps", int(Lz["metrics"]["gap_count"]) == 0
                      and np.array_equal(Lz["arr"]["target_alpha_full"], Lz["arr"]["target_alpha_visible"])
                      and bool(Lz["arr"]["target_visible_mask"].all()),
                      f"{Lz['row']['case_id']}: f=0 has removal")
        # --- legend & only-target-ink change checks (per style) ---
        for st in STYLES:
            boxes = set()
            crops = []
            for dn in dose_names:
                L = idx[(dn, st)]
                bb = tuple(L["gt"]["experiment_gt"]["legend"]["bbox_px"])
                boxes.add(bb)
                x0, y0, x1, y1 = [int(round(v)) for v in bb]
                crops.append(L["img"][max(y0, 0):min(y1, 639) + 1, max(x0, 0):min(x1, 959) + 1].copy())
            if len(boxes) != 1:
                legend_bbox_var += 1
                rep.fail("E2A_scenario_invariance_gaps", f"scenario {seed}/{st}: legend bbox varies across doses {boxes}")
            for c in crops[1:]:
                if not np.array_equal(c, crops[0]):
                    legend_crop_var += 1
                    rep.fail("E2A_scenario_invariance_gaps", f"scenario {seed}/{st}: legend pixels vary across doses")
            # changed pixels vs f=0 must be within gap column bands +-4
            Lf0 = idx[("missing_000", st)]
            img0 = Lf0["img"].astype(np.int16)
            for dn in dose_names[1:]:
                L = idx[(dn, st)]
                img = L["img"].astype(np.int16)
                diff = np.any(img != img0, axis=2)
                cols = np.where(diff.any(axis=0))[0]
                allowed = np.zeros(960, bool)
                for g in L["gt"]["experiment_gt"]["gaps"]:
                    allowed[max(int(g["px_col_start"]) - 4, 0):min(int(g["px_col_end"]) + 5, 960)] = True
                outside = int((~allowed[cols]).sum()) if len(cols) else 0
                if outside:
                    changed_outside += outside
                    rep.fail("E2A_scenario_invariance_gaps",
                             f"{L['row']['case_id']}: {outside} changed columns outside gap bands+-4")
                rep.check("E2A_scenario_invariance_gaps", len(cols) > 0, f"{L['row']['case_id']}: no pixels changed vs f=0")
    stats.update({"e2_legend_bbox_varying_scenarios": int(legend_bbox_var),
                  "e2_legend_crop_varying": int(legend_crop_var),
                  "e2_changed_columns_outside_gap_band": int(changed_outside),
                  "e2_gap_growth_nested_ok": bool(gap_growth_ok)})


def pass_e3(rows: list[dict], ctx: dict, rep: Reporter, csv_rows: list, stats: dict):
    groups = _group_by_scenario(pd.DataFrame(rows))
    prefix_bad = 0
    comp_bad = 0
    n_comp = 0
    for seed, grp in groups.items():
        Ls = [evaluate_static_case(r, ctx, rep) for r in grp]
        L0 = Ls[0]
        scen_sha = sha256_bytes((L0["dir"] / "scenario.json").read_bytes())
        for L in Ls:
            rep.check("E3A_scenario_invariance_prefix", sha256_bytes((L["dir"] / "scenario.json").read_bytes()) == scen_sha,
                      f"{L['row']['case_id']}: scenario.json differs within scenario")
        idx = {(int(L["row"]["dose_value"]), L["row"]["style"]): L for L in Ls}
        ms = [m for _, m in E3_DOSES]
        # same scene, same dose: 3 styles identical GT & alpha
        for m in ms:
            a3 = [idx[(m, st)] for st in STYLES]
            for L in a3[1:]:
                rep.check("E3A_scenario_invariance_prefix",
                          np.array_equal(L["arr"]["branch_centerlines_px"], a3[0]["arr"]["branch_centerlines_px"])
                          and np.array_equal(L["arr"]["branch_centerlines_data"], a3[0]["arr"]["branch_centerlines_data"])
                          and np.array_equal(L["arr"]["target_alpha"], a3[0]["arr"]["target_alpha"])
                          and np.array_equal(L["arr"]["branch_endpoints_px"], a3[0]["arr"]["branch_endpoints_px"])
                          and np.array_equal(L["arr"]["shared_interval_px"], a3[0]["arr"]["shared_interval_px"])
                          and np.array_equal(L["arr"]["apex_px"], a3[0]["arr"]["apex_px"]),
                          f"{L['row']['case_id']}: E3 GT/alpha differs across styles at m={m}")
            # connected components in right strip (on target_alpha; style independent)
            L = a3[0]
            alpha = L["arr"]["target_alpha"]
            bpx = L["arr"]["branch_centerlines_px"]
            split_px = float(L["arr"]["shared_interval_px"][1][0])
            min_end = float(L["arr"]["branch_endpoints_px"][:, 0].min())
            c0 = int(split_px + 0.55 * (min_end - split_px))
            lab, ncomp = label(alpha[:, c0:] >= 128, structure=np.ones((3, 3), int))
            sizes = np.bincount(lab.ravel())[1:]
            n_eff = int((sizes >= 20).sum())
            n_comp += 1
            if n_eff != m:
                comp_bad += 1
                rep.fail("E3B_branch_separability", f"{L['row']['case_id']}: right-strip components {n_eff} != m={m}")
            rep.check("E3B_branch_separability", n_eff == m, f"{L['row']['case_id']}: component count mismatch")
            # keep metrics for CSV: use clean case
            Lc = idx[(m, "clean")]
            mm = dict(Lc["metrics"])
            mm["components_right_strip"] = n_eff
            csv_rows.append({
                "case_id": Lc["row"]["case_id"], "split": Lc["row"]["split"], "experiment": "E3_discrete",
                "dose_name": Lc["row"]["dose_name"], "dose_value": m, "style": "clean",
                "scenario_seed": seed, "scenario_type": Lc["row"]["scenario_type"],
                "branch_count": m, "endpoint_min_sep_px": round(mm["endpoint_min_sep"], 3),
                "branch_ink_support_min": round(mm["ink_support_min"], 6),
                "components_right_strip": n_eff, "trunk_lw_px": round(mm["trunk_lw"], 3),
                "center_alpha_min": mm["center_alpha_min"], "ink_dist_max": round(mm["ink_dist_max"], 4),
                "centerline_luma_median": mm["centerline_luma"], "ink_px_ge128": int(mm["ink_px"]),
                "merged_visible_x_end_px": round(mm["merged_x_end_px"], 3),
                "shared_interval_x_end_px": round(mm["shared_x_end_px"], 3),
                "figure_sha256": Lc["row"]["sha256"], "png_bytes": Lc["row"]["figure_bytes"],
            })
        # ---- prefix property across doses (clean = any style since same GT) ----
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                m1, m2 = ms[i], ms[j]
                a1 = idx[(m1, "clean")]["arr"]; a2 = idx[(m2, "clean")]["arr"]
                ok = (
                    np.array_equal(a1["branch_centerlines_px"], a2["branch_centerlines_px"][:m1])
                    and np.array_equal(a1["branch_centerlines_data"], a2["branch_centerlines_data"][:m1])
                    and np.array_equal(a1["branch_endpoints_px"], a2["branch_endpoints_px"][:m1])
                    and np.array_equal(a1["apex_px"], a2["apex_px"])
                    and np.array_equal(a1["shared_interval_px"], a2["shared_interval_px"])
                )
                if not ok:
                    prefix_bad += 1
                    rep.fail("E3A_scenario_invariance_prefix", f"scenario {seed}: prefix m={m1} not preserved in m={m2}")
                rep.check("E3A_scenario_invariance_prefix", ok, f"scenario {seed}: prefix mismatch {m1}->{m2}")
        # scenario-level "only m changes": scenario fan slot definition same for all 18? scenario bytes same already.
        sc0 = L0["sc"]
        rep.check("E3A_scenario_invariance_prefix", "fan" in sc0 and int(sc0["fan"]["n_vertices_per_branch"]) == 121
                  and len(sc0["fan"]["slot_x_end"]) == 8 and len(sc0["fan"]["slot_y_end"]) == 8,
                  f"scenario {seed}: scenario fan definition malformed")
        # all branch counts present & equal dose
        got_m = sorted(set(int(L["row"]["dose_value"]) for L in Ls))
        rep.check("E3B_branch_separability", got_m == ms, f"scenario {seed}: dose values {got_m} != {ms}")
    stats.update({"e3_prefix_mismatches": int(prefix_bad), "e3_component_mismatches": int(comp_bad),
                  "e3_component_checks": int(n_comp)})


# --------------------------------------------------------------------------- #
# reproducibility pass
# --------------------------------------------------------------------------- #
_REPRO: dict[str, Any] = {}


def _repro_init(root_str: str):
    root = Path(root_str)
    cfg_path = root / "validation_v22" / "configs" / "synth3_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    b = load_builder(root)
    _REPRO.clear()
    _REPRO.update({
        "root": root, "out": root / "data" / "figs" / "synth3", "cfg": cfg, "builder": b,
        "gen_sha": sha256_file(root / "validation_v22" / "scripts" / "build_synth3.py"),
        "cfg_sha": sha256_file(cfg_path),
    })


def _repro_one(task: dict) -> dict:
    root = _REPRO["root"]; out = _REPRO["out"]; cfg = _REPRO["cfg"]; b = _REPRO["builder"]
    payload = b.build_case_payload(task, cfg, _REPRO["gen_sha"], _REPRO["cfg_sha"])
    files = payload["files"]
    regen_png_sha = sha256_bytes(files["figure.png"])
    case_dir = out / task["path"]
    mism = []
    for f in REQUIRED_FILES:
        p = case_dir / f
        if not p.exists():
            mism.append(f + ":missing")
            continue
        if sha256_bytes(p.read_bytes()) != sha256_bytes(files[f]):
            mism.append(f)
    return {
        "case_id": task["case_id"], "split": task["split"], "experiment": task["experiment"],
        "dose_name": task["dose_name"], "style": task["style"],
        "case_seed": task["case_seed"], "scenario_seed": task["scenario_seed"],
        "expected_figure_sha256": task.get("expected_sha", ""),
        "regenerated_figure_sha256": regen_png_sha,
        "png_match": True,  # filled by caller comparing manifest
        "all_files_match": len(mism) == 0,
        "mismatched_files": ";".join(mism),
        "_regen_png": regen_png_sha,
    }


def pass_repro(rows: list[dict], ctx: dict, rep: Reporter, mode: str, workers: int,
               csv_out: Path) -> dict:
    if mode == "none":
        return {"mode": "none", "n_checked": 0, "n_png_match": 0, "n_all_files_match": 0}
    b = ctx["builder"]
    cfg = ctx["cfg"]
    splits = ctx["splits"]
    all_tasks = b.enumerate_tasks(cfg, splits)
    by_id = {t["case_id"]: t for t in all_tasks}
    if mode == "all":
        sel = all_tasks
    else:
        # deterministic stratified sample: for each (split, exp, dose, style) one scene
        nsc = {sp: int(cfg["splits"][sp]["n_scenes_per_experiment"]) for sp in splits}
        ids = []
        for sp in splits:
            for ei, exp in enumerate(EXP_ORDER):
                for di, dose in enumerate(cfg["experiments"][exp]["doses"]):
                    for si, style in enumerate(STYLES):
                        s = (di * 7 + si * 3 + ei * 2) % nsc[sp]
                        cid = f"s3_{sp}_{exp}_{dose['name']}_{style}_c"
                        hit = [t for t in all_tasks if t["split"] == sp and t["experiment"] == exp
                               and t["dose_name"] == dose["name"] and t["style"] == style
                               and t["scene_index"] == s]
                        assert len(hit) == 1
                        ids.append(hit[0]["case_id"])
        sel = [by_id[c] for c in ids]
    expected_sha = {r["case_id"]: r["sha256"] for r in rows}
    for t in sel:
        t["expected_sha"] = expected_sha.get(t["case_id"], "")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=max(1, workers), initializer=_repro_init, initargs=(str(ctx["root"]),)) as ex:
        futs = [ex.submit(_repro_one, t) for t in sel]
        for i, fut in enumerate(as_completed(futs)):
            try:
                results.append(fut.result())
            except Exception:
                results.append({"case_id": "?", "all_files_match": False, "mismatched_files": "exception",
                                "traceback": traceback.format_exc(), "_regen_png": ""})
            if (i + 1) % 200 == 0 or i + 1 == len(futs):
                print(f"[validate] repro {i+1}/{len(futs)} ({time.time()-t0:.1f}s)", flush=True)
    for r in results:
        r["png_match"] = (r["regenerated_figure_sha256"] == expected_sha.get(r["case_id"], ""))
        rep.check("R01_reproducibility", r["png_match"], f"{r['case_id']}: regenerated figure sha != manifest")
        rep.check("R01_reproducibility", r["all_files_match"], f"{r['case_id']}: files differ on rebuild: {r.get('mismatched_files')}")
    out_rows = []
    for r in sorted(results, key=lambda x: x["case_id"]):
        out_rows.append({k: v for k, v in r.items() if not k.startswith("_") and k != "traceback"})
    pd.DataFrame(out_rows).to_csv(csv_out, index=False, encoding="utf-8", lineterminator="\n")
    return {
        "mode": mode,
        "n_checked": int(len(results)),
        "n_png_match": int(sum(1 for r in results if r["png_match"])),
        "n_all_files_match": int(sum(1 for r in results if r["all_files_match"])),
        "all_ok": all(r["png_match"] and r["all_files_match"] for r in results),
        "elapsed_seconds": round(time.time() - t0, 2),
        "csv": csv_out.name,
    }


# --------------------------------------------------------------------------- #
# global checks
# --------------------------------------------------------------------------- #
def global_checks(ctx: dict, rep: Reporter) -> dict:
    root = ctx["root"]; out = ctx["out"]; cfg = ctx["cfg"]; b = ctx["builder"]
    splits = ctx["splits"]
    info: dict[str, Any] = {}

    # ---- manifest ----
    man = pd.read_csv(out / "manifest.csv")
    ctx["manifest"] = man
    rep.check("G05_manifest_consistency", list(man.columns) == b.MANIFEST_COLUMNS,
              f"manifest columns differ from frozen list: {set(man.columns) ^ set(b.MANIFEST_COLUMNS)}")
    rep.check("G05_manifest_consistency", man["case_id"].is_unique and man["path"].is_unique,
              "manifest case_id/path not unique")
    rows = man.to_dict("records")
    ctx["rows"] = rows
    sel = man[man["split"].isin(splits)].reset_index(drop=True)
    info["n_rows_manifest"] = int(len(man))
    info["n_rows_selected"] = int(len(sel))

    # ---- expected tasks (counts, doses, seeds, styles, scenario sharing, assignment) ----
    tasks = b.enumerate_tasks(cfg, splits)
    rep.check("G02_counts_dose_grid", len(sel) == len(tasks),
              f"selected manifest rows {len(sel)} != expected tasks {len(tasks)}")
    exp_counts = {}
    for sp in splits:
        nsc = int(cfg["splits"][sp]["n_scenes_per_experiment"])
        for exp in EXP_ORDER:
            n = len([t for t in tasks if t["split"] == sp and t["experiment"] == exp])
            exp_counts[f"{sp}/{exp}"] = n
            rep.check("G02_counts_dose_grid", n == 6 * nsc * 3, f"{sp}/{exp}: {n} != {6*nsc*3}")
            for dn, dv in (E1_DOSES if exp == "E1_localization" else E2_DOSES if exp == "E2_residual" else E3_DOSES):
                k = len([t for t in tasks if t["split"] == sp and t["experiment"] == exp and t["dose_name"] == dn])
                rep.check("G02_counts_dose_grid", k == nsc * 3, f"{sp}/{exp}/{dn}: {k} != {nsc*3}")
                kk = len(set(t["scenario_seed"] for t in tasks if t["split"] == sp and t["experiment"] == exp and t["dose_name"] == dn))
                rep.check("G02_counts_dose_grid", kk == nsc, f"{sp}/{exp}/{dn}: {kk} scenarios != {nsc}")
    info["expected_counts_by_split_experiment"] = exp_counts
    info["total_cases_expected"] = int(sum(exp_counts.values()))
    info["n_scenarios_expected"] = int(len(set(t["scenario_seed"] for t in tasks)))

    # match row-by-row against enumerator (case seed assignment / canonical order)
    sel_sorted = sel.sort_values("case_seed").reset_index(drop=True)
    rep.check("G03_seeds_assignment", [r["case_id"] for r in sel_sorted.to_dict("records")] == [t["case_id"] for t in tasks],
              "manifest case_id order/set != enumerator")
    for i, t in enumerate(tasks):
        if i >= len(sel_sorted):
            break
        r = sel_sorted.iloc[i].to_dict()
        ok = (r["experiment"] == t["experiment"] and r["split"] == t["split"]
              and r["dose_name"] == t["dose_name"] and abs(float(r["dose_value"]) - float(t["dose_value"])) < 1e-9
              and r["style"] == t["style"] and int(r["case_seed"]) == int(t["case_seed"])
              and int(r["scenario_seed"]) == int(t["scenario_seed"]) and int(r["scenario_rep"]) == int(t["scenario_rep"])
              and int(r["scene_index"]) == int(t["scene_index"]) and r["scenario_type"] == t["scenario_type"]
              and r["path"] == t["path"])
        if not ok:
            rep.fail("G03_seeds_assignment", f"manifest row {i} != enumerator: {r['case_id']} vs {t['case_id']}")
            if rep.n_fail("G03_seeds_assignment") > 20:
                break
    sel_sorted["case_seed"] = sel_sorted["case_seed"].astype(int)
    sel_sorted["scenario_seed"] = sel_sorted["scenario_seed"].astype(int)
    rep.check("G03_seeds_assignment", sel_sorted["case_seed"].is_monotonic_increasing,
              "case_seed not monotone in canonical order")

    # seed uniqueness & pools
    for sp in splits:
        sub = sel[sel["split"] == sp]
        cs = sub["case_seed"].astype(int); ss = sub["scenario_seed"].astype(int)
        cpool = cfg["seed_pools"][sp]["case"]; spool = cfg["seed_pools"][sp]["scenario"]
        rep.check("G03_seeds_assignment", cs.is_unique, f"{sp}: case seeds not unique")
        rep.check("G03_seeds_assignment", len(set(ss)) == 3 * int(cfg["splits"][sp]["n_scenes_per_experiment"]),
                  f"{sp}: scenario seeds not unique per scenario ({len(set(ss))})")
        rep.check("G03_seeds_assignment", cs.min() >= cpool[0] and cs.max() <= cpool[1],
                  f"{sp}: case seeds outside pool [{cs.min()},{cs.max()}]")
        rep.check("G03_seeds_assignment", ss.min() >= spool[0] and ss.max() <= spool[1],
                  f"{sp}: scenario seeds outside pool [{ss.min()},{ss.max()}]")
        n_exp_cases = 6 * int(cfg["splits"][sp]["n_scenes_per_experiment"]) * 3 * 3
        n_exp_scen = 3 * int(cfg["splits"][sp]["n_scenes_per_experiment"])
        rep.check("G03_seeds_assignment", len(cs) == n_exp_cases and len(set(cs)) == n_exp_cases,
                  f"{sp}: case seed count {len(cs)} != {n_exp_cases}")
        rep.check("G03_seeds_assignment", len(set(ss)) == n_exp_scen and ss.min() == spool[0]
                  and ss.max() == spool[0] + n_exp_scen - 1,
                  f"{sp}: scenario seed count/range unexpected ({len(set(ss))}, {ss.min()}..{ss.max()})")
        info.setdefault("seed_ranges", {})[sp] = {
            "case": [int(cs.min()), int(cs.max())], "case_pool": cpool,
            "scenario": [int(ss.min()), int(ss.max())], "scenario_pool": spool,
            "n_case_seeds": int(len(cs)), "n_scenario_seeds": int(len(set(ss))),
        }
        # scenario grouping: each scenario -> 18 cases: 6 doses x 3 styles, 3 styles per dose share scenario
        for seed, g in sub.groupby("scenario_seed"):
            if len(g) != 18 or g["dose_name"].nunique() != 6 or g["style"].nunique() != 3:
                rep.fail("G03_seeds_assignment", f"{sp}: scenario {seed} has {len(g)} cases, doses {g['dose_name'].nunique()}, styles {g['style'].nunique()}")
                continue
            if g["case_seed"].nunique() != 18:
                rep.fail("G03_seeds_assignment", f"{sp}: scenario {seed} case seeds not distinct")
            if g["experiment"].nunique() != 1 or g["scene_index"].nunique() != 1:
                rep.fail("G03_seeds_assignment", f"{sp}: scenario {seed} spans experiments/scene idx")
            rep.check("G03_seeds_assignment", g["scenario_rep"].nunique() == 3 and set(g["scenario_rep"]) == {0, 1, 2},
                      f"{sp}: scenario {seed} scenario_rep not 0/1/2")
            for dn, gg in g.groupby("dose_name"):
                if gg["style"].nunique() != 3 or gg["case_seed"].nunique() != 3:
                    rep.fail("G03_seeds_assignment", f"{sp}: scenario {seed}/{dn} not 3 distinct styles/case seeds")
    # cross-split disjointness
    all_cs = sel["case_seed"].astype(int); all_ss = sel["scenario_seed"].astype(int)
    rep.check("G03_seeds_assignment", all_cs.is_unique, "global case seeds not unique")
    rep.check("G03_seeds_assignment", all_ss.nunique() == info["n_scenarios_expected"],
              f"global scenario seed count {all_ss.nunique()} != {info['n_scenarios_expected']}")
    rep.check("G03_seeds_assignment", len(set(all_cs) & set(all_ss)) == 0, "case and scenario seed pools overlap")
    if len(splits) > 1:
        a = set(sel[sel["split"] == splits[0]]["case_seed"].astype(int)); bset = set(sel[sel["split"] == splits[1]]["case_seed"].astype(int))
        a2 = set(sel[sel["split"] == splits[0]]["scenario_seed"].astype(int)); b2 = set(sel[sel["split"] == splits[1]]["scenario_seed"].astype(int))
        rep.check("G03_seeds_assignment", len(a & bset) == 0 and len(a2 & b2) == 0, "pilot/final seed pools overlap")
    info["n_case_seeds_unique"] = int(all_cs.nunique())
    info["n_scenario_seeds_unique"] = int(all_ss.nunique())
    info["n_cases"] = int(len(sel))
    info["counts_by_split_experiment"] = {
        sp: {exp: int(len(sel[(sel["split"] == sp) & (sel["experiment"] == exp)])) for exp in EXP_ORDER}
        for sp in splits
    }
    info["counts_by_split_experiment_dose"] = {
        sp: {exp: {dn: int(len(sel[(sel["split"] == sp) & (sel["experiment"] == exp) & (sel["dose_name"] == dn)]))
                   for dn, _ in (E1_DOSES if exp == "E1_localization" else E2_DOSES if exp == "E2_residual" else E3_DOSES)}
             for exp in EXP_ORDER}
        for sp in splits
    }
    info["n_unique_figure_sha256"] = int(sel["sha256"].nunique())
    rep.check("X01_uniqueness_misc", sel["sha256"].nunique() == len(sel), "duplicate figure SHA256 across cases")
    info["total_figure_bytes"] = int(sel["figure_bytes"].sum())
    info["mean_figure_bytes"] = float(sel["figure_bytes"].mean())
    info["min_figure_bytes"] = int(sel["figure_bytes"].min())
    info["max_figure_bytes"] = int(sel["figure_bytes"].max())

    # ---- G01 layout ----
    disk_cases = set()
    cases_root = out / "cases"
    for sp in splits:
        sdir = cases_root / sp
        if not sdir.exists():
            rep.fail("G01_layout_files", f"missing cases/{sp}")
            continue
        for p in sdir.iterdir():
            if not p.is_dir(): continue
            for dp in p.iterdir():
                if not dp.is_dir(): continue
                for stp in dp.iterdir():
                    if not stp.is_dir(): continue
                    for cp in stp.iterdir():
                        if cp.is_dir():
                            disk_cases.add(cp.relative_to(out).as_posix())
    manifest_paths = set(sel["path"].tolist())
    rep.check("G01_layout_files", disk_cases == manifest_paths,
              f"disk case dirs != manifest paths: only disk {len(disk_cases - manifest_paths)}, only manifest {len(manifest_paths - disk_cases)}")
    for r in sel.to_dict("records"):
        d = out / r["path"]
        if not d.exists():
            continue
        fs = sorted(x.name for x in d.iterdir() if x.is_file())
        if fs != sorted(REQUIRED_FILES):
            rep.fail("G01_layout_files", f"{r['case_id']}: files {fs} != required 7")
    info["n_case_dirs_on_disk"] = int(len(disk_cases))
    info["n_required_files_expected"] = int(len(sel) * 7)

    # ---- G04 PNG base check: all SHA + bytes (decode done in static pass; here bytes) ----
    for r in sel.to_dict("records"):
        p = out / r["path"] / "figure.png"
        if not p.exists():
            rep.fail("G04_figure_sha_png", f"{r['case_id']}: figure.png missing")
            continue
        bts = p.read_bytes()
        if sha256_bytes(bts) != r["sha256"]:
            rep.fail("G04_figure_sha_png", f"{r['case_id']}: sha mismatch")
        if len(bts) != int(r["figure_bytes"]):
            rep.fail("G04_figure_sha_png", f"{r['case_id']}: figure_bytes mismatch")

    # ---- G06 split csv / split lock / config ----
    for sp in SPLIT_ORDER:
        p = out / "splits" / f"{sp}_cases.csv"
        rep.check("G06_splits_lock_config", p.exists(), f"missing {p.name}")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        sub = man[man["split"] == sp].reset_index(drop=True)
        rep.check("G06_splits_lock_config", list(df.columns) == list(man.columns), f"{sp}_cases.csv columns != manifest")
        rep.check("G06_splits_lock_config", len(df) == len(sub), f"{sp}_cases.csv rows {len(df)} != {len(sub)}")
        if len(df) == len(sub) and list(df.columns) == list(man.columns):
            same = True
            for c in ["case_id", "experiment", "split", "dose_name", "style", "case_seed", "scenario_seed",
                      "scenario_rep", "scene_index", "scenario_type", "path", "sha256"]:
                if not (df[c].astype(str).tolist() == sub[c].astype(str).tolist()):
                    same = False
                    rep.fail("G06_splits_lock_config", f"{sp}_cases.csv column {c} != manifest subset")
            for c in ["dose_value", "image_w", "image_h", "dpi", "line_width_px", "figure_bytes"]:
                if not np.allclose(df[c].astype(float).values, sub[c].astype(float).values, equal_nan=True):
                    same = False
                    rep.fail("G06_splits_lock_config", f"{sp}_cases.csv column {c} != manifest subset")
            rep.check("G06_splits_lock_config", same, f"{sp}_cases.csv != manifest subset")
    lock_p = out / "splits" / "split_lock.json"
    rep.check("G06_splits_lock_config", lock_p.exists(), "split_lock.json missing")
    if lock_p.exists():
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        ctx["lock"] = lock
        rep.check("G06_splits_lock_config", lock.get("manifest", {}).get("sha256") == sha256_file(out / "manifest.csv"),
                  "split_lock manifest sha mismatch")
        rep.check("G06_splits_lock_config", lock.get("manifest", {}).get("n_rows") == len(man),
                  "split_lock manifest n_rows mismatch")
        rep.check("G06_splits_lock_config", lock.get("config", {}).get("sha256") == ctx["cfg_sha"],
                  "split_lock config sha mismatch")
        rep.check("G06_splits_lock_config", lock.get("generator", {}).get("sha256") == ctx["gen_sha"],
                  "split_lock generator sha mismatch")
        rep.check("G06_splits_lock_config", lock.get("config", {}).get("dataset_copy_sha256") == sha256_file(out / "configs" / "synth3_config.json"),
                  "split_lock dataset config copy sha mismatch")
        rep.check("G06_splits_lock_config", (out / "configs" / "synth3_config.json").read_bytes()
                  == (root / "validation_v22" / "configs" / "synth3_config.json").read_bytes(),
                  "dataset config copy != validation_v22 config")
        for sp in SPLIT_ORDER:
            p = out / "splits" / f"{sp}_cases.csv"
            if p.exists():
                rep.check("G06_splits_lock_config",
                          lock["partitions"][sp]["cases_csv_sha256"] == sha256_file(p),
                          f"split_lock {sp} csv sha mismatch")
        for sp in splits:
            pinfo = lock.get("partitions", {}).get(sp, {})
            sub = sel[sel["split"] == sp]
            rep.check("G06_splits_lock_config", pinfo.get("n_cases") == len(sub),
                      f"split_lock {sp} n_cases {pinfo.get('n_cases')} != {len(sub)}")
            if len(sub):
                rep.check("G06_splits_lock_config",
                          pinfo.get("case_seed_range") == [int(sub["case_seed"].min()), int(sub["case_seed"].max())]
                          and pinfo.get("scenario_seed_range") == [int(sub["scenario_seed"].min()), int(sub["scenario_seed"].max())],
                          f"split_lock {sp} seed ranges mismatch")
        info["split_lock"] = {"manifest_sha256": lock.get("manifest", {}).get("sha256"),
                              "generator_sha256": lock.get("generator", {}).get("sha256"),
                              "config_sha256": lock.get("config", {}).get("sha256")}

    # ---- G07 README / build_meta / synth2 ----
    readme = out / "README_SCHEMA_SYNTH3.md"
    rep.check("G07_readme_build_meta", readme.exists() and readme.stat().st_size > 5000, "README_SCHEMA_SYNTH3.md missing/too small")
    if readme.exists():
        txt = readme.read_text(encoding="utf-8")
        for tok in ["centerline_px", "centerline_data", "target_alpha_full", "gap_mask", "target_col_visible",
                    "branch_centerlines_px", "shared_interval_px", "data_to_px", "case_meta.json", "manifest.csv"]:
            rep.check("G07_readme_build_meta", tok in txt, f"README missing schema token {tok!r}")
    bm_p = root / "validation_v22" / "evidence" / "synth3" / "build_meta.json"
    rep.check("G07_readme_build_meta", bm_p.exists(), "build_meta.json missing")
    if bm_p.exists():
        bm = json.loads(bm_p.read_text(encoding="utf-8"))
        rep.check("G07_readme_build_meta", bm.get("generator", {}).get("sha256") == ctx["gen_sha"],
                  "build_meta generator sha != current generator")
        rep.check("G07_readme_build_meta", bm.get("config", {}).get("sha256") == ctx["cfg_sha"],
                  "build_meta config sha != current config")
        rep.check("G07_readme_build_meta", bm.get("generator_version") == b.GENERATOR_VERSION,
                  "build_meta generator version")
        s2 = root / "data" / "figs" / "synth2" / "manifest.csv"
        if s2.exists():
            rep.check("G07_readme_build_meta", bm.get("read_only_reference", {}).get("synth2_manifest_sha256") == sha256_file(s2),
                      "synth2 manifest changed since synth3 build (read-only violated)")
            info["synth2_manifest_sha256"] = sha256_file(s2)
        info["build_meta"] = {"built_utc": bm.get("built_utc"), "elapsed_seconds": bm.get("elapsed_seconds")}
    return info


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    default_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Validate the synth3 dataset.")
    ap.add_argument("--root", type=Path, default=default_root)
    ap.add_argument("--partition", choices=["pilot", "final", "all"], default="all")
    ap.add_argument("--repro", choices=["none", "sample", "all"], default="sample",
                    help="re-render cases and compare all 7 files (default sample=108 stratified cases)")
    ap.add_argument("--workers", type=int, default=min(24, max(1, (os.cpu_count() or 4) - 4)))
    ap.add_argument("--evidence-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    root = args.root.resolve()
    out = root / "data" / "figs" / "synth3"
    ev = (args.evidence_dir.resolve() if args.evidence_dir else root / "validation_v22" / "evidence" / "synth3")
    ev.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "validation_v22" / "configs" / "synth3_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    builder = load_builder(root)
    aff = builder.affine_from_config(cfg)
    splits = SPLIT_ORDER if args.partition == "all" else [args.partition]
    ctx = {
        "root": root, "out": out, "cfg": cfg, "builder": builder, "aff": aff, "splits": splits,
        "gen_sha": sha256_file(root / "validation_v22" / "scripts" / "build_synth3.py"),
        "cfg_sha": sha256_file(cfg_path),
    }
    rep = Reporter()
    define_checks(rep)
    print(f"[validate] root={root} partition={args.partition} repro={args.repro} workers={args.workers}")

    info = global_checks(ctx, rep)
    man: pd.DataFrame = ctx["manifest"]
    rows = ctx["rows"]
    sel = man[man["split"].isin(splits)].reset_index(drop=True)
    # keep reading order deterministic (canonical case_seed order)
    sel = sel.sort_values("case_seed").reset_index(drop=True)

    e1_rows = sel[sel["experiment"] == "E1_localization"].to_dict("records")
    e2_rows = sel[sel["experiment"] == "E2_residual"].to_dict("records")
    e3_rows = sel[sel["experiment"] == "E3_discrete"].to_dict("records")
    e1_csv: list[dict] = []
    e2_csv: list[dict] = []
    e3_csv: list[dict] = []
    corr_stats: dict[str, Any] = {}
    e2_stats: dict[str, Any] = {}
    e3_stats: dict[str, Any] = {}

    t = time.time()
    print(f"[validate] E1: {len(e1_rows)} cases ...", flush=True)
    pass_e1(e1_rows, ctx, rep, e1_csv, corr_stats)
    print(f"[validate] E1 done {time.time()-t:.1f}s; E2: {len(e2_rows)} cases ...", flush=True)
    pass_e2(e2_rows, ctx, rep, e2_csv, e2_stats)
    print(f"[validate] E2 done {time.time()-t:.1f}s; E3: {len(e3_rows)} cases ...", flush=True)
    pass_e3(e3_rows, ctx, rep, e3_csv, e3_stats)
    print(f"[validate] E3 done {time.time()-t:.1f}s", flush=True)

    # ---- reproducibility ----
    repro = pass_repro(rows, ctx, rep, args.repro, args.workers, ev / "reproducibility_checks.csv")
    print(f"[validate] repro: {repro}", flush=True)

    # ---- evidence CSVs ----
    df_e1 = pd.DataFrame(e1_csv)
    df_e2 = pd.DataFrame(e2_csv)
    df_e3 = pd.DataFrame(e3_csv)
    df_e1.to_csv(ev / "dose_quality_E1_noise.csv", index=False, lineterminator="\n")
    df_e2.to_csv(ev / "dose_quality_E2_missing.csv", index=False, lineterminator="\n")
    df_e3.to_csv(ev / "dose_quality_E3_branches.csv", index=False, lineterminator="\n")

    # ---- dose quality summaries (computed from CSVs) ----
    dq: dict[str, Any] = {}
    if len(df_e1):
        g = df_e1.groupby(["split", "style", "dose_name", "dose_value"], as_index=False).agg(
            n=("case_id", "count"),
            sigma_nominal=("noise_sigma_nominal", "first"),
            actual_bg_mean=("noise_sigma_actual_bg", "mean"),
            actual_bg_min=("noise_sigma_actual_bg", "min"),
            actual_bg_max=("noise_sigma_actual_bg", "max"),
            residual_all_mean=("noise_residual_sd_all", "mean"),
            clip_high_max=("noise_clip_high_frac", "max"),
            centerline_luma_median=("centerline_luma_median", "median"),
        )
        g["actual_bg_mean"] = g["actual_bg_mean"].round(6)
        g["actual_bg_min"] = g["actual_bg_min"].round(6)
        g["actual_bg_max"] = g["actual_bg_max"].round(6)
        g["residual_all_mean"] = g["residual_all_mean"].round(6)
        g["clip_high_max"] = g["clip_high_max"].round(8)
        dq["E1_localization"] = {"by_split_style_dose": g.to_dict("records"), **corr_stats}
    if len(df_e2):
        g = df_e2.groupby(["split", "dose_name", "dose_value"], as_index=False).agg(
            n=("case_id", "count"),
            nominal=("missing_fraction_nominal", "first"),
            actual_columns_mean=("missing_fraction_actual_columns", "mean"),
            actual_columns_min=("missing_fraction_actual_columns", "min"),
            actual_columns_max=("missing_fraction_actual_columns", "max"),
            actual_vertices_mean=("missing_fraction_actual_vertices", "mean"),
            actual_ink_mean=("missing_fraction_actual_ink", "mean"),
            residual_ink_mean=("residual_ink_fraction_in_gaps", "mean"),
            flank_pixel_fraction_mean=("flank_pixel_fraction", "mean"),
            gap_count=("gap_count", "unique"),
            missing_vertex_count=("missing_vertex_count", "unique"),
        )
        for c in ["actual_columns_mean", "actual_columns_min", "actual_columns_max", "actual_vertices_mean",
                  "actual_ink_mean", "residual_ink_mean", "flank_pixel_fraction_mean"]:
            g[c] = g[c].round(6)
        g["gap_count"] = g["gap_count"].apply(lambda x: ";".join(map(str, sorted(x))))
        g["missing_vertex_count"] = g["missing_vertex_count"].apply(lambda x: ";".join(map(str, sorted(x))))
        dq["E2_residual"] = {"by_split_dose": g.to_dict("records"), **e2_stats}
    if len(df_e3):
        g = df_e3.groupby(["split", "dose_name", "dose_value"], as_index=False).agg(
            n=("case_id", "count"), branch_count=("branch_count", "first"),
            endpoint_min_sep_min=("endpoint_min_sep_px", "min"),
            endpoint_min_sep_mean=("endpoint_min_sep_px", "mean"),
            ink_support_min=("branch_ink_support_min", "min"),
            components_right_strip=("components_right_strip", "unique"),
            trunk_lw_mean=("trunk_lw_px", "mean"), trunk_lw_min=("trunk_lw_px", "min"), trunk_lw_max=("trunk_lw_px", "max"),
            ink_dist_max=("ink_dist_max", "max"), centerline_luma_median=("centerline_luma_median", "median"),
        )
        for c in ["endpoint_min_sep_min", "endpoint_min_sep_mean", "ink_support_min", "trunk_lw_mean",
                  "trunk_lw_min", "trunk_lw_max", "ink_dist_max"]:
            g[c] = g[c].round(4)
        g["components_right_strip"] = g["components_right_strip"].apply(lambda x: ";".join(map(str, sorted(x))))
        dq["E3_discrete"] = {"by_split_dose": g.to_dict("records"), **e3_stats}

    # ---- dose summary csv (long table) ----
    sum_rows = []
    for key, block in dq.items():
        for r in block.get("by_split_style_dose", block.get("by_split_dose", [])):
            row2 = {"experiment": key}
            row2.update(r)
            sum_rows.append(row2)
    pd.DataFrame(sum_rows).to_csv(ev / "dose_quality_summary.csv", index=False, lineterminator="\n")

    # ---- readability summary ----
    read_metrics = {}
    for exp, dfx in [("E1_localization", df_e1), ("E2_residual", df_e2), ("E3_discrete", df_e3)]:
        if len(dfx):
            read_metrics[exp] = {
                "centerline_luma_median_range": [float(dfx["centerline_luma_median"].min()), float(dfx["centerline_luma_median"].max())],
                "ink_px_ge128_min": int(dfx["ink_px_ge128"].min()),
                "png_bytes_min": int(dfx["png_bytes"].min()), "png_bytes_max": int(dfx["png_bytes"].max()),
                "png_bytes_mean": round(float(dfx["png_bytes"].mean()), 1),
            }

    # ---- deviations / notes (data-driven, not failures) ----
    notes = []
    if len(df_e1):
        d = df_e1[df_e1["dose_name"] == "sigma_1"]["noise_sigma_actual_bg"]
        d9 = df_e1[df_e1["dose_name"] == "sigma_9"]["noise_sigma_actual_bg"]
        d2 = df_e1[df_e1["dose_name"] == "sigma_2"]["noise_sigma_actual_bg"]
        notes.append(
            "E1 uint8 rounding: actual bg residual sd for sigma=1 is %.4f (+%.2f%% vs nominal; rint adds uniform quantization variance 1/12); "
            "sigma=2: %.4f (+%.2f%%); sigma=9: %.4f (%.2f%%; %.3f%% of channel values clip at 255). "
            "Background #E8E8E8 (232) was chosen so clipping is small; values recorded per case."
            % (float(d.mean()), (float(d.mean()) / 1.0 - 1.0) * 100, float(d2.mean()), (float(d2.mean()) / 2.0 - 1.0) * 100,
               float(d9.mean()), (float(d9.mean()) / 9.0 - 1.0) * 100, float(df_e1[df_e1["dose_name"] == "sigma_9"]["noise_clip_high_frac"].max()) * 100))
        notes.append(
            "E1 Z sharing: exact model check rint(clip(base+sigma*Z)) == image over %d pixels/cases; Z corr across doses>=2 is min %.4f; across styles min %.4f; "
            "sigma=1 vs sigma=4 corr ~0.956 (quantization), so sigma=1 is included in the table but not used for the >=0.98 Z-sharing criterion."
            % (corr_stats.get("e1_exact_model_pixels_checked", 0), corr_stats.get("e1_z_corr_dose_min", float("nan")), corr_stats.get("e1_z_corr_style_min", float("nan"))))
        notes.append(
            "E1 evaluable columns: steep columns (|dy_px/dx_px|>2.0) and first/last 8 columns are excluded from column-wise y error; "
            "per-family minimum n_column_eval=%d (out of 426..738 columns), min n_eval_pts=%d. Full GT remains available for point-wise metrics."
            % (int(df_e1["n_column_eval"].min()), int(df_e1["n_eval_pts"].min())))
    if len(df_e2):
        notes.append(
            "E2 flank residual: core (d<=0.8px) is fully removed; flank (0.8<d<2.0px) is linearly attenuated and retained, so gap bands keep "
            "~%.1f%% of target ink mass (alpha-weighted) and ~%.0f%% of gap-band target-ink pixels still have alpha>=16. "
            "missing_fraction_actual_ink is therefore slightly below nominal (mean ratio %.3f); center-column and vertex fractions match nominal."
            % (float(df_e2["residual_ink_fraction_in_gaps"].mean()) * 100, float(df_e2["flank_pixel_fraction"].mean()) * 100,
               float((df_e2["missing_fraction_actual_ink"] / df_e2["missing_fraction_nominal"].replace(0, np.nan)).mean())))
        notes.append(
            "E2 actual missing by column is slightly ABOVE nominal (+0.002..+0.004) because gap column bands are rounded to whole columns and extend half a vertex step on both ends; "
            "vertex fraction is slightly below nominal (M/161; M=8,16,32,48,64). Both are stored; nominal f remains the pre-registered dose axis.")
        notes.append(
            "E2 pilot scenario types are 3 isolated / 3 crossing / 2 neighbor (8 scenes cannot be split evenly across 3 types); final is 8/8/8. "
            "Legend corner cycles scene_index%%4; legend bbox is identical across doses within a style (pixel-identical), and may differ by a few px across styles because of font metrics.")
    if len(df_e3):
        notes.append(
            "E3 uses a fixed 8-slot centre-outward endpoint layout; dose m uses slots 0..m-1 (nested prefix), so increasing m only ADDS branches and keeps the first m branch centerlines/apex/shared interval/endpoints identical. "
            "The trunk (shared interval) is drawn as a single 3px stroke; tails start at x_split with round caps (small node at split)."
        )
        notes.append(
            "E3 visible merged interval (= where max branch spread <= 3px) extends beyond the exact shared interval x_split and depends on m; both are stored. "
            "m=8 tests behaviour outside the main 2-6 working region; min endpoint separation across all cases = %.1f px." % float(df_e3["endpoint_min_sep_px"].min()))
    notes.append(
        "case_seed is a per-case provenance key (written into PNG Software metadata and case_id); shared geometry/noise/gap sequence/scan texture are derived from scenario_seed so paired dose comparisons are exact. "
        "case_seed does not drive shared random fields.")
    notes.append(
        "All cases use background #E8E8E8 (232) instead of white to keep E1 clipping small. grayscale_scan applies grayscale conversion + mild blur + row/illumination/low-frequency paper texture, all fixed across doses of a scenario.")
    notes.append(
        "PNG sizes: E1 images with sigma>0 are large (mean ~%.0f KB; up to %.0f KB) because per-pixel Gaussian noise is incompressible; clean/serif E2/E3 are ~28-43 KB, grayscale_scan ~130-148 KB. Total figure bytes = %.1f MB."
        % (float(df_e1["png_bytes"].mean()) / 1024 if len(df_e1) else 0, float(df_e1["png_bytes"].max()) / 1024 if len(df_e1) else 0,
           float(man["figure_bytes"].sum()) / 1e6))
    notes.append(
        "Caption conditions: only E3 has an object-count caption claim (branch_count); E1/E2 captions describe only the visible curve count. case_meta.json holds only algorithm-visible inputs; gt/scenario/spec/render_info are evaluator-side.")
    notes.append(
        "E1 noise sigma=1 actual sd 1.0406 vs nominal 1.0 is the largest relative deviation; all other doses within 1.1%. Validation tolerance max(0.25, 6%).")

    # ---- assemble summary ----
    rep_sum = rep.summary()
    summary = {
        "schema_version": VALIDATION_SCHEMA,
        "dataset": "synth3",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partition": args.partition,
        "repro_mode": args.repro,
        "elapsed_seconds": round(time.time() - t0, 2),
        "overall_status": rep_sum["overall_status"],
        "n_checks": rep_sum["n_checks"], "n_pass": rep_sum["n_pass"], "n_fail": rep_sum["n_fail"],
        "checks": rep_sum["checks"],
        "counts": info,
        "dose_quality": dq,
        "readability": read_metrics,
        "reproducibility": repro,
        "hashes": {
            "builder_sha256": ctx["gen_sha"], "validator_sha256": sha256_file(Path(__file__).resolve()),
            "config_sha256": ctx["cfg_sha"], "manifest_sha256": sha256_file(out / "manifest.csv"),
            "readme_sha256": sha256_file(out / "README_SCHEMA_SYNTH3.md") if (out / "README_SCHEMA_SYNTH3.md").exists() else None,
        },
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "platform": sys.platform,
        },
        "deviations_and_notes": notes,
        "evidence_files": [
            "validation_summary.json", "dose_quality_E1_noise.csv", "dose_quality_E2_missing.csv",
            "dose_quality_E3_branches.csv", "dose_quality_summary.csv", "reproducibility_checks.csv",
            "build_meta.json", "contact_sheet_doses.png", "contact_sheet_styles.png", "contact_sheet_E2_gaps.png", "contact_sheet_E3_branches.png",
        ],
        "algorithm_inputs": ["figure.png", "case_meta.json"],
        "evaluator_only": ["gt.json", "gt.npz", "scenario.json", "spec.json", "render_info.json"],
    }
    (ev / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- print report ----
    print("\n=== synth3 validation summary ===")
    print(f"overall: {summary['overall_status']}  ({summary['n_pass']}/{summary['n_checks']} checks PASS, {summary['n_fail']} FAIL)")
    for c in rep_sum["checks"]:
        print(f"  [{c['status']}] {c['id']:34s} failures={c['n_failures']}  {c['title']}")
        for ex in c["examples"][:3]:
            print(f"        - {ex}")
    print(f"counts: {info.get('counts_by_split_experiment')}")
    print(f"repro: {repro}")
    print(f"evidence: {ev}")
    return 0 if summary["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
