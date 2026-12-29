# E0 — 对象完整性引导的像素反事实修订层（standalone，v1.1 含遮挡优先级）

v22 协议 §5 的实现。**独立、可单测、CV-only 可运行**；不依赖旧 `figlab`，也不调用真实模型。
本层当前**未接入旧 extractor**（见文末“集成状态”）；E2/E3 通过下文接口提交候选操作。
**E0 v1.1**（2026-12-27）在 v1.0 的 add/remove/transfer、六段证据、U01–U16 之上加入
**显式遮挡层级（z-order）与遮挡优先级**；默认全部 `z_order=0` 时行为与 v1.0 相同（旧 36 测试全过）。
遮挡语义、取舍与 U17–U24 见文末 §9 与 `reports/15_E0_occlusion_priority.md`。

- 单元测试：`validation_v22/tests/test_e0_unit.py`（50 个方法：旧 36 = U01–U16 + 20 extra；新 14 = U17–U24 + 6 遮挡 extra）
- 测试证据：`validation_v22/evidence/e0/unit_test_results_v11.json`（50/50 pass；旧 36/36、U17–U24 8/8、遮挡 extra 6/6）；v1.0 的 `unit_test_results.json` 原样保留（另存 `unit_test_results_v10_baseline.json`）
- 逐例轨迹：`validation_v22/evidence/e0/scenarios/U01..U16/` 与 `.../occlusion_units/U17..U24/`（`decisions.jsonl` + `masks/*.npz` + `summary.json`）
- 报告：`validation_v22/reports/02_E0_unit_tests.md`（v1.0）、`validation_v22/reports/15_E0_occlusion_priority.md`（v1.1）

## 1. 目录

```text
validation_v22/e0/
├─ schema.py        CandidateState / PixelOperation / StructuredEvidence / Decision / RevisionConfig / VLMEvidence
├─ prompts.py       固定、无 GT 的 VLM 审核 prompt 模板（模板哈希）
├─ masks.py         mask 哈希、Zhang-Suen 骨架、端点/分支/闭环/宽度/转角/缺口统计（numpy+scipy.ndimage）
├─ state.py         RevisionContext（可见 owner 掩膜、spec、foreign/support/observed ink）、校验、apply、batch ledger
├─ occlusion.py     v1.1：z-order / 显式遮挡关系、occluder footprint、遮挡证据段（build_occlusion_evidence）
├─ evidence.py      六段结构化证据 + 原始 cv_measurements + tie/geometry 签名
├─ rules.py         硬约束、add/remove/transfer 判据、VLM 合并（veto/confirm）
├─ vlm.py           VlmRequest/VlmRawResponse/FakeVlmClient、严格响应解析、重试（仅 parse/timeout/error）
├─ engine.py        RevisionEngine（迭代、确定性排序、并列→alternatives、revise、日志）
├─ decision_log.py  DecisionLogger（确定性 JSONL + 可选 npz 掩膜）
├─ scenarios.py     U01–U16 + U17–U24 遮挡单元 + 边界场景构造器（合成小图，无真实数据/GT）
├─ make_evidence.py  生成 evidence/e0/scenarios/* 与 decisions_index.json
├─ make_occlusion_evidence.py  生成 evidence/e0/occlusion_units/* 与 occlusion_units_index.json（v1.1）
├─ run_unit_tests.py  v1.1 测试运行器（写 unit_test_results_v11.json；旧 36 仍保留在 v1.0 文件）
└─ demo.py          最小端到端示例（写 evidence/e0/demo/）
```

依赖：Python ≥3.11（本机 3.14）、`numpy`、`scipy`（只用 `scipy.ndimage`）。测试用 `unittest`（本机无 pytest）。

## 2. 给 E2/E3 的调用方式

```python
from validation_v22.e0 import (
    RevisionContext, ObjectSpec, ObjectConstraints, PixelOperation,
    RevisionConfig, RevisionEngine, DecisionLogger,
)

ctx = RevisionContext(
    case_id="case-001",
    shape=mask.shape,                                  # (H, W)，必须等于原图尺寸
    masks={"curve_a": mask_a, "curve_b": mask_b},      # visible owner 掩膜，逐像素最多一个 owner
    specs={
        "curve_a": ObjectSpec(
            "curve_a", kind="data_curve", primitive_id=None,
            references=("traj:A",),                   # 共享笔画可多条 ref；像素只属于本 owner
            color_rgb=(20, 60, 200),                  # 仅 color_semantics="use" 时参与 identity
            z_order=1,                                # v1.1：数值越大越在上层/遮挡者；默认 0 = 无层级
            constraints=ObjectConstraints(
                required_components=1, required_closed_loops=0,
                required_endpoints=2, max_branch_points=0,
                min_extent_px=8, min_line_width_px=None, max_line_width_px=None,
                forbidden_foreign_classes=("legend", "text", "axis", "marker", "other_object"),
                max_contamination_px=0, max_collateral_px=None,
                protected_pixels=((10, 12), (10, 13)),
            ),
        ),
        "curve_b": ObjectSpec("curve_b", references=("traj:B",), z_order=2, ...),
        # 也可显式声明遮挡（与 z_order 不矛盾时等价）：occluded_by=("curve_b",) 或
        # 在 curve_b 上 occludes=("curve_a",)。显式关系只用于 z 相同/无法排序时。
    },
    foreign_masks={"legend": legend_mask, "text": text_mask},   # 已知非目标区域（按类）
    support_masks={"curve_a": target_ink_support_a, ...},        # 目标墨迹支持集（GT-free；见 §4）
    observed_ink_mask=observed_ink,                              # 或给 image 自动导出
    image=rgb_uint8_image,                                       # 可选；颜色语义用
    reference_registry=None,                                     # 默认由 specs 推导；共享 primitive 显式给定也可
    mask_paths={"curve_a": "masks/curve_a.npy"},                 # 可选；默认 memory://<case>/<obj>.npy
)

op = PixelOperation.from_pixels(
    "op-add-1", "add", "curve_a", gap_pixels,
    granularity="gap_fragment",          # single_pixel|connected_component|edge_band|gap_fragment|arbitrary_pixel_set
    proposal_source="residual",          # residual|contamination|branch|abs|manual_unit_test|revision|other
    proposal_evidence=("residual component r3",),
    priority=0,                          # 数字小 = 优先；并列时才进入 tie 判定
)

with DecisionLogger("logs/case-001.jsonl", mask_dir="logs/masks", save_masks=True) as log:
    result = RevisionEngine(RevisionConfig(vlm_mode="off"), logger=log).run(ctx, proposals=[op])
# 或迭代式 proposer(state, iteration) -> list[PixelOperation]
# result = RevisionEngine(cfg).run(ctx, proposer=my_proposer)
```

- `add`: `M → M ∪ P`（`P` 必须未被任何对象持有，且不与目标已有像素重叠）。
- `remove`: `M → M \ P`（`P ⊆ M`；允许删空，随后 `min_extent_px` 等约束会拒绝）。
- `transfer`: `source → target`（`P ⊆ source`，`P ∩ target = ∅`，源/目标必须不同）。
- v1.1 遮挡硬约束（详见 §9）：低层 add 的候选像素若落在任何高层对象的 mask ∪ support 内 → `OCCLUDED_BY_HIGHER_Z`；高层 source → 低层 target 的 transfer → `OCCLUDER_PRIORITY_VIOLATION`；被遮挡者 → 遮挡者的 transfer 允许但需照常通过收益/collateral/守恒；同像素竞争由高 z 胜。
- `RevisionEngine.run` 二选一：`proposals=[...]`（一次性候选；接受后可继续处理 deferred/revise）或 `proposer=fn(state, iteration)`（迭代到无候选或 `max_iterations`）。
- `result`：`status`（`accepted|rejected|alternatives|unresolved|no_proposals`）、`decisions`、`final_context`、`ledger`、`applied_operation_ids`、`alternatives`、`unresolved_operation_ids`、`rounds`、`before/after_state_hash`。

### 2.1 真实接入时 `support_masks` 是什么

`support_masks[object_id]` 是“该对象可被解释的目标墨迹支持集”（GT-free）。例如：
E2 的 residual 候选/目标邻域残墨；E3 的曲线像素支持。有 support 时：
`coverage_of_support = |M ∩ support| / |support|`、`unexplained_residual_px = |support \ M|`、
`gap_count/gap_lengths = support & ~M 的 8 连通分量`。
没有 support 时缺口退化为骨架端点配对启发式（`gap_source="skeleton_endpoint_pairs"`），证据更弱。
**不要把 GT 当 support。** 若 E2/E3 暂时没有 support，请把对应 `ObjectConstraints` 的拓扑字段显式声明并依赖
endpoint/component/gap 启发式；或标成 `unresolved`（见 §5 信息不足）。

### 2.2 与现有模块的接口约定（协议 §5.8）

| 上游 | 提交的操作 |
|---|---|
| residual merge | 只提交 `add` 候选（`proposal_source="residual"`，`granularity="gap_fragment"`/`connected_component`） |
| 图例/文字污染 | `remove` 候选（`proposal_source="contamination"`），图例等已知区域放入 `foreign_masks` |
| 分支竞争/交叉区域 | `transfer` 候选（`proposal_source="branch"`；`source_object_id` 必填） |
| ABS 合成 | `add`/`remove` 候选 + 合成 mask 作为 `support_masks` 或 `observed_ink_mask`；统一由本层审核 |
| data trajectory reference | **不复制像素**：一条共享笔画 = 一个 owner 对象 + `references` 多条；`primitive_id` 相同 |
| measured / reconstructed / unresolved | 本层只改 visible owner mask；下游需据此重新生成点级来源，不得把重构点标为 measured |

## 3. 数据模型（`schema.py`）

- **`PixelOperation`**：`operation_id, operation_type, target_object_id, source_object_id, pixel_indices, bounding_box, granularity, proposal_source, proposal_evidence, priority, revision_of`。
  像素统一为 Python `int` 的 `(y, x)`，**严格递增排序**（`from_pixels` 自动排序；重复索引报错）；`bounding_box=(y0,x0,y1,x1)` 自动计算并校验。`operation_hash()` = 规范 JSON 的 SHA-256。
- **`ObjectSpec`**：`object_id, kind, primitive_id, references, color_rgb, linestyle, panel, constraints, z_order=0, occluded_by=(), occludes=()`。`z_order` 越大越在上层/遮挡者；`occluded_by`/`occludes` 是 z 相同或无法排序时的显式关系（不得与 z_order 矛盾，见 §9）。
- **`ObjectConstraints`**：`required_components`, `required_closed_loops`, `required_endpoints`, `max_branch_points`（None=未声明/不强制），`min_extent_px`（默认 1 强制），`min/max_line_width_px`, `forbidden_foreign_classes`, `max_contamination_px`, `max_collateral_px`, `protected_pixels`。
- **`CandidateState`**：`case_id, object_id, primitive_id, mask_path, mask_sha256, references, constraints, kind, color_rgb, linestyle, panel, n_pixels, bbox, state_hash, z_order, occluded_by, occludes`（后三项 v1.1）；`RevisionContext.candidate_state(oid)` 生成，`to_dict()` JSON-friendly（mask 数组本身在 context/log npz 中）。
- **`StructuredEvidence`**：`extent, identity, topology, morphology, contamination, collateral, occlusion, cv_measurements, vlm_judgment, unresolved_reasons` + `tie_signature, geometry_sha256`。每段含 `status / before / after / delta / flags`（`occlusion` 为 v1.1 新增第 7 段，见 §9；identity/contamination/collateral 按各自语义）。
- **`Decision`**：`decision_id, case_id, operation_id, operation_type, status, reason_codes, before_state_hash, after_state_hash, before_mask_hash, after_mask_hash, operation_hash, config_hash, prompt_hash, model_response_id, evidence, iteration, target/source_object_id, proposal_source, improvements, regressions, alternative_operation_ids, revised_operation, selected, vlm_called, operation, decision_hash`。
  `decision_hash` 是 `to_dict()`（去掉自身）的 SHA-256，可复算。
- **`RevisionConfig`**：`max_iterations=8`, `max_ops_per_iteration=1`, `vlm_mode="off"|"always"|"ambiguous"`, `vlm_max_retries=0`, `vlm_min_confidence=0.0`, `channel_order="rgb"|"bgr"`, `color_semantics="ignore"|"use"`, `color_tolerance=40`, `min_candidate_attachment_ratio=0.5`, `min_observed_ink_fraction=0.5`, `gap_max_px=6.0`, `min_gap_px=1`, `allow_revision_suggestions=True`, `allow_ties=True`, `prompt_hash`（默认模板哈希）。`config_hash()` 覆盖全部字段。
- **`VLMEvidence`**：`status = not_called|ok|unclear|parse_error|timeout|error`；`parse_error` 时 `judgment=None` 且保留 `raw_text`；`unclear` 保留已解析 judgment。字段非法/缺失/类型错都算 `parse_error`，不伪造。

哈希：
- `mask_sha256(mask)`：`HxW:` + `np.packbits` 的 SHA-256。
- `state_hash`：所有对象 `spec+mask_sha+n_pixels+bbox`、foreign/support/observed_ink 哈希、reference registry 的规范 JSON 哈希、`occlusion_edges`（v1.1；spec 本身也含 z_order/显式关系）（不含 image / 路径 / 时间）。
- `operation_hash`、`config_hash`、`prompt_hash`（实际调用时是 request prompt 的 SHA-256；未调用时为固定模板哈希）、`decision_hash`。
- 日志无时间戳 → 相同输入、相同 proposal 顺序（任意打乱也按固定 key 排序）时 **JSONL 字节一致**。npz 是 zip 容器，字节不保证一致（zip 自带时间戳）；测试比较的是**数组内容与文件名一致**。

## 4. CV 证据字段（`evidence.py`）

- **extent**：`n_pixels`, `bbox`, `x_range`, `y_range`, `support_px`, `covered_support_px`, `coverage_of_support`, `unexplained_residual_px`, `gap_count`, `gap_lengths`, `gap_total_length`, `gap_source`, `endpoints`, `gap_endpoint_count`, `unconnected_endpoints`, `nearby_endpoint_pairs`；v1.1 新增（仅 support 存在时有值，否则 null）：`higher_z_footprint_px`, `occluded_support_px`, `visible_support_px`, `covered_visible_support_px`, `coverage_of_visible_support`, `occluded_gap_px`, `visible_gap_px`, `occluded_gap_count`, `occluded_gap_lengths`, `visible_gap_count`, `visible_gap_lengths`；flags 新增 `gap_occluded_before/after`, `gap_fully_occluded_before/after`, `visible_gap_present_before/after`；`status=improved|worsened|unchanged|mixed`。旧 `gap_*`/`coverage_of_support` 语义不变（仍以完整 support 为分母）。
- **identity**：`color`（仅 `color_semantics="use"` 且 image+color 配置）、`references`/`reference_count`/`primitive_id`/`references_valid`、候选 foreign 交集、owner 冲突 px、`references_preserved`；`status=consistent|conflict|unverified`。
- **topology**：`components`, `endpoints`, `junction_count`（T/X 交点簇；用剪枝骨架图度，避免 1-px 拐角被误判为分支）, `branch_point_count`, `crossing_count`, `incident_branch_counts`, `loops`（背景 4 连通孔洞数）, `skeleton_components`, `isolated_pixels`；`declared`, `satisfied_before/after`, `violations_*`, `introduced/fixed/improved/worsened_violations`, `visible_ink_conserved`（transfer）, `owner_unique_after`, `necessary_topology_broken`；`status` 同上。
- **morphology**：`width_mean/median/p90/min/max_px`（距离变换估计）、`turn_abs_mean/p90/max_deg`, `bend_count`, `sharp_turn_count`, `isolated_pixels`, `skeleton_components`；候选 `attachment_ratio`, `observed_ink_fraction`, `candidate_supported`, `width_range_fixed/broken` 等。
- **contamination**：`before/after {by_class, total_px, ratio}`（`legend/text/axis/marker` + 自动 `other_object`）、`delta`、`candidate.foreign_by_class`、`increased/decreased`。
- **collateral**：`other_objects[oid]`（转移源；或 add 重叠的其他 owner 的“假设损失”）：`extent_loss_px`, `coverage_delta`, `residual_delta`, `gap_count_delta`, `components_delta`, `endpoints_delta`, `topology_broken`, `introduced_violations`, `protected_pixels_removed`, `references_preserved`, `acceptable`, `reasons`。`status=none|acceptable|unacceptable`。
- **cv_measurements**：上述原始 before/after 测量、candidate 统计、source before/after（transfer）、`anchors`（support/observed_ink/topology_constraints/foreign_masks/color_semantics）、`hashes`、`anchors`、`after_state_violations`、`owner_conflict_px`。
- **vlm_judgment**：`VLMEvidence.to_dict()`；未调用为 `{"status":"not_called","judgment":null,...}`。
- **unresolved_reasons**：`INSUFFICIENT_EVIDENCE`、`VLM_UNCLEAR`、`VLM_PARSE_ERROR`、`VLM_REQUIRED_UNRESOLVED`、`VLM_TIMEOUT` 等。
- **occlusion**（v1.1 第 7 段，`evidence.occlusion`）：`status`, `hierarchy_declared`, `target_z_order`, `source_z_order`, `occlusion_edges`, `target_occluders`, `target_occluder_details[{object_id,z_order,via,owner_mask_px,support_px,footprint_px,candidate_overlap_px}]`, `candidate{n_pixels,occluded_by_higher_z_px,occluded_by,visible_px,source_priority_excluded_px}`, `gap{before,after}`, `transfer{direction,relation,relation_via,priority_violation,...}`, `exposes_lower_object`, `exposed_lower_objects`, `exposed_px`, `exposed_observed_ink_px`, `flags`, `reasons`, 以及引擎仲裁后加入的 `competition{lost_to,winners,contested_px,loser_z_order,...}`。字段表见 §9。
- 数值缺失一律 `null`（NA），不填 0。`tie_signature` 比较：`operation_type/target/source + 六段证据 + occlusion + VLM judgment`（不含像素坐标、operation_id、priority）；`geometry_sha256` 为 extent/topology/morphology/contamination/collateral/occlusion（不含 color/identity/VLM）→ U12 用它验证几何稳定。

## 5. 规则（`rules.py`，顺序执行）

1. **完整性**：operation 结构、越界、归属（`validate_operation`）；after-state owner 唯一、引用、shape。违规 → reject（`INVALID_OPERATION` + 具体码）。
2. **硬约束**：`IDENTITY_FOREIGN`（add/transfer 候选落入已知 foreign）、`IDENTITY_COLOR_MISMATCH`（`color_semantics="use"` 且候选颜色不符）、`TOPOLOGY_VIOLATION`（after 违反声明拓扑/引入新违规）、`VISIBLE_OWNER_CONFLICT`、`COLLATERAL_UNACCEPTABLE`、`SOURCE_LOSS_UNACCEPTABLE`、`REFERENCES_ORPHANED`、`STATE_INVALID_AFTER`；v1.1 新增遮挡硬约束 `OCCLUDED_BY_HIGHER_Z`（add/transfer 目标侧候选落入高层 footprint）与 `OCCLUDER_PRIORITY_VIOLATION`（遮挡者 source → 被遮挡 target）。
3. **add**：`extent/identity/topology/morphology` 至少一项明确改善；`contamination` 不增；无回归（`TOPOLOGY_WORSENED`/`EXTENT_WORSENED`/`MORPHOLOGY_WORSENED`/`IDENTITY_CONFLICT`）；**仅 coverage 上升不够** → `COVERAGE_ONLY_NOT_SUFFICIENT`（要求候选有 observed-ink/attached/width 支撑，或修复线宽约束）；否则 `ADD_ACCEPTED`。v1.1：若目标有高层遮挡者且候选全部避开了高层 footprint，接受码附加 `OCCLUSION_PRIORITY_RESPECTED`。
4. **remove**：先查完整性下降（coverage/residual/gap/拓扑违规/min_extent/protected/references/形态）→ `CORE_INTEGRITY_LOSS`（保留像素）；完整性不受损时，**必须** `contamination` 严格下降 → `REMOVE_ACCEPTED`；否则 `NO_CONTAMINATION_REDUCTION`（保留）。
5. **transfer**：源损失（collateral）不可接受 → `COLLATERAL_UNACCEPTABLE` + `SOURCE_LOSS_UNACCEPTABLE`（即使目标获益）；随后要求像素守恒 `PIXEL_CONSERVED`、owner 唯一 `VISIBLE_OWNER_UNIQUE`、目标有明确改善且无回归；通过 → `TRANSFER_ACCEPTED` + `SOURCE_LOSS_ACCEPTABLE` + `COLLATERAL_ASSESSED`。v1.1：遮挡者 source → 被遮挡 target 先按硬约束 `OCCLUDER_PRIORITY_VIOLATION` 拒绝；被遮挡 source → 遮挡者 target 通过后附加 `OCCLUDED_TO_OCCLUDER_TRANSFER`。
6. **信息不足**：没有任何证据锚（无 support、无 observed ink、无声明拓扑、无 foreign、无颜色语义）→ `unresolved` + `INSUFFICIENT_EVIDENCE`（不强行接受/拒绝）。
7. **并列**：多个 accepted 且 `(priority, tie_signature)` 相同 → 全部 `alternatives` + `ALTERNATIVES_TIE`，不强制选一个，状态不变。
8. **revise**：被拒的 `add` 若裁掉 foreign/其他 owner 像素后、仅保留与目标 8 连通的部分，且该子集在 CV-only 下可 accept → 原决定 `revise` + `REVISION_SUGGESTED`（`revised_operation`），下一轮评估子集。v1.1：裁剪的 `bad` 集还包括目标所有遮挡者的 footprint（mask ∪ support），因此 revise 只能保留 visible gap 像素（U22）。
9. **遮挡优先级（v1.1，engine/rules）**：`OCCLUDED_BY_HIGHER_Z`、`OCCLUDER_PRIORITY_VIOLATION` 为硬拒绝；`OCCLUSION_PRIORITY_LOST` + `OCCLUSION_PRIORITY_CONFLICT` 用于同像素竞争失败的低 z 候选（CV 已 accept 也被改判 reject，证据记录 `competition.lost_to`）；`EXPOSES_LOWER_OBJECT` 仅作为 remove 的中性证据码（不自动接受/拒绝）。

**VLM 合并**（`combine_vlm`）：
- `off`：不调用。
- `always`：所有有效候选调用；`ambiguous`：仅 CV `accept`/`unresolved` 调用。
- `parse_error|timeout|error`：CV 原本 accept → **unresolved**（`VLM_*` + `VLM_REQUIRED_UNRESOLVED`），不自动接受；CV 原本 reject 保持 reject 并记录 VLM 码。
- `unclear`：CV accept → unresolved（`VLM_UNCLEAR`）；不重试成确定答案（重试只用于 parse/timeout/error，`vlm_max_retries`）。
- `ok`：可 veto（`identity=foreign|mixed` → `VLM_IDENTITY_FOREIGN`；`collateral=unacceptable`；`contamination=increased`；`preferred_candidate=before`；某段 `worse`）→ reject；或确认（`preferred_candidate=after` → `VLM_SUPPORTS_ACCEPT`）；`tie` → unresolved。**VLM 不能推翻 CV 硬拒绝**。

## 6. 迭代、选择与日志

- 每轮：同一 base state 评估本轮全部候选（before/after 反事实）→ 排序 `(priority, 类型, target, source, pixels)` → 评估 → 选择。
- 选择排序 key：v1.0 为 `(priority, -improvements 数, -结构改善数, tie_signature, pixels)`；**v1.1 在用户 priority 之前插入 `-target_z`**：`(-z(target), priority, -improvements 数, -结构改善数, tie_signature, pixels)`（同 z 层内与 v1.0 完全一致；全 z=0 时不变）。**同 priority 且 tie_signature 相同的前列 accepted ≥2 → alternatives**；否则取前 `max_ops_per_iteration` 个互不重叠像素的 accepted 作为 batch；冲突/超额的 deferred 到下一轮重新评估。
- v1.1 同像素竞争仲裁：本轮 `accept` 的 add/transfer 目标像素若相交且目标 z 不同（或显式遮挡）→ 高 z 胜；低 z 候选立即 `reject`（`OCCLUSION_PRIORITY_LOST`、`OCCLUSION_PRIORITY_CONFLICT`，证据写 `occlusion.competition`），不 deferred、不强制 apply。等 z 仍走 v1.0 priority/tie 机制。
- batch 用 `apply_operations_batch`：要求 changed pixel 集两两不相交；记录 `added_px/removed_px/transferred_px/n_before/n_after/expected_after_px/conserved/owner_unique/transfer_conserved/state_valid`，不通过则不改状态。
- `max_iterations` 默认 8；到达上界仍有 carried 操作 → `status=accepted`, `stopped_reason=max_iterations_reached`。
- `DecisionLogger` 每轮结束后逐条写完整 `Decision`（含 evidence）到 JSONL；`save_masks=True` 写 `masks/<case>__<decision_id>.npz`（`before_target`, `after_target`, `before__*`, `after__*`, meta hashes），日志里给相对 `mask_artifact`。
- `revised` 决策的 `revised_operation` 与下一轮实际操作的 `operation_id` 一致（`-rev1` 后缀）；`revision_of` 记录来源。

## 7. 测试与证据

```powershell
# Run from the repository root
python -m unittest validation_v22.tests.test_e0_unit -v
python validation_v22\e0\run_unit_tests.py     # → validation_v22/evidence/e0/unit_test_results_v11.json（v1.1）
python validation_v22\e0\make_evidence.py      # → validation_v22/evidence/e0/scenarios|extras|decisions_index.json
python validation_v22\e0\make_occlusion_evidence.py  # → evidence/e0/occlusion_units/*、occlusion_units_index.json
python validation_v22\e0\demo.py               # → validation_v22/evidence/e0/demo/
```

- v1.1 共 50 个测试方法：旧 36（U01–U16 + 20 个边界/结构测试）+ 新 14（U17–U24 遮挡单元 + 6 个遮挡/结构 extra）。旧 36 的具体覆盖：`COVERAGE_ONLY_NOT_SUFFICIENT`、`INSUFFICIENT_EVIDENCE`、revise、max_iterations、VLM ok/veto/timeout/ambiguous、priority、owner conflict、remove-spur、VLM parser、schema、重复 owner、引用不变量等。
- **VLM 全部用 `FakeVlmClient` stub；未调用任何真实 VLM。**
- 证据目录：`evidence/e0/scenarios/U01..U16/{decisions.jsonl,masks/*.npz,summary.json}`，U11 的 `determinism.json`、U12 的 `variants.json`，`evidence/e0/extras/*`、`decisions_index.json`、`demo/`、`unittest_output.txt`（均为 v1.0，保留不动）；v1.1 新增 `evidence/e0/occlusion_units/U17..U24/{decisions.jsonl,masks/*.npz,summary.json}`、`occlusion_units/extras/*`、`occlusion_units_index.json`、`unit_test_results_v11.json`、`unittest_output_v11.txt`。

## 8. 已知限制 / 未解决事项

1. **未接入旧 extractor**：本层 standalone；旧 `figlab` 的 residual/legend/branch/ABS 代码没有被修改或调用。E2/E3 需要写适配器：从旧输出生成 `masks/specs/foreign_masks/support_masks/observed_ink`，并在结束后把修订掩膜交回点级提取与 `measured/reconstructed/unresolved` 来源重算。
2. **support 的实验定义未定**：`coverage_of_support`/`gap_*` 语义依赖 `support_masks`；E2/E3 的 residual 目标支持集应由 GT-free 流程定义并锁定（不能把 GT 当 support）。没有 support 时退化为端点配对启发式（证据弱）。
3. **几何启发式**：Zhang-Suen 骨架 + 剪枝像素图 + 4 连通孔洞 + 距离变换宽度 + 像素级转角；对 1-px 合成线验证，对真实粗线/抗锯齿/交叉密集箭头可能需调 `min_gap_px`、`gap_max_px`、宽度阈值或增加连通性清理。未在真实图上做参数敏感性分析。
4. **VLM 实机未调用**：请求/响应接口、prompt 哈希、解析与失败语义都已实现并单测，但 Qwen2.5-VL 的真实调用、重试预算、延迟/成本、审核准确率（C3）未验证。`VlmRequest` 的 overlay/side-by-side 只生成数组，尚未落盘成图像文件。
5. **`vlm_mode="ambiguous"` 的触发规则较粗**（CV accept/unresolved 就调用）；未做置信度边界/低 margin 的校准。
6. **`revise` 仅对 add 候选**（trim foreign/other-object/occluder footprint + 保留与目标连通部分）；不生成 remove/transfer 的子候选。
7. **并列判定基于离散化后的证据投影**（6 位小数、排除坐标/op id）；不是统计等价检验。`tie_signature` 相同即视为“证据完全相同”。U10 的两个候选在原始端点坐标上不同，但决策相关证据相同。
8. **性能**：逐候选做多次 skeleton/holes/gap 测量（纯 numpy/scipy），合成小图 50 tests 约 0.4 s；大规模 E2/E3（1,296 图）需缓存测量或批处理（当前每候选重算 before/after 全量统计）。
9. **npz 字节不确定**（zip 时间戳），只保证数组与文件名一致；JSONL 字节确定。
10. **VLM veto/confirm 语义未在真实响应分布上校准**；报告仅证明“接口/失败处理按设计工作”，不代表审核有效。
11. **v1.1 遮挡层的限制**（详见 §9.5 与 `reports/15_E0_occlusion_priority.md`）：z-order / 显式遮挡关系必须由配置或 LLM 提供，**未自动推断**；遮挡判定只用当前 mask ∪ support（没有从阴影/颜色/alpha 推导遮挡）；只在合成小图上验证，未在真实图校准；仍是 standalone，未接入旧 extractor；同像素仲裁只处理本轮 accepted 的 add/transfer 目标交集；transfer 的“污染像素例外”未实现（源当前 mask 内像素一律按 `OCCLUDER_PRIORITY_VIOLATION` 拒绝，污染请先走 remove）。

## 9. E0 v1.1 遮挡优先级（occlusion / z-order）

### 9.1 字段与关系

- `ObjectSpec.z_order: int = 0`：**数值越大越在上层/遮挡者**；`A 遮挡 B` ⇔ `z_A > z_B`。全部 0 = 未声明层级，旧行为不变。
- 可选显式关系：`A.occluded_by = (B,)` 或 `B.occludes = (A,)`（等价），用于 z 相同或无法用 z 排序的场合；显式关系不得与 z 矛盾（`B.occluded_by=(A,)` 要求 `z_A >= z_B`），否则 `RevisionContext.validate()` 报 `OCCLUSION_Z_ORDER_CONFLICT`；引用未知对象报 `OCCLUSION_RELATION_UNKNOWN_OBJECT`；显式等 z 关系若成有向环报 `OCCLUSION_RELATION_CYCLE`；自引用在 `ObjectSpec.__post_init__` 即报错。
- 遮挡边：`relation_edges(specs)` = z 边 ∪ 显式边（去重、排序）；`edge_provenance` 记录每条边来自 `z_order` / `occluded_by` / `occludes`，在 evidence 的 `via = ["z_order"]` 等字段可追溯。
- `occluder_footprint(H) = masks[H] | support_masks[H]`（`support_masks[H]` 不存在时只用 mask）。低层对象 `T` 的所有遮挡者 = `occluders_of(T)`。

### 9.2 语义（v1.1 新增）

1. **add 硬约束**：把候选 P 加到低层 T 时，对每个 `H ∈ occluders_of(T)`，若 `P ∩ occluder_footprint(H) ≠ ∅` → `OCCLUDED_BY_HIGHER_Z`（硬拒绝，即使 T 的 coverage/extent 会改善到 1.0，即使 H 没有 support_masks 只有当前 mask）。`candidate.occluded_by_higher_z_px / occluded_by` 记录被谁挡了多少。
2. **gap 的遮挡拆分**：旧的 `gap_*` / `coverage_of_support` / `unexplained_residual_px` 语义不变（仍以完整 support 为分母）。新增 `occluded_gap_px`、`visible_gap_px`（及 count/lengths）、`visible_support_px`、`occluded_support_px`、`covered_visible_support_px`、`coverage_of_visible_support`。**遮挡造成的 gap 不算缺墨**；add 只能用 visible gap 像素。无 support 时这些字段为 `null`（NA），不伪造 0。
3. **remove**：不新增硬约束——高层 remove 核心仍按原规则 `CORE_INTEGRITY_LOSS` 拒绝（`EXPOSES_LOWER_OBJECT` 只是附加证据码）。若被删像素落在被该对象遮挡的低层对象的 mask ∪ support 内，记录 `occlusion.exposes_lower_object=True`、`exposed_px`、`exposed_lower_objects`、`exposed_observed_ink_px`；**曝光不自动接受，也不自动否决**（它本身不改变 remove 的接受条件）。
4. **transfer 遮挡优先级**：
   - `source ∈ occluders_of(target)`（`z_S > z_T` 或显式遮挡）→ 硬拒绝 `OCCLUDER_PRIORITY_VIOLATION`（即使 target 更完整、source collateral 可接受、守恒/owner 唯一都满足）。当前实现不做“污染像素例外”：transfer 的 P 必须在 source 当前 mask 内，一律按此拒绝；错误归属请先 `remove` 或走 `transfer` 的其他规则。
   - `target ∈ occluders_of(source)`（被遮挡者 → 遮挡者）→ **遮挡层允许**，但仍需通过普通 transfer 规则（目标明确改善且无回归、collateral 可接受、`PIXEL_CONSERVED`、`VISIBLE_OWNER_UNIQUE`），通过后附加 `OCCLUDED_TO_OCCLUDER_TRANSFER`。
   - z 相同且无显式关系 → 旧逻辑（`direction="same_layer"`）。
   - transfer 的目标侧候选还要检查**除 source 外的更高层** footprint（`source_priority_excluded_px` 单独记录），若相交 → `OCCLUDED_BY_HIGHER_Z`。
5. **同像素竞争（engine）**：本轮 accepted 的 add/transfer 目标像素集合相交且目标 z 不同（或显式相互遮挡）→ 高 z 胜；低 z 候选在选前被改判 `reject`，原因码 `OCCLUSION_PRIORITY_LOST` + `OCCLUSION_PRIORITY_CONFLICT`，`evidence.occlusion.status="competition_lost"`，`competition.lost_to/winners/contested_px/loser_z_order` 记录；不 deferred、不应用。等 z 的竞争仍走旧的 priority → improvements → tie_signature → alternatives 路径。排序 key 把 `-target_z` 放在用户 `priority` **之前**（取舍：同层内优先级不变；跨层时用户 priority 不能压过遮挡关系，满足“低 z 候选不得因 priority/证据更强抢走遮挡者像素”）。
6. **对象逻辑**：owner 唯一、shared references（多 trajectory 引用同一 owner）、`foreign_masks`、collateral、`primitive_id` 唯一性全部保留；同一 primitive/共享引用仍只能有一个 owner 对象（`PRIMITIVE_OWNER_DUPLICATE` 仍是校验违规，z-order 不提供拆分 loophole）；U24 用共享引用（`traj:A`,`traj:B`）对象作为遮挡者验证 add/transfer 都不能拆分其像素与引用。U24 测试内还有**等 z 对照**：两对象都 z=1（无遮挡边）时 shared→low transfer 仍被 collateral/source-loss 规则拒绝（`direction="same_layer"`，无 `OCCLUDER_PRIORITY_VIOLATION`），shared 51 px 与 refs 不变；两条 owner 记录共用 `primitive_shared` 仍报 `PRIMITIVE_OWNER_DUPLICATE`。

### 9.3 新增 reason codes 一览

| code | 类型 | 触发 | 证据 |
|---|---|---|---|
| `OCCLUDED_BY_HIGHER_Z` | 硬 reject | add（及 transfer 目标侧）候选像素 ∩ 更高层 footprint | `occlusion.candidate.occluded_by*`、`target_occluder_details` |
| `OCCLUDER_PRIORITY_VIOLATION` | 硬 reject | transfer source 是 target 的遮挡者 | `occlusion.transfer.direction="occluder_to_occluded"` |
| `OCCLUDED_TO_OCCLUDER_TRANSFER` | accept（信息） | transfer 被遮挡者 → 遮挡者并通过普通规则 | `occlusion.transfer.direction="occluded_to_occluder"` |
| `OCCLUSION_PRIORITY_RESPECTED` | accept（信息） | add 的目标有遮挡者但候选全在可见区 | `occlusion.flags.add_respects_higher_z` |
| `OCCLUSION_PRIORITY_LOST` / `OCCLUSION_PRIORITY_CONFLICT` | reject（仲裁） | 低 z accepted 候选与高 z accepted 候选争同像素 | `occlusion.competition` |
| `EXPOSES_LOWER_OBJECT` | remove 信息（不改变接受性） | remove 像素落在低层对象 footprint | `occlusion.exposes_lower_object` 等 |

### 9.4 U17–U24 一览

| 单元 | 场景 | 期望/结果 |
|---|---|---|
| U17 | 低层 gap 被高层不透明 3×3 patch 的当前 mask 全遮（高层无 support） | reject `OCCLUDED_BY_HIGHER_Z`；`occluded_gap_px=3, visible_gap_px=0`；状态不变 |
| U18 | 对照：同一 T、同一 gap 候选，高层 patch 移到 non-occluding 位置 | accept `ADD_ACCEPTED` + `OCCLUSION_PRIORITY_RESPECTED`；gap 关闭，高层不变 |
| U19 | 高层 source（z=2）→ 低层 target（z=1）transfer，target gap 会关闭、collateral 可接受 | reject `OCCLUDER_PRIORITY_VIOLATION`；状态不变 |
| U20 | 被遮挡 source（z=1）→ 遮挡者 target（z=2）transfer | accept `TRANSFER_ACCEPTED` + `OCCLUDED_TO_OCCLUDER_TRANSFER`；守恒、owner 唯一、source loss 2 px 可接受 |
| U21 | 十字交叉同一像素 P，双方 add 都 accepted；低层候选 priority 0，高层 priority 1 | 高层胜并 apply；低层 `reject OCCLUSION_PRIORITY_LOST`；最终 P 仅 high 所有 |
| U22 | gap 4 px = 2 被高层 mask/support 遮 + 2 可见；候选为整段 gap | d1 `revise`（`OCCLUDED_BY_HIGHER_Z`）→ 裁成 2 个可见 px；d2 accept；`occluded_gap_px` 保持 2 |
| U23 | 全 z=0（U01 同构） | 与 v1.0 相同 accept；`occlusion.status=not_declared`，无遮挡码 |
| U24 | 共享引用对象（`primitive_shared`, `traj:A`,`traj:B`, z=2）作遮挡者；可见 gap add / 被遮 gap add / 共享→低层 transfer | 可见 gap accept；被遮 add reject `OCCLUDED_BY_HIGHER_Z`；transfer reject `OCCLUDER_PRIORITY_VIOLATION`；51 px 共享 owner、两条 refs 与 registry 不变 |

### 9.5 取舍与限制

- **z 先于用户 priority**：跨层时 z 是硬优先级；同层内 v1.0 的 priority/tie 行为完全保留（X-PRIORITY 仍成立）。若需要“同层不同目标同像素也分 priority”，仍由旧逻辑处理。
- **只有 accepted 候选才参与同像素仲裁**；若高层候选自己被 tie→alternatives 或被 hard reject，低层候选已在仲裁阶段被 reject（保守：不把 contested pixel 判给低层）。这是有意的“遮挡者优先/不确定则不抢”的取舍。
- **显式关系不得违背 z**（报 `OCCLUSION_Z_ORDER_CONFLICT`），不是“显式覆盖 z”。
- **遮挡判定只在 base state 的当前 mask ∪ support 上做**：若高层对象自己也有 gap（U21），低层 add 不会在 CV 阶段被遮挡硬约束拦下，而是由同像素竞争仲裁解决；若高层候选未被提出，低层可能暂时补上这个尚未被遮挡者拥有的像素（没有 support 时无法知道它被挡）。
- **两个对象 support 相互重叠**、遮挡者自身 support 与低层 owner 交叠等初始状态不新增校验（避免把“尚待修订的初始候选状态”误判为非法）；仅 add/transfer 目标侧与 remove 证据使用这些交叠。
- **真实图未校准**：U17–U24 全是合成 1-px/小 patch；z-order 由配置/LLM 给出，**没有从图像自动推断**（没有阴影/alpha/层次分割）；没有在真实图/synth3 上跑。
- 仍是 standalone，**未接入旧 extractor（figlab）**；旧 extractor、data、manuscript、synth3、E1–E3 结果均未改动。
