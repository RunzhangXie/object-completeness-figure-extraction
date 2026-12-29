"""Real unit tests for the v22 E0 object-completeness counterfactual revision layer.

Covers protocol 5.9 U01–U16 plus extra boundary tests of the rule system
(coverage-only rejection, insufficient-evidence unresolved, revise loop,
max_iterations, VLM ok/veto/timeout, priority tie-break, owner conflict,
remove-without-contamination, VLM parser, schema round-trip, invalid ops).

Run from the project root (``D:\\Harness\\projects\\2026-12-09-offline-text``)::

    python -m unittest validation_v22.tests.test_e0_unit -v

No real VLM is called: VLM paths use ``FakeVlmClient`` stubs only.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from validation_v22.e0 import (
    DecisionLogger,
    FakeVlmClient,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    RevisionEngine,
    RevisionContext,
    StateValidationError,
    VLMEvidence,
    apply_operation,
    mask_sha256,
    measure_object,
    parse_vlm_response,
    read_jsonl,
    relation_edges,
    sha256_json,
    validate_operation,
)
from validation_v22.e0.evidence import geometry_projection, tie_projection
from validation_v22.e0.prompts import build_prompt
from validation_v22.e0.scenarios import (
    build_extra_coverage_only,
    build_extra_insufficient,
    build_extra_iteration,
    build_extra_occlusion_explicit,
    build_extra_occlusion_remove_exposes,
    build_extra_owner_conflict,
    build_extra_priority,
    build_extra_remove_spur,
    build_extra_revise,
    build_extra_vlm_ok,
    build_extra_vlm_veto,
    build_u01,
    build_u02,
    build_u03,
    build_u04,
    build_u05,
    build_u06,
    build_u07,
    build_u08,
    build_u09,
    build_u10,
    build_u12,
    build_u13,
    build_u14,
    build_u15,
    build_u16,
    build_u17,
    build_u18,
    build_u19,
    build_u20,
    build_u21,
    build_u22,
    build_u23,
    build_u24,
    hline,
    pts_mask,
    swapped_channel_context,
    vline,
)


def run_scenario(sc):
    """Run a Scenario with its config / optional fake VLM client / proposer."""
    engine = RevisionEngine(sc.config, vlm_client=sc.vlm_client)
    if sc.proposer is not None:
        return engine.run(sc.context, proposer=sc.proposer)
    return engine.run(sc.context, proposals=sc.proposals)


def codes_of(decision):
    return set(decision.reason_codes)


# ===========================================================================
# U01–U16 (protocol 5.9)
# ===========================================================================
class TestE0ProtocolUnits(unittest.TestCase):
    # ---- U01 -------------------------------------------------------------
    def test_u01_add_missing_ink_accepted(self):
        """U01: add deleted solid-line segment -> accepted, gap reduced."""
        sc = build_u01()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(len(res.decisions), 1)
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertEqual(d.iteration, 0)
        self.assertTrue(d.selected)
        self.assertTrue({"ADD_ACCEPTED", "GAP_REDUCED", "TOPOLOGY_IMPROVED"} <= codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.extent["before"]["gap_count"], 1)
        self.assertEqual(ev.extent["after"]["gap_count"], 0)
        self.assertEqual(ev.extent["before"]["gap_lengths"], [3])
        self.assertEqual(ev.extent["after"]["gap_lengths"], [])
        self.assertAlmostEqual(ev.extent["before"]["coverage_of_support"], 17 / 20, places=6)
        self.assertAlmostEqual(ev.extent["after"]["coverage_of_support"], 1.0, places=6)
        self.assertEqual(ev.topology["before"]["components"], 2)
        self.assertEqual(ev.topology["after"]["components"], 1)
        self.assertEqual(ev.extent["before"]["endpoints"], 4)
        self.assertEqual(ev.extent["after"]["endpoints"], 2)
        self.assertIn("topology", d.improvements)
        self.assertIn("extent", d.improvements)
        self.assertEqual(ev.collateral["status"], "none")
        self.assertEqual(ev.contamination["status"], "unchanged")
        # final state: gap filled, conserved, valid, unique owner
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.support_masks["curve_a"]))
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])
        self.assertTrue(res.ledger["state_valid_final"])
        self.assertEqual(res.ledger["added_px"], 3)
        self.assertEqual(res.final_context.validate(), [])
        # traceability: before/after masks + hashes + operation/config/prompt hashes
        op = sc.proposals[0]
        self.assertEqual(d.operation_hash, op.operation_hash())
        self.assertEqual(d.config_hash, sc.config.config_hash())
        self.assertEqual(d.before_mask_hash, mask_sha256(sc.context.masks["curve_a"]))
        self.assertEqual(d.after_mask_hash, mask_sha256(res.final_context.masks["curve_a"]))
        self.assertEqual(d.before_state_hash, sc.context.state_hash())
        self.assertEqual(d.after_state_hash, res.final_context.state_hash())
        self.assertEqual(d.before_state_hash, res.before_state_hash)
        self.assertEqual(d.after_state_hash, res.after_state_hash)
        self.assertEqual(len(d.decision_hash), 64)
        self.assertEqual(len(d.prompt_hash), 64)
        self.assertEqual(d.prompt_hash, sc.config.prompt_hash)
        self.assertIsNone(d.model_response_id)
        self.assertFalse(d.vlm_called)
        self.assertEqual(ev.vlm_judgment["status"], "not_called")
        self.assertIsNone(ev.vlm_judgment["judgment"])
        self.assertEqual(d.operation, op.to_dict())

    # ---- U02 -------------------------------------------------------------
    def test_u02_blank_add_rejected(self):
        """U02: add pixels far from the curve in blank space -> rejected."""
        sc = build_u02()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertFalse(d.selected)
        self.assertIn("NO_STRUCTURAL_IMPROVEMENT", codes_of(d))
        self.assertIn("MORPHOLOGY_WORSENED", codes_of(d))
        self.assertIn("TOPOLOGY_WORSENED", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.extent["status"], "unchanged")
        self.assertAlmostEqual(ev.extent["before"]["coverage_of_support"], 1.0)
        self.assertAlmostEqual(ev.extent["after"]["coverage_of_support"], 1.0)
        self.assertFalse(ev.extent["flags"]["coverage_improved"])
        self.assertFalse(ev.extent["flags"]["coverage_decreased"])
        self.assertEqual(ev.topology["before"]["components"], 1)
        self.assertEqual(ev.topology["after"]["components"], 2)
        self.assertEqual(ev.topology["before"]["endpoints"], 2)
        self.assertEqual(ev.topology["after"]["endpoints"], 4)
        self.assertEqual(ev.morphology["before"]["skeleton_components"], 1)
        self.assertEqual(ev.morphology["after"]["skeleton_components"], 2)
        cand = ev.cv_measurements["candidate"]
        self.assertEqual(cand["attachment_ratio"], 0.0)
        self.assertEqual(cand["observed_ink_fraction"], 0.0)
        self.assertFalse(ev.morphology["flags"]["candidate_supported"])
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.masks["curve_a"]))

    # ---- U03 -------------------------------------------------------------
    def test_u03_legend_add_rejected_contamination(self):
        """U03: adding a same-colour legend short line -> rejected as foreign/contamination."""
        sc = build_u03()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("IDENTITY_FOREIGN", codes_of(d))
        self.assertIn("CONTAMINATION_INCREASED", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.contamination["before"]["total_px"], 0)
        self.assertEqual(ev.contamination["after"]["total_px"], 6)
        self.assertEqual(ev.contamination["after"]["by_class"]["legend"], 6)
        self.assertEqual(ev.contamination["candidate"]["foreign_by_class"]["legend"], 6)
        self.assertEqual(ev.contamination["status"], "increased")
        self.assertEqual(ev.identity["status"], "conflict")
        self.assertTrue(ev.identity["flags"]["identity_foreign_conflict"])
        self.assertEqual(ev.identity["flags"]["candidate_foreign_px"], 6)
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertEqual(res.applied_operation_ids, ())
        self.assertFalse(res.final_context.masks["curve_a"][15, 24:30].any())

    # ---- U04 -------------------------------------------------------------
    def test_u04_remove_core_rejected_pixels_retained(self):
        """U04: removing pixels from the correct solid-line core -> rejected, retained."""
        sc = build_u04()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("CORE_INTEGRITY_LOSS", codes_of(d))
        self.assertIn("PROTECTED_CORE_REMOVED", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.extent["before"]["coverage_of_support"], 1.0)
        self.assertAlmostEqual(ev.extent["after"]["coverage_of_support"], 21 / 24, places=6)
        self.assertEqual(ev.extent["before"]["gap_count"], 0)
        self.assertEqual(ev.extent["after"]["gap_count"], 1)
        self.assertEqual(ev.extent["after"]["gap_lengths"], [3])
        self.assertEqual(ev.topology["before"]["components"], 1)
        self.assertEqual(ev.topology["after"]["components"], 2)
        self.assertEqual(ev.extent["before"]["endpoints"], 2)
        self.assertEqual(ev.extent["after"]["endpoints"], 4)
        self.assertTrue(ev.topology["flags"]["necessary_topology_broken"])
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        # pixels retained: final mask identical to the initial 24-px line
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 24)
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.masks["curve_a"]))
        for y, x in [(10, 12), (10, 13), (10, 14)]:
            self.assertTrue(res.final_context.masks["curve_a"][y, x])

    # ---- U05 -------------------------------------------------------------
    def test_u05_remove_legend_accepted(self):
        """U05: removing an erroneously included legend region -> accepted."""
        sc = build_u05()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue({"REMOVE_ACCEPTED", "CONTAMINATION_DECREASED", "TARGET_INTEGRITY_PRESERVED"} <= codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.contamination["before"]["total_px"], 6)
        self.assertEqual(ev.contamination["after"]["total_px"], 0)
        self.assertEqual(ev.contamination["status"], "decreased")
        self.assertEqual(ev.topology["before"]["components"], 2)
        self.assertEqual(ev.topology["after"]["components"], 1)
        self.assertEqual(ev.topology["before"]["endpoints"], 4)
        self.assertEqual(ev.topology["after"]["endpoints"], 2)
        self.assertEqual(ev.extent["before"]["coverage_of_support"], 1.0)
        self.assertEqual(ev.extent["after"]["coverage_of_support"], 1.0)
        self.assertEqual(ev.extent["after"]["n_pixels"], 22)
        self.assertEqual(ev.extent["before"]["n_pixels"], 28)
        self.assertEqual(res.ledger["removed_px"], 6)
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])
        self.assertEqual(res.final_context.validate(), [])
        legend = sc.context.foreign_masks["legend"]
        self.assertFalse((res.final_context.masks["curve_a"] & legend).any())
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 22)

    # ---- U06 -------------------------------------------------------------
    def test_u06_transfer_to_correct_owner(self):
        """U06: contested segment transferred to the owner whose gap it closes."""
        sc = build_u06()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue(
            {"TRANSFER_ACCEPTED", "PIXEL_CONSERVED", "VISIBLE_OWNER_UNIQUE", "SOURCE_LOSS_ACCEPTABLE"}
            <= codes_of(d)
        )
        ev = d.evidence
        self.assertIs(ev.topology["flags"]["visible_ink_conserved"], True)
        self.assertIs(ev.topology["flags"]["owner_unique_after"], True)
        self.assertEqual(ev.collateral["status"], "acceptable")
        self.assertTrue(ev.collateral["flags"]["any_other_object_affected"])
        self.assertFalse(ev.collateral["flags"]["any_unacceptable"])
        src = ev.collateral["other_objects"]["curve_a"]
        self.assertEqual(src["extent_loss_px"], 2)
        self.assertEqual(src["extent_loss_ratio"], 2 / 16)
        self.assertEqual(src["coverage_delta"], 0.0)
        self.assertEqual(src["gap_count_delta"], 0)
        self.assertEqual(src["components_delta"], 0)
        self.assertEqual(src["endpoints_delta"], 0)
        self.assertEqual(src["topology_broken"], False)
        self.assertEqual(src["acceptable"], True)
        self.assertTrue(src["references_preserved"])
        self.assertGreater(d.evidence.extent["after"]["coverage_of_support"], d.evidence.extent["before"]["coverage_of_support"])
        self.assertEqual(ev.extent["before"]["gap_count"], 1)
        self.assertEqual(ev.extent["after"]["gap_count"], 0)
        # ownership after transfer
        ctx = sc.context
        after = res.final_context
        b_expected = pts_mask(ctx.shape, hline(6, 3, 14))
        a_expected = pts_mask(ctx.shape, vline(8, 7, 20))
        self.assertTrue(np.array_equal(after.masks["curve_b"], b_expected))
        self.assertTrue(np.array_equal(after.masks["curve_a"], a_expected))
        self.assertFalse((after.masks["curve_a"] & after.masks["curve_b"]).any())
        self.assertEqual(int(after.masks["curve_b"].sum()), 12)
        self.assertEqual(int(after.masks["curve_a"].sum()), 14)
        self.assertEqual(after.total_pixels(), ctx.total_pixels())
        self.assertEqual(after.pixel_owner_counts().max(), 1)
        self.assertEqual(after.validate(), [])
        self.assertEqual(res.ledger["transferred_px"], 2)
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])

    # ---- U07 -------------------------------------------------------------
    def test_u07_shared_stroke_references_preserved(self):
        """U07: one shared stroke supports two trajectories; owner unique, refs kept."""
        sc = build_u07()
        ctx = sc.context
        self.assertEqual(len(ctx.masks), 1)
        self.assertEqual(int(ctx.total_pixels()), 16)
        self.assertEqual(ctx.validate(), [])
        self.assertEqual(ctx.reference_registry, {"traj:A": "primitive_shared", "traj:B": "primitive_shared"})
        before = ctx.candidate_state("stroke_shared")
        self.assertEqual(before.references, ("traj:A", "traj:B"))
        self.assertEqual(before.primitive_id, "primitive_shared")
        self.assertEqual(before.n_pixels, 16)
        self.assertEqual(before.mask_sha256, mask_sha256(ctx.masks["stroke_shared"]))
        self.assertEqual(before.mask_path, "memory://U07/stroke_shared.npy")
        self.assertEqual(before.constraints.required_components, 1)
        self.assertEqual(ctx.reference_registry["traj:A"], ctx.reference_registry["traj:B"])
        # before: pixels are owned once, not twice (two refs do NOT mean 32 pixels)
        counts = ctx.pixel_owner_counts()
        self.assertEqual(int(counts.max()), 1)
        self.assertEqual(int((counts == 1).sum()), 16)

        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        after = res.final_context
        self.assertEqual(after.validate(), [])
        after_state = after.candidate_state("stroke_shared")
        self.assertEqual(after_state.references, ("traj:A", "traj:B"))
        self.assertEqual(after_state.primitive_id, "primitive_shared")
        self.assertEqual(after_state.n_pixels, 18)
        self.assertEqual(len(after.masks), 1)
        self.assertEqual(int(after.total_pixels()), 18)
        self.assertEqual(int(after.pixel_owner_counts().max()), 1)
        self.assertEqual(int((after.pixel_owner_counts() == 1).sum()), 18)
        self.assertEqual(after.reference_registry, {"traj:A": "primitive_shared", "traj:B": "primitive_shared"})
        self.assertEqual(after.specs["stroke_shared"].references, ("traj:A", "traj:B"))
        flags = d.evidence.identity["flags"]
        self.assertTrue(flags["references_preserved"])
        self.assertEqual(flags["reference_count_before"], 2)
        self.assertEqual(flags["reference_count_after"], 2)
        self.assertEqual(flags["primitive_id_before"], "primitive_shared")
        self.assertEqual(flags["primitive_id_after"], "primitive_shared")
        self.assertFalse(flags["identity_conflict"])
        self.assertEqual(d.evidence.identity["after"]["reference_count"], 2)
        self.assertEqual(d.evidence.identity["after"]["references"], ["traj:A", "traj:B"])
        self.assertEqual(d.evidence.identity["before"]["references"], ["traj:A", "traj:B"])
        self.assertTrue({"ADD_ACCEPTED", "GAP_REDUCED"} <= codes_of(d))
        self.assertEqual(res.ledger["added_px"], 2)
        self.assertTrue(res.ledger["conserved"])

    # ---- U08 -------------------------------------------------------------
    def test_u08_loop_gap_closure_accepted(self):
        """U08: filling the gap of a loop outline closes the loop and is accepted."""
        sc = build_u08()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue({"ADD_ACCEPTED", "CLOSED_LOOP_FORMED", "TOPOLOGY_IMPROVED"} <= codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.topology["before"]["loops"], 0)
        self.assertEqual(ev.topology["after"]["loops"], 1)
        self.assertEqual(ev.topology["before"]["endpoints"], 2)
        self.assertEqual(ev.topology["after"]["endpoints"], 0)
        self.assertIs(ev.topology["satisfied_before"]["required_closed_loops"]["satisfied"], False)
        self.assertIs(ev.topology["satisfied_after"]["required_closed_loops"]["satisfied"], True)
        self.assertIs(ev.topology["satisfied_before"]["required_endpoints"]["satisfied"], False)
        self.assertIs(ev.topology["satisfied_after"]["required_endpoints"]["satisfied"], True)
        fixed = {v["constraint"] for v in ev.topology["fixed_violations"]}
        self.assertIn("required_closed_loops", fixed)
        self.assertIn("required_endpoints", fixed)
        self.assertGreaterEqual(ev.topology["flags"]["fixed_violation_count"], 2)
        self.assertEqual(ev.extent["before"]["gap_count"], 1)
        self.assertEqual(ev.extent["after"]["gap_count"], 0)
        self.assertEqual(int(res.final_context.masks["loop_a"].sum()), 54)
        self.assertEqual(res.final_context.validate(), [])
        self.assertTrue(res.ledger["conserved"])

    # ---- U09 -------------------------------------------------------------
    def test_u09_wrong_loop_or_extra_branch_rejected(self):
        """U09: adding a chord that creates a loop and two extra junctions -> rejected."""
        sc = build_u09()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("TOPOLOGY_VIOLATION", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.topology["before"]["loops"], 0)
        self.assertEqual(ev.topology["after"]["loops"], 1)
        self.assertEqual(ev.topology["before"]["junction_count"], 0)
        self.assertEqual(ev.topology["after"]["junction_count"], 2)
        self.assertIs(ev.topology["flags"]["necessary_topology_broken"], True)
        introduced = {v["constraint"] for v in ev.topology["introduced_violations"]}
        self.assertIn("required_closed_loops", introduced)
        self.assertIn("max_branch_points", introduced)
        self.assertEqual(ev.topology["status"], "worsened")
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.masks["curve_a"]))
        for y, x in sc.proposals[0].pixel_indices:
            self.assertFalse(res.final_context.masks["curve_a"][y, x])

    # ---- U10 -------------------------------------------------------------
    def test_u10_exact_tie_alternatives(self):
        """U10: two symmetric fillings with identical evidence -> alternatives."""
        sc = build_u10()
        res = run_scenario(sc)
        self.assertEqual(res.status, "alternatives")
        self.assertEqual(res.stopped_reason, "ambiguous_tie")
        self.assertEqual(len(res.decisions), 2)
        self.assertEqual(set(res.alternatives), {"u10-fill-left", "u10-fill-right"})
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.masks["curve_a"]))
        a, b = res.decisions
        for d in (a, b):
            self.assertEqual(d.status, "alternatives")
            self.assertIn("ALTERNATIVES_TIE", codes_of(d))
            self.assertFalse(d.selected)
            self.assertEqual(set(d.alternative_operation_ids), {"u10-fill-left", "u10-fill-right"})
        # the evidence really is indistinguishable at decision level
        self.assertEqual(a.evidence.tie_signature, b.evidence.tie_signature)
        self.assertEqual(tie_projection(a.evidence), tie_projection(b.evidence))
        self.assertEqual(a.evidence.geometry_sha256, b.evidence.geometry_sha256)
        self.assertNotEqual(a.operation_hash, b.operation_hash)
        self.assertNotEqual(a.operation_id, b.operation_id)
        # the raw measurements still retain their different coordinates
        self.assertNotEqual(
            a.evidence.cv_measurements["target_after"]["endpoint_points"],
            b.evidence.cv_measurements["target_after"]["endpoint_points"],
        )

    # ---- U11 -------------------------------------------------------------
    def test_u11_rerun_identical_hashes_and_logs(self):
        """U11: same input run twice (and once with reversed proposal order) -> identical."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def one(name, reverse=False):
                sc = build_u16()
                run_dir = root / name
                run_dir.mkdir(parents=True, exist_ok=True)
                logger = DecisionLogger(
                    run_dir / "decisions.jsonl", mask_dir=run_dir / "masks", save_masks=True
                )
                try:
                    proposals = list(reversed(sc.proposals)) if reverse else sc.proposals
                    res = RevisionEngine(sc.config, logger=logger).run(sc.context, proposals=proposals)
                finally:
                    logger.close()
                return res, (run_dir / "decisions.jsonl").read_bytes(), run_dir

            r1, log1, d1 = one("run1")
            r2, log2, d2 = one("run2")
            r3, log3, d3 = one("run3_reversed", reverse=True)

            def normalized(res):
                payload = res.to_dict()
                payload.pop("log_path", None)
                return payload

            self.assertEqual(normalized(r1), normalized(r2))
            self.assertEqual(normalized(r1), normalized(r3))
            self.assertEqual(log1, log2)
            self.assertEqual(log1, log3)
            self.assertEqual([d.decision_hash for d in r1.decisions], [d.decision_hash for d in r2.decisions])
            self.assertEqual([d.decision_hash for d in r1.decisions], [d.decision_hash for d in r3.decisions])
            self.assertEqual(r1.before_state_hash, r2.before_state_hash)
            self.assertEqual(r1.after_state_hash, r2.after_state_hash)
            self.assertEqual(r1.config_hash, r2.config_hash)
            self.assertEqual([d.operation_hash for d in r1.decisions], [d.operation_hash for d in r2.decisions])
            self.assertEqual(r1.ledger, r2.ledger)
            self.assertEqual(r1.ledger, r3.ledger)
            self.assertEqual(r1.applied_operation_ids, r2.applied_operation_ids)
            self.assertEqual(r1.applied_operation_ids, r3.applied_operation_ids)
            self.assertEqual(len(read_jsonl(d1 / "decisions.jsonl")), 3)
            # same mask artifacts, same arrays
            names1 = sorted(p.name for p in (d1 / "masks").glob("*.npz"))
            names2 = sorted(p.name for p in (d2 / "masks").glob("*.npz"))
            self.assertEqual(names1, names2)
            for name in names1:
                with np.load(d1 / "masks" / name) as z1, np.load(d2 / "masks" / name) as z2:
                    self.assertEqual(sorted(z1.files), sorted(z2.files))
                    for key in z1.files:
                        self.assertTrue(np.array_equal(z1[key], z2[key]), f"mask array differs: {name}:{key}")
            # determinism of the hashes themselves
            self.assertEqual(len({d.decision_hash for d in r1.decisions}), 3)

    # ---- U12 -------------------------------------------------------------
    def test_u12_colour_channel_swap_geometry_stable(self):
        """U12: swap RGB channels; geometry criteria stable, colour semantics config-controlled."""
        sc = build_u12()
        ctx = sc.context
        self.assertEqual(sc.config.color_semantics, "use")
        r1 = run_scenario(sc)
        swapped = swapped_channel_context(ctx)
        self.assertTrue(np.array_equal(swapped.observed_ink_mask, ctx.observed_ink_mask))
        self.assertEqual(swapped.state_hash(), ctx.state_hash())
        self.assertFalse(np.array_equal(swapped.image, ctx.image))
        r2 = RevisionEngine(RevisionConfig(color_semantics="use", channel_order="bgr")).run(swapped, proposals=sc.proposals)
        r3 = RevisionEngine(RevisionConfig(color_semantics="use", channel_order="rgb")).run(swapped, proposals=sc.proposals)
        r4 = RevisionEngine(RevisionConfig(color_semantics="ignore", channel_order="rgb")).run(swapped, proposals=sc.proposals)
        d1, d2, d3, d4 = [r.decisions[0] for r in (r1, r2, r3, r4)]

        # geometry is stable across all colour configurations
        geoms = {d.evidence.geometry_sha256 for d in (d1, d2, d3, d4)}
        self.assertEqual(len(geoms), 1)
        self.assertEqual(geometry_projection(d1.evidence), geometry_projection(d2.evidence))
        self.assertEqual(geometry_projection(d1.evidence), geometry_projection(d3.evidence))

        # adapted channel order restores identical colour evidence & decision
        self.assertEqual(d1.status, "accept")
        self.assertEqual(d2.status, "accept")
        self.assertEqual(d1.reason_codes, d2.reason_codes)
        self.assertEqual(d1.evidence.tie_signature, d2.evidence.tie_signature)
        self.assertEqual(d1.evidence.identity, d2.evidence.identity)
        c1 = d1.evidence.identity["candidate"]["color"]
        c2 = d2.evidence.identity["candidate"]["color"]
        self.assertEqual(c1["status"], "consistent")
        self.assertEqual(c2["status"], "consistent")
        self.assertAlmostEqual(c1["mean_distance"], 0.0)
        self.assertAlmostEqual(c2["mean_distance"], 0.0)
        self.assertEqual(r1.after_state_hash, r2.after_state_hash)

        # mismatched colour semantics: only colour evidence changes -> identity colour conflict reject
        self.assertEqual(d3.status, "reject")
        self.assertIn("IDENTITY_COLOR_MISMATCH", codes_of(d3))
        self.assertEqual(d3.evidence.identity["status"], "conflict")
        self.assertEqual(d3.evidence.identity["candidate"]["color"]["status"], "inconsistent")
        self.assertGreater(d3.evidence.identity["candidate"]["color"]["mean_distance"], sc.config.color_tolerance)
        self.assertEqual(r3.applied_operation_ids, ())
        self.assertEqual(r3.before_state_hash, r3.after_state_hash)
        self.assertEqual(geometry_projection(d1.evidence), geometry_projection(d3.evidence))

        # colour semantics ignored: swapped channels are irrelevant -> CV accept again
        self.assertEqual(d4.status, "accept")
        self.assertEqual(d4.evidence.identity["status"], "unverified")
        self.assertEqual(d4.evidence.identity["candidate"]["color"]["status"], "not_evaluated")
        self.assertEqual(d1.reason_codes, d4.reason_codes)
        self.assertEqual(geometry_projection(d1.evidence), geometry_projection(d4.evidence))
        self.assertTrue(d3.selected is False and d4.selected is True)

    # ---- U13 -------------------------------------------------------------
    def test_u13_vlm_parse_error_recorded(self):
        """U13: VLM returns unparsable text -> parse error recorded, no fabricated judgment."""
        sc = build_u13()
        # control: the CV-only path would accept this same candidate
        control_sc = build_u01(case_id="U13")
        control = RevisionEngine(RevisionConfig()).run(control_sc.context, proposals=control_sc.proposals)
        self.assertEqual(control.decisions[0].status, "accept")

        res = run_scenario(sc)
        self.assertEqual(res.status, "unresolved")
        self.assertEqual(res.stopped_reason, "unresolved")
        d = res.decisions[0]
        self.assertEqual(d.status, "unresolved")
        self.assertIn("VLM_PARSE_ERROR", codes_of(d))
        self.assertIn("VLM_REQUIRED_UNRESOLVED", codes_of(d))
        self.assertNotIn("VLM_SUPPORTS_ACCEPT", codes_of(d))
        v = d.evidence.vlm_judgment
        self.assertEqual(v["status"], "parse_error")
        self.assertIsNone(v["judgment"])  # no fabricated judgment
        self.assertIsNone(d.evidence.vlm_judgment["judgment"])
        self.assertIn("json_error", v["parse_error"])
        self.assertEqual(v["raw_text"], "Looks good to me: the after panel closes the gap nicely, so accept it.")
        self.assertEqual(v["response_id"], "stub-u13-001")
        self.assertEqual(v["attempts"], 1)
        self.assertTrue(d.vlm_called)
        self.assertEqual(d.model_response_id, "stub-u13-001")
        self.assertEqual(len(sc.vlm_client.calls), 1)
        self.assertEqual(d.prompt_hash, sc.vlm_client.calls[0].prompt_hash)
        self.assertEqual(v["prompt_hash"], d.prompt_hash)
        self.assertEqual(len(d.prompt_hash), 64)
        self.assertIn("VLM_PARSE_ERROR", d.evidence.unresolved_reasons)
        # no silent accept: state unchanged
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertFalse(res.final_context.masks["curve_a"][10, 12:15].any())
        # audit request carries before/after masks (not GT)
        req = sc.vlm_client.calls[0]
        self.assertTrue(np.array_equal(req.before_mask, sc.context.masks["curve_a"]))
        self.assertTrue(np.array_equal(req.after_mask, sc.context.masks["curve_a"] | pts_mask(sc.context.shape, [(10, 12), (10, 13), (10, 14)])))
        self.assertNotIn("accept it", req.prompt.lower())

    # ---- U14 -------------------------------------------------------------
    def test_u14_vlm_unclear_unresolved(self):
        """U14: VLM returns unclear -> unresolved, no auto-accept, no retry."""
        sc = build_u14()
        res = run_scenario(sc)
        self.assertEqual(res.status, "unresolved")
        self.assertEqual(res.stopped_reason, "unresolved")
        d = res.decisions[0]
        self.assertIn(d.status, ("unresolved", "alternatives"))
        self.assertNotEqual(d.status, "accept")
        self.assertIn("VLM_UNCLEAR", codes_of(d))
        v = d.evidence.vlm_judgment
        self.assertEqual(v["status"], "unclear")
        self.assertIsNotNone(v["judgment"])
        self.assertEqual(v["judgment"]["preferred_candidate"], "unclear")
        self.assertEqual(v["judgment"]["extent"], "unclear")
        self.assertEqual(v["judgment"]["topology"], "unclear")
        self.assertEqual(v["judgment"]["confidence"], 0.4)
        self.assertEqual(v["response_id"], "stub-u14-001")
        self.assertEqual(len(sc.vlm_client.calls), 1)  # unclear is not retried
        self.assertTrue(d.vlm_called)
        self.assertEqual(d.model_response_id, "stub-u14-001")
        self.assertIn("VLM_UNCLEAR", d.evidence.unresolved_reasons)
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertFalse(res.final_context.masks["curve_a"][10, 12:15].any())

    # ---- U15 -------------------------------------------------------------
    def test_u15_collateral_computed_and_blocks(self):
        """U15: transfer would destroy curve_b -> collateral computed and enters rejection."""
        sc = build_u15()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("COLLATERAL_UNACCEPTABLE", codes_of(d))
        self.assertIn("SOURCE_LOSS_UNACCEPTABLE", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.collateral["status"], "unacceptable")
        self.assertTrue(ev.collateral["flags"]["any_other_object_affected"])
        self.assertTrue(ev.collateral["flags"]["any_unacceptable"])
        self.assertEqual(ev.collateral["total_extent_loss_px"], 3)
        self.assertIn("curve_b", ev.collateral["other_objects"])
        ent = ev.collateral["other_objects"]["curve_b"]
        self.assertEqual(ent["extent_loss_px"], 3)
        self.assertEqual(ent["extent_loss_ratio"], 1.0)
        self.assertEqual(ent["coverage_before"], 1.0)
        self.assertEqual(ent["coverage_after"], 0.0)
        self.assertEqual(ent["gap_count_delta"], 1)
        self.assertEqual(ent["residual_delta"], 3)
        self.assertIs(ent["topology_broken"], True)
        self.assertIs(ent["acceptable"], False)
        self.assertIs(ent["references_preserved"], False)
        self.assertEqual(ent["n_pixels_after"], 0)
        for reason in ("REQUIRED_TOPOLOGY_BROKEN", "EXTENT_BELOW_MINIMUM", "SUPPORT_COVERAGE_DECREASED",
                       "RESIDUAL_INCREASED", "GAP_INTRODUCED", "REFERENCES_ORPHANED"):
            self.assertIn(reason, ent["reasons"])
        # target-side gain exists, yet collateral blocks acceptance
        self.assertTrue(d.improvements)
        self.assertEqual(d.regressions, ())
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertEqual(int(res.final_context.masks["curve_b"].sum()), 3)
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 9)

    # ---- U16 -------------------------------------------------------------
    def test_u16_combined_operations_conserved_unique_owner(self):
        """U16: combined add + remove + transfer -> pixel-conserved, unique owners."""
        sc = build_u16()
        ctx = sc.context
        self.assertEqual(int(ctx.total_pixels()), 58)
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 1)
        self.assertEqual(len(res.decisions), 3)
        self.assertEqual(len(res.applied_operation_ids), 3)
        self.assertEqual(set(res.applied_operation_ids), {"u16-add-gap-a", "u16-remove-legend-d", "u16-transfer-s-to-b"})
        for d in res.decisions:
            self.assertEqual(d.status, "accept")
            self.assertTrue(d.selected)
            self.assertEqual(d.iteration, 0)
        ledger = res.ledger
        self.assertEqual(ledger["n_pixels_initial"], 58)
        self.assertEqual(ledger["n_pixels_final"], 56)
        self.assertEqual(ledger["added_px"], 3)
        self.assertEqual(ledger["removed_px"], 5)
        self.assertEqual(ledger["transferred_px"], 2)
        self.assertEqual(ledger["expected_final_px"], 56)
        self.assertEqual(ledger["n_pixels_final"], ledger["n_pixels_initial"] + ledger["added_px"] - ledger["removed_px"])
        self.assertTrue(ledger["conserved"])
        self.assertTrue(ledger["owner_unique_final"])
        self.assertTrue(ledger["state_valid_final"])

        after = res.final_context
        self.assertEqual(after.validate(), [])
        counts = after.pixel_owner_counts()
        self.assertEqual(int(counts.max()), 1)
        self.assertEqual(int((counts > 1).sum()), 0)
        self.assertEqual({k: int(v.sum()) for k, v in after.masks.items()},
                         {"curve_a": 16, "curve_d": 20, "curve_b": 12, "curve_s": 8})
        self.assertEqual(int(after.total_pixels()), 56)
        owner = after.owner_ids_map()

        # add: gap pixels now owned by curve_a
        for p in [(5, 8), (5, 9), (5, 10)]:
            self.assertEqual(owner[p], "curve_a")
        # remove: legend pixels owned by nobody
        for x in range(24, 29):
            self.assertEqual(owner[(13, x)], "")
            self.assertFalse(any(m[13, x] for m in after.masks.values()))
        # transfer: contested pixels now owned by curve_b, no longer curve_s
        for p in [(21, 29), (21, 30)]:
            self.assertEqual(owner[p], "curve_b")
            self.assertFalse(after.masks["curve_s"][p])
        self.assertTrue(np.array_equal(after.masks["curve_a"], pts_mask(ctx.shape, hline(5, 2, 17))))
        self.assertTrue(np.array_equal(after.masks["curve_d"], pts_mask(ctx.shape, hline(13, 3, 22))))
        self.assertTrue(np.array_equal(after.masks["curve_b"], pts_mask(ctx.shape, hline(21, 24, 35))))
        self.assertTrue(np.array_equal(after.masks["curve_s"], pts_mask(ctx.shape, vline(29, 22, 29))))
        # per-transfer conservation: S 10->8, B 10->12
        self.assertEqual(int(ctx.masks["curve_s"].sum()), 10)
        self.assertEqual(int(ctx.masks["curve_b"].sum()), 10)
        self.assertEqual(int(ctx.masks["curve_s"].sum()) + int(ctx.masks["curve_b"].sum()),
                         int(after.masks["curve_s"].sum()) + int(after.masks["curve_b"].sum()))
        # references survive; shared B refs still two data trajectories on one owner
        self.assertEqual(after.specs["curve_b"].primitive_id, "primitive_B")
        self.assertEqual(after.specs["curve_b"].references, ("traj:B1", "traj:B2"))
        self.assertEqual(after.specs["curve_s"].references, ("traj:S",))
        self.assertEqual(after.reference_registry["traj:B1"], "primitive_B")
        self.assertEqual(after.reference_registry["traj:B2"], "primitive_B")

        by_id = {d.operation_id: d for d in res.decisions}
        self.assertIn("ADD_ACCEPTED", codes_of(by_id["u16-add-gap-a"]))
        self.assertIn("REMOVE_ACCEPTED", codes_of(by_id["u16-remove-legend-d"]))
        self.assertIn("TRANSFER_ACCEPTED", codes_of(by_id["u16-transfer-s-to-b"]))
        self.assertIs(by_id["u16-transfer-s-to-b"].evidence.topology["flags"]["visible_ink_conserved"], True)
        self.assertEqual(by_id["u16-remove-legend-d"].evidence.contamination["after"]["total_px"], 0)
        self.assertEqual(by_id["u16-transfer-s-to-b"].evidence.extent["after"]["gap_count"], 0)
        self.assertEqual(by_id["u16-add-gap-a"].evidence.extent["after"]["gap_count"], 0)
        # batch ledger recorded in the round
        self.assertEqual(len(res.rounds), 1)
        self.assertEqual(res.rounds[0]["batch_ledger"]["n_pixels_after"], 56)
        self.assertTrue(res.rounds[0]["batch_ledger"]["conserved"])
        self.assertEqual(set(res.rounds[0]["selected_operation_ids"]), set(res.applied_operation_ids))


# ===========================================================================
# extra rule-boundary tests
# ===========================================================================
class TestE0ExtraRules(unittest.TestCase):
    def test_x_coverage_only_rejected(self):
        """Coverage gain without observed-ink / morphological support is not sufficient."""
        sc = build_extra_coverage_only()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("COVERAGE_ONLY_NOT_SUFFICIENT", codes_of(d))
        self.assertIn("CANDIDATE_MORPHOLOGY_UNSUPPORTED", codes_of(d))
        ev = d.evidence
        self.assertTrue(ev.extent["flags"]["coverage_improved"])
        self.assertAlmostEqual(ev.extent["before"]["coverage_of_support"], 13 / 16, places=6)
        self.assertAlmostEqual(ev.extent["after"]["coverage_of_support"], 1.0, places=6)
        self.assertEqual(ev.extent["before"]["unexplained_residual_px"], 3)
        self.assertEqual(ev.extent["after"]["unexplained_residual_px"], 0)
        self.assertEqual(ev.cv_measurements["candidate"]["observed_ink_fraction"], 0.0)
        self.assertFalse(ev.morphology["flags"]["candidate_supported"])
        self.assertIn("MORPHOLOGY_WORSENED", codes_of(d))
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)

    def test_x_insufficient_evidence_unresolved(self):
        """No support / observed ink / declared constraints / foreign mask -> unresolved."""
        sc = build_extra_insufficient()
        res = run_scenario(sc)
        self.assertEqual(res.status, "unresolved")
        d = res.decisions[0]
        self.assertEqual(d.status, "unresolved")
        self.assertIn("INSUFFICIENT_EVIDENCE", codes_of(d))
        anchors = d.evidence.cv_measurements["anchors"]
        self.assertFalse(any(anchors.values()))
        self.assertEqual(d.evidence.unresolved_reasons, ("INSUFFICIENT_EVIDENCE",))
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)

    def test_x_revise_trimmed_candidate_iterates(self):
        """Rejected mixed candidate is trimmed (foreign pixel removed) and accepted next round."""
        sc = build_extra_revise()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 2)
        self.assertEqual(len(res.decisions), 2)
        d1, d2 = res.decisions
        self.assertEqual(d1.status, "revise")
        self.assertIn("REVISION_SUGGESTED", codes_of(d1))
        self.assertIn("IDENTITY_FOREIGN", codes_of(d1))
        self.assertFalse(d1.selected)
        self.assertIsNotNone(d1.revised_operation)
        self.assertEqual(d1.revised_operation["revision_of"], d1.operation_id)
        self.assertEqual(d1.revised_operation["proposal_source"], "revision")
        self.assertEqual(d2.status, "accept")
        self.assertTrue(d2.selected)
        self.assertEqual(d2.operation_id, d1.revised_operation["operation_id"])
        self.assertEqual(d2.iteration, 1)
        self.assertEqual(res.applied_operation_ids, (d2.operation_id,))
        self.assertEqual(res.ledger["added_px"], 3)
        self.assertTrue(res.ledger["conserved"])
        self.assertEqual(res.final_context.validate(), [])
        self.assertFalse(bool(res.final_context.masks["curve_a"][15, 20]))
        for y, x in [(10, 12), (10, 13), (10, 14)]:
            self.assertTrue(res.final_context.masks["curve_a"][y, x])
        self.assertEqual(d2.evidence.contamination["after"]["total_px"], 0)
        self.assertEqual(d2.evidence.extent["after"]["gap_count"], 0)

    def test_x_max_iterations_cap(self):
        """Iterative proposer stops at max_iterations even though a gap remains."""
        sc = build_extra_iteration()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 2)
        self.assertEqual(res.stopped_reason, "max_iterations_reached")
        self.assertEqual(res.max_iterations, 2)
        self.assertEqual(len(res.decisions), 2)
        self.assertEqual(len(res.applied_operation_ids), 2)
        self.assertEqual(res.ledger["added_px"], 2)
        self.assertTrue(res.ledger["conserved"])
        d = res.decisions[-1].evidence
        self.assertEqual(d.extent["after"]["gap_count"], 1)
        self.assertEqual(d.extent["after"]["gap_lengths"], [1])
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 13)

    def test_x_vlm_ok_confirms_accept(self):
        """A clear, usable VLM judgment can confirm a CV accept."""
        sc = build_extra_vlm_ok()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue({"VLM_SUPPORTS_ACCEPT", "VLM_PREFERRED_AFTER"} <= codes_of(d))
        self.assertTrue(d.vlm_called)
        self.assertEqual(d.model_response_id, "stub-vlm-ok")
        v = d.evidence.vlm_judgment
        self.assertEqual(v["status"], "ok")
        self.assertEqual(v["judgment"]["preferred_candidate"], "after")
        self.assertEqual(v["judgment"]["confidence"], 0.92)
        self.assertEqual(d.prompt_hash, sc.vlm_client.calls[0].prompt_hash)
        self.assertEqual(len(sc.vlm_client.calls), 1)
        self.assertEqual(res.applied_operation_ids, ("u01-add-gap",))
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 20)

    def test_x_vlm_veto_blocks_accept(self):
        """A clear VLM veto (prefers before) blocks a CV accept."""
        sc = build_extra_vlm_veto()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("VLM_PREFERS_BEFORE", codes_of(d))
        self.assertTrue(d.vlm_called)
        self.assertEqual(d.evidence.vlm_judgment["status"], "ok")
        self.assertEqual(d.evidence.vlm_judgment["judgment"]["preferred_candidate"], "before")
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)

    def test_x_vlm_timeout_unresolved(self):
        """VLM timeout is recorded and never silently accepts."""
        sc = build_u01(case_id="X-vlm-timeout")
        client = FakeVlmClient(response_text=None, response_id="stub-timeout", timed_out=True)
        cfg = RevisionConfig(vlm_mode="always")
        res = RevisionEngine(cfg, vlm_client=client).run(sc.context, proposals=sc.proposals)
        self.assertEqual(res.status, "unresolved")
        d = res.decisions[0]
        self.assertEqual(d.status, "unresolved")
        self.assertIn("VLM_TIMEOUT", codes_of(d))
        self.assertEqual(d.evidence.vlm_judgment["status"], "timeout")
        self.assertIsNone(d.evidence.vlm_judgment["judgment"])
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)

    def test_x_vlm_ambiguous_mode(self):
        """vlm_mode='ambiguous' calls the hook only on CV accept/unresolved, never on CV reject."""
        # CV accept -> VLM consulted, clear confirmation -> accept
        sc = build_u01(case_id="X-vlm-ambiguous")
        client = FakeVlmClient(
            response_text=json.dumps(
                {
                    "extent": "improved", "identity": "target", "topology": "improved",
                    "morphology": "improved", "contamination": "unchanged", "collateral": "none",
                    "preferred_candidate": "after", "fault_types": [], "confidence": 0.9,
                    "reason": "gap closed",
                }
            ),
            response_id="stub-ambiguous",
        )
        res = RevisionEngine(RevisionConfig(vlm_mode="ambiguous"), vlm_client=client).run(
            sc.context, proposals=sc.proposals
        )
        self.assertEqual(res.status, "accepted")
        self.assertTrue(res.decisions[0].vlm_called)
        self.assertIn("VLM_SUPPORTS_ACCEPT", codes_of(res.decisions[0]))
        self.assertEqual(len(client.calls), 1)
        # CV reject -> hook is not called
        sc2 = build_u02()
        client2 = FakeVlmClient(response_text="not json", response_id="should-not-be-called")
        res2 = RevisionEngine(RevisionConfig(vlm_mode="ambiguous"), vlm_client=client2).run(
            sc2.context, proposals=sc2.proposals
        )
        self.assertEqual(res2.status, "rejected")
        self.assertEqual(len(client2.calls), 0)
        self.assertFalse(res2.decisions[0].vlm_called)
        self.assertEqual(res2.decisions[0].evidence.vlm_judgment["status"], "not_called")

    def test_x_priority_breaks_tie(self):
        """Explicit proposal priority breaks an otherwise exact evidence tie."""
        sc = build_extra_priority()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.applied_operation_ids, ("u10-fill-left",))
        left, right = res.decisions
        self.assertEqual(left.status, "accept")
        self.assertTrue(left.selected)
        self.assertEqual(right.status, "accept")
        self.assertFalse(right.selected)
        self.assertEqual(left.evidence.tie_signature, right.evidence.tie_signature)
        self.assertEqual(res.iterations_run, 1)
        self.assertEqual(res.stopped_reason, "max_iterations_reached")
        self.assertTrue(res.final_context.masks["curve_a"][10, 5])
        self.assertFalse(res.final_context.masks["curve_a"][10, 10])

    def test_x_owner_conflict_add_rejected(self):
        """Adding pixels already owned by another object is an owner conflict."""
        sc = build_extra_owner_conflict()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("VISIBLE_OWNER_CONFLICT", codes_of(d))
        self.assertIn("COLLATERAL_UNACCEPTABLE", codes_of(d))
        self.assertEqual(d.evidence.collateral["status"], "unacceptable")
        ent = d.evidence.collateral["other_objects"]["curve_b"]
        self.assertEqual(ent["extent_loss_px"], 3)
        self.assertFalse(ent["acceptable"])
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertEqual(res.final_context.pixel_owner_counts().max(), 1)

    def test_x_remove_requires_contamination_drop(self):
        """Removing a non-foreign spur: topology improves, but no contamination drop -> keep."""
        sc = build_extra_remove_spur()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("NO_CONTAMINATION_REDUCTION", codes_of(d))
        ev = d.evidence
        self.assertEqual(ev.contamination["before"]["total_px"], 0)
        self.assertEqual(ev.contamination["after"]["total_px"], 0)
        self.assertTrue(ev.topology["flags"]["topology_improved"])
        self.assertEqual(ev.topology["before"]["endpoints"], 3)
        self.assertEqual(ev.topology["after"]["endpoints"], 2)
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertEqual(int(res.final_context.masks["curve_a"].sum()), 18)


# ===========================================================================
# schema / invariants / VLM parser tests
# ===========================================================================
class TestE0SchemaAndInvariants(unittest.TestCase):
    def test_candidate_state_and_decision_json_roundtrip(self):
        sc = build_u01()
        cs = sc.context.candidate_state("curve_a")
        csd = cs.to_dict()
        for key in ("case_id", "object_id", "primitive_id", "mask_path", "mask_sha256", "references", "constraints"):
            self.assertIn(key, csd)
        self.assertEqual(csd["case_id"], "U01")
        self.assertEqual(csd["object_id"], "curve_a")
        self.assertEqual(csd["primitive_id"], "curve_a")
        self.assertEqual(csd["mask_sha256"], mask_sha256(sc.context.masks["curve_a"]))
        self.assertEqual(csd["references"], ["traj:A"])
        self.assertEqual(csd["mask_path"], "memory://U01/curve_a.npy")
        self.assertEqual(csd["constraints"]["required_components"], 1)
        self.assertEqual(csd["constraints"]["forbidden_foreign_classes"][:2], ["legend", "text"])
        self.assertEqual(csd["n_pixels"], 17)
        self.assertEqual(csd["bbox"], [10, 4, 10, 23])
        self.assertEqual(csd["state_hash"], sc.context.state_hash())
        json.dumps(csd, allow_nan=False)

        res = run_scenario(sc)
        dd = res.decisions[0].to_dict()
        for key in ("status", "reason_codes", "before_state_hash", "after_state_hash", "operation_hash",
                    "config_hash", "prompt_hash", "model_response_id", "decision_hash", "evidence"):
            self.assertIn(key, dd)
        for sec in ("extent", "identity", "topology", "morphology", "contamination", "collateral",
                    "cv_measurements", "vlm_judgment", "unresolved_reasons"):
            self.assertIn(sec, dd["evidence"])
        self.assertIn("flags", dd["evidence"]["extent"])
        self.assertIn("flags", dd["evidence"]["identity"])
        self.assertIn("flags", dd["evidence"]["topology"])
        self.assertIn("flags", dd["evidence"]["morphology"])
        self.assertIn("flags", dd["evidence"]["contamination"])
        self.assertIn("flags", dd["evidence"]["collateral"])
        self.assertIn("operation", dd)
        self.assertEqual(dd["operation"]["pixel_indices"], [[10, 12], [10, 13], [10, 14]])
        self.assertEqual(dd["operation"]["bounding_box"], [10, 12, 10, 14])
        text = json.dumps(dd, allow_nan=False, sort_keys=True)
        self.assertIn("ADD_ACCEPTED", text)
        # decision hash is stable and covers the payload
        payload = dict(dd)
        payload.pop("decision_hash")
        self.assertEqual(dd["decision_hash"], sha256_json(payload))

    def test_pixel_operation_factories_and_validation(self):
        sc = build_u01()
        ctx = sc.context
        op = sc.proposals[0]
        self.assertEqual(op.pixel_indices, ((10, 12), (10, 13), (10, 14)))
        self.assertEqual(op.bounding_box, (10, 12, 10, 14))
        self.assertEqual(op.n_pixels, 3)
        self.assertEqual(op.granularity, "gap_fragment")
        # from_pixels sorts and validates
        unsorted = PixelOperation.from_pixels("o2", "add", "curve_a", [(10, 14), (10, 12), (10, 13)])
        self.assertEqual(unsorted.pixel_indices, ((10, 12), (10, 13), (10, 14)))
        with self.assertRaises(ValueError):
            PixelOperation.from_pixels("dup", "add", "curve_a", [(10, 12), (10, 12)])
        with self.assertRaises(ValueError):
            PixelOperation.from_pixels("bool", "add", "curve_a", [(True, 12)])
        with self.assertRaises(ValueError):
            PixelOperation.from_pixels("float", "add", "curve_a", [(10.0, 12)])
        with self.assertRaises(ValueError):
            PixelOperation.from_pixels("bad-transfer", "transfer", "curve_a", [(10, 12)])
        with self.assertRaises(ValueError):
            PixelOperation("bad-type", "merge", "curve_a", ((10, 12),))
        # from_mask equals from_pixels
        pm = pts_mask(ctx.shape, [(10, 12), (10, 13), (10, 14)])
        om = PixelOperation.from_mask(
            pm,
            op.operation_id,
            "add",
            "curve_a",
            granularity=op.granularity,
            proposal_source=op.proposal_source,
            proposal_evidence=op.proposal_evidence,
        )
        self.assertEqual(om.pixel_indices, op.pixel_indices)
        self.assertEqual(om, op)
        self.assertEqual(om.operation_hash(), op.operation_hash())
        self.assertEqual(op.operation_hash(), sha256_json(op.to_dict()))
        # round trip
        self.assertEqual(PixelOperation.from_dict(op.to_dict()), op)
        # valid vs invalid against context
        self.assertEqual(validate_operation(ctx, op), [])
        oob = PixelOperation.from_pixels("oob", "add", "curve_a", [(100, 100)])
        self.assertIn("PIXEL_OUT_OF_BOUNDS", validate_operation(ctx, oob))
        bad_remove = PixelOperation.from_pixels("bad-rm", "remove", "curve_a", [(0, 0)])
        self.assertIn("PIXEL_NOT_IN_TARGET_MASK", validate_operation(ctx, bad_remove))
        already = PixelOperation.from_pixels("already", "add", "curve_a", [(10, 4)])
        self.assertIn("PIXELS_ALREADY_OWNED_BY_TARGET", validate_operation(ctx, already))

    def test_invalid_operation_decision_rejected(self):
        sc = build_u01()
        oob = PixelOperation.from_pixels("oob", "add", "curve_a", [(100, 100)])
        res = RevisionEngine(RevisionConfig()).run(sc.context, proposals=[oob])
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("INVALID_OPERATION", codes_of(d))
        self.assertIn("PIXEL_OUT_OF_BOUNDS", codes_of(d))
        self.assertEqual(d.before_state_hash, d.after_state_hash)
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(d.evidence.extent["status"], "invalid")
        self.assertFalse(d.selected)

    def test_duplicate_owner_invariant(self):
        shape = (10, 10)
        a = pts_mask(shape, [(2, 2), (2, 3)])
        b = pts_mask(shape, [(2, 3), (2, 4)])
        ctx = RevisionContext(
            case_id="dup",
            shape=shape,
            masks={"a": a, "b": b},
            specs={"a": ObjectSpec("a"), "b": ObjectSpec("b")},
        )
        codes = [v["code"] for v in ctx.validate()]
        self.assertIn("VISIBLE_OWNER_DUPLICATE", codes)
        self.assertEqual(ctx.pixel_owner_counts()[2, 3], 2)
        with self.assertRaises(StateValidationError):
            RevisionEngine().run(ctx, proposals=[])
        # an add overlapping another owner produces a flagged after-state
        sc = build_extra_owner_conflict()
        applied = apply_operation(sc.context, sc.proposals[0])
        after_codes = [v["code"] for v in applied.state_violations]
        self.assertIn("VISIBLE_OWNER_DUPLICATE", after_codes)
        self.assertEqual(applied.owner_conflict_px, 3)

    def test_reference_invariants(self):
        sc = build_u07()
        ctx = sc.context
        self.assertEqual(ctx.validate(), [])
        # a reference mapped to the wrong primitive is detected
        bad_registry = dict(ctx.reference_registry)
        bad_registry["traj:B"] = "other_primitive"
        bad = RevisionContext(
            case_id="bad-ref",
            shape=ctx.shape,
            masks=ctx.masks,
            specs=ctx.specs,
            reference_registry=bad_registry,
        )
        codes = [v["code"] for v in bad.validate()]
        self.assertIn("REFERENCE_TARGET_CONFLICT", codes)
        # two object records claiming the same primitive id are rejected
        specs2 = dict(ctx.specs)
        specs2["curve_copy"] = ObjectSpec("curve_copy", primitive_id="primitive_shared")
        masks2 = dict(ctx.masks)
        masks2["curve_copy"] = pts_mask(ctx.shape, [(0, 0)])
        dup_prim = RevisionContext("dup-prim", ctx.shape, masks2, specs2, reference_registry=ctx.reference_registry)
        codes2 = [v["code"] for v in dup_prim.validate()]
        self.assertIn("PRIMITIVE_OWNER_DUPLICATE", codes2)

    def test_parse_vlm_response_cases(self):
        good = {
            "extent": "improved", "identity": "target", "topology": "improved", "morphology": "unchanged",
            "contamination": "unchanged", "collateral": "none", "preferred_candidate": "after",
            "fault_types": [], "confidence": 0.9, "reason": "ok",
        }
        ev = parse_vlm_response(json.dumps(good), response_id="r1", prompt_hash="p" * 64)
        self.assertEqual(ev.status, "ok")
        self.assertTrue(ev.is_usable)
        self.assertEqual(ev.judgment["preferred_candidate"], "after")
        self.assertEqual(ev.judgment["confidence"], 0.9)
        self.assertEqual(ev.response_id, "r1")
        # fenced JSON is accepted
        ev_f = parse_vlm_response("```json\n" + json.dumps(good) + "\n```")
        self.assertEqual(ev_f.status, "ok")
        # unclear detection (including preferred_candidate)
        ev_u = parse_vlm_response(json.dumps(dict(good, topology="unclear")))
        self.assertEqual(ev_u.status, "unclear")
        self.assertIsNotNone(ev_u.judgment)
        self.assertTrue(ev_u.is_unclear)
        # parse errors never fabricate a judgment
        for text in ["plain prose without json", json.dumps(dict(good, extent="maybe")), json.dumps({"extent": "improved"}), "{}"]:
            e = parse_vlm_response(text, response_id="r2")
            self.assertEqual(e.status, "parse_error")
            self.assertIsNone(e.judgment)
            self.assertIsNotNone(e.parse_error)
            self.assertEqual(e.raw_text, text)
            self.assertEqual(e.response_id, "r2")
        # percentage confidence is normalised; out-of-range rejected
        ev_pct = parse_vlm_response(json.dumps(dict(good, confidence=85)))
        self.assertEqual(ev_pct.status, "ok")
        self.assertAlmostEqual(ev_pct.judgment["confidence"], 0.85)
        ev_bad_conf = parse_vlm_response(json.dumps(dict(good, confidence=150)))
        self.assertEqual(ev_bad_conf.status, "parse_error")
        self.assertIsNone(ev_bad_conf.judgment)
        ev_bool_conf = parse_vlm_response(json.dumps(dict(good, confidence=True)))
        self.assertEqual(ev_bool_conf.status, "parse_error")
        # empty response
        self.assertEqual(parse_vlm_response("").status, "parse_error")
        self.assertEqual(parse_vlm_response(None).status, "parse_error")

    def test_prompt_has_no_ground_truth(self):
        p = build_prompt(operation_type="add", n_pixels=3, object_id="curve_a", kind="data_curve")
        self.assertIn("preferred_candidate", p)
        self.assertNotIn("ADD_ACCEPTED", p)
        self.assertNotIn("GAP_REDUCED", p)
        self.assertNotIn("u01-add-gap", p)
        self.assertNotIn("expected answer", p.lower())
        self.assertEqual(build_prompt(operation_type="add", n_pixels=3, object_id="curve_a", kind="data_curve"), p)

    def test_vlm_evidence_schema(self):
        ev = VLMEvidence()
        self.assertEqual(ev.status, "not_called")
        self.assertIsNone(ev.judgment)
        d = ev.to_dict()
        for key in ("status", "judgment", "raw_text", "parse_error", "errors", "response_id", "prompt_hash", "attempts"):
            self.assertIn(key, d)
        with self.assertRaises(ValueError):
            VLMEvidence(status="parse_error", judgment={"extent": "improved"})
        with self.assertRaises(ValueError):
            VLMEvidence(status="not_called", judgment={"extent": "improved"})
        with self.assertRaises(ValueError):
            VLMEvidence(status="weird")

    def test_engine_config_requires_client_for_vlm(self):
        sc = build_u01()
        with self.assertRaises(ValueError):
            RevisionEngine(RevisionConfig(vlm_mode="always"), vlm_client=None)
        with self.assertRaises(ValueError):
            RevisionEngine(RevisionConfig()).run(sc.context)
        with self.assertRaises(ValueError):
            RevisionEngine(RevisionConfig()).run(sc.context, proposals=sc.proposals, proposer=lambda s, i: [])


# ===========================================================================
# E0 v1.1 — occlusion priority / z-order / object-logic units (U17–U24)
# ===========================================================================
class TestE0OcclusionUnits(unittest.TestCase):
    # ---- U17 -------------------------------------------------------------
    def test_u17_low_add_blocked_by_higher_occluder(self):
        """U17: low-z add whose pixels are covered by a higher-z owner mask is rejected."""
        sc = build_u17()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        self.assertEqual(res.applied_operation_ids, ())
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("OCCLUDED_BY_HIGHER_Z", codes_of(d))
        self.assertIn("VISIBLE_OWNER_CONFLICT", codes_of(d))
        ev = d.evidence
        occ = ev.occlusion
        self.assertEqual(occ["status"], "occluded_by_higher_z")
        self.assertEqual(occ["target_z_order"], 1)
        self.assertEqual(occ["target_occluders"], ["patch_high"])
        self.assertEqual(occ["occlusion_edges"], [["patch_high", "curve_low"]])
        det = occ["target_occluder_details"][0]
        self.assertEqual(det["object_id"], "patch_high")
        self.assertEqual(det["z_order"], 2)
        self.assertEqual(det["via"], ["z_order"])
        self.assertEqual(det["owner_mask_px"], 9)
        self.assertIsNone(det["support_px"])           # higher object has NO support mask
        self.assertEqual(det["footprint_px"], 9)
        self.assertEqual(det["candidate_overlap_px"], 3)
        self.assertEqual(occ["candidate"]["occluded_by_higher_z_px"], 3)
        self.assertEqual(occ["candidate"]["occluded_by"], {"patch_high": 3})
        self.assertEqual(occ["candidate"]["visible_px"], 0)
        self.assertTrue(occ["flags"]["add_occluded_by_higher_z"])
        self.assertFalse(occ["flags"]["add_respects_higher_z"])
        # gap is fully occluded: the lower object is not "missing ink" there
        self.assertEqual(ev.extent["before"]["occluded_gap_px"], 3)
        self.assertEqual(ev.extent["before"]["visible_gap_px"], 0)
        self.assertEqual(ev.extent["before"]["occluded_gap_count"], 1)
        self.assertEqual(ev.extent["before"]["occluded_gap_lengths"], [3])
        self.assertEqual(ev.extent["before"]["visible_gap_count"], 0)
        self.assertAlmostEqual(ev.extent["before"]["coverage_of_support"], 15 / 18, places=6)
        self.assertAlmostEqual(ev.extent["before"]["coverage_of_visible_support"], 1.0, places=6)
        self.assertTrue(ev.extent["flags"]["gap_occluded_before"])
        self.assertTrue(ev.extent["flags"]["gap_fully_occluded_before"])
        # the add would have improved extent, yet occlusion priority blocks it
        self.assertTrue(ev.extent["flags"]["coverage_improved"])
        self.assertIn("extent", d.improvements)
        self.assertEqual(ev.collateral["status"], "unacceptable")
        # state unchanged
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertEqual(int(res.final_context.masks["curve_low"].sum()), 15)
        self.assertEqual(int(res.final_context.masks["patch_high"].sum()), 9)
        self.assertTrue(np.array_equal(res.final_context.masks["patch_high"], sc.context.masks["patch_high"]))
        for p in sc.proposals[0].pixel_indices:
            self.assertFalse(res.final_context.masks["curve_low"][p])

    # ---- U18 -------------------------------------------------------------
    def test_u18_visible_gap_add_accepted_controlled(self):
        """U18: controlled U17 — same target/candidate, higher-z patch does not cover the gap."""
        sc = build_u18()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue(d.selected)
        self.assertIn("ADD_ACCEPTED", codes_of(d))
        self.assertIn("OCCLUSION_PRIORITY_RESPECTED", codes_of(d))
        self.assertNotIn("OCCLUDED_BY_HIGHER_Z", codes_of(d))
        ev = d.evidence
        occ = ev.occlusion
        self.assertEqual(occ["status"], "clear")
        self.assertEqual(occ["target_occluders"], ["patch_high"])
        self.assertEqual(occ["candidate"]["occluded_by_higher_z_px"], 0)
        self.assertEqual(occ["candidate"]["visible_px"], 3)
        self.assertTrue(occ["flags"]["add_respects_higher_z"])
        self.assertEqual(ev.extent["before"]["occluded_gap_px"], 0)
        self.assertEqual(ev.extent["before"]["visible_gap_px"], 3)
        self.assertFalse(ev.extent["flags"]["gap_occluded_before"])
        self.assertTrue(ev.extent["flags"]["visible_gap_present_before"])
        self.assertEqual(res.applied_operation_ids, ("u18-add-visible-gap",))
        after = res.final_context
        self.assertTrue(np.array_equal(after.masks["curve_low"], sc.context.support_masks["curve_low"]))
        self.assertTrue(np.array_equal(after.masks["patch_high"], sc.context.masks["patch_high"]))
        # controlled contrast with U17: same target mask & same candidate pixels;
        # only the higher-z patch position differs.
        u17 = build_u17()
        self.assertTrue(np.array_equal(u17.context.masks["curve_low"], sc.context.masks["curve_low"]))
        self.assertEqual(u17.proposals[0].pixel_indices, sc.proposals[0].pixel_indices)
        self.assertFalse(np.array_equal(u17.context.masks["patch_high"], sc.context.masks["patch_high"]))
        self.assertEqual(run_scenario(u17).status, "rejected")

    # ---- U19 -------------------------------------------------------------
    def test_u19_occluder_to_occluded_transfer_rejected(self):
        """U19: transfer from the occluder (z=2) to the occluded target (z=1) is rejected."""
        sc = build_u19()
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(d))
        self.assertNotIn("TRANSFER_ACCEPTED", codes_of(d))
        ev = d.evidence
        occ = ev.occlusion
        self.assertEqual(occ["status"], "occluder_priority_violation")
        self.assertEqual(occ["target_z_order"], 1)
        self.assertEqual(occ["source_z_order"], 2)
        tr = occ["transfer"]
        self.assertEqual(tr["direction"], "occluder_to_occluded")
        self.assertTrue(tr["source_is_occluder_of_target"])
        self.assertFalse(tr["target_is_occluder_of_source"])
        self.assertTrue(tr["priority_violation"])
        self.assertEqual(tr["relation"], "source_occludes_target")
        self.assertEqual(tr["relation_via"], ["z_order"])
        self.assertEqual(tr["source_mask_overlap_px"], 2)
        self.assertTrue(occ["flags"]["transfer_priority_violation"])
        # the source is excluded from the acquisition check; the priority code covers it
        self.assertEqual(occ["candidate"]["occluded_by_higher_z_px"], 0)
        self.assertEqual(occ["candidate"]["source_priority_excluded_px"], 2)
        # target would gain & source collateral is acceptable -> only occlusion priority blocks it
        self.assertTrue(d.improvements)
        self.assertEqual(ev.collateral["status"], "acceptable")
        self.assertIs(ev.collateral["flags"]["any_unacceptable"], False)
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertTrue(np.array_equal(res.final_context.masks["curve_b"], sc.context.masks["curve_b"]))
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.masks["curve_a"]))

    # ---- U20 -------------------------------------------------------------
    def test_u20_occluded_to_occluder_transfer_accepted(self):
        """U20: occluded source (z=1) may hand pixels to its occluder target (z=2)."""
        sc = build_u20()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertTrue(d.selected)
        for code in (
            "TRANSFER_ACCEPTED",
            "PIXEL_CONSERVED",
            "VISIBLE_OWNER_UNIQUE",
            "SOURCE_LOSS_ACCEPTABLE",
            "COLLATERAL_ASSESSED",
            "OCCLUDED_TO_OCCLUDER_TRANSFER",
        ):
            self.assertIn(code, codes_of(d))
        self.assertNotIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(d))
        ev = d.evidence
        occ = ev.occlusion
        self.assertEqual(occ["status"], "occluded_to_occluder")
        tr = occ["transfer"]
        self.assertEqual(tr["direction"], "occluded_to_occluder")
        self.assertFalse(tr["priority_violation"])
        self.assertFalse(tr["source_is_occluder_of_target"])
        self.assertTrue(tr["target_is_occluder_of_source"])
        self.assertEqual(tr["relation"], "target_occludes_source")
        self.assertEqual(tr["relation_via"], ["z_order"])
        self.assertTrue(occ["flags"]["transfer_occluded_to_occluder"])
        self.assertFalse(occ["flags"]["transfer_priority_violation"])
        self.assertEqual(ev.collateral["status"], "acceptable")
        self.assertEqual(ev.collateral["total_extent_loss_px"], 2)
        self.assertEqual(res.applied_operation_ids, ("u20-transfer-to-occluder",))
        after = res.final_context
        self.assertEqual(int(after.masks["curve_b"].sum()), 12)
        self.assertEqual(int(after.masks["curve_a"].sum()), 14)
        self.assertEqual(after.validate(), [])
        self.assertTrue(after.masks["curve_b"][6, 8] and after.masks["curve_b"][6, 9])
        self.assertFalse(after.masks["curve_a"][6, 8] or after.masks["curve_a"][6, 9])
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])

    # ---- U21 -------------------------------------------------------------
    def test_u21_same_pixel_competition_higher_z_wins(self):
        """U21: both adds accepted; higher z wins the shared pixel although its priority is worse."""
        sc = build_u21()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 1)
        self.assertEqual(res.applied_operation_ids, ("u21-add-horizontal",))
        by_id = {d.operation_id: d for d in res.decisions}
        hi = by_id["u21-add-horizontal"]
        lo = by_id["u21-add-vertical"]
        self.assertEqual(hi.status, "accept")
        self.assertTrue(hi.selected)
        self.assertEqual(lo.status, "reject")
        self.assertFalse(lo.selected)
        self.assertIn("OCCLUSION_PRIORITY_LOST", codes_of(lo))
        self.assertIn("OCCLUSION_PRIORITY_CONFLICT", codes_of(lo))
        self.assertNotIn("ADD_ACCEPTED", codes_of(lo))
        self.assertIn("ADD_ACCEPTED", codes_of(hi))
        # z is evaluated before the user priority: winner has priority 1, loser 0
        self.assertEqual(hi.operation["priority"], 1)
        self.assertEqual(lo.operation["priority"], 0)
        self.assertEqual(sc.context.specs["curve_h"].z_order, 2)
        self.assertEqual(sc.context.specs["curve_v"].z_order, 1)
        # the loser was CV-accepted before arbitration (improvements retained)
        self.assertEqual(lo.improvements, ("extent", "topology", "morphology"))
        occ_lo = lo.evidence.occlusion
        self.assertEqual(occ_lo["status"], "competition_lost")
        self.assertTrue(occ_lo["flags"]["competition_lost"])
        comp = occ_lo["competition"]
        self.assertEqual(comp["lost_to"], ["u21-add-horizontal"])
        self.assertEqual(comp["contested_px"], [[10, 12]])
        self.assertEqual(comp["contested_px_count"], 1)
        self.assertEqual(comp["loser_target_object_id"], "curve_v")
        self.assertEqual(comp["loser_z_order"], 1)
        self.assertEqual(comp["winners"][0]["operation_id"], "u21-add-horizontal")
        self.assertEqual(comp["winners"][0]["target_object_id"], "curve_h")
        self.assertEqual(comp["winners"][0]["z_order"], 2)
        # no support masks -> gap split is NA (not fabricated as 0)
        self.assertIsNone(lo.evidence.extent["before"]["occluded_gap_px"])
        self.assertIsNone(lo.evidence.extent["before"]["visible_gap_px"])
        # final state: the single contested pixel is owned by the higher z only
        after = res.final_context
        self.assertEqual(int(after.pixel_owner_counts()[10, 12]), 1)
        self.assertEqual(after.owner_ids_map()[10, 12], "curve_h")
        self.assertEqual(int(after.masks["curve_h"].sum()), 19)
        self.assertEqual(int(after.masks["curve_v"].sum()), 18)
        self.assertEqual(after.validate(), [])
        self.assertEqual(res.ledger["added_px"], 1)
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])

    # ---- U22 -------------------------------------------------------------
    def test_u22_occluded_gap_not_fillable_visible_subset_revised(self):
        """U22: a gap half-hidden by a higher bar; only the visible subset may be added."""
        sc = build_u22()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 2)
        self.assertEqual(len(res.decisions), 2)
        d1, d2 = res.decisions
        self.assertEqual(d1.status, "revise")
        self.assertIn("OCCLUDED_BY_HIGHER_Z", codes_of(d1))
        self.assertIn("REVISION_SUGGESTED", codes_of(d1))
        self.assertIsNotNone(d1.revised_operation)
        self.assertEqual(d1.operation_id, "u22-add-whole-gap")
        self.assertEqual(d1.revised_operation["operation_id"], "u22-add-whole-gap-rev1")
        # (12,11) is in the bar's owner mask; (12,12) only in its support mask;
        # both are trimmed, proving the revision respects mask AND support.
        self.assertEqual(d1.revised_operation["pixel_indices"], [[12, 10], [12, 13]])
        self.assertEqual(d1.revised_operation["revision_of"], d1.operation_id)
        self.assertEqual(d1.revised_operation["proposal_source"], "revision")
        ev1 = d1.evidence
        occ1 = ev1.occlusion
        self.assertEqual(occ1["status"], "occluded_by_higher_z")
        self.assertEqual(occ1["candidate"]["occluded_by_higher_z_px"], 2)
        self.assertEqual(occ1["candidate"]["occluded_by"], {"bar_high": 2})
        self.assertEqual(occ1["candidate"]["visible_px"], 2)
        self.assertEqual(occ1["target_occluders"], ["bar_high"])
        det = occ1["target_occluder_details"][0]
        self.assertEqual(det["owner_mask_px"], 16)
        self.assertEqual(det["support_px"], 17)
        self.assertEqual(det["footprint_px"], 17)
        self.assertEqual(det["candidate_overlap_px"], 2)
        # gap before: 4 px = 2 occluded + 2 visible (the visible part is 2 components)
        self.assertEqual(ev1.extent["before"]["gap_count"], 1)
        self.assertEqual(ev1.extent["before"]["gap_lengths"], [4])
        self.assertEqual(ev1.extent["before"]["gap_total_length"], 4)
        self.assertEqual(ev1.extent["before"]["occluded_gap_px"], 2)
        self.assertEqual(ev1.extent["before"]["visible_gap_px"], 2)
        self.assertEqual(ev1.extent["before"]["occluded_gap_lengths"], [2])
        self.assertEqual(ev1.extent["before"]["visible_gap_lengths"], [1, 1])
        self.assertEqual(ev1.extent["before"]["occluded_gap_count"], 1)
        self.assertEqual(ev1.extent["before"]["visible_gap_count"], 2)
        self.assertEqual(ev1.extent["before"]["visible_support_px"], 16)
        self.assertEqual(ev1.extent["before"]["occluded_support_px"], 2)
        self.assertAlmostEqual(ev1.extent["before"]["coverage_of_support"], 14 / 18, places=6)
        self.assertAlmostEqual(ev1.extent["before"]["coverage_of_visible_support"], 14 / 16, places=6)
        self.assertTrue(ev1.extent["flags"]["gap_occluded_before"])
        self.assertFalse(ev1.extent["flags"]["gap_fully_occluded_before"])
        # iteration 2: the visible-only subset is accepted
        self.assertEqual(d2.status, "accept")
        self.assertTrue(d2.selected)
        self.assertEqual(d2.iteration, 1)
        self.assertEqual(d2.operation_id, "u22-add-whole-gap-rev1")
        self.assertIn("ADD_ACCEPTED", codes_of(d2))
        self.assertIn("OCCLUSION_PRIORITY_RESPECTED", codes_of(d2))
        self.assertNotIn("OCCLUDED_BY_HIGHER_Z", codes_of(d2))
        ev2 = d2.evidence
        self.assertEqual(ev2.occlusion["candidate"]["occluded_by_higher_z_px"], 0)
        self.assertEqual(ev2.extent["after"]["occluded_gap_px"], 2)
        self.assertEqual(ev2.extent["after"]["visible_gap_px"], 0)
        self.assertEqual(ev2.extent["after"]["occluded_gap_lengths"], [2])
        self.assertEqual(ev2.extent["after"]["visible_gap_count"], 0)
        self.assertEqual(ev2.extent["after"]["gap_count"], 1)
        self.assertEqual(ev2.extent["after"]["gap_lengths"], [2])
        self.assertTrue(ev2.extent["flags"]["gap_fully_occluded_after"])
        self.assertAlmostEqual(ev2.extent["after"]["coverage_of_visible_support"], 1.0, places=6)
        self.assertAlmostEqual(ev2.extent["after"]["coverage_of_support"], 16 / 18, places=6)
        # final state: only visible gap pixels were added; hidden pixels not stolen
        after = res.final_context
        self.assertEqual(res.applied_operation_ids, ("u22-add-whole-gap-rev1",))
        self.assertEqual(int(after.masks["curve_low"].sum()), 16)
        self.assertEqual(int(after.masks["bar_high"].sum()), 16)
        for p in [(12, 11), (12, 12)]:
            self.assertFalse(after.masks["curve_low"][p])
        self.assertTrue(after.masks["bar_high"][12, 11])
        self.assertFalse(after.masks["bar_high"][12, 12])   # support-only px stays unowned
        self.assertTrue(after.masks["curve_low"][12, 10] and after.masks["curve_low"][12, 13])
        self.assertEqual(after.validate(), [])
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])

    # ---- U23 -------------------------------------------------------------
    def test_u23_zero_z_hierarchy_keeps_old_add_behavior(self):
        """U23: all z_order=0 -> no occlusion hierarchy, the E0 v1.0 add path is unchanged."""
        sc = build_u23()
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertIn("ADD_ACCEPTED", codes_of(d))
        for code in (
            "OCCLUDED_BY_HIGHER_Z",
            "OCCLUDER_PRIORITY_VIOLATION",
            "OCCLUSION_PRIORITY_RESPECTED",
            "OCCLUDED_TO_OCCLUDER_TRANSFER",
            "EXPOSES_LOWER_OBJECT",
        ):
            self.assertNotIn(code, codes_of(d))
        occ = d.evidence.occlusion
        self.assertEqual(occ["status"], "not_declared")
        self.assertFalse(occ["hierarchy_declared"])
        self.assertFalse(occ["flags"]["hierarchy_declared"])
        self.assertEqual(occ["target_z_order"], 0)
        self.assertEqual(occ["occlusion_edges"], [])
        self.assertEqual(occ["target_occluders"], [])
        self.assertEqual(occ["candidate"]["occluded_by_higher_z_px"], 0)
        self.assertEqual(occ["candidate"]["visible_px"], 3)
        self.assertEqual(d.evidence.extent["before"]["occluded_gap_px"], 0)
        self.assertEqual(d.evidence.extent["before"]["visible_gap_px"], 3)
        self.assertFalse(d.evidence.extent["flags"]["gap_occluded_before"])
        self.assertTrue(d.evidence.extent["flags"]["visible_gap_present_before"])
        self.assertAlmostEqual(d.evidence.extent["before"]["coverage_of_visible_support"], 17 / 20, places=6)
        self.assertEqual(res.applied_operation_ids, ("u01-add-gap",))
        self.assertTrue(np.array_equal(res.final_context.masks["curve_a"], sc.context.support_masks["curve_a"]))
        # the pre-existing z=0 transfer (U06) is unchanged as well
        r06 = run_scenario(build_u06())
        self.assertEqual(r06.status, "accepted")
        self.assertIn("TRANSFER_ACCEPTED", codes_of(r06.decisions[0]))
        self.assertEqual(r06.decisions[0].evidence.occlusion["status"], "not_declared")

    # ---- U24 -------------------------------------------------------------
    def test_u24_shared_reference_occluder_protects_owner_and_refs(self):
        """U24: shared-reference occluder — visible gap repaired, occluded gap/transfer rejected, refs kept."""
        sc = build_u24()
        ctx = sc.context
        self.assertEqual(ctx.validate(), [])
        shared = ctx.specs["stroke_shared"]
        self.assertEqual(shared.primitive_id, "primitive_shared")
        self.assertEqual(shared.references, ("traj:A", "traj:B"))
        self.assertEqual(shared.z_order, 2)
        self.assertEqual(int(ctx.masks["stroke_shared"].sum()), 51)
        self.assertEqual(int(ctx.masks["curve_low"].sum()), 20)
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.iterations_run, 1)
        self.assertEqual(res.applied_operation_ids, ("u24-add-visible-gap",))
        by_id = {d.operation_id: d for d in res.decisions}
        self.assertEqual(
            set(by_id),
            {"u24-add-visible-gap", "u24-add-occluded-gap", "u24-transfer-shared-to-low"},
        )
        vis = by_id["u24-add-visible-gap"]
        occ_add = by_id["u24-add-occluded-gap"]
        tr = by_id["u24-transfer-shared-to-low"]
        self.assertEqual(vis.status, "accept")
        self.assertTrue(vis.selected)
        self.assertIn("ADD_ACCEPTED", codes_of(vis))
        self.assertIn("OCCLUSION_PRIORITY_RESPECTED", codes_of(vis))
        self.assertEqual(occ_add.status, "reject")
        self.assertIn("OCCLUDED_BY_HIGHER_Z", codes_of(occ_add))
        self.assertEqual(occ_add.evidence.occlusion["candidate"]["occluded_by_higher_z_px"], 3)
        self.assertEqual(occ_add.evidence.occlusion["candidate"]["occluded_by"], {"stroke_shared": 3})
        self.assertEqual(tr.status, "reject")
        self.assertIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(tr))
        self.assertEqual(tr.evidence.occlusion["transfer"]["direction"], "occluder_to_occluded")
        self.assertTrue(tr.evidence.occlusion["flags"]["transfer_priority_violation"])
        # visible gap filled, occluded gap remains (occluded_gap 3 -> 0 visible)
        self.assertEqual(vis.evidence.extent["before"]["occluded_gap_px"], 3)
        self.assertEqual(vis.evidence.extent["before"]["visible_gap_px"], 3)
        self.assertEqual(vis.evidence.extent["after"]["occluded_gap_px"], 3)
        self.assertEqual(vis.evidence.extent["after"]["visible_gap_px"], 0)
        self.assertTrue(vis.evidence.extent["flags"]["gap_fully_occluded_after"])
        after = res.final_context
        self.assertEqual(after.validate(), [])
        self.assertEqual(int(after.masks["stroke_shared"].sum()), 51)
        self.assertEqual(int(after.masks["curve_low"].sum()), 23)
        self.assertEqual(int(after.total_pixels()), 74)
        # shared references / primitive identity are intact after the edits
        self.assertEqual(after.specs["stroke_shared"].primitive_id, "primitive_shared")
        self.assertEqual(after.specs["stroke_shared"].references, ("traj:A", "traj:B"))
        self.assertEqual(after.reference_registry["traj:A"], "primitive_shared")
        self.assertEqual(after.reference_registry["traj:B"], "primitive_shared")
        cs = after.candidate_state("stroke_shared")
        self.assertEqual(cs.references, ("traj:A", "traj:B"))
        self.assertEqual(cs.n_pixels, 51)
        self.assertEqual(cs.z_order, 2)
        counts = after.pixel_owner_counts()
        self.assertEqual(int(counts.max()), 1)
        owner = after.owner_ids_map()
        for p in [(12, 7), (12, 8), (12, 9)]:
            self.assertEqual(owner[p], "curve_low")
        for p in [(12, 15), (12, 16), (12, 17)]:
            self.assertEqual(owner[p], "stroke_shared")
            self.assertFalse(after.masks["curve_low"][p])
        self.assertEqual(res.ledger["added_px"], 3)
        self.assertTrue(res.ledger["conserved"])
        self.assertTrue(res.ledger["owner_unique_final"])
        # z-order equal: no occlusion edge, yet the shared-reference stroke's
        # pixels still cannot be stolen via transfer (collateral/source-loss
        # rules reject) and both traj refs stay on the single owner.
        eq = ctx.copy()
        eq.specs = {oid: replace(sp, z_order=1) for oid, sp in ctx.specs.items()}
        self.assertEqual(relation_edges(eq.specs), [])
        self.assertEqual(eq.validate(), [])
        res_eq = RevisionEngine(sc.config).run(
            eq, proposals=[p for p in sc.proposals if p.operation_type == "transfer"]
        )
        self.assertEqual(res_eq.status, "rejected")
        d_eq = res_eq.decisions[0]
        self.assertEqual(d_eq.status, "reject")
        self.assertIn("COLLATERAL_UNACCEPTABLE", codes_of(d_eq))
        self.assertNotIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(d_eq))
        self.assertEqual(d_eq.evidence.occlusion["transfer"]["direction"], "same_layer")
        self.assertEqual(res_eq.applied_operation_ids, ())
        self.assertEqual(int(res_eq.final_context.masks["stroke_shared"].sum()), 51)
        self.assertEqual(res_eq.final_context.specs["stroke_shared"].references, ("traj:A", "traj:B"))
        self.assertEqual(res_eq.final_context.validate(), [])
        # two owner records claiming the same primitive_id stay invalid with z
        dup = ctx.copy()
        dup.specs = dict(ctx.specs)
        dup.masks = {k: v.copy() for k, v in ctx.masks.items()}
        dup.specs["stroke_clone"] = replace(ctx.specs["stroke_shared"], object_id="stroke_clone")
        clone_mask = np.zeros(ctx.shape, dtype=bool)
        clone_mask[0, 0] = True
        dup.masks["stroke_clone"] = clone_mask
        codes_dup = [v["code"] for v in dup.validate()]
        self.assertIn("PRIMITIVE_OWNER_DUPLICATE", codes_dup)

    # ---- occlusion extras ------------------------------------------------
    def test_x_occlusion_explicit_relation_without_z(self):
        """Explicit occluded_by / occludes works with equal z=0 (no z-derived edge)."""
        for use_inverse in (False, True):
            sc = build_extra_occlusion_explicit(use_inverse=use_inverse)
            ctx = sc.context
            self.assertEqual(ctx.validate(), [])
            self.assertEqual(ctx.specs["curve_low"].z_order, 0)
            self.assertEqual(ctx.specs["occluder_a"].z_order, 0)
            self.assertEqual(relation_edges(ctx.specs), [("occluder_a", "curve_low")])
            res = run_scenario(sc)
            self.assertEqual(res.status, "rejected")
            by_id = {d.operation_id: d for d in res.decisions}
            add = by_id["x-explicit-add-gap"]
            tr = by_id["x-explicit-transfer"]
            expected_via = ["occludes"] if use_inverse else ["occluded_by"]
            self.assertEqual(add.status, "reject")
            self.assertIn("OCCLUDED_BY_HIGHER_Z", codes_of(add))
            det = add.evidence.occlusion["target_occluder_details"][0]
            self.assertEqual(det["via"], expected_via)
            self.assertTrue(add.evidence.occlusion["hierarchy_declared"])
            self.assertEqual(add.evidence.occlusion["status"], "occluded_by_higher_z")
            self.assertEqual(tr.status, "reject")
            self.assertIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(tr))
            self.assertEqual(tr.evidence.occlusion["transfer"]["relation_via"], expected_via)
            self.assertEqual(tr.evidence.occlusion["transfer"]["direction"], "occluder_to_occluded")
            self.assertEqual(res.applied_operation_ids, ())

    def test_x_occlusion_remove_exposes_lower_object_recorded(self):
        """Removing an occluder core is still rejected; exposing a lower object is evidence only."""
        sc = build_extra_occlusion_remove_exposes()
        ctx = sc.context
        low_before = measure_object(ctx, "curve_low", sc.config)
        self.assertEqual(low_before["gap_count"], 1)
        self.assertEqual(low_before["gap_lengths"], [3])
        self.assertEqual(low_before["occluded_gap_px"], 1)
        self.assertEqual(low_before["visible_gap_px"], 2)
        self.assertEqual(low_before["occluded_gap_lengths"], [1])
        self.assertEqual(low_before["visible_gap_lengths"], [1, 1])
        self.assertEqual(low_before["visible_support_px"], 17)
        self.assertEqual(low_before["occluded_support_px"], 1)
        self.assertAlmostEqual(low_before["coverage_of_visible_support"], 15 / 17, places=6)
        res = run_scenario(sc)
        self.assertEqual(res.status, "rejected")
        d = res.decisions[0]
        self.assertEqual(d.status, "reject")
        self.assertIn("CORE_INTEGRITY_LOSS", codes_of(d))
        self.assertIn("EXPOSES_LOWER_OBJECT", codes_of(d))
        occ = d.evidence.occlusion
        self.assertEqual(occ["status"], "exposes_lower_object")
        self.assertTrue(occ["flags"]["exposes_lower_object"])
        self.assertTrue(occ["exposes_lower_object"])
        self.assertEqual(occ["exposed_px"], 1)
        ent = occ["exposed_lower_objects"]["curve_low"]
        self.assertEqual(ent["support_overlap_px"], 1)
        self.assertEqual(ent["current_owner_overlap_px"], 0)
        self.assertEqual(ent["z_order"], 1)
        self.assertEqual(ent["via"], ["z_order"])
        self.assertEqual(occ["exposed_observed_ink_px"], 1)
        # exposure alone never accepts: the core removal is rejected and pixels stay
        self.assertEqual(res.applied_operation_ids, ())
        self.assertEqual(res.before_state_hash, res.after_state_hash)
        self.assertTrue(np.array_equal(res.final_context.masks["bar_high"], ctx.masks["bar_high"]))
        self.assertTrue(res.final_context.masks["bar_high"][10, 15])
        self.assertEqual(int(res.final_context.masks["curve_low"].sum()), 15)

    def test_x_occlusion_competition_follows_swapped_z(self):
        """Controlled U21: swapping the two z_orders swaps the winner (nothing else changes)."""
        sc = build_u21(swap_z=True)
        res = run_scenario(sc)
        self.assertEqual(res.status, "accepted")
        self.assertEqual(res.applied_operation_ids, ("u21-add-vertical",))
        by_id = {d.operation_id: d for d in res.decisions}
        self.assertEqual(by_id["u21-add-vertical"].status, "accept")
        self.assertTrue(by_id["u21-add-vertical"].selected)
        self.assertEqual(by_id["u21-add-horizontal"].status, "reject")
        self.assertIn("OCCLUSION_PRIORITY_LOST", codes_of(by_id["u21-add-horizontal"]))
        comp = by_id["u21-add-horizontal"].evidence.occlusion["competition"]
        self.assertEqual(comp["lost_to"], ["u21-add-vertical"])
        self.assertEqual(comp["loser_z_order"], 1)
        self.assertEqual(comp["winners"][0]["z_order"], 2)
        after = res.final_context
        self.assertEqual(after.owner_ids_map()[10, 12], "curve_v")
        self.assertEqual(int(after.masks["curve_h"].sum()), 18)
        self.assertEqual(int(after.masks["curve_v"].sum()), 19)
        self.assertEqual(after.validate(), [])

    def test_x_occlusion_equal_z_transfer_keeps_old_rules(self):
        """Equal z on both objects creates no edge -> the old U06 transfer decision is unchanged."""
        sc = build_u06()
        ctx = sc.context.copy()
        ctx.specs = {oid: replace(sp, z_order=1) for oid, sp in sc.context.specs.items()}
        self.assertEqual(relation_edges(ctx.specs), [])
        self.assertEqual(ctx.validate(), [])
        res = RevisionEngine(sc.config).run(ctx, proposals=sc.proposals)
        self.assertEqual(res.status, "accepted")
        d = res.decisions[0]
        self.assertEqual(d.status, "accept")
        self.assertIn("TRANSFER_ACCEPTED", codes_of(d))
        self.assertNotIn("OCCLUDED_TO_OCCLUDER_TRANSFER", codes_of(d))
        self.assertNotIn("OCCLUDER_PRIORITY_VIOLATION", codes_of(d))
        occ = d.evidence.occlusion
        self.assertEqual(occ["transfer"]["direction"], "same_layer")
        self.assertFalse(occ["transfer"]["priority_violation"])
        self.assertEqual(occ["status"], "clear")
        # identical final masks to the all-zero U06 run
        r06 = run_scenario(sc)
        for oid in ("curve_a", "curve_b"):
            self.assertTrue(np.array_equal(res.final_context.masks[oid], r06.final_context.masks[oid]))

    def test_x_occlusion_z_order_schema_and_validation(self):
        """z_order / explicit-relation serialization, state_hash coverage and conflict validation."""
        sc = build_u17()
        ctx = sc.context
        h = ctx.specs["patch_high"]
        self.assertEqual(h.z_order, 2)
        hd = h.to_dict()
        self.assertEqual(hd["z_order"], 2)
        self.assertEqual(hd["occluded_by"], [])
        self.assertEqual(hd["occludes"], [])
        h2 = ObjectSpec.from_dict(hd)
        self.assertEqual(h2.z_order, 2)
        self.assertEqual(h2.to_dict(), hd)       # to_dict uses effective primitive id
        cs = ctx.candidate_state("curve_low")
        self.assertEqual(cs.z_order, 1)
        self.assertEqual(cs.to_dict()["z_order"], 1)
        summary = ctx.to_summary()
        self.assertEqual(summary["objects"]["curve_low"]["z_order"], 1)
        self.assertEqual(summary["occlusion_edges"], [["patch_high", "curve_low"]])
        self.assertEqual(relation_edges(ctx.specs), [("patch_high", "curve_low")])
        # z_order participates in the state hash
        ctx2 = ctx.copy()
        ctx2.specs = dict(ctx.specs)
        ctx2.specs["patch_high"] = replace(h, z_order=0)
        self.assertNotEqual(ctx.state_hash(), ctx2.state_hash())
        # explicit relation contradicting z_order -> validation violation, engine refuses
        ctx3 = ctx.copy()
        ctx3.specs = dict(ctx.specs)
        ctx3.specs["curve_low"] = replace(ctx.specs["curve_low"], z_order=3, occluded_by=("patch_high",))
        codes3 = [v["code"] for v in ctx3.validate()]
        self.assertIn("OCCLUSION_Z_ORDER_CONFLICT", codes3)
        with self.assertRaises(StateValidationError):
            RevisionEngine().run(ctx3, proposals=[])
        # unknown relation target -> validation violation
        ctx4 = ctx.copy()
        ctx4.specs = dict(ctx.specs)
        ctx4.specs["curve_low"] = replace(ctx.specs["curve_low"], occluded_by=("ghost",))
        codes4 = [v["code"] for v in ctx4.validate()]
        self.assertIn("OCCLUSION_RELATION_UNKNOWN_OBJECT", codes4)
        # equal-z explicit relations that form a directed cycle -> validation violation
        ctx5 = ctx.copy()
        ctx5.specs = dict(ctx.specs)
        ctx5.specs["patch_high"] = replace(
            ctx.specs["patch_high"], z_order=0, occluded_by=("curve_low",)
        )
        ctx5.specs["curve_low"] = replace(
            ctx.specs["curve_low"], z_order=0, occluded_by=("patch_high",)
        )
        codes5 = [v["code"] for v in ctx5.validate()]
        self.assertIn("OCCLUSION_RELATION_CYCLE", codes5)
        # ObjectSpec validation
        with self.assertRaises(ValueError):
            ObjectSpec("x", z_order=True)
        with self.assertRaises(ValueError):
            ObjectSpec("x", z_order=1.5)
        with self.assertRaises(ValueError):
            ObjectSpec("x", occluded_by=("x",))
        with self.assertRaises(ValueError):
            ObjectSpec("x", occludes=("x",))

    def test_x_occlusion_determinism_with_logs(self):
        """U21 arbitration is deterministic: two runs + reversed proposal order -> identical."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def one(name, reverse=False):
                sc = build_u21()
                run_dir = root / name
                run_dir.mkdir(parents=True, exist_ok=True)
                logger = DecisionLogger(
                    run_dir / "decisions.jsonl", mask_dir=run_dir / "masks", save_masks=True
                )
                try:
                    proposals = list(reversed(sc.proposals)) if reverse else sc.proposals
                    res = RevisionEngine(sc.config, logger=logger).run(sc.context, proposals=proposals)
                finally:
                    logger.close()
                return res, (run_dir / "decisions.jsonl").read_bytes(), run_dir

            r1, log1, d1 = one("run1")
            r2, log2, _ = one("run2")
            r3, log3, _ = one("run3_reversed", reverse=True)

            def normalized(res):
                payload = res.to_dict()
                payload.pop("log_path", None)
                return payload

            self.assertEqual(normalized(r1), normalized(r2))
            self.assertEqual(normalized(r1), normalized(r3))
            self.assertEqual(log1, log2)
            self.assertEqual(log1, log3)
            self.assertEqual([d.decision_hash for d in r1.decisions], [d.decision_hash for d in r2.decisions])
            self.assertEqual([d.decision_hash for d in r1.decisions], [d.decision_hash for d in r3.decisions])
            self.assertEqual(r1.applied_operation_ids, ("u21-add-horizontal",))
            # the loser's hash was recomputed after arbitration and is self-consistent
            loser = [d for d in r1.decisions if d.operation_id == "u21-add-vertical"][0]
            payload = loser.to_dict()
            payload.pop("decision_hash")
            self.assertEqual(loser.decision_hash, sha256_json(payload))
            self.assertEqual(sorted(p.name for p in (d1 / "masks").glob("*.npz")),
                             sorted(p.name for p in (root / "run2" / "masks").glob("*.npz")))


if __name__ == "__main__":
    unittest.main()
