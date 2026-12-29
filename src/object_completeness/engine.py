"""Deterministic engine for object-completeness-guided pixel revision.

Public entry point:

    engine = RevisionEngine(config, vlm_client=None, logger=None)
    result = engine.run(context, proposals=[...])      # one-shot candidate review
    result = engine.run(context, proposer=callable)    # iterative, proposer(state, iteration)

The engine evaluates every proposal against the *same* state at the start of
the iteration (before/after counterfactuals), decides with
:mod:`object_completeness.rules`, calls the optional VLM hook, resolves exact
ties as ``alternatives``, applies up to ``max_ops_per_iteration`` accepted,
pixel-disjoint operations as a batch, and repeats until no candidate remains
or ``max_iterations`` is reached.  Every decision is logged to JSONL.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

from .evidence import (
    build_evidence,
    build_invalid_evidence,
    tie_signature,
    with_occlusion_competition,
    with_vlm,
)
from .occlusion import is_occluder, occluder_footprint
from .rules import (
    CvOutcome,
    combine_vlm,
    cv_review,
    dedupe,
    hard_constraint_codes,
)
from .schema import (
    Decision,
    PixelOperation,
    RevisionConfig,
    StructuredEvidence,
    VLMEvidence,
    sha256_json,
)
from .state import (
    AppliedOperation,
    RevisionContext,
    StateValidationError,
    apply_operation,
    apply_operations_batch,
    validate_operation,
)
from .vlm import call_vlm, make_request, vlm_required


@dataclass
class _Record:
    operation: PixelOperation
    decision: Decision
    applied: AppliedOperation | None
    cv: CvOutcome | None
    valid: bool
    target_z: int = 0


@dataclass
class RevisionResult:
    case_id: str
    status: str
    iterations_run: int
    max_iterations: int
    stopped_reason: str
    decisions: list[Decision]
    initial_context: RevisionContext
    final_context: RevisionContext
    before_state_hash: str
    after_state_hash: str
    config_hash: str
    applied_operation_ids: tuple[str, ...]
    alternatives: tuple[str, ...]
    unresolved_operation_ids: tuple[str, ...]
    ledger: dict
    rounds: list[dict] = field(default_factory=list)
    log_path: str | None = None

    def to_dict(self, include_decisions: bool = True) -> dict:
        out = {
            "case_id": self.case_id,
            "status": self.status,
            "iterations_run": self.iterations_run,
            "max_iterations": self.max_iterations,
            "stopped_reason": self.stopped_reason,
            "before_state_hash": self.before_state_hash,
            "after_state_hash": self.after_state_hash,
            "config_hash": self.config_hash,
            "applied_operation_ids": list(self.applied_operation_ids),
            "alternatives": list(self.alternatives),
            "unresolved_operation_ids": list(self.unresolved_operation_ids),
            "ledger": self.ledger,
            "rounds": self.rounds,
            "initial_summary": self.initial_context.to_summary(),
            "final_summary": self.final_context.to_summary(),
            "log_path": self.log_path,
        }
        if include_decisions:
            out["decisions"] = [d.to_dict() for d in self.decisions]
        return out


class RevisionEngine:
    def __init__(self, config: RevisionConfig | None = None, vlm_client=None, logger=None, vlm_model_hint=None):
        self.config = config or RevisionConfig()
        if self.config.vlm_mode != "off" and vlm_client is None:
            raise ValueError(
                "vlm_mode is not 'off' but no vlm_client was supplied; "
                "use RevisionConfig(vlm_mode='off') for the CV-only path"
            )
        self.vlm_client = vlm_client
        self.logger = logger
        self.vlm_model_hint = vlm_model_hint

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def run(self, context: RevisionContext, proposals=None, proposer: Callable | None = None) -> RevisionResult:
        if (proposals is None) == (proposer is None):
            raise ValueError("provide exactly one of proposals=[...] or proposer=callable")
        violations = context.validate()
        if violations:
            raise StateValidationError(violations)

        config = self.config
        initial = context
        state = context
        decisions_all: list[Decision] = []
        rounds: list[dict] = []
        applied_ids: list[str] = []
        applied_keys: set[tuple] = set()
        carry: list[PixelOperation] = []
        alternatives: list[str] = []
        explicit_status: str | None = None
        stopped_reason = ""
        iterations_run = 0

        for iteration in range(config.max_iterations):
            if iteration == 0:
                raw = list(proposals) if proposals is not None else list(proposer(state, 0) or [])
            else:
                raw = list(carry)
                if proposer is not None:
                    raw += list(proposer(state, iteration) or [])
                carry = []

            # deterministic de-duplication & ordering
            batch: list[PixelOperation] = []
            seen_ids: set[str] = set()
            seen_keys: set[tuple] = set()
            for op in raw:
                if not isinstance(op, PixelOperation):
                    raise TypeError(f"proposals must be PixelOperation, got {type(op)!r}")
                key = op.semantic_key()
                if op.operation_id in seen_ids or key in seen_keys or key in applied_keys:
                    continue
                seen_ids.add(op.operation_id)
                seen_keys.add(key)
                batch.append(op)
            batch.sort(
                key=lambda o: (
                    int(o.priority),
                    o.operation_type,
                    o.target_object_id,
                    o.source_object_id or "",
                    o.pixel_indices,
                )
            )
            if not batch:
                stopped_reason = "no_proposals" if iteration == 0 else "no_more_proposals"
                break
            iterations_run = iteration + 1

            records: list[_Record] = []
            for op in batch:
                rec = self._evaluate(state, op, iteration)
                # revision suggestion for rejected adds (once; never for a revision)
                if (
                    rec.valid
                    and rec.cv is not None
                    and rec.decision.status == "reject"
                    and op.operation_type == "add"
                    and config.allow_revision_suggestions
                    and op.revision_of is None
                    and rec.cv.status != "unresolved"
                ):
                    rev = self._suggest_revision(state, op)
                    if rev is not None:
                        d = rec.decision.with_updates(
                            status="revise",
                            reason_codes=dedupe(list(rec.decision.reason_codes) + ["REVISION_SUGGESTED"]),
                            revised_operation=rev.to_dict(),
                            selected=False,
                        ).finalize()
                        rec = _Record(rec.operation, d, rec.applied, rec.cv, rec.valid, rec.target_z)
                records.append(rec)

            # revision v1.1: same-pixel competition between accepted candidates of
            # different z layers -> higher z (occluder) wins; the lower-z
            # candidate is rejected with OCCLUSION_PRIORITY_LOST.  No-op when
            # no hierarchy is declared (all z == 0), so v1.0 selection is kept.
            records = self._arbitrate_occlusion(state, records)

            accepted = [r for r in records if r.decision.status == "accept"]
            round_info: dict = {
                "iteration": iteration,
                "proposed_operation_ids": [o.operation_id for o in batch],
                "decision_ids": [r.decision.decision_id for r in records],
                "selected_operation_ids": [],
                "deferred_operation_ids": [],
                "alternatives": [],
            }

            if accepted:
                accepted_sorted = sorted(accepted, key=self._rank_key)
                top = accepted_sorted[0]
                tied = [
                    r
                    for r in accepted_sorted
                    if r.operation.priority == top.operation.priority
                    and r.decision.evidence.tie_signature == top.decision.evidence.tie_signature
                ]
                if len(tied) >= 2 and config.allow_ties:
                    tied_ids = [r.operation.operation_id for r in tied]
                    tied_dids = {r.decision.decision_id for r in tied}
                    new_records = []
                    for r in records:
                        if r.decision.decision_id in tied_dids:
                            d = r.decision.with_updates(
                                status="alternatives",
                                reason_codes=dedupe(("ALTERNATIVES_TIE",) + r.decision.reason_codes),
                                alternative_operation_ids=tuple(tied_ids),
                                selected=False,
                            ).finalize()
                            new_records.append(_Record(r.operation, d, r.applied, r.cv, r.valid, r.target_z))
                        else:
                            new_records.append(r)
                    records = new_records
                    alternatives = list(tied_ids)
                    explicit_status = "alternatives"
                    stopped_reason = "ambiguous_tie"
                    round_info["alternatives"] = alternatives
                    self._log_records(records, state)
                    decisions_all.extend(r.decision for r in records)
                    rounds.append(round_info)
                    break

                selected: list[_Record] = []
                deferred: list[_Record] = []
                occupied: set[tuple[int, int]] = set()
                for r in accepted_sorted:
                    pset = set(r.operation.pixel_indices)
                    if len(selected) < config.max_ops_per_iteration and not (pset & occupied):
                        selected.append(r)
                        occupied |= pset
                    else:
                        deferred.append(r)

                batch_result = apply_operations_batch(state, [r.operation for r in selected])
                if not batch_result.ok:
                    sel_dids = {r.decision.decision_id for r in selected}
                    new_records = []
                    for r in records:
                        if r.decision.decision_id in sel_dids:
                            d = r.decision.with_updates(
                                status="unresolved",
                                reason_codes=dedupe(("BATCH_APPLICATION_FAILED",) + r.decision.reason_codes),
                                selected=False,
                            ).finalize()
                            new_records.append(_Record(r.operation, d, r.applied, r.cv, r.valid, r.target_z))
                        else:
                            new_records.append(r)
                    records = new_records
                    explicit_status = "unresolved"
                    stopped_reason = "batch_application_failed"
                    round_info["batch_ledger"] = batch_result.ledger
                    self._log_records(records, state)
                    decisions_all.extend(r.decision for r in records)
                    rounds.append(round_info)
                    break

                sel_dids = {r.decision.decision_id for r in selected}
                new_records = []
                for r in records:
                    if r.decision.decision_id in sel_dids:
                        d = r.decision.with_updates(selected=True).finalize()
                        new_records.append(_Record(r.operation, d, r.applied, r.cv, r.valid, r.target_z))
                    else:
                        new_records.append(r)
                records = new_records

                state = batch_result.context
                applied_ids.extend(r.operation.operation_id for r in selected)
                applied_keys.update(r.operation.semantic_key() for r in selected)
                round_info["selected_operation_ids"] = [r.operation.operation_id for r in selected]
                round_info["deferred_operation_ids"] = [r.operation.operation_id for r in deferred]
                round_info["batch_ledger"] = batch_result.ledger
                round_info["selected_decision_ids"] = sorted(sel_dids)

                next_carry = [r.operation for r in deferred]
                for r in records:
                    if r.decision.status == "revise" and r.decision.revised_operation is not None:
                        next_carry.append(PixelOperation.from_dict(r.decision.revised_operation))

                self._log_records(records, state)
                decisions_all.extend(r.decision for r in records)
                rounds.append(round_info)

                carry = next_carry
                if not carry and proposer is None:
                    stopped_reason = "no_more_proposals"
                    break
                continue

            # no accepted operation this round
            revise_ops: list[PixelOperation] = []
            for r in records:
                if r.decision.status == "revise" and r.decision.revised_operation is not None:
                    revise_ops.append(PixelOperation.from_dict(r.decision.revised_operation))
            self._log_records(records, state)
            decisions_all.extend(r.decision for r in records)
            rounds.append(round_info)

            if revise_ops:
                carry = revise_ops
                continue

            if any(r.decision.status == "unresolved" for r in records):
                explicit_status = "unresolved"
                stopped_reason = "unresolved"
            elif any(r.decision.status == "alternatives" for r in records):
                explicit_status = "alternatives"
                stopped_reason = "alternatives"
            else:
                explicit_status = "rejected"
                stopped_reason = "no_accepted"
            break

        if not stopped_reason:
            stopped_reason = "max_iterations_reached"

        applied_ops = [d.operation for d in decisions_all if d.selected and d.operation is not None]
        added = sum(d.operation["pixel_indices"].__len__() for d in decisions_all if d.selected and d.operation and d.operation["operation_type"] == "add")
        removed = sum(d.operation["pixel_indices"].__len__() for d in decisions_all if d.selected and d.operation and d.operation["operation_type"] == "remove")
        transferred = sum(d.operation["pixel_indices"].__len__() for d in decisions_all if d.selected and d.operation and d.operation["operation_type"] == "transfer")
        counts = state.pixel_owner_counts()
        final_violations = state.validate()
        n_before = initial.total_pixels()
        n_after = state.total_pixels()
        ledger = {
            "n_pixels_initial": n_before,
            "n_pixels_final": n_after,
            "added_px": int(added),
            "removed_px": int(removed),
            "transferred_px": int(transferred),
            "expected_final_px": int(n_before + added - removed),
            "conserved": bool(n_after == n_before + added - removed),
            "owner_unique_final": bool(int(counts.max()) <= 1) if counts.size else True,
            "state_valid_final": len(final_violations) == 0,
            "applied_operation_ids": list(applied_ids),
            "n_applied_ops": len(applied_ids),
        }

        if explicit_status is not None:
            status = explicit_status
        elif applied_ids:
            status = "accepted"
        elif decisions_all:
            if any(d.status == "unresolved" for d in decisions_all):
                status = "unresolved"
            elif any(d.status == "alternatives" for d in decisions_all):
                status = "alternatives"
            else:
                status = "rejected"
        else:
            status = "no_proposals"

        unresolved_ids = [d.operation_id for d in decisions_all if d.status == "unresolved"]
        return RevisionResult(
            case_id=context.case_id,
            status=status,
            iterations_run=iterations_run,
            max_iterations=config.max_iterations,
            stopped_reason=stopped_reason,
            decisions=decisions_all,
            initial_context=initial,
            final_context=state,
            before_state_hash=initial.state_hash(),
            after_state_hash=state.state_hash(),
            config_hash=config.config_hash(),
            applied_operation_ids=tuple(applied_ids),
            alternatives=tuple(alternatives),
            unresolved_operation_ids=tuple(unresolved_ids),
            ledger=ledger,
            rounds=rounds,
            log_path=str(self.logger.jsonl_path) if self.logger is not None else None,
        )

    # ------------------------------------------------------------------
    # internal evaluation
    # ------------------------------------------------------------------
    def _rank_key(self, rec: _Record):
        d = rec.decision
        n_improved = len(d.improvements)
        structural = int("topology" in d.improvements) + int("morphology" in d.improvements)
        return (
            -int(rec.target_z),
            int(rec.operation.priority),
            -n_improved,
            -structural,
            d.evidence.tie_signature,
            rec.operation.pixel_indices,
        )

    def _arbitrate_occlusion(self, context: RevisionContext, records: list[_Record]) -> list[_Record]:
        """Reject accepted lower-z candidates that compete for an occluder's pixel.

        Only *accepted* target-side candidates (``add`` / ``transfer``) are
        arbitrated, and only when their pixel sets intersect.  The winner is the
        candidate whose target occludes the other's target (explicit relation
        first, then higher ``z_order``).  Equal-z candidates fall through to the
        original priority / tie machinery.  ``z_order`` is placed before the
        user ``priority`` in :meth:`_rank_key`; within one z layer the v1.0
        ordering (priority, improvements, tie signature, pixels) is unchanged.
        """
        accepted = [
            r
            for r in records
            if r.decision.status == "accept" and r.operation.operation_type in ("add", "transfer")
        ]
        if len(accepted) < 2:
            return records
        specs = context.specs

        def outranks(a: _Record, b: _Record) -> bool:
            ta = a.operation.target_object_id
            tb = b.operation.target_object_id
            if ta == tb:
                return False
            if is_occluder(specs, ta, tb):
                return True
            if is_occluder(specs, tb, ta):
                return False
            return int(specs[ta].z_order) > int(specs[tb].z_order)

        losers: dict[str, dict] = {}
        for i in range(len(accepted)):
            for j in range(i + 1, len(accepted)):
                a, b = accepted[i], accepted[j]
                overlap = sorted(set(a.operation.pixel_indices) & set(b.operation.pixel_indices))
                if not overlap:
                    continue
                if outranks(a, b):
                    winner, loser = a, b
                elif outranks(b, a):
                    winner, loser = b, a
                else:
                    continue
                ent = losers.setdefault(
                    loser.decision.decision_id, {"lost_to": {}, "contested_px": set()}
                )
                ent["lost_to"][winner.operation.operation_id] = winner.operation.target_object_id
                ent["contested_px"].update(overlap)
        if not losers:
            return records

        new_records: list[_Record] = []
        for r in records:
            ent = losers.get(r.decision.decision_id)
            if ent is None:
                new_records.append(r)
                continue
            target = r.operation.target_object_id
            winner_ids = sorted(ent["lost_to"])
            info = {
                "rule": "higher z_order wins same-pixel competition (occlusion priority)",
                "lost_to": winner_ids,
                "loser_target_object_id": target,
                "loser_z_order": int(specs[target].z_order),
                "winners": [
                    {
                        "operation_id": wid,
                        "target_object_id": ent["lost_to"][wid],
                        "z_order": int(specs[ent["lost_to"][wid]].z_order),
                    }
                    for wid in winner_ids
                ],
                "contested_px": [list(p) for p in sorted(ent["contested_px"])],
                "contested_px_count": len(ent["contested_px"]),
            }
            ev = with_occlusion_competition(r.decision.evidence, info)
            d = r.decision.with_updates(
                status="reject",
                reason_codes=dedupe(("OCCLUSION_PRIORITY_LOST", "OCCLUSION_PRIORITY_CONFLICT")),
                evidence=ev,
            ).finalize()
            new_records.append(_Record(r.operation, d, r.applied, r.cv, r.valid, r.target_z))
        return new_records

    def _evaluate(self, context: RevisionContext, op: PixelOperation, iteration: int) -> _Record:
        config = self.config
        target_z = (
            int(context.specs[op.target_object_id].z_order)
            if op.target_object_id in context.specs
            else 0
        )
        op_codes = validate_operation(context, op)
        if op_codes:
            codes = list(dedupe(tuple(["INVALID_OPERATION"] + op_codes)))
            ev = build_invalid_evidence(context, op, config, op_codes)
            before_hash = context.state_hash()
            mask_hash = ""
            if op.target_object_id in context.masks:
                from .masks import mask_sha256

                mask_hash = mask_sha256(context.masks[op.target_object_id])
            base = {
                "case_id": context.case_id,
                "operation_hash": op.operation_hash(),
                "before_state_hash": before_hash,
                "after_state_hash": before_hash,
                "config_hash": config.config_hash(),
                "iteration": iteration,
            }
            decision = Decision(
                decision_id="dec-" + sha256_json(base)[:16],
                case_id=context.case_id,
                operation_id=op.operation_id,
                operation_type=op.operation_type,
                status="reject",
                reason_codes=tuple(codes),
                before_state_hash=before_hash,
                after_state_hash=before_hash,
                operation_hash=op.operation_hash(),
                config_hash=config.config_hash(),
                prompt_hash=config.prompt_hash,
                model_response_id=None,
                evidence=ev,
                iteration=iteration,
                before_mask_hash=mask_hash,
                after_mask_hash=mask_hash,
                target_object_id=op.target_object_id,
                source_object_id=op.source_object_id,
                proposal_source=op.proposal_source,
                operation=op.to_dict(),
            ).finalize()
            return _Record(op, decision, None, None, False, target_z)

        applied = apply_operation(context, op)
        not_called = VLMEvidence(status="not_called", prompt_hash=config.prompt_hash)
        ev = build_evidence(context, op, applied, config, not_called)
        hard = hard_constraint_codes(op, applied, ev)
        cv = cv_review(op, ev, hard, context.specs[op.target_object_id])

        vlm_called = False
        vlm_ev = not_called
        if vlm_required(config, cv.status):
            request = make_request(
                context=context,
                operation=op,
                applied=applied,
                iteration=iteration,
                model_hint=self.vlm_model_hint,
            )
            vlm_ev = call_vlm(self.vlm_client, request, config, model_hint=self.vlm_model_hint)
            vlm_called = True
            ev = with_vlm(ev, vlm_ev, ev.unresolved_reasons)

        status, reason_codes, unresolved = combine_vlm(cv, ev, config)
        if unresolved and tuple(unresolved) != ev.unresolved_reasons:
            ev = replace(ev, unresolved_reasons=tuple(unresolved))
            ev = with_vlm(ev, vlm_ev, tuple(unresolved))

        prompt_hash = vlm_ev.prompt_hash if vlm_called else config.prompt_hash
        model_response_id = vlm_ev.response_id if vlm_called else None
        before_hash = context.state_hash()
        after_hash = applied.after_context.state_hash()
        base = {
            "case_id": context.case_id,
            "operation_hash": op.operation_hash(),
            "before_state_hash": before_hash,
            "after_state_hash": after_hash,
            "config_hash": config.config_hash(),
            "iteration": iteration,
        }
        decision = Decision(
            decision_id="dec-" + sha256_json(base)[:16],
            case_id=context.case_id,
            operation_id=op.operation_id,
            operation_type=op.operation_type,
            status=status,
            reason_codes=tuple(reason_codes),
            before_state_hash=before_hash,
            after_state_hash=after_hash,
            operation_hash=op.operation_hash(),
            config_hash=config.config_hash(),
            prompt_hash=prompt_hash,
            model_response_id=model_response_id,
            evidence=ev,
            iteration=iteration,
            before_mask_hash=ev.cv_measurements["hashes"]["target_mask_before"],
            after_mask_hash=ev.cv_measurements["hashes"]["target_mask_after"],
            target_object_id=op.target_object_id,
            source_object_id=op.source_object_id,
            proposal_source=op.proposal_source,
            improvements=tuple(cv.improvements),
            regressions=tuple(cv.regressions),
            vlm_called=vlm_called,
            operation=op.to_dict(),
        ).finalize()
        return _Record(op, decision, applied, cv, True, target_z)

    def _suggest_revision(self, context: RevisionContext, op: PixelOperation) -> PixelOperation | None:
        """Trim an add candidate to its clean, target-connected subset.

        Used only when the original candidate was rejected and the trimmed
        subset is *itself* CV-accepted; the original decision then gets status
        ``revise`` and the engine evaluates the revised operation next round.
        """
        config = self.config
        target = op.target_object_id
        base_mask = context.masks[target]
        bad = set()
        for fm in context.foreign_masks.values():
            ys, xs = fm.nonzero()
            bad.update((int(y), int(x)) for y, x in zip(ys, xs))
        for oid in context.object_ids:
            if oid == target:
                continue
            ys, xs = context.masks[oid].nonzero()
            bad.update((int(y), int(x)) for y, x in zip(ys, xs))
        # revision v1.1: trimmed-out pixels also include the footprint (mask |
        # support) of every object that occludes the target, so a revision can
        # only use visible gap pixels.
        occ_fp = occluder_footprint(context, target)
        ys, xs = occ_fp.nonzero()
        bad.update((int(y), int(x)) for y, x in zip(ys, xs))
        kept = [p for p in op.pixel_indices if p not in bad]
        if not kept:
            return None
        h, w = context.shape
        allowed = set(kept)
        # keep only components (8-connected within the candidate) touching the target
        stack = []
        reach: set[tuple[int, int]] = set()
        for y, x in kept:
            attached = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and base_mask[yy, xx]:
                        attached = True
                        break
                if attached:
                    break
            if attached:
                stack.append((y, x))
                reach.add((y, x))
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    p = (y + dy, x + dx)
                    if p in allowed and p not in reach:
                        reach.add(p)
                        stack.append(p)
        trimmed = sorted(reach)
        if not trimmed or tuple(trimmed) == op.pixel_indices:
            return None
        rev = PixelOperation.from_pixels(
            operation_id=f"{op.operation_id}-rev1",
            operation_type="add",
            target_object_id=target,
            pixels=trimmed,
            granularity=op.granularity,
            proposal_source="revision",
            proposal_evidence=tuple(op.proposal_evidence) + (f"revision_of:{op.operation_id}",),
            priority=op.priority,
            revision_of=op.operation_id,
        )
        if validate_operation(context, rev):
            return None
        applied = apply_operation(context, rev)
        not_called = VLMEvidence(status="not_called", prompt_hash=config.prompt_hash)
        ev = build_evidence(context, rev, applied, config, not_called)
        hard = hard_constraint_codes(rev, applied, ev)
        cv = cv_review(rev, ev, hard, context.specs[target])
        if cv.status != "accept":
            return None
        return rev

    def _log_records(self, records: Iterable[_Record], base_state: RevisionContext) -> None:
        if self.logger is None:
            return
        for r in records:
            if r.applied is not None:
                self.logger.log(
                    r.decision,
                    before_context=r.applied.before_context,
                    after_context=r.applied.after_context,
                    operation=r.decision.operation,
                )
            else:
                self.logger.log(
                    r.decision,
                    before_context=base_state,
                    after_context=None,
                    operation=r.decision.operation,
                )
