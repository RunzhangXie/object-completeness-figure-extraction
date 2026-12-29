"""Deterministic JSONL decision log + optional npz mask artifacts.

Each log line is the full ``Decision.to_dict()`` payload (structured evidence,
before/after state & mask hashes, operation, reasons, VLM record).  With
``save_masks=True`` the before/after target masks (and all object masks) are
written to a deterministic ``.npz`` file next to the log; the log entry then
carries the relative ``mask_artifact`` path.  Log lines contain **no
timestamps**, so identical runs produce byte-identical JSONL.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np


def _safe_key(oid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", oid)


class DecisionLogger:
    def __init__(self, jsonl_path, mask_dir=None, save_masks: bool = False):
        self.jsonl_path = Path(jsonl_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_masks = bool(save_masks)
        self.mask_dir = Path(mask_dir) if mask_dir is not None else self.jsonl_path.parent / "masks"
        if self.save_masks:
            self.mask_dir.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.jsonl_path, "a", encoding="utf-8", newline="\n")

    # -- context manager ---------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    # -- writing -----------------------------------------------------------
    def log(self, decision, *, before_context=None, after_context=None, operation=None) -> dict:
        entry = decision.to_dict()
        if self.save_masks and before_context is not None:
            mask_path = self.mask_dir / f"{_safe_key(decision.case_id)}__{decision.decision_id}.npz"
            arrays = {}
            tgt = getattr(decision, "target_object_id", "") or ""
            if tgt in before_context.masks:
                arrays["before_target"] = before_context.masks[tgt].astype(np.uint8)
            if after_context is not None and tgt in after_context.masks:
                arrays["after_target"] = after_context.masks[tgt].astype(np.uint8)
            for oid in before_context.object_ids:
                arrays[f"before__{_safe_key(oid)}"] = before_context.masks[oid].astype(np.uint8)
            if after_context is not None:
                for oid in after_context.object_ids:
                    arrays[f"after__{_safe_key(oid)}"] = after_context.masks[oid].astype(np.uint8)
            arrays["meta_before_state_hash"] = np.array(before_context.state_hash())
            arrays["meta_after_state_hash"] = np.array(
                after_context.state_hash() if after_context is not None else before_context.state_hash()
            )
            np.savez_compressed(mask_path, **arrays)
            try:
                rel = os.path.relpath(mask_path, self.jsonl_path.parent)
            except ValueError:
                rel = str(mask_path)
            entry["mask_artifact"] = Path(rel).as_posix()
        line = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self._fh.write(line + "\n")
        self._fh.flush()
        return entry


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
