"""Label column order metadata helpers for graph LMDBs.

Stores and verifies explicit per-node-type label column ordering inside the
existing ``b"extra_dataset_info"`` metadata key as::

    {"label_names": {"atom": [...], ...}}

Using ``b"extra_dataset_info"`` preserves compatibility with ``qtaim_embed``'s
closed LMDB metadata whitelist (which treats unknown keys as molecule graphs).
"""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Mapping, Optional

import lmdb


def normalize_label_names(mapping: Optional[Mapping[str, Any]]) -> Dict[str, List[str]]:
    """Canonicalize a target_dict / label_names mapping to non-empty per-node-type lists."""
    if not mapping:
        return {}
    out: Dict[str, List[str]] = {}
    for nt in sorted(mapping.keys()):
        names = mapping[nt]
        if names:
            out[str(nt)] = [str(n) for n in names]
    return out


def has_ambiguous_target_order(mapping: Optional[Mapping[str, Any]]) -> bool:
    """True if any node type has >= 2 targets (so column order could differ)."""
    norm = normalize_label_names(mapping)
    return any(len(v) > 1 for v in norm.values())


def extract_stored_label_names(extra_raw: Optional[bytes]) -> Optional[Dict[str, List[str]]]:
    """Extract normalized label_names from pickled b'extra_dataset_info', or None if absent."""
    if extra_raw is None:
        return None
    extra = pickle.loads(extra_raw)
    if not isinstance(extra, dict) or "label_names" not in extra:
        return None
    return normalize_label_names(extra["label_names"])


def build_extra_dataset_info(
    label_names: Optional[Mapping[str, Any]],
    existing_extra_raw: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Build or update an extra_dataset_info dict with canonical label_names."""
    base: Dict[str, Any] = {}
    if existing_extra_raw is not None:
        loaded = pickle.loads(existing_extra_raw)
        if isinstance(loaded, dict):
            base.update(loaded)
    base["label_names"] = normalize_label_names(label_names)
    return base


def resolve_effective_label_names(
    extra_raw: Optional[bytes],
    target_dict_raw: Optional[bytes],
    *,
    context: str,
) -> Dict[str, List[str]]:
    """Return verified label_names for an LMDB, applying the <=1 target exception.

    Raises ValueError if:
    - extra_dataset_info["label_names"] is missing AND target_dict is missing
      (unfinalized pre-PR LMDB where target count cannot be verified), OR
    - extra_dataset_info["label_names"] is missing AND stored target_dict has
      >= 2 targets on any node type (pointing the caller to stamp-label-order).
    """
    stored_order = extract_stored_label_names(extra_raw)
    if stored_order is not None:
        return stored_order

    if target_dict_raw is None:
        raise ValueError(
            f"{context}: missing 'extra_dataset_info[\"label_names\"]' and 'target_dict' "
            "metadata on unfinalized LMDB; cannot verify label column order. "
            "Rebuild with restart=False."
        )

    stored_targets = normalize_label_names(pickle.loads(target_dict_raw))
    if has_ambiguous_target_order(stored_targets):
        raise ValueError(
            f"{context}: missing 'extra_dataset_info[\"label_names\"]' on multi-target LMDB "
            f"(stored target_dict={stored_targets}). Stamp the verified column order first with: "
            "stamp-label-order --lmdb <FILE> (--from_config config.json | --label_names JSON) --apply"
        )
    return stored_targets


def validate_label_names_against_expected(
    extra_raw: Optional[bytes],
    target_dict_raw: Optional[bytes],
    expected_targets: Optional[Mapping[str, Any]],
    *,
    context: str,
) -> Dict[str, List[str]]:
    """Verify stored LMDB label order matches expected_targets; raise ValueError on mismatch."""
    effective = resolve_effective_label_names(extra_raw, target_dict_raw, context=context)
    expected = normalize_label_names(expected_targets)
    if effective != expected:
        raise ValueError(
            f"{context}: label column order mismatch: stored label_names={effective} "
            f"vs expected keys_target={expected}."
        )
    return effective


def validate_lmdb_label_order(
    lmdb_path: str,
    expected_targets: Optional[Mapping[str, Any]],
    *,
    context: Optional[str] = None,
) -> Dict[str, List[str]]:
    """Open lmdb_path read-only and verify its label order matches expected_targets."""
    if not os.path.exists(lmdb_path):
        raise FileNotFoundError(f"LMDB file not found: {lmdb_path}")
    ctx = context or lmdb_path
    env = lmdb.open(
        lmdb_path, subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False,
    )
    try:
        with env.begin(write=False) as txn:
            extra_raw = txn.get(b"extra_dataset_info")
            target_raw = txn.get(b"target_dict")
    finally:
        env.close()
    return validate_label_names_against_expected(
        extra_raw, target_raw, expected_targets, context=ctx
    )
