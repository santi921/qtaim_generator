"""Stamp verified label column order onto an existing graph LMDB.

Pre-PR #97 multi-target runs stored ``target_dict`` without recording whether
graph label columns followed feature discovery order or ``target_dict`` order.
Old runs saved the actual column order they used in ``config.json`` under
``index_dict["include_names"]``.

Usage::

    stamp-label-order --lmdb graphs.lmdb --from_config config.json
    stamp-label-order --lmdb graphs.lmdb --label_names '{"atom": ["charge_mbis", "charge_hirshfeld"]}' --apply

Without ``--apply``, this command runs in dry-run mode: it validates the
proposed names against ``target_dict`` and the first graph's label tensor
widths, prints sample values next to each name, and leaves the LMDB untouched.
``target_dict`` is never modified.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import lmdb
import numpy as np

from qtaim_gen.source.utils.label_order import (
    build_extra_dataset_info,
    extract_stored_label_names,
    normalize_label_names,
)

_META_KEYS = frozenset({
    b"length",
    b"length_chunk",
    b"scaled",
    b"scaler_finalized",
    b"processed_source_keys",
    b"feature_names",
    b"feature_size",
    b"target_dict",
    b"element_set",
    b"allowed_ring_size",
    b"allowed_charges",
    b"allowed_spins",
    b"extra_dataset_info",
    b"log_scale_features",
    b"split_name",
})


def _load_candidate_from_config(config_path: str) -> Dict[str, List[str]]:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as fh:
        cfg = json.load(fh)
    index_dict = cfg.get("index_dict")
    if not isinstance(index_dict, dict) or "include_names" not in index_dict:
        raise ValueError(
            f"Config '{config_path}' has no index_dict['include_names']; "
            "pass --label_names JSON explicitly instead."
        )
    return _validate_raw_mapping(index_dict["include_names"], source=config_path)


def _load_candidate_from_json(raw_json: str) -> Dict[str, List[str]]:
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --label_names JSON: {exc}") from exc
    return _validate_raw_mapping(parsed, source="--label_names")


def _validate_raw_mapping(mapping: Any, *, source: str) -> Dict[str, List[str]]:
    if not isinstance(mapping, dict):
        raise ValueError(f"{source}: expected a dict mapping node_type -> list of label names")
    for nt, names in mapping.items():
        if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
            raise ValueError(f"{source}: node_type '{nt}' must map to a list of strings")
        if len(names) != len(set(names)):
            raise ValueError(f"{source}: duplicate label names in node_type '{nt}': {names}")
    return normalize_label_names(mapping)


def _deserialize_graph_obj(raw_bytes: bytes) -> Any:
    outer = pickle.loads(raw_bytes)
    payload = outer["molecule_graph"] if isinstance(outer, dict) and "molecule_graph" in outer else outer
    if isinstance(payload, (bytes, bytearray)):
        try:
            from qtaim_embed.data.lmdb import load_graph_from_serialized

            return load_graph_from_serialized(payload)
        except Exception:
            return pickle.loads(payload)
    return payload


def _extract_node_labels(graph: Any, node_type: str) -> Optional[np.ndarray]:
    store = None
    if isinstance(graph, dict):
        store = graph.get(node_type)
    else:
        node_types = getattr(graph, "node_types", None)
        if node_types is None or node_type in node_types:
            try:
                store = graph[node_type]
            except Exception:
                store = None
    if store is None:
        return None
    labels = store.get("labels") if isinstance(store, dict) else getattr(store, "labels", None)
    if labels is None:
        return None
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().numpy()
    return np.asarray(labels)


def _first_graph_record(txn: lmdb.Transaction) -> Tuple[str, Any]:
    val0 = txn.get(b"0")
    if val0 is not None:
        return "0", _deserialize_graph_obj(val0)
    for k, v in txn.cursor():
        if k in _META_KEYS:
            continue
        return k.decode("ascii", errors="replace"), _deserialize_graph_obj(v)
    raise ValueError("LMDB contains 0 graph entries; cannot verify label widths.")


def stamp_lmdb_label_order(
    lmdb_path: str,
    candidate: Dict[str, List[str]],
    *,
    apply: bool = False,
) -> Dict[str, List[str]]:
    """Validate candidate label_names against lmdb_path and optionally write stamp."""
    if not os.path.exists(lmdb_path):
        raise FileNotFoundError(f"LMDB file not found: {lmdb_path}")

    env = lmdb.open(
        lmdb_path, subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False,
    )
    try:
        with env.begin(write=False) as txn:
            target_raw = txn.get(b"target_dict")
            if target_raw is None:
                raise ValueError(
                    f"{lmdb_path}: missing 'target_dict' metadata (unfinalized LMDB)."
                )
            stored_targets = normalize_label_names(pickle.loads(target_raw))
            extra_raw = txn.get(b"extra_dataset_info")
            existing_stamp = extract_stored_label_names(extra_raw)
            first_key, first_graph = _first_graph_record(txn)
    finally:
        env.close()

    if existing_stamp is not None and existing_stamp != candidate:
        raise ValueError(
            f"{lmdb_path}: refusing to overwrite existing label_names stamp "
            f"{existing_stamp} with different order {candidate}."
        )

    if set(candidate.keys()) != set(stored_targets.keys()):
        raise ValueError(
            f"{lmdb_path}: candidate node types {sorted(candidate.keys())} do not match "
            f"stored target_dict node types {sorted(stored_targets.keys())}."
        )
    for nt, names in candidate.items():
        if set(names) != set(stored_targets[nt]) or len(names) != len(stored_targets[nt]):
            raise ValueError(
                f"{lmdb_path}: candidate names for '{nt}' ({names}) do not match "
                f"stored target_dict ({stored_targets[nt]}) as a set."
            )

    mol_id = (
        first_graph.get("mol_name")
        if isinstance(first_graph, dict)
        else getattr(first_graph, "mol_name", None)
    )
    header_id = f"key={first_key}" + (f" (mol_name={mol_id})" if mol_id else "")
    print(f"First graph [{header_id}] in {lmdb_path}:")

    for nt, names in candidate.items():
        arr = _extract_node_labels(first_graph, nt)
        if arr is None:
            raise ValueError(
                f"{lmdb_path}: first graph has no '{nt}.labels' tensor, "
                f"expected {len(names)} column(s) ({names})."
            )
        if arr.ndim != 2 or arr.shape[1] != len(names):
            actual_w = arr.shape[1] if arr.ndim == 2 else arr.shape
            raise ValueError(
                f"{lmdb_path}: '{nt}.labels' width {actual_w} does not match "
                f"{len(names)} candidate name(s) {names}."
            )
        for col_idx, col_name in enumerate(names):
            preview = [round(float(x), 6) for x in arr[:5, col_idx]]
            suffix = ", ..." if arr.shape[0] > 5 else ""
            print(f"  {nt}[col {col_idx}] {col_name}: {preview}{suffix}")

    if existing_stamp == candidate and existing_stamp is not None:
        print(f"Stamp already matches {candidate}; nothing to write.")
        return candidate

    if not apply:
        print(f"Dry run complete for {candidate}. Pass --apply to write extra_dataset_info.")
        return candidate

    new_extra = build_extra_dataset_info(candidate, extra_raw)
    wenv = lmdb.open(
        lmdb_path,
        subdir=False,
        readonly=False,
        lock=False,
        meminit=False,
        map_size=int(1099511627776 * 2),
    )
    try:
        with wenv.begin(write=True) as wtxn:
            wtxn.put(b"extra_dataset_info", pickle.dumps(new_extra, protocol=-1))
        wenv.sync()
    finally:
        wenv.close()

    print(f"Stamped extra_dataset_info['label_names'] = {candidate} on {lmdb_path}")
    return candidate


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and stamp label_names order onto an existing graph LMDB.",
    )
    parser.add_argument(
        "--lmdb",
        required=True,
        help="Path to the graph LMDB file to inspect or stamp.",
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--from_config",
        type=str,
        help="Path to converter config.json containing index_dict['include_names'].",
    )
    src_group.add_argument(
        "--label_names",
        type=str,
        help="Explicit JSON object mapping node_type -> ordered list of target names.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the verified label_names into extra_dataset_info (default: dry-run).",
    )
    args = parser.parse_args(argv)

    candidate = (
        _load_candidate_from_config(args.from_config)
        if args.from_config
        else _load_candidate_from_json(args.label_names)
    )
    stamp_lmdb_label_order(args.lmdb, candidate, apply=bool(args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
