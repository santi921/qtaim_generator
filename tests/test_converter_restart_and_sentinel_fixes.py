"""Regression tests for converter restart retries, shard .done/lock safety, and bond sentinels."""

import copy
import os
import pickle
from pathlib import Path

import lmdb
import pytest

pytest.importorskip("qtaim_embed")
torch = pytest.importorskip("torch")

from qtaim_embed.data.lmdb import load_graph_from_serialized
from qtaim_gen.source.core.converter import BaseConverter, GeneralConverter

_MERGED_DIR = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"
_FIXTURE_KEYS = ["orca5", "orca5_rks", "orca5_uks", "orca6_rks"]

requires_fixtures = pytest.mark.skipif(
    not (_MERGED_DIR / "merged_geom.lmdb").exists(),
    reason="LMDB test fixtures not available",
)


def _copy_subset_lmdb(src_path: Path, dst_path: Path, keep_keys: list[str]) -> None:
    src = lmdb.open(str(src_path), subdir=False, readonly=True, lock=False)
    dst = lmdb.open(str(dst_path), subdir=False, map_size=50 * 1024 * 1024)
    try:
        with src.begin() as rtxn, dst.begin(write=True) as wtxn:
            for k in keep_keys:
                kb = k.encode("ascii")
                val = rtxn.get(kb)
                if val is not None:
                    wtxn.put(kb, val)
            wtxn.put(b"length", pickle.dumps(len(keep_keys)))
        dst.sync()
    finally:
        dst.close()
        src.close()


@requires_fixtures
def test_unscaled_restart_retries_failed_keys_after_backfill(tmp_path):
    """Unscaled --restart retries previously skipped keys once descriptors are backfilled."""
    partial_charge = tmp_path / "charge.lmdb"
    _copy_subset_lmdb(
        _MERGED_DIR / "merged_charge.lmdb",
        partial_charge,
        ["orca5_rks", "orca5_uks", "orca6_rks"],
    )

    out_dir = tmp_path / "out_retry"
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": ["charge_hirshfeld"], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "charge"],
        "charge_filter": ["hirshfeld"],
        "charge_dipole_global": False,
        "missing_data_strategy": "skip",
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
            "charge_lmdb": str(partial_charge),
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv1 = GeneralConverter(cfg)
    info1 = conv1.process(return_info=True)
    assert info1["processed_count"] == 3
    assert info1["fail_log_dict"]["charge"] == ["orca5"]
    assert os.path.isfile(conv1._skipped_sidecar)
    conv1.close()

    # Backfill 'orca5' into charge.lmdb, then rerun with restart=True (unscaled)
    _copy_subset_lmdb(_MERGED_DIR / "merged_charge.lmdb", partial_charge, _FIXTURE_KEYS)

    cfg2 = copy.deepcopy(cfg)
    cfg2["restart"] = True
    conv2 = GeneralConverter(cfg2)
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 1
    assert info2["total_count"] == 4
    assert not os.path.exists(conv2._skipped_sidecar)

    env = lmdb.open(conv2.file, subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            assert pickle.loads(txn.get(b"length")) == 4
            assert pickle.loads(txn.get(b"processed_source_keys")) == set(_FIXTURE_KEYS)
    finally:
        env.close()


@requires_fixtures
def test_zero_graph_shard_does_not_write_done_sentinel(tmp_path):
    """A shard that builds 0 graphs raises RuntimeError BEFORE writing shard_{i}.done."""
    empty_charge = tmp_path / "empty_charge.lmdb"
    # Keep 1 unrelated key so pull_lmdbs() non-empty check passes, while all shard keys fail
    env = lmdb.open(str(empty_charge), subdir=False, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(b"unrelated_key", pickle.dumps({}))
        txn.put(b"length", pickle.dumps(1))
    env.sync()
    env.close()

    shard_dir = tmp_path / "shard_0"
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": ["charge_hirshfeld"], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "charge"],
        "charge_filter": ["hirshfeld"],
        "missing_data_strategy": "skip",
        "shard_index": 0,
        "total_shards": 2,
        "skip_scaling": True,
        "lmdb_path": str(shard_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
            "charge_lmdb": str(empty_charge),
        },
        "n_workers": 1,
    }
    conv = GeneralConverter(cfg)
    with pytest.raises(RuntimeError, match="Converter built 0 graphs"):
        conv.process()
    assert not (shard_dir / "shard_0.done").exists()


@requires_fixtures
def test_stale_auto_merge_lock_recovered_and_cleared_on_restart(tmp_path):
    """Dead-PID .auto_merge.lock is reclaimed; shard restart with new keys also clears lock."""
    geom_lmdb = str(_MERGED_DIR / "merged_geom.lmdb")

    def _shard_cfg(sdir: Path, idx: int, **extra):
        c = {
            "chunk": -1,
            "filter_list": ["scaled", "length"],
            "restart": False,
            "allowed_ring_size": [3, 4, 5, 6, 7, 8],
            "allowed_charges": None,
            "allowed_spins": None,
            "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "shard_index": idx,
            "total_shards": 2,
            "skip_scaling": True,
            "auto_merge": False,
            "lmdb_path": str(sdir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {"geom_lmdb": geom_lmdb},
            "n_workers": 1,
        }
        c.update(extra)
        return c

    s0 = tmp_path / "shard_0"
    s1 = tmp_path / "shard_1"
    BaseConverter(_shard_cfg(s0, 0, include_keys=_FIXTURE_KEYS[:2])).process()
    conv1 = BaseConverter(_shard_cfg(s1, 1))
    conv1.process()

    # Plant a stale .auto_merge.lock from a nonexistent PID with no merged/merged.lmdb
    lock_file = tmp_path / ".auto_merge.lock"
    lock_file.write_text("99999999\nshard_0\n")

    conv1._auto_merge_shards()
    merged_lmdb = tmp_path / "merged" / "merged.lmdb"
    assert merged_lmdb.exists()

    # Now extend shard_0 on all keys with restart=True and auto_merge=True:
    # shard_0 has new keys, so _prepare_restart_state must clear .auto_merge.lock
    # and re-merge all 4 graphs once shard_0 finishes.
    BaseConverter(_shard_cfg(s0, 0, restart=True, auto_merge=True)).process()
    env = lmdb.open(str(merged_lmdb), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            assert pickle.loads(txn.get(b"length")) == 4
    finally:
        env.close()


@requires_fixtures
def test_sentinel_mode_writes_nan_for_missing_bond_lmdb_record(tmp_path):
    """Missing bond.lmdb entry under missing_data_strategy='sentinel' gets NaN, not 0.0."""
    partial_bond = tmp_path / "partial_bond.lmdb"
    _copy_subset_lmdb(
        _MERGED_DIR / "merged_bond.lmdb",
        partial_bond,
        ["orca5_rks", "orca5_uks", "orca6_rks"],
    )

    out_dir = tmp_path / "sentinel_bonds"
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": ["ibsi"], "global": []},
        "keys_data": {"atom": [], "bond": ["ibsi", "fuzzy"], "global": ["n_atoms"]},
        "data_inputs": ["geom", "bond"],
        "bond_filter": ["ibsi", "fuzzy"],
        "bond_list_definition": "ibsi",
        "bonding_scheme": "structural",
        "missing_data_strategy": "sentinel",
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
            "bonds_lmdb": str(partial_bond),
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv = GeneralConverter(cfg)
    info = conv.process(return_info=True)
    assert info["processed_count"] == 4
    assert info["fail_log_dict"]["bonds"] == ["orca5"]

    env = lmdb.open(conv.file, subdir=False, readonly=True, lock=False)
    graphs = {}
    try:
        with env.begin() as txn:
            feat_names = pickle.loads(txn.get(b"feature_names"))
            fuzzy_col = feat_names["bond"].index("fuzzy")
            for idx in range(4):
                raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
                g = load_graph_from_serialized(raw["molecule_graph"])
                graphs[g.mol_name] = g
    finally:
        env.close()

    # Missing bond record ('orca5'): BOTH bond target ('ibsi') and bond feature ('fuzzy') are NaN
    g_missing = graphs["orca5"]
    assert g_missing["bond"].num_nodes > 0
    assert torch.isnan(g_missing["bond"].labels).all()
    assert torch.isnan(g_missing["bond"].feat[:, fuzzy_col]).all()

    # Present bond records: finite everywhere (with 0.0 on any sub-threshold structural edges)
    for present_key in ("orca5_rks", "orca5_uks", "orca6_rks"):
        gp = graphs[present_key]
        assert torch.isfinite(gp["bond"].labels).all()
        assert torch.isfinite(gp["bond"].feat).all()
