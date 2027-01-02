"""Tests for extra_dataset_info['label_names'] persistence and validation."""

import copy
import json
import os
import pickle
from pathlib import Path

import lmdb
import pytest

from qtaim_gen.source.utils.label_order import (
    extract_stored_label_names,
    validate_lmdb_label_order,
)
from qtaim_gen.source.utils.splits import SplitConfig, partition_lmdb_into_splits

_MERGED_DIR = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"
_FIXTURE_KEYS = ["orca5", "orca5_rks", "orca5_uks", "orca6_rks"]

requires_fixtures = pytest.mark.skipif(
    not (_MERGED_DIR / "merged_geom.lmdb").exists(),
    reason="LMDB test fixtures not available",
)


def _charge_converter_cfg(out_dir: str, atom_targets: list[str], **overrides) -> dict:
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": list(atom_targets), "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "charge"],
        "charge_filter": ["mbis", "hirshfeld"],
        "charge_dipole_global": False,
        "bonding_scheme": "structural",
        "lmdb_path": out_dir,
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
            "charge_lmdb": str(_MERGED_DIR / "merged_charge.lmdb"),
        },
        "n_workers": 1,
        "batch_size": 100,
        "skip_scaling": True,
    }
    cfg.update(overrides)
    return cfg


def _count_graphs_in(lmdb_path: str) -> int:
    from qtaim_gen.source.utils.scaling import _METADATA_KEYS

    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            return sum(1 for k, _ in txn.cursor() if k not in _METADATA_KEYS)
    finally:
        env.close()


@requires_fixtures
def test_restart_reversed_order_raises_before_config_overwrite_and_preserves_graphs(tmp_path):
    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import GeneralConverter

    out_dir = tmp_path / "run_rev"
    cfg_path = out_dir / "config.json"

    cfg1 = _charge_converter_cfg(
        str(out_dir),
        ["charge_mbis", "charge_hirshfeld"],
        include_keys=_FIXTURE_KEYS[:2],
    )
    conv1 = GeneralConverter(cfg1, config_path=str(cfg_path))
    conv1.process()
    saved_config_before = json.loads(cfg_path.read_text())
    assert saved_config_before["index_dict"]["include_names"]["atom"] == [
        "charge_mbis",
        "charge_hirshfeld",
    ]
    assert _count_graphs_in(conv1.file) == 2

    # Attempt restart with reversed keys_target: must raise naming both orders,
    # keep graph count at 2, and NOT overwrite config.json.
    cfg2 = _charge_converter_cfg(
        str(out_dir),
        ["charge_hirshfeld", "charge_mbis"],
        restart=True,
    )
    conv2 = GeneralConverter(cfg2, config_path=str(cfg_path))
    with pytest.raises(ValueError, match="label column order mismatch") as exc_info:
        conv2.process()

    msg = str(exc_info.value)
    assert "['charge_mbis', 'charge_hirshfeld']" in msg
    assert "['charge_hirshfeld', 'charge_mbis']" in msg
    assert _count_graphs_in(conv1.file) == 2
    assert json.loads(cfg_path.read_text())["index_dict"]["include_names"]["atom"] == [
        "charge_mbis",
        "charge_hirshfeld",
    ]


@requires_fixtures
def test_restart_missing_label_order_raises_for_two_targets_and_passes_for_one(tmp_path):
    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import GeneralConverter

    # Two targets with stripped extra_dataset_info -> raises pointing to stamp-label-order
    two_dir = tmp_path / "two_targets"
    cfg_two = _charge_converter_cfg(
        str(two_dir),
        ["charge_hirshfeld", "charge_mbis"],
        include_keys=_FIXTURE_KEYS[:2],
    )
    conv_two = GeneralConverter(cfg_two)
    conv_two.process()

    env = lmdb.open(conv_two.file, subdir=False, map_size=50 * 1024 * 1024)
    with env.begin(write=True) as txn:
        assert txn.delete(b"extra_dataset_info") is True
    env.sync()
    env.close()

    cfg_two_restart = copy.deepcopy(cfg_two)
    cfg_two_restart.pop("include_keys")
    cfg_two_restart["restart"] = True
    conv_two_r = GeneralConverter(cfg_two_restart)
    with pytest.raises(ValueError, match="stamp-label-order"):
        conv_two_r.process()
    assert _count_graphs_in(conv_two.file) == 2

    # Single target with stripped extra_dataset_info -> passes and appends remaining keys
    one_dir = tmp_path / "one_target"
    cfg_one = _charge_converter_cfg(
        str(one_dir),
        ["charge_hirshfeld"],
        include_keys=_FIXTURE_KEYS[:2],
    )
    conv_one = GeneralConverter(cfg_one)
    conv_one.process()

    env = lmdb.open(conv_one.file, subdir=False, map_size=50 * 1024 * 1024)
    with env.begin(write=True) as txn:
        assert txn.delete(b"extra_dataset_info") is True
    env.sync()
    env.close()

    cfg_one_restart = copy.deepcopy(cfg_one)
    cfg_one_restart.pop("include_keys")
    cfg_one_restart["restart"] = True
    conv_one_r = GeneralConverter(cfg_one_restart)
    info = conv_one_r.process(return_info=True)
    assert info["processed_count"] == 2
    assert info["total_count"] == 4


@requires_fixtures
def test_interrupt_after_one_batch_then_restart_preserves_multi_target_order(tmp_path, monkeypatch):
    pytest.importorskip("qtaim_embed")
    import torch
    from qtaim_embed.data.lmdb import load_graph_from_serialized
    from qtaim_gen.source.core.converter import GeneralConverter
    from qtaim_gen.source.utils.lmdbs import gather_structure_info, parse_charge_data

    targets = ["charge_hirshfeld", "charge_mbis"]
    out_dir = tmp_path / "batch_crash"
    cfg1 = _charge_converter_cfg(str(out_dir), targets, batch_size=2)
    conv1 = GeneralConverter(cfg1)

    orig_commit = conv1._commit_write_buffer

    class _CrashAfterBatch1(BaseException):
        pass

    def _commit_then_crash(buf, total_count):
        orig_commit(buf, total_count)
        raise _CrashAfterBatch1("simulated crash after first batch")

    monkeypatch.setattr(conv1, "_commit_write_buffer", _commit_then_crash)
    with pytest.raises(_CrashAfterBatch1):
        conv1.process()
    conv1.close()

    # Verify batch 1 committed 2 graphs + extra_dataset_info, without target_dict
    env = lmdb.open(conv1.file, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        assert txn.get(b"target_dict") is None
        assert extract_stored_label_names(txn.get(b"extra_dataset_info")) == {"atom": targets}
    env.close()
    assert _count_graphs_in(conv1.file) == 2

    # Resume with restart=True -> finishes remaining 2 keys; all 4 graphs match [hirshfeld, mbis]
    cfg2 = _charge_converter_cfg(str(out_dir), targets, batch_size=2, restart=True)
    conv2 = GeneralConverter(cfg2)
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 2
    assert info2["total_count"] == 4

    geom_env = lmdb.open(str(_MERGED_DIR / "merged_geom.lmdb"), subdir=False, readonly=True, lock=False)
    charge_env = lmdb.open(str(_MERGED_DIR / "merged_charge.lmdb"), subdir=False, readonly=True, lock=False)
    out_env = lmdb.open(conv2.file, subdir=False, readonly=True, lock=False)
    try:
        with out_env.begin() as txn:
            assert extract_stored_label_names(txn.get(b"extra_dataset_info")) == {"atom": targets}
            for idx in range(4):
                raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
                g = load_graph_from_serialized(raw["molecule_graph"])
                mk = g.mol_name.encode("ascii")
                with geom_env.begin() as gtxn, charge_env.begin() as ctxn:
                    _, gfeats = gather_structure_info(pickle.loads(gtxn.get(mk)))
                    ac, _ = parse_charge_data(
                        pickle.loads(ctxn.get(mk)),
                        gfeats["n_atoms"],
                        charge_filter=["mbis", "hirshfeld"],
                    )
                expected0 = torch.tensor(
                    [ac[i]["charge_hirshfeld"] for i in range(gfeats["n_atoms"])],
                    dtype=g["atom"].labels.dtype,
                )
                expected1 = torch.tensor(
                    [ac[i]["charge_mbis"] for i in range(gfeats["n_atoms"])],
                    dtype=g["atom"].labels.dtype,
                )
                assert torch.allclose(g["atom"].labels[:, 0], expected0, atol=1e-5)
                assert torch.allclose(g["atom"].labels[:, 1], expected1, atol=1e-5)
    finally:
        geom_env.close()
        charge_env.close()
        out_env.close()


def test_merge_shards_raises_on_different_or_missing_label_order(tmp_path):
    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import BaseConverter

    def _make_shard(sdir: Path, target_list: list[str], label_names_override):
        sdir.mkdir(parents=True, exist_ok=True)
        path = str(sdir / "shard.lmdb")
        env = lmdb.open(path, subdir=False, map_size=10 * 1024 * 1024)
        with env.begin(write=True) as txn:
            txn.put(b"0", pickle.dumps({"molecule_graph": b"dummy"}, protocol=-1))
            txn.put(b"length", pickle.dumps(1, protocol=-1))
            txn.put(b"feature_names", pickle.dumps({"atom": ["x"]}, protocol=-1))
            txn.put(b"feature_size", pickle.dumps({"atom": 1}, protocol=-1))
            txn.put(b"target_dict", pickle.dumps({"atom": target_list}, protocol=-1))
            txn.put(b"element_set", pickle.dumps(["H"], protocol=-1))
            if label_names_override is not None:
                txn.put(
                    b"extra_dataset_info",
                    pickle.dumps({"label_names": {"atom": label_names_override}}, protocol=-1),
                )
        env.sync()
        env.close()
        return str(sdir)

    # Case 1: Matching target_dict header (simulating legacy stamp), different label_names order
    s0 = _make_shard(tmp_path / "diff_s0", ["a", "b"], ["a", "b"])
    s1 = _make_shard(tmp_path / "diff_s1", ["a", "b"], ["b", "a"])
    merged_diff = tmp_path / "merged_diff"
    with pytest.raises(ValueError, match="Label column order mismatch"):
        BaseConverter.merge_shards([s0, s1], str(merged_diff), skip_scaling=True)
    assert not (merged_diff / "merged.lmdb").exists()

    # Case 2: Multi-target shard missing extra_dataset_info["label_names"]
    m0 = _make_shard(tmp_path / "miss_s0", ["a", "b"], ["a", "b"])
    m1 = _make_shard(tmp_path / "miss_s1", ["a", "b"], None)
    merged_miss = tmp_path / "merged_miss"
    with pytest.raises(ValueError, match="stamp-label-order"):
        BaseConverter.merge_shards([m0, m1], str(merged_miss), skip_scaling=True)
    assert not (merged_miss / "merged.lmdb").exists()


def test_build_phase_raises_on_finished_shard_with_wrong_label_order(tmp_path):
    from qtaim_gen.source.scripts.helpers.multi_vertical_merge import build_phase
    from qtaim_gen.source.utils.multi_vertical import (
        MultiVerticalPipelineConfig,
        SplitPlan,
        VerticalConfig,
    )

    out_dir = tmp_path / "mv_out"
    train_dir = out_dir / "va" / "train"
    train_dir.mkdir(parents=True)
    shard_path = str(train_dir / "shard_0.lmdb")

    # Pre-populate a "complete" shard built with ["charge_mbis", "charge_hirshfeld"]
    env = lmdb.open(shard_path, subdir=False, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(b"0", pickle.dumps({"molecule_graph": b"dummy"}, protocol=-1))
        txn.put(b"length", pickle.dumps(1, protocol=-1))
        txn.put(
            b"target_dict",
            pickle.dumps({"atom": ["charge_mbis", "charge_hirshfeld"]}, protocol=-1),
        )
        txn.put(
            b"extra_dataset_info",
            pickle.dumps(
                {"label_names": {"atom": ["charge_mbis", "charge_hirshfeld"]}},
                protocol=-1,
            ),
        )
    env.sync()
    env.close()

    plan = SplitPlan(
        assignment={"va": {"train": ["k0"], "val": [], "test": []}},
        global_element_set=["H"],
        converter_configs={
            "va": {
                "keys_target": {
                    "atom": ["charge_hirshfeld", "charge_mbis"],
                    "bond": [],
                    "global": [],
                }
            }
        },
        summary={},
    )
    config = MultiVerticalPipelineConfig(
        output_dir=str(out_dir),
        verticals=(VerticalConfig(name="va", converter_config="unused"),),
        split_config=SplitConfig(method="random", ratios=(0.8, 0.1, 0.1)),
        n_shards_per_split=1,
        build_max_workers=1,
    )

    with pytest.raises(ValueError, match="label column order mismatch"):
        build_phase(plan, config)
    assert os.path.exists(shard_path)


@requires_fixtures
def test_label_order_survives_split_merge_and_scaling(tmp_path):
    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import GeneralConverter
    from qtaim_gen.source.utils.scaling import apply_scalers_to_lmdb_inplace, fit_scalers_on_lmdbs

    targets = ["charge_hirshfeld", "charge_mbis"]

    # 1. Sharded build + merge_shards + scaling
    shard_dirs = []
    for idx in range(2):
        sdir = tmp_path / f"shard_{idx}"
        cfg = _charge_converter_cfg(
            str(sdir),
            targets,
            shard_index=idx,
            total_shards=2,
            save_unfinalized_scaler=True,
        )
        GeneralConverter(cfg).process()
        shard_dirs.append(str(sdir))

    merged_dir = tmp_path / "merged"
    merged_path = GeneralConverter.merge_shards(
        shard_dirs=shard_dirs,
        output_dir=str(merged_dir),
        output_name="merged.lmdb",
        skip_scaling=False,
    )
    assert validate_lmdb_label_order(merged_path, {"atom": targets}) == {"atom": targets}

    # 2. partition_lmdb_into_splits + apply_scalers_to_lmdb_inplace
    unscaled_dir = tmp_path / "unscaled"
    unscaled_conv = GeneralConverter(_charge_converter_cfg(str(unscaled_dir), targets))
    unscaled_conv.process()

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    split_paths = partition_lmdb_into_splits(
        src_path=unscaled_conv.file,
        out_dir=str(split_dir),
        base_name="g",
        config=SplitConfig(method="random", ratios=(0.5, 0.25, 0.25), seed=42),
    )
    assert set(split_paths.keys()) == {"train", "val", "test"}

    feat_s, lbl_s = fit_scalers_on_lmdbs([split_paths["train"]], set())
    for sp_path in split_paths.values():
        apply_scalers_to_lmdb_inplace(sp_path, feat_s, lbl_s, set())
        assert validate_lmdb_label_order(sp_path, {"atom": targets}) == {"atom": targets}
