import os
import copy
import pickle
import lmdb
import pytest

pytest.importorskip("qtaim_embed")
torch = pytest.importorskip("torch")

from qtaim_embed.data.lmdb import load_graph_from_serialized
from qtaim_gen.source.core.converter import BaseConverter, GeneralConverter, ASELMDBConverter


def _merged_geom_path():
    return os.path.join(
        os.path.dirname(__file__),
        "test_files",
        "lmdb_tests",
        "generator_lmdbs_merged",
        "merged_geom.lmdb",
    )


def test_restart_existing_keys_and_scaled_flag(tmp_path):
    merged_geom = _merged_geom_path()

    config = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(tmp_path / "out_restart"),
        "lmdb_name": "graphs_restart.lmdb",
        "lmdb_locations": {"geom_lmdb": merged_geom},
    }

    config_path = os.path.join(config["lmdb_path"], "config.json")
    conv1 = BaseConverter(config, config_path=config_path)

    info1 = conv1.process(return_info=True)
    assert info1["processed_count"] > 0

    info_scale = conv1.scale_graph_lmdb(return_info=True)
    assert info_scale is not None and info_scale.get("scaled_count", 0) > 0

    # create restart config and new converter
    config2 = copy.deepcopy(config)
    config2["restart"] = True
    conv2 = BaseConverter(config2, config_path=config_path)

    # existing_keys should be present and scaled flag should be True
    assert hasattr(conv2, "existing_keys")
    assert len(conv2.existing_keys) == info1["processed_count"]
    assert getattr(conv2, "scaled", False) is True

    # processing again should skip existing keys and keep scaled=True on disk
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 0
    assert info2["total_count"] == info1["processed_count"]

    env = lmdb.open(conv2.file, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        assert pickle.loads(txn.get(b"scaled")) is True
        assert pickle.loads(txn.get(b"length")) == info1["processed_count"]
    env.close()

    # scaling should detect already-scaled and skip (return None)
    info_scale2 = conv2.scale_graph_lmdb(return_info=True)
    assert info_scale2 is None


def test_restart_appends_new_keys_without_overwriting_and_replays_scaler(tmp_path):
    """P0-BUG-02 regression: restart appends at existing_graph_count and replays scaler."""
    merged_geom = _merged_geom_path()

    # Ground-truth single-shot 4-key run
    ref_cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(tmp_path / "ref_full"),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {"geom_lmdb": merged_geom},
        "n_workers": 1,
    }
    conv_ref = BaseConverter(ref_cfg)
    conv_ref.process()

    # Run 1: convert only 2 of the 4 keys, unscaled
    inc_dir = tmp_path / "incremental"
    cfg1 = copy.deepcopy(ref_cfg)
    cfg1["lmdb_path"] = str(inc_dir)
    cfg1["include_keys"] = ["orca5", "orca5_rks"]
    cfg1["skip_scaling"] = True
    conv1 = BaseConverter(cfg1)
    info1 = conv1.process(return_info=True)
    assert info1["processed_count"] == 2
    assert info1["total_count"] == 2

    # Run 2: restart=True on all 4 keys -> appends remaining 2 keys at indices 2..3
    cfg2 = copy.deepcopy(ref_cfg)
    cfg2["lmdb_path"] = str(inc_dir)
    cfg2["restart"] = True
    conv2 = BaseConverter(cfg2)
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 2
    assert info2["total_count"] == 4

    # Scaler replayed existing 2 graphs + new 2 graphs -> matches 4-key reference
    for nt in conv_ref.feature_scaler_iterative._mean:
        assert torch.allclose(
            conv2.feature_scaler_iterative._mean[nt],
            conv_ref.feature_scaler_iterative._mean[nt],
            atol=1e-5,
        )
        assert torch.allclose(
            conv2.feature_scaler_iterative._std[nt],
            conv_ref.feature_scaler_iterative._std[nt],
            atol=1e-5,
        )

    scale_info = conv2.scale_graph_lmdb(return_info=True)
    assert scale_info["scaled_count"] == 4

    # Verify all 4 distinct molecules are stored at keys "0".."3"
    env = lmdb.open(conv2.file, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        assert pickle.loads(txn.get(b"length")) == 4
        assert pickle.loads(txn.get(b"scaled")) is True
        psk = pickle.loads(txn.get(b"processed_source_keys"))
        assert psk == {"orca5", "orca5_rks", "orca5_uks", "orca6_rks"}

        mol_names = set()
        for idx in range(4):
            raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
            g = load_graph_from_serialized(raw["molecule_graph"])
            mol_names.add(g.mol_name)
        assert mol_names == {"orca5", "orca5_rks", "orca5_uks", "orca6_rks"}
    env.close()


def test_restart_refuses_appending_to_already_scaled_lmdb(tmp_path):
    """P0-BUG-02 regression: appending unscaled keys onto a scaled LMDB raises RuntimeError."""
    merged_geom = _merged_geom_path()
    out_dir = tmp_path / "scaled_append"

    cfg1 = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {"geom_lmdb": merged_geom},
        "include_keys": ["orca5", "orca5_rks"],
        "n_workers": 1,
    }
    conv1 = BaseConverter(cfg1)
    conv1.process()
    conv1.scale_graph_lmdb()

    cfg2 = copy.deepcopy(cfg1)
    cfg2.pop("include_keys")
    cfg2["restart"] = True
    conv2 = BaseConverter(cfg2)
    with pytest.raises(RuntimeError, match="already-scaled LMDB"):
        conv2.process()


def test_ase_lmdb_converter_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        ASELMDBConverter({})


def test_restart_idempotent_after_skipped_keys_and_resume_to_scale(tmp_path):
    """Regression: skipped keys under missing_data_strategy='skip' do not break restart or scaling."""
    merged_dir = os.path.dirname(_merged_geom_path())
    partial_charge = str(tmp_path / "partial_charge.lmdb")
    src = lmdb.open(
        os.path.join(merged_dir, "merged_charge.lmdb"), subdir=False, readonly=True, lock=False
    )
    dst = lmdb.open(partial_charge, subdir=False, map_size=50 * 1024 * 1024)
    with src.begin() as rtxn, dst.begin(write=True) as wtxn:
        for k in (b"orca5_rks", b"orca5_uks", b"orca6_rks"):
            wtxn.put(k, rtxn.get(k))
        wtxn.put(b"length", pickle.dumps(3))
    dst.sync()
    dst.close()
    src.close()

    out_dir = tmp_path / "out_skip_restart"
    cfg1 = {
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
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": _merged_geom_path(),
            "charge_lmdb": partial_charge,
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv1 = GeneralConverter(cfg1)
    info1 = conv1.process(return_info=True)
    assert info1["processed_count"] == 3
    assert info1["fail_log_dict"]["charge"] == ["orca5"]

    # Run 2: resume unscaled LMDB -> 0 pending keys, replays 3 graphs into scalers, scales cleanly
    cfg2 = copy.deepcopy(cfg1)
    cfg2["restart"] = True
    cfg2["skip_scaling"] = False
    conv2 = GeneralConverter(cfg2)
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 0
    assert info2["total_count"] == 3
    scale_info = conv2.scale_graph_lmdb(return_info=True)
    assert scale_info["scaled_count"] == 3

    # Run 3: idempotent restart on scaled LMDB with previously skipped 'orca5' must not raise
    cfg3 = copy.deepcopy(cfg2)
    conv3 = GeneralConverter(cfg3)
    info3 = conv3.process(return_info=True)
    assert info3["processed_count"] == 0
    assert conv3.scale_graph_lmdb(return_info=True) is None
