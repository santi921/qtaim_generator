import os
import pickle
from glob import glob

import lmdb
import torch
from qtaim_embed.data.lmdb import load_graph_from_serialized
from qtaim_gen.source.core.converter import BaseConverter, GeneralConverter
from qtaim_gen.source.utils.lmdbs import (
    gather_structure_info,
    parse_charge_data,
    parse_fuzzy_data,
)


def test_folder_indexing_maps_to_correct_env(tmp_path):
    base_tests = os.path.dirname(__file__)
    input_folder = os.path.join(
        base_tests, "test_files", "lmdb_tests", "generator_lmdbs"
    )

    config = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(tmp_path / "out_index_test"),
        "lmdb_name": "graphs_index.lmdb",
        "lmdb_locations": {"geom_lmdb": input_folder},
    }

    config_path = os.path.join(config["lmdb_path"], "config.json")
    conv = BaseConverter(config, config_path=config_path)

    # Read expected records directly from shard files on disk (independent of conv.lmdb_dict)
    disk_records = {}
    pos_records = []
    for shard_path in sorted(glob(os.path.join(input_folder, "*geom*.lmdb"))):
        env = lmdb.open(shard_path, subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            for k, v in txn.cursor():
                if k in (b"length", b"scaled"):
                    continue
                rec = pickle.loads(v)
                disk_records[k] = rec
                pos_records.append((k, rec))
        env.close()

    assert conv.lmdb_dict["geom_lmdb"]["num_samples"] == len(disk_records)

    # Verify both key-based lookup (bytes and str) and legacy positional int lookup
    for idx, (key_bytes, expected) in enumerate(pos_records):
        got_by_int = conv.__getitem__("geom_lmdb", idx)
        got_by_bytes = conv.__getitem__("geom_lmdb", key_bytes)
        got_by_str = conv.__getitem__("geom_lmdb", key_bytes.decode("ascii"))

        for got in (got_by_int, got_by_bytes, got_by_str):
            assert got is not None
            assert expected.get("spin") == got.get("spin")
            assert expected.get("charge") == got.get("charge")
            assert len(expected.get("molecule_graph")) == len(got.get("molecule_graph"))


def _write_subset_lmdb(src_lmdb_path: str, dst_lmdb_path: str, keys: list[str]) -> None:
    src = lmdb.open(src_lmdb_path, subdir=False, readonly=True, lock=False)
    dst = lmdb.open(dst_lmdb_path, subdir=False, map_size=50 * 1024 * 1024)
    with src.begin() as rtxn, dst.begin(write=True) as wtxn:
        for k in keys:
            kb = k.encode("ascii")
            val = rtxn.get(kb)
            assert val is not None
            wtxn.put(kb, val)
        wtxn.put(b"length", pickle.dumps(len(keys), protocol=-1))
    dst.sync()
    dst.close()
    src.close()


def test_folder_of_lmdbs_misaligned_shards_join_by_key(tmp_path):
    """P0-BUG-04 regression: missing key in shard 0 of charge_lmdb does not shift subsequent molecules."""
    merged_dir = os.path.join(
        os.path.dirname(__file__),
        "test_files",
        "lmdb_tests",
        "generator_lmdbs_merged",
    )
    merged_geom = os.path.join(merged_dir, "merged_geom.lmdb")
    merged_charge = os.path.join(merged_dir, "merged_charge.lmdb")

    geom_folder = tmp_path / "geom_shards"
    charge_folder = tmp_path / "charge_shards"
    geom_folder.mkdir()
    charge_folder.mkdir()

    # geom has 2 shards: [orca5, orca5_rks] and [orca5_uks, orca6_rks]
    _write_subset_lmdb(merged_geom, str(geom_folder / "00_geom.lmdb"), ["orca5", "orca5_rks"])
    _write_subset_lmdb(merged_geom, str(geom_folder / "01_geom.lmdb"), ["orca5_uks", "orca6_rks"])

    # charge drops "orca5" from shard 0 -> positional lookup would shift every remaining molecule!
    _write_subset_lmdb(merged_charge, str(charge_folder / "00_charge.lmdb"), ["orca5_rks"])
    _write_subset_lmdb(
        merged_charge, str(charge_folder / "01_charge.lmdb"), ["orca5_uks", "orca6_rks"]
    )

    out_dir = tmp_path / "out_graphs"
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
        "bonding_scheme": "structural",
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(geom_folder),
            "charge_lmdb": str(charge_folder),
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv = GeneralConverter(cfg)
    info = conv.process(return_info=True)

    assert info["processed_count"] == 3
    assert info["fail_log_dict"]["charge"] == ["orca5"]

    # Verify each of the 3 built graphs carries its own exact Hirshfeld charges
    geom_env = lmdb.open(merged_geom, subdir=False, readonly=True, lock=False)
    charge_env = lmdb.open(merged_charge, subdir=False, readonly=True, lock=False)
    out_env = lmdb.open(conv.file, subdir=False, readonly=True, lock=False)
    try:
        seen_mols = set()
        with out_env.begin() as txn:
            for idx in range(3):
                raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
                g = load_graph_from_serialized(raw["molecule_graph"])
                seen_mols.add(g.mol_name)
                kb = g.mol_name.encode("ascii")
                with geom_env.begin() as gtxn, charge_env.begin() as ctxn:
                    _, gfeats = gather_structure_info(pickle.loads(gtxn.get(kb)))
                    expected_charge, _ = parse_charge_data(
                        pickle.loads(ctxn.get(kb)),
                        gfeats["n_atoms"],
                        charge_filter=["hirshfeld"],
                    )
                expected_vec = torch.tensor(
                    [expected_charge[i]["charge_hirshfeld"] for i in range(gfeats["n_atoms"])],
                    dtype=g["atom"].labels.dtype,
                )
                assert torch.allclose(g["atom"].labels[:, 0], expected_vec, atol=1e-5)
        assert seen_mols == {"orca5_rks", "orca5_uks", "orca6_rks"}
    finally:
        geom_env.close()
        charge_env.close()
        out_env.close()


def test_parse_fuzzy_data_does_not_mutate_input_dict():
    """P3-BUG-02 regression: parse_fuzzy_data preserves caller's sum/abs_sum entries."""
    raw_fuzzy = {
        "becke_fuzzy_density": {
            "0": 1.25,
            "1": 0.75,
            "sum": 2.0,
            "abs_sum": 2.0,
        }
    }
    _, global1 = parse_fuzzy_data(raw_fuzzy, n_atoms=2, fuzzy_filter=["becke_fuzzy_density"])
    _, global2 = parse_fuzzy_data(raw_fuzzy, n_atoms=2, fuzzy_filter=["becke_fuzzy_density"])

    assert "sum" in raw_fuzzy["becke_fuzzy_density"]
    assert "abs_sum" in raw_fuzzy["becke_fuzzy_density"]
    assert global1 == global2
    assert global1["fuzzy_becke_fuzzy_density_sum"] == 2.0
    assert global1["fuzzy_becke_fuzzy_density_abs_sum"] == 2.0
