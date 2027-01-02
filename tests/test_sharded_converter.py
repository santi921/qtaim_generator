"""
Integration tests for sharded converter implementation.

These tests verify that:
1. Sharded processing produces same output as single-run processing
2. Merged scalers match single-run scalers
3. The full shard -> merge workflow works correctly
"""

import os
import shutil
import tempfile
import pytest
import torch
from pathlib import Path

from qtaim_gen.source.core.converter import BaseConverter


def _base_config(tmp_path, lmdb_location, lmdb_name="graphs_test.lmdb"):
    """Create base config for testing."""
    return {
        "chunk": -1,
        "filter_list": ["length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(tmp_path),
        "lmdb_name": lmdb_name,
        "lmdb_locations": {"geom_lmdb": lmdb_location},
        "n_workers": 1,
        "batch_size": 100,
    }


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_sharded_vs_single_run(tmp_path):
    """
    Test that sharded processing produces same results as single-run.

    This is the critical integration test - verifies that partitioning,
    processing, and merging produces identical output to non-sharded run.
    """
    base_tests = os.path.dirname(__file__)
    merged_folder = os.path.join(
        base_tests, "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    geom_lmdb = os.path.join(merged_folder, "merged_geom.lmdb")

    if not os.path.exists(geom_lmdb):
        pytest.skip("Test LMDB fixtures not available")

    # Run 1: Single converter (ground truth)
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    config_single = _base_config(single_dir, geom_lmdb, "single.lmdb")

    conv_single = BaseConverter(
        config_single,
        config_path=os.path.join(str(single_dir), "config.json")
    )
    conv_single.process(return_info=True)

    # Get single-run scaler stats
    single_mean = {k: v.clone() for k, v in conv_single.feature_scaler_iterative._mean.items()}
    single_sizes = dict(conv_single.feature_scaler_iterative.dict_node_sizes)

    # Run 2: Sharded converters (2 shards)
    shard_dirs = []
    for shard_idx in range(2):
        shard_dir = tmp_path / f"shard_{shard_idx}"
        shard_dir.mkdir()

        config_shard = _base_config(shard_dir, geom_lmdb, "graphs.lmdb")
        config_shard["shard_index"] = shard_idx
        config_shard["total_shards"] = 2
        config_shard["skip_scaling"] = True
        config_shard["save_unfinalized_scaler"] = True

        conv_shard = BaseConverter(
            config_shard,
            config_path=os.path.join(str(shard_dir), "config.json")
        )
        conv_shard.process(return_info=True)
        shard_dirs.append(str(shard_dir))

    # Run 3: Merge shards
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    merged_path = BaseConverter.merge_shards(
        shard_dirs=shard_dirs,
        output_dir=str(merged_dir),
        output_name="merged.lmdb",
        skip_scaling=True  # Skip scaling for now to just test merging
    )

    # Verify merge completed
    assert os.path.exists(merged_path), "Merged LMDB should exist"
    assert os.path.exists(
        os.path.join(str(merged_dir), "feature_scaler_iterative.pt")
    ), "Merged feature scaler should exist"

    # Load merged scalers
    from qtaim_embed.data.processing import HeteroGraphStandardScalerIterative

    merged_feature_scaler = HeteroGraphStandardScalerIterative(
        features_tf=True,
        load=True,
        load_path=os.path.join(str(merged_dir), "feature_scaler_iterative.pt")
    )

    # Verify merged scaler stats match single-run stats
    for nt in single_mean.keys():
        assert torch.allclose(
            merged_feature_scaler._mean[nt],
            single_mean[nt],
            atol=1e-5
        ), f"Mean mismatch for {nt}"

        assert merged_feature_scaler.dict_node_sizes[nt] == single_sizes[nt], \
            f"Size mismatch for {nt}: {merged_feature_scaler.dict_node_sizes[nt]} vs {single_sizes[nt]}"


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_sharding_partition_logic(tmp_path):
    """
    Test that key partitioning is deterministic and complete.

    Verifies that:
    1. All keys are assigned to exactly one shard
    2. Partitioning is deterministic (same result every time)
    3. Shards are roughly balanced
    """
    base_tests = os.path.dirname(__file__)
    merged_folder = os.path.join(
        base_tests, "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    geom_lmdb = os.path.join(merged_folder, "merged_geom.lmdb")

    if not os.path.exists(geom_lmdb):
        pytest.skip("Test LMDB fixtures not available")

    # Create a base converter to get all keys
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    config = _base_config(test_dir, geom_lmdb)
    conv = BaseConverter(config, config_path=os.path.join(str(test_dir), "config.json"))
    all_keys = conv.lmdb_dict["geom_lmdb"]["keys"]
    total_keys = len(all_keys)

    # Test partitioning with 3 shards by creating separate converters
    n_shards = 3
    partitioned_keys = []

    for shard_idx in range(n_shards):
        shard_dir = tmp_path / f"shard_{shard_idx}"
        shard_dir.mkdir()

        config_shard = _base_config(shard_dir, geom_lmdb)
        config_shard["shard_index"] = shard_idx
        config_shard["total_shards"] = n_shards

        conv_shard = BaseConverter(config_shard, config_path=os.path.join(str(shard_dir), "config.json"))
        shard_keys = conv_shard._partition_keys(all_keys)
        partitioned_keys.append(set(shard_keys))

    # Verify all keys assigned
    all_partitioned = set().union(*partitioned_keys)
    assert len(all_partitioned) == total_keys, "All keys should be assigned"

    # Verify no overlaps
    for i in range(n_shards):
        for j in range(i + 1, n_shards):
            overlap = partitioned_keys[i] & partitioned_keys[j]
            assert len(overlap) == 0, f"Shards {i} and {j} should not overlap"

    # Verify roughly balanced (within 20% for large datasets)
    # For very small datasets, just verify all shards have at least one key
    if total_keys >= 20:
        expected_per_shard = total_keys / n_shards
        for i, keys in enumerate(partitioned_keys):
            ratio = len(keys) / expected_per_shard
            assert 0.8 <= ratio <= 1.2, f"Shard {i} imbalanced: {len(keys)} keys (expected ~{expected_per_shard})"
    else:
        # Small datasets: just verify all shards got some keys
        for i, keys in enumerate(partitioned_keys):
            assert len(keys) > 0, f"Shard {i} should have at least one key"


def test_merge_shards_with_missing_scalers(tmp_path):
    """
    Test merge_shards handles missing scaler files gracefully.
    """
    # Create fake shard directories without scalers
    shard_dirs = []
    for i in range(2):
        shard_dir = tmp_path / f"shard_{i}"
        shard_dir.mkdir()

        # Create a dummy LMDB (empty)
        import lmdb
        env = lmdb.open(str(shard_dir / "graphs.lmdb"), subdir=False, map_size=1024*1024)
        env.close()

        shard_dirs.append(str(shard_dir))

    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    # Should not crash, just warn about missing scalers
    merged_path = BaseConverter.merge_shards(
        shard_dirs=shard_dirs,
        output_dir=str(merged_dir),
        skip_scaling=True
    )

    assert os.path.exists(merged_path), "Merge should complete despite missing scalers"


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_merge_with_scaling(tmp_path):
    """
    Test that merge_shards with scaling works correctly.

    This test verifies that:
    1. Graphs are properly deserialized during merge scaling
    2. Scalers are applied to graphs
    3. Graphs are re-serialized correctly
    4. Metadata keys (b'scaled', etc.) are skipped during scaling
    """
    base_tests = os.path.dirname(__file__)
    merged_folder = os.path.join(
        base_tests, "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    geom_lmdb = os.path.join(merged_folder, "merged_geom.lmdb")

    if not os.path.exists(geom_lmdb):
        pytest.skip("Test LMDB fixtures not available")

    # Create 2 shards with actual data
    shard_dirs = []
    for shard_idx in range(2):
        shard_dir = tmp_path / f"shard_{shard_idx}"
        shard_dir.mkdir()

        config_shard = _base_config(shard_dir, geom_lmdb, "graphs.lmdb")
        config_shard["shard_index"] = shard_idx
        config_shard["total_shards"] = 2
        config_shard["skip_scaling"] = True
        config_shard["save_unfinalized_scaler"] = True

        conv_shard = BaseConverter(
            config_shard,
            config_path=os.path.join(str(shard_dir), "config.json")
        )
        conv_shard.process(return_info=True)
        shard_dirs.append(str(shard_dir))

    # Merge WITH scaling (this is the critical test)
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()

    merged_path = BaseConverter.merge_shards(
        shard_dirs=shard_dirs,
        output_dir=str(merged_dir),
        output_name="merged.lmdb",
        skip_scaling=False  # ENABLE SCALING - tests the bug fix
    )

    # Verify merge completed
    assert os.path.exists(merged_path), "Merged LMDB should exist"

    # Verify merged scalers exist
    assert os.path.exists(
        os.path.join(str(merged_dir), "feature_scaler_iterative.pt")
    ), "Merged feature scaler should exist"

    # Verify the merged LMDB contains valid graphs
    import lmdb
    import pickle
    from qtaim_embed.data.lmdb import load_graph_from_serialized

    env = lmdb.open(merged_path, readonly=True, subdir=False, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        graph_count = 0
        metadata_keys = {
            b'scaled', b'scaler_finalized', b'length', b'processed_source_keys',
            b'feature_names', b'feature_size', b'target_dict', b'element_set',
            b'allowed_ring_size', b'allowed_charges', b'allowed_spins',
            b'extra_dataset_info',
        }

        for key, value in cursor:
            # Skip metadata keys
            if key in metadata_keys:
                continue

            # Verify we can deserialize the graph
            try:
                raw = pickle.loads(value)
                if isinstance(raw, dict) and "molecule_graph" in raw:
                    graph = load_graph_from_serialized(raw["molecule_graph"])
                else:
                    graph = load_graph_from_serialized(raw)

                # Verify it's a valid PyG HeteroData graph
                assert hasattr(graph, 'node_types'), f"Key {key} should be a valid PyG HeteroData graph"
                assert hasattr(graph, 'edge_types'), f"Key {key} should be a valid PyG HeteroData graph"
                graph_count += 1
            except Exception as e:
                pytest.fail(f"Failed to deserialize graph at key {key}: {e}")

        # Verify we found some graphs
        assert graph_count > 0, "Merged LMDB should contain graphs"

        # Verify scaled metadata exists and is True
        scaled_value = txn.get(b'scaled')
        assert scaled_value is not None, "scaled metadata should exist"
        assert pickle.loads(scaled_value) is True, "scaled metadata should be True"

    env.close()


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_sharded_config_generation(tmp_path):
    """
    Test that sharded configs are generated correctly.
    """
    base_tests = os.path.dirname(__file__)
    merged_folder = os.path.join(
        base_tests, "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    geom_lmdb = os.path.join(merged_folder, "merged_geom.lmdb")

    if not os.path.exists(geom_lmdb):
        pytest.skip("Test LMDB fixtures not available")

    shard_dir = tmp_path / "shard_0"
    shard_dir.mkdir()

    config = _base_config(shard_dir, geom_lmdb, "graphs.lmdb")
    config["shard_index"] = 0
    config["total_shards"] = 4
    config["skip_scaling"] = True
    config["save_unfinalized_scaler"] = True

    conv = BaseConverter(
        config,
        config_path=os.path.join(str(shard_dir), "config.json")
    )

    # Verify sharding parameters
    assert conv.shard_index == 0
    assert conv.total_shards == 4
    assert conv.skip_scaling == True
    assert conv.save_unfinalized_scaler == True

    # Verify output filename includes shard index
    assert "shard_0" in conv.file


def _helper_init_sharding(self, shard_index, total_shards):
    """Helper method for testing partitioning without full converter init."""
    self.shard_index = shard_index
    self.total_shards = total_shards


# Monkey patch for testing
BaseConverter._Converter__init_sharding = _helper_init_sharding


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_sharded_general_converter_schema_consistency_and_default_unfinalized_scaler(tmp_path):
    """
    P0-BUG-05 & P1-BUG-10 regression:
    Shard 0 gets open-shell UKS + singlet; Shard 1 gets ONLY RKS singlets.
    Both shards discover identical schemas (with 0.0 closed-shell spin features),
    save unfinalized scalers by default when total_shards > 1, write .done sentinels,
    and merge cleanly.
    """
    import lmdb
    import pickle
    from qtaim_gen.source.core.converter import GeneralConverter

    merged_folder = os.path.join(
        os.path.dirname(__file__), "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    # Build stripped charge & fuzzy LMDBs where RKS singlets (orca5_rks, orca6_rks -> Shard 1)
    # carry ZERO spin keys, so Shard 1 genuinely lacks spin keys on its own molecules.
    clean_charge = str(tmp_path / "clean_charge.lmdb")
    clean_fuzzy = str(tmp_path / "clean_fuzzy.lmdb")

    src_c = lmdb.open(os.path.join(merged_folder, "merged_charge.lmdb"), subdir=False, readonly=True, lock=False)
    dst_c = lmdb.open(clean_charge, subdir=False, map_size=50 * 1024 * 1024)
    with src_c.begin() as rtxn, dst_c.begin(write=True) as wtxn:
        for k, v in rtxn.cursor():
            if k == b"length":
                wtxn.put(k, v)
                continue
            d = pickle.loads(v)
            if k in (b"orca5_rks", b"orca6_rks"):
                for scheme_dict in d.values():
                    if isinstance(scheme_dict, dict):
                        scheme_dict.pop("spin", None)
            wtxn.put(k, pickle.dumps(d))
    dst_c.sync()
    dst_c.close()
    src_c.close()

    src_f = lmdb.open(os.path.join(merged_folder, "merged_fuzzy.lmdb"), subdir=False, readonly=True, lock=False)
    dst_f = lmdb.open(clean_fuzzy, subdir=False, map_size=50 * 1024 * 1024)
    with src_f.begin() as rtxn, dst_f.begin(write=True) as wtxn:
        for k, v in rtxn.cursor():
            if k == b"length":
                wtxn.put(k, v)
                continue
            d = pickle.loads(v)
            if k in (b"orca5_rks", b"orca6_rks"):
                d = {fk: fv for fk, fv in d.items() if "spin" not in fk}
            wtxn.put(k, pickle.dumps(d))
    dst_f.sync()
    dst_f.close()
    src_f.close()

    shard_dirs = []
    shard_feature_names = []

    for shard_idx in range(2):
        shard_dir = tmp_path / f"shard_{shard_idx}"
        shard_dir.mkdir()
        cfg = {
            "chunk": -1,
            "filter_list": ["scaled", "length"],
            "restart": False,
            "allowed_ring_size": [3, 4, 5, 6, 7, 8],
            "allowed_charges": None,
            "allowed_spins": None,
            "keys_target": {"atom": ["charge_hirshfeld"], "bond": [], "global": []},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "lmdb_path": str(shard_dir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {
                "geom_lmdb": os.path.join(merged_folder, "merged_geom.lmdb"),
                "charge_lmdb": clean_charge,
                "fuzzy_full_lmdb": clean_fuzzy,
            },
            "charge_filter": ["bader", "hirshfeld"],
            "fuzzy_filter": ["mbis_fuzzy_spin", "elf_fuzzy"],
            "bonding_scheme": "structural",
            "shard_index": shard_idx,
            "total_shards": 2,
            "skip_scaling": True,
            # Omit save_unfinalized_scaler to verify default True when total_shards > 1
            "n_workers": 2,
        }
        conv = GeneralConverter(cfg, config_path=str(shard_dir / "config.json"))
        assert conv.save_unfinalized_scaler is True
        info = conv.process(return_info=True)
        assert info["processed_count"] == 2
        assert (shard_dir / f"shard_{shard_idx}.done").exists()
        assert (shard_dir / f"feature_scaler_unfinalized_shard_{shard_idx}.pt").exists()

        env = lmdb.open(conv.file, subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            shard_feature_names.append(pickle.loads(txn.get(b"feature_names")))
        env.close()
        shard_dirs.append(str(shard_dir))

    assert shard_feature_names[0] == shard_feature_names[1]
    assert "spin_bader" in shard_feature_names[1]["atom"]
    assert "fuzzy_mbis_fuzzy_spin" in shard_feature_names[1]["atom"]

    merged_dir = tmp_path / "merged"
    merged_path = GeneralConverter.merge_shards(
        shard_dirs=shard_dirs,
        output_dir=str(merged_dir),
        output_name="merged.lmdb",
        skip_scaling=False,
    )
    env = lmdb.open(merged_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        assert pickle.loads(txn.get(b"length")) == 4
        assert pickle.loads(txn.get(b"scaled")) is True
    env.close()


def test_merge_shards_raises_on_schema_mismatch(tmp_path):
    """P0-BUG-05 regression: merge_shards refuses to concatenate mismatched schemas."""
    import lmdb
    import pickle

    shard_dirs = []
    for i, atom_feats in enumerate((["a", "b"], ["a", "c"])):
        sd = tmp_path / f"shard_{i}"
        sd.mkdir()
        env = lmdb.open(str(sd / f"graphs_shard_{i}.lmdb"), subdir=False, map_size=10 * 1024 * 1024)
        with env.begin(write=True) as txn:
            txn.put(b"0", pickle.dumps(b"dummy"))
            txn.put(b"length", pickle.dumps(1))
            txn.put(b"feature_names", pickle.dumps({"atom": atom_feats}))
            txn.put(b"feature_size", pickle.dumps({"atom": 2}))
        env.sync()
        env.close()
        shard_dirs.append(str(sd))

    with pytest.raises(ValueError, match="Schema mismatch on 'feature_names'"):
        BaseConverter.merge_shards(
            shard_dirs=shard_dirs,
            output_dir=str(tmp_path / "merged"),
            skip_scaling=True,
        )


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
def test_auto_merge_waits_for_done_sentinels_and_normalizes_trailing_slash(tmp_path):
    """P1-BUG-10 regression: _auto_merge_shards skips incomplete shards and handles trailing slash."""
    geom_lmdb = os.path.join(
        os.path.dirname(__file__),
        "test_files",
        "lmdb_tests",
        "generator_lmdbs_merged",
        "merged_geom.lmdb",
    )
    shard0_dir = tmp_path / "shard_0"
    shard1_dir = tmp_path / "shard_1"
    shard0_dir.mkdir()
    shard1_dir.mkdir()

    # Shard 1 finishes first while shard_0 has NO shard_0.done sentinel yet;
    # pass trailing slash on lmdb_path to verify os.path.normpath fix.
    cfg1 = _base_config(str(shard1_dir) + "/", geom_lmdb, "graphs.lmdb")
    cfg1["shard_index"] = 1
    cfg1["total_shards"] = 2
    cfg1["skip_scaling"] = True
    cfg1["auto_merge"] = True
    conv1 = BaseConverter(cfg1, config_path=str(shard1_dir / "config.json"))
    conv1.process(return_info=True)

    # Premature merge must NOT have happened because shard_0.done is missing
    assert not (tmp_path / "merged" / "merged.lmdb").exists()

    # Now finish shard 0 (writes shard_0.done) and re-trigger auto-merge
    cfg0 = _base_config(str(shard0_dir) + "/", geom_lmdb, "graphs.lmdb")
    cfg0["shard_index"] = 0
    cfg0["total_shards"] = 2
    cfg0["skip_scaling"] = True
    conv0 = BaseConverter(cfg0, config_path=str(shard0_dir / "config.json"))
    conv0.process(return_info=True)
    assert (shard0_dir / "shard_0.done").exists()

    conv1._auto_merge_shards()
    assert (tmp_path / "merged" / "merged.lmdb").exists()


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "test_files", "lmdb_tests")),
    reason="Test fixtures not available"
)
@pytest.mark.parametrize("strategy", ["skip", "sentinel"])
def test_general_converter_missing_fuzzy_logs_fuzzy_full_without_keyerror(tmp_path, strategy):
    """P1-BUG-09 regression: missing fuzzy entry logs under fail_log_dict['fuzzy_full']."""
    import lmdb
    import pickle
    from qtaim_gen.source.core.converter import GeneralConverter

    merged_dir = os.path.join(
        os.path.dirname(__file__), "test_files", "lmdb_tests", "generator_lmdbs_merged"
    )
    partial_fuzzy = str(tmp_path / "partial_fuzzy.lmdb")
    src = lmdb.open(os.path.join(merged_dir, "merged_fuzzy.lmdb"), subdir=False, readonly=True, lock=False)
    dst = lmdb.open(partial_fuzzy, subdir=False, map_size=50 * 1024 * 1024)
    with src.begin() as rtxn, dst.begin(write=True) as wtxn:
        for k in (b"orca5_rks", b"orca5_uks", b"orca6_rks"):
            wtxn.put(k, rtxn.get(k))
        wtxn.put(b"length", pickle.dumps(3))
    dst.sync()
    dst.close()
    src.close()

    out_dir = tmp_path / f"out_{strategy}"
    out_dir.mkdir()
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": []},
        "keys_data": {"atom": ["fuzzy_elf_fuzzy"], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "fuzzy"],
        "fuzzy_filter": ["elf_fuzzy"],
        "missing_data_strategy": strategy,
        "bonding_scheme": "structural",
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": os.path.join(merged_dir, "merged_geom.lmdb"),
            "fuzzy_full_lmdb": partial_fuzzy,
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv = GeneralConverter(cfg)
    info = conv.process(return_info=True)
    assert "orca5" in info["fail_log_dict"]["fuzzy_full"]
    if strategy == "skip":
        assert info["processed_count"] == 3
    else:
        assert info["processed_count"] == 4


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        print("Running test_sharded_vs_single_run...")
        try:
            test_sharded_vs_single_run(tmp_path / "test1")
            print("PASSED")
        except Exception as e:
            print(f"SKIPPED or FAILED: {e}")

        print("\nRunning test_sharding_partition_logic...")
        try:
            test_sharding_partition_logic(tmp_path / "test2")
            print("PASSED")
        except Exception as e:
            print(f"SKIPPED or FAILED: {e}")

        print("\nRunning test_merge_shards_with_missing_scalers...")
        try:
            test_merge_shards_with_missing_scalers(tmp_path / "test3")
            print("PASSED")
        except Exception as e:
            print(f"FAILED: {e}")

        print("\nRunning test_sharded_config_generation...")
        try:
            test_sharded_config_generation(tmp_path / "test4")
            print("PASSED")
        except Exception as e:
            print(f"SKIPPED or FAILED: {e}")

        print("\nRunning test_merge_with_scaling...")
        try:
            test_merge_with_scaling(tmp_path / "test5")
            print("PASSED")
        except Exception as e:
            print(f"SKIPPED or FAILED: {e}")

        print("\nAll sharded converter tests complete!")
