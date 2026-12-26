"""
Test GeneralConverter filter interactions and written graph schemas.

Verifies that:
1. charge_filter, fuzzy_filter, other_filter, and bond_filter filter raw data
2. filter_bond_feats utility works as expected
3. keys_data and keys_target control graph features vs labels in written LMDBs
4. bonding_scheme ("structural", "bonding", "qtaim") controls graph bond counts
5. data_inputs + filters exclude unrequested descriptors from written PyG graphs
"""

import os
import pickle
import shutil
from pathlib import Path

import lmdb
import pytest
import torch
from qtaim_embed.data.lmdb import load_graph_from_serialized

from qtaim_gen.source.core.converter import GeneralConverter
from qtaim_gen.source.utils.lmdbs import (
    parse_charge_data,
    parse_fuzzy_data,
    parse_other_data,
    parse_bond_data,
    parse_qtaim_data,
    filter_bond_feats,
    gather_structure_info,
    json_2_lmdbs,
)


# ============================================================================
# Fixtures and helpers
# ============================================================================


@pytest.fixture(scope="module")
def lmdb_fixture_paths():
    """Return test file paths."""
    base = Path(__file__).parent / "test_files" / "lmdb_tests"
    return {
        "base": base,
        "merged": base / "generator_lmdbs_merged",
        "orca5_uks": base / "orca5_uks",
        "orca5_rks": base / "orca5_rks",
        "orca6_rks": base / "orca6_rks",
        "orca5": base / "orca5",
    }


def _base_config(tmp_path, lmdb_fixture_paths):
    """Create base config for GeneralConverter tests."""
    merged = lmdb_fixture_paths["merged"]
    return {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "lmdb_path": str(tmp_path),
        "lmdb_name": "test_graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(merged / "merged_geom.lmdb"),
            "charge_lmdb": str(merged / "merged_charge.lmdb"),
            "fuzzy_full_lmdb": str(merged / "merged_fuzzy.lmdb"),
            "bonds_lmdb": str(merged / "merged_bond.lmdb"),
            "other_lmdb": str(merged / "merged_other.lmdb"),
            "qtaim_lmdb": str(merged / "merged_qtaim.lmdb"),
        },
        "n_workers": 1,
        "batch_size": 100,
        "skip_scaling": True,
    }


def _read_written_lmdb(lmdb_file: str):
    """Read metadata and PyG HeteroData graphs written by Converter.process()."""
    env = lmdb.open(lmdb_file, subdir=False, readonly=True, lock=False)
    graphs = {}
    try:
        with env.begin() as txn:
            meta = {
                k.decode("ascii"): pickle.loads(txn.get(k))
                for k in (b"length", b"feature_names", b"feature_size", b"target_dict")
                if txn.get(k) is not None
            }
            for idx in range(meta.get("length", 0)):
                raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
                g = load_graph_from_serialized(raw["molecule_graph"])
                graphs[g.mol_name] = g
    finally:
        env.close()
    return meta, graphs


# ============================================================================
# Test charge_filter
# ============================================================================


class TestChargeFilter:
    """Tests for charge_filter behavior."""

    def test_charge_filter_single_type(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis"]
        config["keys_data"]["atom"] = ["charge_mbis"]

        converter = GeneralConverter(config)
        charge_raw = converter.__getitem__("charge_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_charge_data(
            charge_raw, global_feats["n_atoms"], charge_filter=["mbis"]
        )

        for atom_idx, feats in atom_feats.items():
            assert "charge_mbis" in feats, f"Missing charge_mbis for atom {atom_idx}"
            assert "charge_hirshfeld" not in feats
            assert "charge_bader" not in feats

    def test_charge_filter_multiple_types(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis", "hirshfeld"]
        config["keys_data"]["atom"] = ["charge_mbis", "charge_hirshfeld"]

        converter = GeneralConverter(config)
        charge_raw = converter.__getitem__("charge_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_charge_data(
            charge_raw, global_feats["n_atoms"], charge_filter=["mbis", "hirshfeld"]
        )

        for _, feats in atom_feats.items():
            assert "charge_mbis" in feats
            assert "charge_hirshfeld" in feats
            assert "charge_bader" not in feats

    def test_charge_filter_none_includes_all(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)

        converter = GeneralConverter(config)
        charge_raw = converter.__getitem__("charge_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_charge_data(
            charge_raw, global_feats["n_atoms"], charge_filter=None
        )

        all_charge_types = [
            "mbis", "chelpg", "hirshfeld", "bader", "cm5", "becke", "adch", "vdd"
        ]
        first_atom_feats = atom_feats[0]
        for charge_type in all_charge_types:
            assert f"charge_{charge_type}" in first_atom_feats


# ============================================================================
# Test fuzzy_filter
# ============================================================================


class TestFuzzyFilter:
    """Tests for fuzzy_filter behavior."""

    def test_fuzzy_filter_single_type(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["fuzzy_filter"] = ["mbis_fuzzy_density"]

        converter = GeneralConverter(config)
        fuzzy_raw = converter.__getitem__("fuzzy_full_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_fuzzy_data(
            fuzzy_raw, global_feats["n_atoms"], fuzzy_filter=["mbis_fuzzy_density"]
        )

        first_atom = atom_feats[0]
        assert "fuzzy_mbis_fuzzy_density" in first_atom
        assert "fuzzy_elf_fuzzy" not in first_atom
        assert "fuzzy_becke_fuzzy_density" not in first_atom

    def test_fuzzy_filter_multiple_types(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["fuzzy_filter"] = ["mbis_fuzzy_density", "elf_fuzzy"]

        converter = GeneralConverter(config)
        fuzzy_raw = converter.__getitem__("fuzzy_full_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_fuzzy_data(
            fuzzy_raw,
            global_feats["n_atoms"],
            fuzzy_filter=["mbis_fuzzy_density", "elf_fuzzy"],
        )

        first_atom = atom_feats[0]
        assert "fuzzy_mbis_fuzzy_density" in first_atom
        assert "fuzzy_elf_fuzzy" in first_atom
        assert "fuzzy_becke_fuzzy_density" not in first_atom

    def test_fuzzy_filter_none_includes_all(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)

        converter = GeneralConverter(config)
        fuzzy_raw = converter.__getitem__("fuzzy_full_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        atom_feats, _ = parse_fuzzy_data(
            fuzzy_raw, global_feats["n_atoms"], fuzzy_filter=None
        )

        all_fuzzy_types = [
            "mbis_fuzzy_spin",
            "grad_norm_rho_fuzzy",
            "becke_fuzzy_spin",
            "mbis_fuzzy_density",
            "becke_fuzzy_density",
            "laplacian_rho_fuzzy",
            "elf_fuzzy",
        ]
        first_atom = atom_feats[0]
        for fuzzy_type in all_fuzzy_types:
            assert f"fuzzy_{fuzzy_type}" in first_atom

    def test_fuzzy_filter_global_sum_features(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["fuzzy_filter"] = ["mbis_fuzzy_density"]

        converter = GeneralConverter(config)
        fuzzy_raw = converter.__getitem__("fuzzy_full_lmdb", b"orca5_uks")
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5_uks")
        _, global_feats = gather_structure_info(struct_raw)

        _, global_feats_fuzzy = parse_fuzzy_data(
            fuzzy_raw, global_feats["n_atoms"], fuzzy_filter=["mbis_fuzzy_density"]
        )

        assert "fuzzy_mbis_fuzzy_density_sum" in global_feats_fuzzy
        assert "fuzzy_mbis_fuzzy_density_abs_sum" in global_feats_fuzzy
        assert "fuzzy_elf_fuzzy_sum" not in global_feats_fuzzy


# ============================================================================
# Test other_filter
# ============================================================================


class TestOtherFilter:
    """Tests for other_filter behavior."""

    def test_other_filter_single_type(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["other_filter"] = ["mpp_full"]

        converter = GeneralConverter(config)
        other_raw = converter.__getitem__("other_lmdb", b"orca6_rks")

        global_feats = parse_other_data(other_raw, other_filter=["mpp_full"])

        assert "other_mpp_full" in global_feats
        assert "other_sdp_full" not in global_feats
        assert "other_ESP_Volume" not in global_feats

    def test_other_filter_multiple_types(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["other_filter"] = ["mpp_full", "sdp_full", "ESP_Volume"]

        converter = GeneralConverter(config)
        other_raw = converter.__getitem__("other_lmdb", b"orca6_rks")

        global_feats = parse_other_data(
            other_raw, other_filter=["mpp_full", "sdp_full", "ESP_Volume"]
        )

        assert "other_mpp_full" in global_feats
        assert "other_sdp_full" in global_feats
        assert "other_ESP_Volume" in global_feats
        assert "other_ESP_Surface_Density" not in global_feats

    def test_other_filter_none_includes_all(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)

        converter = GeneralConverter(config)
        other_raw = converter.__getitem__("other_lmdb", b"orca6_rks")

        global_feats = parse_other_data(other_raw, other_filter=None)

        assert "other_mpp_full" in global_feats
        assert "other_sdp_full" in global_feats
        assert "other_ESP_Volume" in global_feats
        assert "other_ALIE_Volume" in global_feats


# ============================================================================
# Test bond_filter and filter_bond_feats
# ============================================================================


class TestBondFilter:
    """Tests for bond_filter behavior."""

    def test_bond_filter_single_type(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["bond_filter"] = ["ibsi"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        bond_feats, _ = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi"]
        )

        assert len(bond_feats) > 0
        for bond_key, feats in bond_feats.items():
            assert "ibsi" in feats, f"Missing ibsi for bond {bond_key}"
            assert "fuzzy" not in feats, f"Should not have fuzzy for bond {bond_key}"

    def test_bond_filter_multiple_types(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["bond_filter"] = ["ibsi", "fuzzy"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        bond_feats, _ = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi", "fuzzy"]
        )

        bonds_with_ibsi = sum(1 for feats in bond_feats.values() if "ibsi" in feats)
        bonds_with_fuzzy = sum(1 for feats in bond_feats.values() if "fuzzy" in feats)
        bonds_with_both = sum(
            1 for feats in bond_feats.values() if "ibsi" in feats and "fuzzy" in feats
        )

        assert bonds_with_ibsi == len(bond_feats)
        assert bonds_with_fuzzy == 144
        assert bonds_with_both == 144

        for feats in bond_feats.values():
            for key in feats.keys():
                assert key in ["ibsi", "fuzzy"]

    def test_bond_list_definition_ibsi(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["bond_filter"] = ["ibsi", "fuzzy"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        _, bond_list_ibsi = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi", "fuzzy"]
        )
        _, bond_list_fuzzy = parse_bond_data(
            bond_raw, bond_list_definition="fuzzy", bond_filter=["ibsi", "fuzzy"]
        )

        assert isinstance(bond_list_ibsi, list) and len(bond_list_ibsi) > 0
        assert isinstance(bond_list_fuzzy, list) and len(bond_list_fuzzy) > 0

    def test_bond_cutoff_filters_weak_bonds(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["bond_filter"] = ["ibsi"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        _, bond_list_no_cutoff = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi"], cutoff=None
        )
        _, bond_list_high_cutoff = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi"], cutoff=0.5
        )

        assert len(bond_list_high_cutoff) <= len(bond_list_no_cutoff)


class TestFilterBondFeats:
    """Tests for filter_bond_feats utility function."""

    def test_filter_bond_feats_basic(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        bond_feats_all, bond_list = parse_bond_data(
            bond_raw,
            bond_list_definition="ibsi",
            bond_filter=["ibsi", "fuzzy"],
            as_lists=False,
        )
        subset_bond_list = bond_list[:5] if len(bond_list) >= 5 else bond_list
        filtered_feats = filter_bond_feats(bond_feats_all, subset_bond_list)

        assert len(filtered_feats) == len(subset_bond_list)
        for bond in subset_bond_list:
            assert bond in filtered_feats

    def test_filter_bond_feats_empty_list(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")

        bond_feats_all, _ = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi"]
        )
        filtered_feats = filter_bond_feats(bond_feats_all, [])
        assert len(filtered_feats) == 0


# ============================================================================
# Test keys_data and keys_target interaction
# ============================================================================


class TestKeysDataInteraction:
    """Tests for keys_data auto-discovery and written schemas."""

    def test_keys_data_atom_filters_atom_features(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis", "hirshfeld"]
        config["keys_data"]["atom"] = []

        converter = GeneralConverter(config)
        converter.process()

        meta, _ = _read_written_lmdb(converter.file)
        assert "charge_mbis" in meta["feature_names"]["atom"]
        assert "charge_hirshfeld" in meta["feature_names"]["atom"]

    def test_keys_data_global_filters_global_features(
        self, tmp_path, lmdb_fixture_paths
    ):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis"]
        config["other_filter"] = ["mpp_full", "sdp_full"]
        config["bond_list_definition"] = "ibsi"
        config["keys_data"]["global"] = []

        converter = GeneralConverter(config)
        converter.process()

        meta, _ = _read_written_lmdb(converter.file)
        assert "other_mpp_full" in meta["feature_names"]["global"]
        assert "other_sdp_full" in meta["feature_names"]["global"]

    def test_keys_data_bond_filters_bond_features(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis"]
        config["bond_filter"] = ["ibsi", "fuzzy"]
        config["bonding_scheme"] = "bonding"
        config["bond_list_definition"] = "ibsi"
        config["keys_data"]["bond"] = []

        converter = GeneralConverter(config)
        converter.process()

        meta, _ = _read_written_lmdb(converter.file)
        assert "ibsi" in meta["feature_names"]["bond"]
        assert "fuzzy" in meta["feature_names"]["bond"]


class TestKeysTargetInteraction:
    """Tests for keys_target splitting targets out of features in output graphs."""

    def test_keys_target_atom_marks_targets(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis", "hirshfeld"]
        config["keys_target"]["atom"] = ["charge_mbis"]

        converter = GeneralConverter(config)
        converter.process()

        meta, graphs = _read_written_lmdb(converter.file)
        assert meta["target_dict"]["atom"] == ["charge_mbis"]
        assert "charge_mbis" not in meta["feature_names"]["atom"]
        assert "charge_hirshfeld" in meta["feature_names"]["atom"]
        for g in graphs.values():
            assert g["atom"].labels.shape == (g["atom"].num_nodes, 1)
            assert g["atom"].feat.shape[1] == meta["feature_size"]["atom"]

    def test_keys_target_global_marks_targets(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis"]
        config["keys_target"]["global"] = ["n_atoms"]

        converter = GeneralConverter(config)
        converter.process()

        meta, graphs = _read_written_lmdb(converter.file)
        assert meta["target_dict"]["global"] == ["n_atoms"]
        assert "n_atoms" not in meta["feature_names"]["global"]
        for g in graphs.values():
            assert g["global"].labels.shape == (1, 1)
            assert int(g["global"].labels[0, 0].item()) == g["atom"].num_nodes


# ============================================================================
# Test QTAIM data parsing
# ============================================================================


class TestQTAIMDataParsing:
    """Tests for QTAIM data parsing."""

    def test_qtaim_atom_features(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        converter = GeneralConverter(config)
        qtaim_raw = converter.__getitem__("qtaim_lmdb", b"orca5")

        atom_keys, bond_keys, _, _, _ = parse_qtaim_data(
            dict_qtaim=qtaim_raw,
            atom_feats={},
            bond_feats={},
        )

        # 22 qtaim.json properties minus delta_g_promolecular (DROPPED_QTAIM_FIELDS)
        assert len(atom_keys) == 21
        assert len(bond_keys) == 21
        for feat in ("eta", "lol", "density_alpha", "density_beta"):
            assert feat in atom_keys

    def test_qtaim_bond_paths(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        converter = GeneralConverter(config)
        qtaim_raw = converter.__getitem__("qtaim_lmdb", b"orca5")

        _, _, _, _, connected_bond_paths = parse_qtaim_data(
            dict_qtaim=qtaim_raw,
            atom_feats={},
            bond_feats={},
        )

        assert len(connected_bond_paths) == 158
        for bp in connected_bond_paths:
            assert len(bp) == 2


# ============================================================================
# Test bonding_scheme
# ============================================================================


class TestBondingScheme:
    """End-to-end tests verifying GeneralConverter bonding_scheme controls output graph edges."""

    def test_bonding_scheme_structural(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["data_inputs"] = ["geom", "charge"]
        config["charge_filter"] = ["mbis"]
        config["bonding_scheme"] = "structural"

        converter = GeneralConverter(config)
        struct_raw = converter.__getitem__("geom_lmdb", b"orca5")
        expected_bonds = {
            tuple(sorted(b)) for b in struct_raw.get("bonds", []) if b[0] != b[1]
        }
        converter.process()

        _, graphs = _read_written_lmdb(converter.file)
        assert graphs["orca5"]["bond"].num_nodes == len(expected_bonds)

    def test_bonding_scheme_bonding(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["data_inputs"] = ["geom", "charge", "bond"]
        config["charge_filter"] = ["mbis"]
        config["bonding_scheme"] = "bonding"
        config["bond_filter"] = ["ibsi"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        bond_raw = converter.__getitem__("bonds_lmdb", b"orca5_rks")
        _, bond_list = parse_bond_data(
            bond_raw, bond_list_definition="ibsi", bond_filter=["ibsi"]
        )
        expected_bonds = {tuple(sorted(b)) for b in bond_list}
        converter.process()

        _, graphs = _read_written_lmdb(converter.file)
        assert graphs["orca5_rks"]["bond"].num_nodes == len(expected_bonds)

    def test_bonding_scheme_qtaim(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["data_inputs"] = ["geom", "qtaim"]
        config["bonding_scheme"] = "qtaim"

        converter = GeneralConverter(config)
        qtaim_raw = converter.__getitem__("qtaim_lmdb", b"orca5")
        _, _, _, _, connected_bond_paths = parse_qtaim_data(
            dict_qtaim=qtaim_raw,
            atom_feats={},
            bond_feats={},
        )
        converter.process()

        _, graphs = _read_written_lmdb(converter.file)
        assert graphs["orca5"]["bond"].num_nodes == len(connected_bond_paths)


# ============================================================================
# Integration tests
# ============================================================================


class TestGeneralConverterIntegration:
    """Integration tests for GeneralConverter with all filters."""

    def test_full_pipeline_with_filters(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis", "hirshfeld"]
        config["fuzzy_filter"] = ["mbis_fuzzy_density", "elf_fuzzy"]
        config["other_filter"] = ["mpp_full", "sdp_full"]
        config["bond_filter"] = ["ibsi"]
        config["bond_list_definition"] = "ibsi"
        config["bonding_scheme"] = "structural"
        config["keys_target"] = {
            "atom": ["charge_hirshfeld"],
            "bond": [],
            "global": ["other_sdp_full"],
        }

        converter = GeneralConverter(config)
        info = converter.process(return_info=True)
        assert info["processed_count"] == 4

        meta, graphs = _read_written_lmdb(converter.file)
        assert "charge_mbis" in meta["feature_names"]["atom"]
        assert "charge_hirshfeld" not in meta["feature_names"]["atom"]
        assert meta["target_dict"]["atom"] == ["charge_hirshfeld"]
        assert "fuzzy_elf_fuzzy" in meta["feature_names"]["atom"]
        assert "fuzzy_mbis_fuzzy_density" in meta["feature_names"]["atom"]
        assert "other_mpp_full" in meta["feature_names"]["global"]
        assert "other_sdp_full" not in meta["feature_names"]["global"]
        assert meta["target_dict"]["global"] == ["other_sdp_full"]
        assert "ibsi" in meta["feature_names"]["bond"]
        for g in graphs.values():
            assert g["atom"].labels.shape == (g["atom"].num_nodes, 1)
            assert g["global"].labels.shape == (1, 1)

    def test_converter_process_completes(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["charge_filter"] = ["mbis"]
        config["bond_list_definition"] = "ibsi"

        converter = GeneralConverter(config)
        info = converter.process(return_info=True)
        assert info["processed_count"] == 4

    def test_graph_has_correct_features(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["data_inputs"] = ["geom", "charge", "fuzzy"]
        config["charge_filter"] = ["mbis"]
        config["fuzzy_filter"] = ["elf_fuzzy"]

        converter = GeneralConverter(config)
        converter.process()

        meta, graphs = _read_written_lmdb(converter.file)
        atom_names = meta["feature_names"]["atom"]
        assert "charge_mbis" in atom_names
        assert "fuzzy_elf_fuzzy" in atom_names
        assert "charge_hirshfeld" not in atom_names
        assert "charge_bader" not in atom_names
        assert "fuzzy_becke_fuzzy_density" not in atom_names
        for g in graphs.values():
            assert g["atom"].feat.shape[1] == len(atom_names)
            assert torch.isfinite(g["atom"].feat).all()

    def test_filtered_out_features_not_in_graph(self, tmp_path, lmdb_fixture_paths):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["data_inputs"] = ["geom", "charge"]
        config["charge_filter"] = ["mbis"]

        converter = GeneralConverter(config)
        converter.process()

        meta, graphs = _read_written_lmdb(converter.file)
        atom_names = meta["feature_names"]["atom"]
        assert "charge_mbis" in atom_names
        assert "charge_hirshfeld" not in atom_names
        assert "charge_bader" not in atom_names
        # Unrequested qtaim/fuzzy LMDBs in lmdb_locations must NOT leak into Phase 1 discovery
        assert "eta" not in atom_names
        assert "fuzzy_elf_fuzzy" not in atom_names
        for g in graphs.values():
            assert g["atom"].feat.shape[1] == len(atom_names)


# ============================================================================
# Test orca data integration
# ============================================================================


@pytest.fixture(scope="module")
def orca_lmdb_dir(tmp_path_factory, lmdb_fixture_paths):
    """Build an orca.lmdb keyed by the same job folder names as the merged fixtures."""
    out_dir = tmp_path_factory.mktemp("orca_lmdb_for_tests")
    staging = out_dir / "_staging"
    staging.mkdir()
    base = lmdb_fixture_paths["base"]
    for name in ("orca5", "orca5_rks", "orca5_uks", "orca6_rks"):
        dst = staging / name
        dst.mkdir()
        shutil.copy(base / name / "orca.json", dst / "orca.json")
    json_2_lmdbs(
        root_dir=str(staging) + os.sep,
        out_dir=str(out_dir) + os.sep,
        data_type="orca",
        out_lmdb="orca.lmdb",
        chunk_size=10,
        clean=True,
        merge=True,
        move_files=False,
    )
    shutil.rmtree(staging)
    return out_dir


class TestOrcaDataIntegration:
    """Integration test: GeneralConverter with orca data input and orca_filter."""

    def test_orca_features_appear_in_auto_discovered_keys(
        self, tmp_path, lmdb_fixture_paths, orca_lmdb_dir
    ):
        config = _base_config(tmp_path, lmdb_fixture_paths)
        config["lmdb_locations"]["orca_lmdb"] = str(orca_lmdb_dir / "orca.lmdb")
        config["data_inputs"] = ["geom", "charge", "orca"]
        config["charge_filter"] = ["mbis"]
        # Explicit narrow orca_filter - opts in to globals + per-atom mulliken
        config["orca_filter"] = ["final_energy_eh", "homo_eh", "mulliken_charges"]
        # fixture orca.json files predate orca_parser_version; disable the gate
        config["orca_min_parser_version"] = 0

        converter = GeneralConverter(config)
        converter.process(return_info=True)

        discovered_atom = config["keys_data"]["atom"]
        discovered_global = config["keys_data"]["global"]

        assert "orca_final_energy_eh" in discovered_global
        assert "orca_homo_eh" in discovered_global
        assert "orca_charge_mulliken" in discovered_atom
        assert "orca_lumo_eh" not in discovered_global
        assert "orca_charge_loewdin" not in discovered_atom

        meta, graphs = _read_written_lmdb(converter.file)
        assert len(graphs) == 4
        assert "orca_final_energy_eh" in meta["feature_names"]["global"]
        assert "orca_homo_eh" in meta["feature_names"]["global"]
        assert "orca_charge_mulliken" in meta["feature_names"]["atom"]
        for g in graphs.values():
            assert torch.isfinite(g["atom"].feat).all()
            assert torch.isfinite(g["global"].feat).all()
