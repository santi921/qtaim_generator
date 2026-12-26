"""
End-to-end integration tests for BaseConverter, QTAIMConverter, and GeneralConverter.

Verifies that converter.process() writes real PyG HeteroData graphs and schema
metadata into output LMDB files with expected atom/bond/global features,
bonding schemes, filters, and LMDBMoleculeDataset compatibility.
"""

import os
import pickle
from pathlib import Path

import lmdb
import pytest

try:
    import torch
    from qtaim_gen.source.core.converter import (
        BaseConverter,
        QTAIMConverter,
        GeneralConverter,
    )
    from qtaim_embed.core.dataset import LMDBMoleculeDataset
    from qtaim_embed.data.lmdb import TransformMol, load_graph_from_serialized

    QTAIM_EMBED_AVAILABLE = True
except ImportError:
    QTAIM_EMBED_AVAILABLE = False
    torch = None
    BaseConverter = None
    QTAIMConverter = None
    GeneralConverter = None

pytestmark = pytest.mark.skipif(
    not QTAIM_EMBED_AVAILABLE,
    reason="qtaim-embed dependency not available",
)


@pytest.fixture(scope="module")
def lmdb_fixture_paths():
    """Return paths to test LMDB fixtures."""
    base = Path(__file__).parent / "test_files" / "lmdb_tests"
    return {
        "base": base,
        "merged": base / "generator_lmdbs_merged",
        "orca5_uks": base / "orca5_uks",
        "orca5_rks": base / "orca5_rks",
        "orca6_rks": base / "orca6_rks",
        "orca5": base / "orca5",
    }


def _base_converter_config(tmp_path, geom_lmdb_path, lmdb_name="test_graphs.lmdb"):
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
        "lmdb_name": lmdb_name,
        "lmdb_locations": {"geom_lmdb": str(geom_lmdb_path)},
        "n_workers": 1,
        "batch_size": 100,
        "skip_scaling": True,
    }


def _qtaim_converter_config(tmp_path, fixture_paths, lmdb_name="test_graphs.lmdb"):
    merged = fixture_paths["merged"]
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
        "lmdb_name": lmdb_name,
        "lmdb_locations": {
            "geom_lmdb": str(merged / "merged_geom.lmdb"),
            "qtaim_lmdb": str(merged / "merged_qtaim.lmdb"),
        },
        "n_workers": 4,
        "batch_size": 100,
        "skip_scaling": True,
    }


def _general_converter_config(tmp_path, fixture_paths, lmdb_name="test_graphs.lmdb"):
    merged = fixture_paths["merged"]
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
        "lmdb_name": lmdb_name,
        "lmdb_locations": {
            "geom_lmdb": str(merged / "merged_geom.lmdb"),
            "charge_lmdb": str(merged / "merged_charge.lmdb"),
            "fuzzy_full_lmdb": str(merged / "merged_fuzzy.lmdb"),
            "bonds_lmdb": str(merged / "merged_bond.lmdb"),
            "other_lmdb": str(merged / "merged_other.lmdb"),
            "qtaim_lmdb": str(merged / "merged_qtaim.lmdb"),
        },
        "charge_filter": ["mbis", "hirshfeld"],
        "fuzzy_filter": ["mbis_fuzzy_density", "elf_fuzzy"],
        "bond_filter": ["ibsi", "fuzzy"],
        "bond_list_definition": "ibsi",
        "bonding_scheme": "bonding",
        "n_workers": 4,
        "batch_size": 100,
        "skip_scaling": True,
    }


def _run_converter_and_read_lmdb(converter):
    """Execute converter.process() and read back all written graphs and metadata."""
    info = converter.process(return_info=True)
    assert os.path.exists(converter.file), f"Expected output LMDB at {converter.file}"

    graphs_by_mol = {}
    meta = {}
    env = lmdb.open(converter.file, subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            for mkey in (
                b"length",
                b"scaled",
                b"processed_source_keys",
                b"feature_names",
                b"feature_size",
                b"target_dict",
                b"element_set",
            ):
                raw_meta = txn.get(mkey)
                if raw_meta is not None:
                    meta[mkey.decode("ascii")] = pickle.loads(raw_meta)

            length = meta.get("length", 0)
            for idx in range(length):
                raw_entry = txn.get(f"{idx}".encode("ascii"))
                assert raw_entry is not None, f"Missing graph key {idx}"
                payload = pickle.loads(raw_entry)
                assert isinstance(payload, dict) and "molecule_graph" in payload
                graph = load_graph_from_serialized(payload["molecule_graph"])
                graphs_by_mol[graph.mol_name] = graph
    finally:
        env.close()

    return info, graphs_by_mol, meta


class TestBaseConverterGraphs:
    """End-to-end tests for BaseConverter output graphs."""

    def test_base_converter_writes_all_graphs_and_metadata(
        self, tmp_path, lmdb_fixture_paths
    ):
        geom_lmdb = lmdb_fixture_paths["merged"] / "merged_geom.lmdb"
        if not geom_lmdb.exists():
            pytest.skip("Test LMDB fixtures not available")

        config = _base_converter_config(tmp_path, geom_lmdb)
        converter = BaseConverter(config, config_path=str(tmp_path / "config.json"))
        info, graphs, meta = _run_converter_and_read_lmdb(converter)

        assert info["processed_count"] == 4
        assert meta["length"] == 4
        assert set(graphs.keys()) == {"orca5", "orca5_rks", "orca5_uks", "orca6_rks"}

        for mol_name, graph in graphs.items():
            assert graph["atom"].num_nodes > 0
            assert graph["atom"].pos.shape == (graph["atom"].num_nodes, 3)
            assert graph["atom"].feat.shape[1] == meta["feature_size"]["atom"]
            assert graph["bond"].feat.shape[1] == meta["feature_size"]["bond"]
            assert graph["global"].feat.shape == (1, meta["feature_size"]["global"])
            assert torch.isfinite(graph["atom"].feat).all(), f"Non-finite atom feat in {mol_name}"

    def test_base_converter_global_n_atoms_matches_graph_nodes(
        self, tmp_path, lmdb_fixture_paths
    ):
        geom_lmdb = lmdb_fixture_paths["merged"] / "merged_geom.lmdb"
        if not geom_lmdb.exists():
            pytest.skip("Test LMDB fixtures not available")

        config = _base_converter_config(tmp_path, geom_lmdb)
        converter = BaseConverter(config, config_path=str(tmp_path / "config.json"))
        _, graphs, meta = _run_converter_and_read_lmdb(converter)

        n_atoms_col = meta["feature_names"]["global"].index("n_atoms")
        for graph in graphs.values():
            assert int(graph["global"].feat[0, n_atoms_col].item()) == graph["atom"].num_nodes


class TestQTAIMConverterGraphs:
    """End-to-end tests for QTAIMConverter output graphs."""

    def test_qtaim_converter_populates_qtaim_features_and_bond_paths(
        self, tmp_path, lmdb_fixture_paths
    ):
        merged = lmdb_fixture_paths["merged"]
        if not (merged / "merged_qtaim.lmdb").exists():
            pytest.skip("Test LMDB fixtures not available")

        config = _qtaim_converter_config(tmp_path, lmdb_fixture_paths)
        converter = QTAIMConverter(config, config_path=str(tmp_path / "config.json"))
        info, graphs, meta = _run_converter_and_read_lmdb(converter)

        assert info["processed_count"] == 4
        atom_feat_names = meta["feature_names"]["atom"]
        bond_feat_names = meta["feature_names"]["bond"]
        for expected in ("eta", "lol", "density_alpha", "density_beta"):
            assert expected in atom_feat_names
            assert expected in bond_feat_names

        # Verify dropped field never leaks into output schema
        assert "delta_g_promolecular" not in atom_feat_names
        assert "delta_g_promolecular" not in bond_feat_names

        # In fixture data, orca5 has 158 connected QTAIM bond paths;
        # det_hessian at heavy nuclear cusps (Tl/Sb) exceeds float32 max -> -inf, never NaN.
        non_det_atom = [i for i, n in enumerate(atom_feat_names) if n != "det_hessian"]
        assert graphs["orca5"]["bond"].num_nodes == 158
        for graph in graphs.values():
            assert graph["atom"].feat.shape[1] == meta["feature_size"]["atom"]
            assert graph["bond"].feat.shape[1] == meta["feature_size"]["bond"]
            assert not torch.isnan(graph["atom"].feat).any()
            assert torch.isfinite(graph["atom"].feat[:, non_det_atom]).all()
            assert torch.isfinite(graph["bond"].feat).all()


class TestGeneralConverterGraphs:
    """End-to-end tests for GeneralConverter output graphs, filters, and bonding schemes."""

    def test_general_converter_charge_and_fuzzy_filters_in_written_graphs(
        self, tmp_path, lmdb_fixture_paths
    ):
        merged = lmdb_fixture_paths["merged"]
        if not (merged / "merged_geom.lmdb").exists():
            pytest.skip("Test LMDB fixtures not available")

        config = _general_converter_config(tmp_path, lmdb_fixture_paths)
        config["other_filter"] = ["mpp_full", "sdp_full"]
        converter = GeneralConverter(config, config_path=str(tmp_path / "config.json"))
        info, graphs, meta = _run_converter_and_read_lmdb(converter)

        assert info["processed_count"] == 4
        atom_names = meta["feature_names"]["atom"]
        bond_names = meta["feature_names"]["bond"]
        global_names = meta["feature_names"]["global"]

        # Charge filter: mbis and hirshfeld included, bader excluded
        assert "charge_mbis" in atom_names
        assert "charge_hirshfeld" in atom_names
        assert "charge_bader" not in atom_names

        # Fuzzy filter: mbis_fuzzy_density and elf_fuzzy included, becke excluded
        assert "fuzzy_mbis_fuzzy_density" in atom_names
        assert "fuzzy_elf_fuzzy" in atom_names
        assert "fuzzy_becke_fuzzy_density" not in atom_names

        # Bond filter: ibsi and fuzzy included
        assert "ibsi" in bond_names
        assert "fuzzy" in bond_names

        # Other filter: mpp_full and sdp_full included, ESP_Volume excluded
        assert "other_mpp_full" in global_names
        assert "other_sdp_full" in global_names
        assert "other_ESP_Volume" not in global_names

        # All 4 molecules (both RKS singlets and UKS open-shell) have identical feature shapes
        non_det_atom = [i for i, n in enumerate(atom_names) if n != "det_hessian"]
        for mol_name, graph in graphs.items():
            assert graph["atom"].feat.shape[1] == meta["feature_size"]["atom"]
            assert graph["bond"].feat.shape[1] == meta["feature_size"]["bond"]
            assert graph["global"].feat.shape[1] == meta["feature_size"]["global"]
            assert not torch.isnan(graph["atom"].feat).any(), f"NaN in {mol_name} atom.feat"
            assert torch.isfinite(graph["atom"].feat[:, non_det_atom]).all(), (
                f"NaN/Inf in {mol_name} atom.feat"
            )
            assert torch.isfinite(graph["bond"].feat).all(), f"NaN/Inf in {mol_name} bond.feat"
            assert torch.isfinite(graph["global"].feat).all(), f"NaN/Inf in {mol_name} global.feat"

    def test_general_converter_bonding_schemes_affect_graph_topology(
        self, tmp_path, lmdb_fixture_paths
    ):
        merged = lmdb_fixture_paths["merged"]
        if not (merged / "merged_geom.lmdb").exists():
            pytest.skip("Test LMDB fixtures not available")

        bond_counts = {}
        for scheme in ("structural", "bonding", "qtaim"):
            sub = tmp_path / scheme
            sub.mkdir()
            config = _general_converter_config(sub, lmdb_fixture_paths)
            config["bonding_scheme"] = scheme
            converter = GeneralConverter(config, config_path=str(sub / "config.json"))
            info, graphs, _ = _run_converter_and_read_lmdb(converter)
            assert info["processed_count"] == 4
            bond_counts[scheme] = graphs["orca5"]["bond"].num_nodes

        # QTAIM bond paths (158) and unfiltered IBSI bond pairs (351) differ from coordinate bonds
        assert bond_counts["qtaim"] == 158
        assert bond_counts["bonding"] > bond_counts["qtaim"]
        assert bond_counts["structural"] > 0


class TestConverterDatasetIntegration:
    """Verify scaled converter output loads directly in LMDBMoleculeDataset + TransformMol."""

    def test_scaled_general_converter_loads_in_qtaim_embed_dataset(
        self, tmp_path, lmdb_fixture_paths
    ):
        merged = lmdb_fixture_paths["merged"]
        if not (merged / "merged_geom.lmdb").exists():
            pytest.skip("Test LMDB fixtures not available")

        config = _general_converter_config(tmp_path, lmdb_fixture_paths)
        config["skip_scaling"] = False
        config["keys_target"] = {
            "atom": ["charge_hirshfeld"],
            "bond": [],
            "global": ["n_atoms"],
        }
        converter = GeneralConverter(config, config_path=str(tmp_path / "config.json"))
        info = converter.process(return_info=True)
        assert info["processed_count"] == 4
        scale_info = converter.scale_graph_lmdb(return_info=True)
        assert scale_info["scaled_count"] == 4

        ds = LMDBMoleculeDataset({"src": converter.file}, transform=TransformMol)
        assert len(ds) == 4
        assert ds.target_dict["atom"] == ["charge_hirshfeld"]
        assert "charge_hirshfeld" not in ds.feature_names["atom"]

        non_det_atom = [
            i for i, n in enumerate(ds.feature_names["atom"]) if n != "det_hessian"
        ]
        for i in range(len(ds)):
            g = ds[i]
            assert g["atom"].feat.shape[1] == ds.feature_size["atom"]
            assert g["atom"].labels.shape == (g["atom"].num_nodes, 1)
            assert g["global"].labels.shape == (1, 1)
            assert not torch.isnan(g["atom"].feat).any()
            assert torch.isfinite(g["atom"].feat[:, non_det_atom]).all()
            assert torch.isfinite(g["atom"].labels).all()
