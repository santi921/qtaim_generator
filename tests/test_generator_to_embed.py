"""
Regression and CLI integration tests for qtaim_embed label ordering,
generator_to_embed CLI workflows (base/qtaim/general, random & composition
splits, sharding mutual-exclusivity, default unfinalized shard scalers),
and degenerate scaler validation.
"""

import json
import os
import pickle
from pathlib import Path

import lmdb
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("qtaim_embed")

from pymatgen.core import Molecule
from pymatgen.core.graphs import MoleculeGraph
from torch_geometric.data import HeteroData

from qtaim_embed.core.dataset import LMDBMoleculeDataset
from qtaim_embed.data.lmdb import load_graph_from_serialized, serialize_graph
from qtaim_embed.data.processing import HeteroGraphStandardScalerIterative

from qtaim_gen.source.core.converter import BaseConverter, GeneralConverter
from qtaim_gen.source.core.qtaim_embed import (
    get_include_exclude_indices,
    split_graph_labels,
)
from qtaim_gen.source.scripts.helpers import generator_to_embed
from qtaim_gen.source.utils.lmdbs import (
    gather_structure_info,
    parse_charge_data,
)
from qtaim_gen.source.utils.scaling import fit_scalers_on_lmdbs
from qtaim_gen.source.utils.splits import assign_formula_to_split


_MERGED_DIR = (
    Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"
)

requires_fixtures = pytest.mark.skipif(
    not (_MERGED_DIR / "merged_geom.lmdb").exists(),
    reason="LMDB test fixtures not available",
)


# ---------------------------------------------------------------------------
# P0-BUG-01: Label column ordering in get_include_exclude_indices & Converter
# ---------------------------------------------------------------------------


class TestLabelOrderingRegression:
    """Verify multi-target labels align 1-to-1 with target_dict order."""

    def test_get_include_exclude_indices_preserves_target_dict_order(self):
        feat_names = {
            "atom": [
                "chemical_symbol_C",
                "charge_adch",
                "charge_hirshfeld",
                "charge_mbis",
            ],
            "bond": ["bond_length", "ibsi", "fuzzy"],
            "global": ["n_atoms", "spin", "charge"],
        }
        target_dict = {
            "atom": ["charge_mbis", "charge_hirshfeld", "charge_adch"],
            "bond": ["fuzzy", "ibsi"],
            "global": ["spin", "n_atoms"],
        }

        res = get_include_exclude_indices(feat_names, target_dict)

        assert res["include_names"]["atom"] == [
            "charge_mbis",
            "charge_hirshfeld",
            "charge_adch",
        ]
        assert res["include_locs"]["atom"] == [3, 2, 1]
        assert res["exclude_names"]["atom"] == ["chemical_symbol_C"]
        assert res["exclude_locs"]["atom"] == [0]

        assert res["include_names"]["bond"] == ["fuzzy", "ibsi"]
        assert res["include_locs"]["bond"] == [2, 1]
        assert res["exclude_names"]["bond"] == ["bond_length"]
        assert res["exclude_locs"]["bond"] == [0]

        assert res["include_names"]["global"] == ["spin", "n_atoms"]
        assert res["include_locs"]["global"] == [1, 0]
        assert res["exclude_names"]["global"] == ["charge"]
        assert res["exclude_locs"]["global"] == [2]

    def test_split_graph_labels_preserves_order_and_handles_all_targets(self):
        graph = HeteroData()
        graph["atom"].feat = torch.tensor(
            [[10.0, 1.0, 2.0, 3.0], [20.0, 4.0, 5.0, 6.0]]
        )
        graph["global"].feat = torch.tensor([[100.0, 200.0]])

        feat_names = {
            "atom": ["sym", "adch", "hirshfeld", "mbis"],
            "global": ["a", "b"],
        }
        target_dict = {
            "atom": ["mbis", "adch"],
            "global": ["b", "a"],
        }
        idx = get_include_exclude_indices(feat_names, target_dict)
        split_graph_labels(
            graph,
            include_names=idx["include_names"],
            include_locs=idx["include_locs"],
            exclude_locs=idx["exclude_locs"],
        )

        # Atom labels follow ["mbis", "adch"] (cols 3, 1), NOT feat_names order (cols 1, 3)
        assert torch.equal(
            graph["atom"].labels, torch.tensor([[3.0, 1.0], [6.0, 4.0]])
        )
        assert torch.equal(
            graph["atom"].feat, torch.tensor([[10.0, 2.0], [20.0, 5.0]])
        )

        # Global had all features marked as targets -> empty feat (1, 0), reversed labels
        assert graph["global"].feat.shape == (1, 0)
        assert torch.equal(graph["global"].labels, torch.tensor([[200.0, 100.0]]))

    def test_unknown_target_node_type_raises(self):
        with pytest.raises(ValueError, match="not present in feat_names"):
            get_include_exclude_indices(
                {"atom": ["x"]}, {"nonexistent": ["x"]}
            )

    @requires_fixtures
    def test_general_converter_end_to_end_multi_target_order(self, tmp_path):
        """Reverse target_dict order vs discovery order still maps exact charge columns."""
        # parse_charge_data on merged_charge discovers charge_mbis before charge_hirshfeld;
        # request keys_target in reverse order ["charge_hirshfeld", "charge_mbis"].
        targets = ["charge_hirshfeld", "charge_mbis"]
        cfg = {
            "chunk": -1,
            "filter_list": ["scaled", "length"],
            "restart": False,
            "allowed_ring_size": [3, 4, 5, 6, 7, 8],
            "allowed_charges": None,
            "allowed_spins": None,
            "keys_target": {"atom": list(targets), "bond": [], "global": []},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "data_inputs": ["geom", "charge"],
            "charge_filter": ["mbis", "hirshfeld"],
            "charge_dipole_global": False,
            "bonding_scheme": "structural",
            "lmdb_path": str(tmp_path),
            "lmdb_name": "ordered_targets.lmdb",
            "lmdb_locations": {
                "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
                "charge_lmdb": str(_MERGED_DIR / "merged_charge.lmdb"),
            },
            "n_workers": 1,
            "batch_size": 100,
            "skip_scaling": True,
        }
        conv = GeneralConverter(cfg)
        info = conv.process(return_info=True)
        assert info["processed_count"] == 4

        # Verify raw charge values against output graph labels for every molecule
        geom_env = lmdb.open(
            str(_MERGED_DIR / "merged_geom.lmdb"), subdir=False, readonly=True, lock=False
        )
        charge_env = lmdb.open(
            str(_MERGED_DIR / "merged_charge.lmdb"), subdir=False, readonly=True, lock=False
        )
        out_env = lmdb.open(conv.file, subdir=False, readonly=True, lock=False)
        try:
            with out_env.begin() as txn:
                stored_targets = pickle.loads(txn.get(b"target_dict"))
                assert stored_targets["atom"] == targets

                for idx in range(4):
                    raw = pickle.loads(txn.get(f"{idx}".encode("ascii")))
                    graph = load_graph_from_serialized(raw["molecule_graph"])
                    mol_key = graph.mol_name.encode("ascii")

                    with geom_env.begin() as gtxn, charge_env.begin() as ctxn:
                        _, gfeats = gather_structure_info(pickle.loads(gtxn.get(mol_key)))
                        atom_charge, _ = parse_charge_data(
                            pickle.loads(ctxn.get(mol_key)),
                            gfeats["n_atoms"],
                            charge_filter=["mbis", "hirshfeld"],
                        )

                    n_atoms = gfeats["n_atoms"]
                    expected_col0 = torch.tensor(
                        [atom_charge[i]["charge_hirshfeld"] for i in range(n_atoms)],
                        dtype=graph["atom"].labels.dtype,
                    )
                    expected_col1 = torch.tensor(
                        [atom_charge[i]["charge_mbis"] for i in range(n_atoms)],
                        dtype=graph["atom"].labels.dtype,
                    )
                    assert torch.allclose(graph["atom"].labels[:, 0], expected_col0, atol=1e-5)
                    assert torch.allclose(graph["atom"].labels[:, 1], expected_col1, atol=1e-5)
        finally:
            geom_env.close()
            charge_env.close()
            out_env.close()


# ---------------------------------------------------------------------------
# P1-TEST-06, P0-BUG-03, P1-BUG-10: generator_to_embed CLI workflows
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data, indent=2))
    return str(path)


def _create_multi_formula_structure_lmdb(lmdb_path: str) -> dict[str, str]:
    """Build a real pymatgen structure LMDB with 3 distinct formulas (2 conformers each)."""
    specs = {
        "w0": (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        "w1": (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0], [-0.25, 0.92, 0.0]]),
        "m0": (
            ["C", "H", "H", "H", "H"],
            [[0, 0, 0], [1.09, 0, 0], [-0.36, 1.03, 0], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89]],
        ),
        "m1": (
            ["C", "H", "H", "H", "H"],
            [[0, 0, 0], [1.10, 0, 0], [-0.36, 1.04, 0], [-0.36, -0.52, 0.89], [-0.36, -0.52, -0.89]],
        ),
        "a0": (
            ["N", "H", "H", "H"],
            [[0, 0, 0], [1.01, 0, 0], [-0.34, 0.95, 0], [-0.34, -0.47, 0.82]],
        ),
        "a1": (
            ["N", "H", "H", "H"],
            [[0, 0, 0], [1.02, 0, 0], [-0.34, 0.96, 0], [-0.34, -0.48, 0.82]],
        ),
    }
    formulas = {}
    env = lmdb.open(lmdb_path, map_size=50 * 1024 * 1024, subdir=False)
    with env.begin(write=True) as txn:
        for key, (species, coords) in specs.items():
            mol = Molecule(species, coords)
            mg = MoleculeGraph.from_empty_graph(mol)
            bonds = [[0, i] for i in range(1, len(species))]
            for b in bonds:
                mg.add_edge(b[0], b[1])
            val = {
                "molecule": mol,
                "molecule_graph": mg,
                "bonds": bonds,
                "charge": 0,
                "spin": 1,
            }
            txn.put(key.encode("ascii"), pickle.dumps(val, protocol=-1))
            formulas[key] = mol.composition.formula.replace(" ", "")
        txn.put(b"length", pickle.dumps(len(specs), protocol=-1))
    env.sync()
    env.close()
    return formulas


class TestGeneratorToEmbedCLI:
    """In-process CLI tests for generator_to_embed.main."""

    @requires_fixtures
    @pytest.mark.parametrize("converter_type", ["base", "qtaim", "general"])
    def test_cli_single_lmdb_all_converters(self, tmp_path, converter_type):
        out_dir = tmp_path / f"out_{converter_type}"
        out_dir.mkdir()
        locs = {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")}
        if converter_type in ("qtaim", "general"):
            locs["qtaim_lmdb"] = str(_MERGED_DIR / "merged_qtaim.lmdb")
        if converter_type == "general":
            locs["charge_lmdb"] = str(_MERGED_DIR / "merged_charge.lmdb")

        cfg = {
            "lmdb_path": str(out_dir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": locs,
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "charge_filter": ["mbis"] if converter_type == "general" else None,
            "bonding_scheme": "structural",
            "n_workers": 1,
        }
        cfg_path = _write_json(tmp_path / f"{converter_type}.json", cfg)
        generator_to_embed.main(["--config_path", cfg_path, "--converter", converter_type])

        out_lmdb = out_dir / "graphs.lmdb"
        assert out_lmdb.exists()
        env = lmdb.open(str(out_lmdb), subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            assert pickle.loads(txn.get(b"length")) == 4
            assert pickle.loads(txn.get(b"scaled")) is True
            assert txn.get(b"feature_names") is not None
            assert txn.get(b"target_dict") is not None
        env.close()

        ds = LMDBMoleculeDataset({"src": str(out_lmdb)})
        assert len(ds) == 4
        sample = ds[0]
        assert load_graph_from_serialized(sample["molecule_graph"]) is not None

    @requires_fixtures
    def test_cli_random_split_contiguous_keys_and_train_only_scaler(self, tmp_path):
        out_dir = tmp_path / "split_random"
        out_dir.mkdir()
        cfg = {
            "lmdb_path": str(out_dir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "keys_target": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "split_method": "random",
            "split_ratios": [0.5, 0.25, 0.25],
            "split_seed": 42,
            "n_workers": 1,
        }
        cfg_path = _write_json(tmp_path / "random_split.json", cfg)
        generator_to_embed.main(
            ["--config_path", cfg_path, "--converter", "base", "--split"]
        )

        expected_sizes = {"train": 2, "val": 1, "test": 1}
        for split_name, exp_len in expected_sizes.items():
            split_file = out_dir / f"graphs_{split_name}.lmdb"
            assert split_file.exists(), f"Missing {split_file}"

            env = lmdb.open(str(split_file), subdir=False, readonly=True, lock=False)
            with env.begin() as txn:
                assert pickle.loads(txn.get(b"length")) == exp_len
                assert pickle.loads(txn.get(b"scaled")) is True
                assert pickle.loads(txn.get(b"split_name")) == split_name
                # Schema metadata preserved across every split
                assert txn.get(b"feature_names") is not None
                assert txn.get(b"feature_size") is not None
                assert txn.get(b"target_dict") is not None
                assert txn.get(b"element_set") is not None
                # Contiguous 0..exp_len-1 keys
                for idx in range(exp_len):
                    assert txn.get(f"{idx}".encode("ascii")) is not None
            env.close()

            ds = LMDBMoleculeDataset({"src": str(split_file)})
            assert len(ds) == exp_len
            for idx in range(exp_len):
                assert load_graph_from_serialized(ds[idx]["molecule_graph"]) is not None

        # Verify saved scaler was fitted on the 2 train graphs only (not all 4)
        label_scaler = HeteroGraphStandardScalerIterative(
            features_tf=False,
            load=True,
            load_path=str(out_dir / "label_scaler_iterative.pt"),
        )
        assert label_scaler.dict_node_sizes["global"] == 2

    def test_cli_composition_split_resolves_converter_integer_keys(self, tmp_path):
        """P0-BUG-03 regression: Converter integer keys resolve to formulas via mol_name."""
        geom_path = str(tmp_path / "multi_formula_geom.lmdb")
        formula_by_key = _create_multi_formula_structure_lmdb(geom_path)
        unique_formulas = sorted(set(formula_by_key.values()))
        assert len(unique_formulas) == 3

        # Pick a seed that places the 3 formulas across at least 2 distinct splits
        chosen_seed = None
        ratios = (0.5, 0.25, 0.25)
        for candidate_seed in range(200):
            assigned = {
                assign_formula_to_split(f, ratios, candidate_seed)
                for f in unique_formulas
            }
            if len(assigned) >= 2 and "train" in assigned:
                chosen_seed = candidate_seed
                break
        assert chosen_seed is not None

        out_dir = tmp_path / "split_comp"
        out_dir.mkdir()
        cfg = {
            "lmdb_path": str(out_dir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {"geom_lmdb": geom_path},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "keys_target": {"atom": [], "bond": [], "global": []},
            "split_method": "composition",
            "split_ratios": list(ratios),
            "split_seed": chosen_seed,
            "n_workers": 1,
            "skip_scaling": True,
        }
        cfg_path = _write_json(tmp_path / "comp_split.json", cfg)
        generator_to_embed.main(
            ["--config_path", cfg_path, "--converter", "base", "--split", "--skip_scaling"]
        )

        # Before P0-BUG-03 fix, integer keys "0".."5" missed formula_map and dumped 100% into train.
        split_formulas: dict[str, set[str]] = {}
        total_graphs = 0
        for split_name in ("train", "val", "test"):
            split_file = out_dir / f"graphs_{split_name}.lmdb"
            if not split_file.exists():
                continue
            ds = LMDBMoleculeDataset({"src": str(split_file)})
            total_graphs += len(ds)
            formulas_here = set()
            for idx in range(len(ds)):
                g = load_graph_from_serialized(ds[idx]["molecule_graph"])
                formulas_here.add(formula_by_key[g.mol_name])
            split_formulas[split_name] = formulas_here

        assert total_graphs == 6
        assert len(split_formulas) >= 2, (
            f"Expected >=2 non-empty splits from composition split, got {split_formulas}"
        )
        # Zero formula overlap across splits
        seen: set[str] = set()
        for fset in split_formulas.values():
            assert not (seen & fset), f"Formula leaked across splits: {split_formulas}"
            seen.update(fset)

    @requires_fixtures
    def test_cli_split_and_sharding_mutually_exclusive(self, tmp_path):
        cfg = {
            "lmdb_path": str(tmp_path / "out"),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")},
            "total_shards": 2,
            "shard_index": 0,
        }
        cfg_path = _write_json(tmp_path / "bad_split_shard.json", cfg)
        with pytest.raises(ValueError, match="mutually exclusive"):
            generator_to_embed.main(
                ["--config_path", cfg_path, "--converter", "base", "--split"]
            )

    @requires_fixtures
    def test_cli_sharded_run_saves_unfinalized_scaler_by_default_and_skips_self_scaling(
        self, tmp_path
    ):
        """P1-BUG-10 regression: total_shards > 1 saves unfinalized scaler and .done sentinel."""
        out_dir = tmp_path / "shard_0"
        out_dir.mkdir()
        cfg = {
            "lmdb_path": str(out_dir),
            "lmdb_name": "graphs.lmdb",
            "lmdb_locations": {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")},
            "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
            "keys_target": {"atom": [], "bond": [], "global": []},
            "total_shards": 2,
            "shard_index": 0,
            "n_workers": 1,
        }
        cfg_path = _write_json(tmp_path / "shard0.json", cfg)
        generator_to_embed.main(["--config_path", cfg_path, "--converter", "base"])

        assert (out_dir / "feature_scaler_unfinalized_shard_0.pt").exists()
        assert (out_dir / "label_scaler_unfinalized_shard_0.pt").exists()
        assert (out_dir / "shard_0.done").exists()

        env = lmdb.open(
            str(out_dir / "graphs_shard_0.lmdb"), subdir=False, readonly=True, lock=False
        )
        with env.begin() as txn:
            assert pickle.loads(txn.get(b"scaled")) is False
        env.close()


# ---------------------------------------------------------------------------
# P1-BUG-11: Degenerate scaler validation in Converter & scaling.py
# ---------------------------------------------------------------------------


class TestScalerDegenerateValidation:
    """Verify NaN/zero-std scalers raise RuntimeError instead of poisoning LMDBs."""

    @requires_fixtures
    def test_fit_and_apply_scalers_raise_on_degenerate_std(self, tmp_path):
        from qtaim_gen.source.utils.scaling import apply_scalers_to_lmdb_inplace

        out_dir = tmp_path / "nan_fit"
        out_dir.mkdir()
        cfg = {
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
            "lmdb_locations": {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")},
            "n_workers": 1,
            "skip_scaling": True,
        }
        conv = BaseConverter(cfg)
        conv.process()

        # Fit valid scalers first, then poison _std with NaN to verify apply guard
        feat_scaler, lbl_scaler = fit_scalers_on_lmdbs([conv.file], {"length", "scaled"})
        feat_scaler._std["global"] = torch.full_like(
            feat_scaler._std["global"], float("nan")
        )
        with pytest.raises(RuntimeError, match="degenerate std"):
            apply_scalers_to_lmdb_inplace(
                conv.file, feat_scaler, lbl_scaler, {"length", "scaled"}
            )

        # Overflowing float64 feature (1e200**2 -> inf) poisons fit_scalers_on_lmdbs _std
        env = lmdb.open(conv.file, subdir=False, map_size=50 * 1024 * 1024)
        with env.begin(write=True) as txn:
            raw = pickle.loads(txn.get(b"0"))
            g = load_graph_from_serialized(raw["molecule_graph"])
            g["global"].feat = g["global"].feat.to(torch.float64)
            g["global"].feat[0, 0] = 1e200
            txn.put(
                b"0",
                pickle.dumps({"molecule_graph": serialize_graph(g, ret=True)}, protocol=-1),
            )
        env.sync()
        env.close()

        with pytest.raises(RuntimeError, match="degenerate std"):
            fit_scalers_on_lmdbs([conv.file], {"length", "scaled"})

    @requires_fixtures
    def test_converter_scale_graph_lmdb_raises_on_zero_std(self, tmp_path):
        out_dir = tmp_path / "zero_std"
        out_dir.mkdir()
        cfg = {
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
            "lmdb_locations": {"geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb")},
            "n_workers": 1,
            "skip_scaling": True,
        }
        conv = BaseConverter(cfg)
        conv.process()

        # Force zero std on global feature scaler
        conv.feature_scaler_iterative._std["global"] = torch.zeros_like(
            conv.feature_scaler_iterative._std["global"]
        )
        with pytest.raises(RuntimeError, match="degenerate std"):
            conv.scale_graph_lmdb()

        # LMDB remains unscaled on disk
        env = lmdb.open(conv.file, subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            assert pickle.loads(txn.get(b"scaled")) is False
        env.close()
