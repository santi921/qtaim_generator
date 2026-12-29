"""
Atom vector labels (atomic dipoles) and the raw Becke charge.

A scaled old-schema build, patched into a new LMDB, has to equal a fresh build with
atom_vector_labels=true and charge_becke_raw as the last atom target scaled with its
own scaler: graph by graph, in the label scaler and in the LMDB metadata.
"""

import hashlib
import pickle
from pathlib import Path

import lmdb
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("qtaim_embed")

from qtaim_gen.source.core.converter import GeneralConverter
from qtaim_gen.source.scripts.helpers.add_pos_z_to_graphs import StructureLookup
from qtaim_gen.source.scripts.helpers.patch_atom_vector_labels import (
    build_label_scaler,
    fit_label_stats,
    patch_lmdb,
    vector_label_scale_from_lmdbs,
)
from qtaim_gen.source.utils.atom_vector_labels import (
    RAW_BECKE_NAME,
    VECTOR_LABEL_NAMES,
    atomic_dipole_vectors,
    raw_becke_charges,
)
from qtaim_gen.source.utils.scaling import _deserialize_graph, _is_metadata, apply_scalers_to_lmdb_inplace
from qtaim_embed.data.processing import HeteroGraphStandardScalerIterative

MERGED = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"
GEOM = MERGED / "merged_geom.lmdb"
CHARGE = MERGED / "merged_charge.lmdb"
FUZZY = MERGED / "merged_fuzzy.lmdb"
SCHEMES = ["hirshfeld", "adch", "cm5", "becke"]
TARGETS = [f"charge_{s}" for s in SCHEMES]

pytestmark = pytest.mark.skipif(not GEOM.exists(), reason="Test LMDB fixtures not available")


def _config(out, vectors=False):
    targets = TARGETS + [RAW_BECKE_NAME] if vectors else TARGETS
    c = {
        "chunk": -1, "filter_list": ["scaled", "length"], "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8], "allowed_charges": None, "allowed_spins": None,
        "data_inputs": ["geom", "charge"], "bonding_scheme": "structural", "charge_filter": SCHEMES,
        "charge_dipole_global": False,
        "keys_data": {"atom": list(targets), "bond": [], "global": []},
        "keys_target": {"atom": list(targets), "bond": [], "global": []},
        "lmdb_path": str(out), "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {"geom_lmdb": str(GEOM), "charge_lmdb": str(CHARGE)},
        "n_workers": 1, "batch_size": 100, "save_scaler": True,
    }
    if vectors:
        c["data_inputs"] = ["geom", "charge", "fuzzy"]
        c["fuzzy_filter"] = []
        c["lmdb_locations"]["fuzzy_lmdb"] = str(FUZZY)
        c["atom_vector_labels"] = True
    return c


def _build_scaled(out, vectors=False):
    GeneralConverter(_config(out, vectors)).process()
    path = str(out / "graphs.lmdb")
    fs = HeteroGraphStandardScalerIterative(features_tf=True, load=True, finalized=True,
                                            load_path=str(out / "feature_scaler_iterative.pt"))
    ls = HeteroGraphStandardScalerIterative(features_tf=False, load=True, finalized=True,
                                            load_path=str(out / "label_scaler_iterative.pt"))
    apply_scalers_to_lmdb_inplace(path, fs, ls, set())
    return path


def _read(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    graphs, meta = {}, {}
    with env.begin() as t:
        for k, v in t.cursor():
            if _is_metadata(k, set()):
                meta[k] = pickle.loads(v)
            else:
                g = _deserialize_graph(v)
                graphs[g.mol_name] = g
    env.close()
    return graphs, meta


def _records(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    with env.begin() as t:
        out = {k.decode(): pickle.loads(v) for k, v in t.cursor() if k != b"length"}
    env.close()
    return out


def _write_records(path, records):
    env = lmdb.open(str(path), subdir=False, map_size=1 << 28)
    with env.begin(write=True) as t:
        for k, v in records.items():
            t.put(k.encode(), pickle.dumps(v, protocol=-1))
        t.put(b"length", pickle.dumps(len(records), protocol=-1))
    env.close()
    return str(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Lookups:
    def __init__(self, charge=CHARGE, fuzzy=FUZZY):
        self.struct = StructureLookup([str(GEOM)])
        self.charge = StructureLookup([str(charge)])
        self.fuzzy = StructureLookup([str(fuzzy)])

    def __enter__(self):
        return self.struct, self.charge, self.fuzzy

    def __exit__(self, *exc):
        for lk in (self.struct, self.charge, self.fuzzy):
            lk.close()


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    old_dir = tmp_path_factory.mktemp("old")
    new_dir = tmp_path_factory.mktemp("new")
    return _build_scaled(old_dir), old_dir, _build_scaled(new_dir, vectors=True), new_dir


def test_label_functions_on_a_synthetic_record():
    charge = {
        "adch": {"atomic_dipole": {"1_O": [0.1, 0.2, 0.3], "3_Cl": [1.0, -1.0, 0.5]}},
        "becke": {"charge": {"1_O": -0.4}},
    }
    vec = atomic_dipole_vectors(charge, 3)
    assert vec.shape == (3, 2, 3) and vec.dtype == np.float32
    assert VECTOR_LABEL_NAMES == ["atomic_dipole_hirshfeld", "atomic_dipole_becke"]
    np.testing.assert_allclose(vec[0, 0], [0.1, 0.2, 0.3], rtol=1e-6)
    np.testing.assert_allclose(vec[2, 0], [1.0, -1.0, 0.5], rtol=1e-6)
    assert np.isnan(vec[1, 0]).all() and np.isnan(vec[:, 1]).all()
    assert np.isnan(atomic_dipole_vectors(None, 2)).all()

    fuzzy = {"becke_fuzzy_density": {"1_O": 8.5, "3_Cl": 17.25, "sum": 25.75, "abs_sum": 25.75}}
    q, z = raw_becke_charges(fuzzy, 3)
    np.testing.assert_allclose(q[[0, 2]], [-0.5, -0.25])
    assert np.isnan(q[1]) and z.tolist() == [8, 0, 17]
    q, z = raw_becke_charges(None, 2)
    assert np.isnan(q).all() and z.tolist() == [0, 0]


def test_fresh_build_carries_the_raw_values(builds):
    _, _, new, new_dir = builds
    graphs, meta = _read(new)
    charge, fuzzy = _records(CHARGE), _records(FUZZY)
    scaler = torch.load(new_dir / "label_scaler_iterative.pt", weights_only=False)
    mean, std = scaler["mean"]["atom"], scaler["std"]["atom"]
    assert meta[b"target_dict"]["atom"] == TARGETS + [RAW_BECKE_NAME]
    assert meta[b"extra_dataset_info"]["vector_label_names"] == {"atom": VECTOR_LABEL_NAMES}
    assert len(graphs) == len(charge) > 0
    with _Lookups() as (struct, _c, _f):
        for name, g in graphs.items():
            n = g["atom"].num_nodes
            assert g["atom"].vec_labels.shape == (n, 2, 3) and g["atom"].vec_labels.dtype == torch.float32
            for t, scheme in enumerate(("adch", "becke")):
                ref = np.array([charge[name][scheme]["atomic_dipole"][k]
                                for k in sorted(charge[name][scheme]["atomic_dipole"], key=lambda s: int(s.split("_")[0]))])
                np.testing.assert_allclose(g["atom"].vec_labels[:, t].numpy(), ref, rtol=1e-6, atol=1e-7)
            q = (g["atom"].labels.double() * std + mean)[:, -1].numpy()
            pop = fuzzy[name]["becke_fuzzy_density"]
            ref_q = np.array([g["atom"].z[int(k.split("_")[0]) - 1].item() - v
                              for k, v in pop.items() if k not in ("sum", "abs_sum")])
            np.testing.assert_allclose(q, ref_q, atol=1e-5)
            rec = pickle.loads(struct._get_raw(name))
            assert g["global"].net_charge.tolist() == [int(rec["charge"])]
            assert g["global"].spin_multiplicity.tolist() == [int(rec["spin"])]
            # raw Becke populations add up to the electron count, ECP atoms included
            assert abs(q.sum() - int(rec["charge"])) < 0.02


def test_patch_matches_fresh_build(builds, tmp_path):
    old, old_dir, new, new_dir = builds
    before = _sha(old)
    dst = str(tmp_path / "out" / "graphs.lmdb")
    old_scaler = str(old_dir / "label_scaler_iterative.pt")
    with _Lookups() as (struct, charge, fuzzy):
        stats = fit_label_stats(old, struct, charge, fuzzy)
        d = build_label_scaler(old_scaler, str(tmp_path / "label_scaler_iterative.pt"), stats)
        dry = patch_lmdb(old, dst, struct, charge, fuzzy, stats, old_scaler, dry_run=True)
        assert not Path(dst).exists() and dry["patched"] == stats["n_graphs"]
        counts = patch_lmdb(old, dst, struct, charge, fuzzy, stats, old_scaler)
        again = patch_lmdb(old, dst, struct, charge, fuzzy, stats, old_scaler)
    assert _sha(old) == before
    assert counts["patched"] == stats["n_graphs"] > 0
    assert again == {"patched": 0, "already_patched": True}
    for key in ("atoms_raw_becke_nan", "graphs_no_fuzzy_record", "graphs_charge_sum_off",
                "atoms_atomic_dipole_hirshfeld_nan", "atoms_atomic_dipole_becke_nan"):
        assert counts[key] == 0, key

    patched, meta_p = _read(dst)
    fresh, meta_f = _read(new)
    assert set(patched) == set(fresh)
    assert meta_p[b"target_dict"] == meta_f[b"target_dict"]
    for key in ("label_names", "vector_label_names", "vector_label_units"):
        assert meta_p[b"extra_dataset_info"][key] == meta_f[b"extra_dataset_info"][key], key
    for key in (b"feature_names", b"feature_size", b"length"):
        assert meta_p[key] == meta_f[key], key
    for name, g in fresh.items():
        p = patched[name]
        torch.testing.assert_close(p["atom"].labels.double(), g["atom"].labels.double(), atol=1e-6, rtol=0)
        torch.testing.assert_close(p["atom"].vec_labels, g["atom"].vec_labels, atol=0, rtol=0)
        for nt, attr in (("atom", "feat"), ("bond", "feat"), ("global", "feat"), ("atom", "pos"), ("atom", "z"),
                         ("global", "net_charge"), ("global", "spin_multiplicity")):
            torch.testing.assert_close(getattr(p[nt], attr), getattr(g[nt], attr))

    ref = torch.load(new_dir / "label_scaler_iterative.pt", weights_only=False)
    torch.testing.assert_close(d["mean"]["atom"], ref["mean"]["atom"].double(), atol=1e-9, rtol=0)
    torch.testing.assert_close(d["std"]["atom"], ref["std"]["atom"].double(), atol=1e-9, rtol=0)
    assert d["dict_node_sizes"]["atom"] == ref["dict_node_sizes"]["atom"]

    scale = meta_p[b"extra_dataset_info"]["vector_label_scale"]["atom"]
    assert scale == stats["vector_label_scale"] and all(s > 0 for s in scale)
    np.testing.assert_allclose(vector_label_scale_from_lmdbs([new]), scale, rtol=1e-6)
    vec = torch.cat([g["atom"].vec_labels for g in fresh.values()]).double()
    np.testing.assert_allclose(scale, vec.pow(2).mean(dim=(0, 2)).sqrt().numpy(), rtol=1e-6)


def test_wrong_label_order_aborts(builds, tmp_path):
    old, old_dir, _, _ = builds
    dst = str(tmp_path / "graphs.lmdb")
    old_scaler = str(old_dir / "label_scaler_iterative.pt")
    swapped = [TARGETS[1], TARGETS[0]] + TARGETS[2:]
    with _Lookups() as (struct, charge, fuzzy):
        stats = fit_label_stats(old, struct, charge, fuzzy)
        with pytest.raises(RuntimeError, match="label order"):
            patch_lmdb(old, dst, struct, charge, fuzzy, stats, old_scaler, label_names=swapped)
        with pytest.raises(ValueError, match="not the stored atom targets"):
            patch_lmdb(old, dst, struct, charge, fuzzy, stats, old_scaler, label_names=TARGETS[:3])
        with pytest.raises(ValueError, match="must differ"):
            patch_lmdb(old, old, struct, charge, fuzzy, stats, old_scaler)
    assert not Path(dst).exists() and not Path(dst + ".tmp").exists()


def test_missing_blocks_become_nan_and_are_counted(builds, tmp_path):
    old, old_dir, _, _ = builds
    charge, fuzzy = _records(CHARGE), _records(FUZZY)
    names = sorted(charge)
    del charge[names[0]]["adch"]["atomic_dipole"]
    del fuzzy[names[1]]["becke_fuzzy_density"]
    del fuzzy[names[2]]
    c_path = _write_records(tmp_path / "charge.lmdb", charge)
    f_path = _write_records(tmp_path / "fuzzy.lmdb", fuzzy)
    dst = str(tmp_path / "graphs.lmdb")
    old_scaler = str(old_dir / "label_scaler_iterative.pt")
    with _Lookups(c_path, f_path) as (struct, clk, flk):
        stats = fit_label_stats(old, struct, clk, flk)
        counts = patch_lmdb(old, dst, struct, clk, flk, stats, old_scaler)
    graphs, _ = _read(dst)
    n = {name: graphs[name]["atom"].num_nodes for name in names}
    assert counts["graphs_no_atomic_dipole_hirshfeld"] == 1
    assert counts["atoms_atomic_dipole_hirshfeld_nan"] == n[names[0]]
    assert counts["atoms_atomic_dipole_becke_nan"] == 0
    assert counts["graphs_no_fuzzy_record"] == 1
    assert counts["atoms_raw_becke_nan"] == n[names[1]] + n[names[2]]
    assert stats["coverage"]["atoms_raw_becke_nan"] == counts["atoms_raw_becke_nan"]
    assert torch.isnan(graphs[names[0]]["atom"].vec_labels[:, 0]).all()
    assert torch.isfinite(graphs[names[0]]["atom"].vec_labels[:, 1]).all()
    for name in names[1:3]:
        assert torch.isnan(graphs[name]["atom"].labels[:, -1]).all()
        assert torch.isfinite(graphs[name]["atom"].labels[:, :-1]).all()
    assert torch.isfinite(graphs[names[3]]["atom"].labels).all()

    del charge[names[3]]
    c_path2 = _write_records(tmp_path / "charge2.lmdb", charge)
    with _Lookups(c_path2, f_path) as (struct, clk, flk):
        with pytest.raises(RuntimeError, match="not found in any charge LMDB"):
            patch_lmdb(old, str(tmp_path / "graphs2.lmdb"), struct, clk, flk, stats, old_scaler)


def test_element_mismatch_aborts(builds, tmp_path):
    old, old_dir, _, _ = builds
    fuzzy = _records(FUZZY)
    name = sorted(fuzzy)[0]
    pop = fuzzy[name]["becke_fuzzy_density"]
    first, second = [k for k in pop if k not in ("sum", "abs_sum")][:2]
    sym_a, sym_b = first.split("_")[1], second.split("_")[1]
    assert sym_a != sym_b
    pop[f"1_{sym_b}"] = pop.pop(first)
    f_path = _write_records(tmp_path / "fuzzy.lmdb", fuzzy)
    with _Lookups(CHARGE, f_path) as (struct, clk, flk):
        with pytest.raises(RuntimeError, match="atom order"):
            fit_label_stats(old, struct, clk, flk)


def test_converter_rejects_missing_inputs(tmp_path):
    c = _config(tmp_path, vectors=True)
    c["data_inputs"] = ["geom", "charge"]
    with pytest.raises(ValueError, match=RAW_BECKE_NAME):
        GeneralConverter(c)
    c = _config(tmp_path / "b")
    c["data_inputs"] = ["geom"]
    c["keys_data"]["atom"] = []
    c["keys_target"]["atom"] = []
    c["atom_vector_labels"] = True
    with pytest.raises(ValueError, match="atom_vector_labels"):
        GeneralConverter(c)
