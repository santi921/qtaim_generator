"""Routines that can never be computed for a wavefunction are recorded in provenance.json
("skipped") and no longer expected by validation, so the folder completes instead of
rerunning them on every pass."""

import json
import logging

from qtaim_gen.source.data.multiwfn import MBIS_FAMILY
from qtaim_gen.source.utils import provenance
from qtaim_gen.source.utils.validation import (
    validate_charge_dict,
    validate_fuzzy_dict,
    validate_timing_dict,
)

LOG = logging.getLogger("test_permanent_skips")


def _inp(folder, atoms):
    lines = ["! PBE0 def2-SVP", "* xyz 0 1"] + [f"{el} 0.0 0.0 {i:.1f}" for i, el in enumerate(atoms)] + ["*"]
    (folder / "orca.inp").write_text("\n".join(lines) + "\n")


def test_engine_skip_is_recorded_and_the_run_stamped(tmp_path, monkeypatch):
    from qtaim_gen.source.core import charge_engine, omol

    (tmp_path / "orca.wfx").write_text("wfx")
    monkeypatch.setattr(omol, "check_spin", lambda folder: False)
    wanted = omol._engine_routines(1, False)
    mbis = {"mbis", "mbis_fuzzy_density"} & wanted
    out = {r: {"x": 1.0} for r in wanted - mbis}
    out["_meta"] = {"skipped": [{"schemes": "mbis family", "reason": "ecp_disabled", "routines": list(MBIS_FAMILY)}]}
    monkeypatch.setattr(charge_engine, "run", lambda path, full_set=0, **kw: out)
    assert omol._run_charge_engine(str(tmp_path), n_threads=1, logger=LOG, full_set=1) is True
    timings = json.loads((tmp_path / "timings.json").read_text())
    assert timings["charge_engine"] > 0
    prov = provenance.load(str(tmp_path))
    assert prov["skipped"] == {r: {"reason": "ecp_disabled", "by": "charge_engine"} for r in mbis}
    assert provenance.engine_routines(prov) == wanted - mbis


def test_a_routine_missing_without_a_skip_still_blocks_the_stamp(tmp_path, monkeypatch):
    from qtaim_gen.source.core import charge_engine, omol

    (tmp_path / "orca.wfx").write_text("wfx")
    monkeypatch.setattr(omol, "check_spin", lambda folder: False)
    wanted = sorted(omol._engine_routines(1, False))
    out = {r: {"x": 1.0} for r in wanted[1:]}
    out["_meta"] = {"skipped": [{"schemes": "mbis family", "reason": "ecp_disabled", "routines": list(MBIS_FAMILY)}]}
    monkeypatch.setattr(charge_engine, "run", lambda path, full_set=0, **kw: out)
    if wanted[0] in MBIS_FAMILY:  # the dropped routine must be one the skip does not cover
        out.pop(wanted[1])
    assert omol._run_charge_engine(str(tmp_path), n_threads=1, logger=LOG, full_set=1) is False
    timings = tmp_path / "timings.json"
    assert not timings.exists() or "charge_engine" not in json.loads(timings.read_text())
    assert not provenance.engine_routines(provenance.load(str(tmp_path)))


def test_multiwfn_skips_mbis_beyond_rn_at_level_1(tmp_path):
    from qtaim_gen.source.core.omol import _multiwfn_permanent_skips, _skip_routines
    from qtaim_gen.source.data.multiwfn import ENGINE_ROUTINES

    act = tmp_path / "act"
    act.mkdir()
    _inp(act, ["Pu", "Cl", "O"])
    assert set(_multiwfn_permanent_skips(str(act), 1)) == set(MBIS_FAMILY)
    assert _multiwfn_permanent_skips(str(act), 0) == {}
    assert _skip_routines(str(act), 1, charge_engine=False) == frozenset(MBIS_FAMILY)
    assert _skip_routines(str(act), 1, charge_engine=True) == ENGINE_ROUTINES

    rn = tmp_path / "rn"
    rn.mkdir()
    _inp(rn, ["Rn", "Pt"])
    assert _multiwfn_permanent_skips(str(rn), 1) == {}
    assert _skip_routines(str(rn), 1, charge_engine=False) is None


def test_validators_stop_expecting_skipped_routines(tmp_path):
    skipped = set(MBIS_FAMILY) | {"hirshfeld"}
    charges = {k: {"charge": {"1_U": 1.0}} for k in ("adch", "becke", "cm5")}
    (tmp_path / "charge.json").write_text(json.dumps(charges))
    assert not validate_charge_dict(str(tmp_path / "charge.json"), n_atoms=1)
    assert validate_charge_dict(str(tmp_path / "charge.json"), n_atoms=1, skipped=skipped)

    fz = {k: {"1_U": 1.0, "sum": 1.0, "abs_sum": 1.0} for k in ("becke_fuzzy_density", "hirsh_fuzzy_density", "elf_fuzzy")}
    (tmp_path / "fuzzy_full.json").write_text(json.dumps(fz))
    assert not validate_fuzzy_dict(str(tmp_path / "fuzzy_full.json"), n_atoms=1, full_set=1)
    assert validate_fuzzy_dict(str(tmp_path / "fuzzy_full.json"), n_atoms=1, full_set=1, skipped=skipped)


def test_timing_validation_and_patching_ignore_skipped_routines(tmp_path):
    from qtaim_gen.source.core.omol import patch_timings_from_log
    from qtaim_gen.source.utils.validation import get_expected_timing_keys

    expected, _ = get_expected_timing_keys(full_set=1, spin_tf=False)
    timings = {k: 1.0 for k in expected if k not in MBIS_FAMILY}
    (tmp_path / "timings.json").write_text(json.dumps(timings))
    skips = {r: {"reason": "z_above_86", "by": "multiwfn"} for r in MBIS_FAMILY}
    provenance.record_skips(str(tmp_path), skips)
    assert provenance.skipped(provenance.load(str(tmp_path))) == set(MBIS_FAMILY)
    assert validate_timing_dict(str(tmp_path / "timings.json"), full_set=1)
    provenance.drop(str(tmp_path), MBIS_FAMILY)
    assert not validate_timing_dict(str(tmp_path / "timings.json"), full_set=1)

    provenance.record_skips(str(tmp_path), skips)
    (tmp_path / "gbw_analysis.log").write_text("")
    assert patch_timings_from_log(str(tmp_path), full_set=1, spin_tf=False, move_results=False, logger=LOG) is not None
    patched = json.loads((tmp_path / "timings.json").read_text())
    assert not set(MBIS_FAMILY) & set(patched)


def test_parsers_fill_missing_schemes_with_nan_and_flag():
    import math

    from qtaim_gen.source.utils.lmdbs import parse_charge_data, parse_fuzzy_data

    rec = {"hirshfeld": {"charge": {"1_U": 1.2, "2_O": -0.6}, "dipole": {"mag": 0.3}}}
    atoms, glob = parse_charge_data(rec, 2, charge_filter=["hirshfeld", "mbis"], fill_missing=float("nan"))
    assert atoms[0]["charge_hirshfeld"] == 1.2 and math.isnan(atoms[1]["charge_mbis"])
    assert glob["missing_charge_mbis"] == 1.0 and glob["missing_charge_hirshfeld"] == 0.0
    assert "charge_mbis_dipole_mag" not in glob  # MBIS records carry no dipole
    atoms, glob = parse_charge_data(rec, 2, charge_filter=["hirshfeld", "mbis"])
    assert "charge_mbis" not in atoms[0] and "missing_charge_mbis" not in glob  # default: unchanged

    fz = {"becke_fuzzy_density": {"1_U": 90.0, "2_O": 8.0, "sum": 98.0, "abs_sum": 98.0}}
    atoms, glob = parse_fuzzy_data(fz, 2, fuzzy_filter=["becke_fuzzy_density", "mbis_fuzzy_density"],
                                   fill_missing=float("nan"))
    assert math.isnan(atoms[0]["fuzzy_mbis_fuzzy_density"]) and math.isnan(glob["fuzzy_mbis_fuzzy_density_sum"])
    assert glob["missing_fuzzy_mbis_fuzzy_density"] == 1.0 and glob["missing_fuzzy_becke_fuzzy_density"] == 0.0


def test_converter_keeps_a_molecule_whose_scheme_is_missing(tmp_path):
    import math
    import pickle
    import shutil
    from pathlib import Path

    import lmdb
    import pytest

    pytest.importorskip("qtaim_embed")

    from qtaim_gen.source.core.converter import GeneralConverter
    from qtaim_gen.source.utils.scaling import _deserialize_graph

    base = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"

    def run(fill):
        work = tmp_path / f"fill_{fill}"
        work.mkdir()
        shutil.copy(base / "merged_charge.lmdb", work / "charge.lmdb")
        env = lmdb.open(str(work / "charge.lmdb"), subdir=False, map_size=1 << 30)
        with env.begin(write=True) as txn:
            rec = pickle.loads(txn.get(b"orca5_uks"))
            rec.pop("mbis")
            txn.put(b"orca5_uks", pickle.dumps(rec))
        env.close()
        cfg = {"chunk": -1, "filter_list": ["scaled", "length"], "restart": False,
               "allowed_ring_size": [3, 4, 5, 6, 7, 8], "allowed_charges": None, "allowed_spins": None,
               "keys_target": {"atom": [], "bond": [], "global": []},
               "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]}, "lmdb_path": str(work), "lmdb_name": "g.lmdb",
               "lmdb_locations": {"geom_lmdb": str(base / "merged_geom.lmdb"), "charge_lmdb": str(work / "charge.lmdb")},
               "n_workers": 1, "batch_size": 100, "charge_filter": ["mbis", "hirshfeld"], "fill_missing_schemes": fill}
        GeneralConverter(cfg).process()
        out = lmdb.open(str(work / "g.lmdb"), subdir=False, readonly=True, lock=False)
        with out.begin() as txn:
            graphs = [_deserialize_graph(v) for k, v in txn.cursor() if k.isdigit()]
            names = pickle.loads(txn.get(b"feature_names"))
        out.close()
        return graphs, names

    dropped, _ = run(False)
    graphs, names = run(True)
    assert len(graphs) == len(dropped) + 1  # the molecule without MBIS is kept, not dropped
    i_mbis = names["atom"].index("charge_mbis")
    i_flag = names["global"].index("missing_charge_mbis")
    flagged = [g for g in graphs if g["global"].feat[0, i_flag] == 1.0]
    assert len(flagged) == 1
    assert all(math.isnan(v) for v in flagged[0]["atom"].feat[:, i_mbis].tolist())
    others = [g for g in graphs if g["global"].feat[0, i_flag] == 0.0]
    assert others and all(not math.isnan(v) for g in others for v in g["atom"].feat[:, i_mbis].tolist())


def test_a_skipped_esp_surface_needs_no_esp_fields(tmp_path):
    from qtaim_gen.source.utils.validation import validate_other_dict

    other = {k: 1.0 for k in ("mpp_full", "sdp_full", "mpp_heavy", "sdp_heavy", "ALIE_Volume", "ALIE_Surface_Density",
                              "ALIE_Minimal_value", "ALIE_Maximal_value", "ALIE_Overall_surface_area",
                              "ALIE_Positive_surface_area", "ALIE_Negative_surface_area", "ALIE_Overall_skewness")}
    (tmp_path / "other.json").write_text(json.dumps(other))
    assert validate_other_dict(str(tmp_path / "other.json"), full_set=1)
    assert not validate_other_dict(str(tmp_path / "other.json"), full_set=2)
    assert validate_other_dict(str(tmp_path / "other.json"), full_set=2, skipped={"other_esp"})


def test_fill_missing_schemes_handles_ddec6_spin_on_singlets_and_skipped_open_shell(tmp_path):
    """Regression: fill_missing_schemes=True keeps singlets (0.0 spin) and skipped open-shell (NaN spin + dipole)."""
    import math
    import pickle
    from pathlib import Path

    import lmdb
    import pytest

    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import GeneralConverter
    from qtaim_gen.source.utils.scaling import _deserialize_graph

    base = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"
    charge_path = tmp_path / "charge_ddec6.lmdb"
    src = lmdb.open(str(base / "merged_charge.lmdb"), subdir=False, readonly=True, lock=False)
    dst = lmdb.open(str(charge_path), subdir=False, map_size=50 * 1024 * 1024)
    with src.begin() as rtxn, dst.begin(write=True) as wtxn:
        for k, v in rtxn.cursor():
            if k == b"length":
                wtxn.put(k, v)
                continue
            d = pickle.loads(v)
            h_chg = d["hirshfeld"]["charge"]
            if k == b"orca5":
                # Open-shell probe or singlet with ddec6 spin present (discover spin_ddec6)
                d["ddec6"] = {
                    "charge": dict(h_chg),
                    "spin": {ak: 0.01 for ak in h_chg},
                    "dipole": {"mag": 0.5},
                }
            elif k in (b"orca5_rks", b"orca6_rks"):
                # Closed-shell RKS singlets: ddec6 succeeded, no 'spin' sub-dict
                d["ddec6"] = {
                    "charge": dict(h_chg),
                    "dipole": {"mag": 0.4},
                }
            # b"orca5_uks" (open-shell spin != 1): omit ddec6 completely (permanently skipped!)
            wtxn.put(k, pickle.dumps(d))
    dst.sync()
    dst.close()
    src.close()

    out_dir = tmp_path / "out_ddec6"
    cfg = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": [], "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "charge"],
        "charge_filter": ["hirshfeld", "ddec6"],
        "fill_missing_schemes": True,
        "charge_dipole_global": True,
        "lmdb_path": str(out_dir),
        "lmdb_name": "g.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(base / "merged_geom.lmdb"),
            "charge_lmdb": str(charge_path),
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    info = GeneralConverter(cfg).process(return_info=True)
    assert info["processed_count"] == 4

    out = lmdb.open(str(out_dir / "g.lmdb"), subdir=False, readonly=True, lock=False)
    with out.begin() as txn:
        graphs = {g.mol_name: g for k, v in txn.cursor() if k.isdigit() for g in (_deserialize_graph(v),)}
        names = pickle.loads(txn.get(b"feature_names"))
    out.close()

    spin_col = names["atom"].index("spin_ddec6")
    dip_col = names["global"].index("charge_ddec6_dipole_mag")
    miss_col = names["global"].index("missing_charge_ddec6")

    # Closed-shell singlets received 0.0 for spin_ddec6
    for rks_key in ("orca5_rks", "orca6_rks"):
        assert graphs[rks_key]["global"].feat[0, miss_col] == 0.0
        assert (graphs[rks_key]["atom"].feat[:, spin_col] == 0.0).all()

    # Open-shell skipped molecule received NaN for spin_ddec6 and charge_ddec6_dipole_mag
    assert graphs["orca5_uks"]["global"].feat[0, miss_col] == 1.0
    assert math.isnan(float(graphs["orca5_uks"]["global"].feat[0, dip_col]))
    assert all(math.isnan(v) for v in graphs["orca5_uks"]["atom"].feat[:, spin_col].tolist())
