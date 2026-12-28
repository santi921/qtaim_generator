"""Tests for create_files reaction-mode script generation."""

import json

import pytest

from qtaim_gen.source.scripts.create_files import main as create_files_main


def _sample_mol_dict():
    return {
        "charge": 0,
        "spin_multiplicity": 1,
        "sites": [
            {"element": "H", "xyz": [0.0, 0.0, 0.0]},
            {"element": "H", "xyz": [0.0, 0.0, 0.74]},
        ],
    }


@pytest.mark.parametrize("molden", [False, True])
def test_create_files_reaction_mode_paths(tmp_path, molden):
    root_dir = tmp_path / "rxn_root"
    root_dir.mkdir()
    rxn_id = "rxn_42"

    reactions = [
        {
            "reaction_id": rxn_id,
            "reactant_molecule_graph": {"molecule": _sample_mol_dict()},
            "product_molecule_graph": {"molecule": _sample_mol_dict()},
        }
    ]
    rxn_json = root_dir / "reactions.json"
    rxn_json.write_text(json.dumps(reactions))

    options_qm = {
        "functional": "wB97X-D3",
        "basis": "def2-SVP",
        "multiwfn_cmd": "Multiwfn",
        "multiwfn_options_file": "multiwfn_opts.txt",
    }
    opts_path = tmp_path / "options_qm.json"
    opts_path.write_text(json.dumps(options_qm))

    argv = [
        "-reaction",
        "-parser",
        "Multiwfn",
        "-file",
        "reactions.json",
        "-root",
        f"{root_dir}/",
        "-options_qm_file",
        str(opts_path),
    ]
    if molden:
        argv.append("--molden_sub")

    rc = create_files_main(argv)
    assert rc == 0

    for side in ("reactants", "products"):
        side_dir = root_dir / "QTAIM" / rxn_id / side
        input_in = side_dir / "input.in"
        props_sh = side_dir / "props.sh"
        assert input_in.is_file()
        assert props_sh.is_file()

        script_text = props_sh.read_text()
        expected_wfn = "input.molden.input" if molden else "input.wfn"
        assert str(side_dir / expected_wfn) in script_text
        assert str(side_dir / rxn_id / expected_wfn) not in script_text

        if molden:
            assert f"orca_2mkl {side_dir}/input -molden" in script_text
        else:
            assert "orca_2mkl" not in script_text
