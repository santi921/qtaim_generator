"""Tests for the stamp-label-order CLI helper."""

import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
import pytest

from qtaim_gen.source.scripts.helpers.stamp_label_order import main as stamp_main
from qtaim_gen.source.utils.label_order import extract_stored_label_names

_MERGED_DIR = Path(__file__).parent / "test_files" / "lmdb_tests" / "generator_lmdbs_merged"


def _make_legacy_unstamped_lmdb(
    lmdb_path: str,
    target_dict: dict,
    atom_labels: np.ndarray,
    existing_extra: dict | None = None,
) -> None:
    """Create a synthetic pre-PR #97 graph LMDB without qtaim_embed dependency."""
    fake_graph = {
        "mol_name": "mol_0",
        "atom": {"labels": np.asarray(atom_labels, dtype=np.float32)},
    }
    env = lmdb.open(lmdb_path, subdir=False, map_size=10 * 1024 * 1024)
    with env.begin(write=True) as txn:
        txn.put(
            b"0",
            pickle.dumps({"molecule_graph": pickle.dumps(fake_graph, protocol=-1)}, protocol=-1),
        )
        txn.put(b"length", pickle.dumps(1, protocol=-1))
        txn.put(b"scaled", pickle.dumps(False, protocol=-1))
        txn.put(b"target_dict", pickle.dumps(target_dict, protocol=-1))
        if existing_extra is not None:
            txn.put(b"extra_dataset_info", pickle.dumps(existing_extra, protocol=-1))
    env.sync()
    env.close()


def test_dry_run_prints_values_and_does_not_modify_lmdb(tmp_path, capsys):
    lmdb_path = str(tmp_path / "legacy.lmdb")
    # Stored target_dict had ["charge_hirshfeld", "charge_mbis"], while old run
    # actually wrote columns in discovery order ["charge_mbis", "charge_hirshfeld"].
    _make_legacy_unstamped_lmdb(
        lmdb_path,
        {"atom": ["charge_hirshfeld", "charge_mbis"], "bond": [], "global": []},
        np.array([[-0.45, -0.12], [0.22, 0.06]]),
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "index_dict": {
                    "include_names": {"atom": ["charge_mbis", "charge_hirshfeld"]}
                }
            }
        )
    )

    rc = stamp_main(["--lmdb", lmdb_path, "--from_config", str(cfg_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "charge_mbis" in out
    assert "-0.45" in out
    assert "Dry run complete" in out

    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        assert txn.get(b"extra_dataset_info") is None
        # target_dict is untouched
        assert pickle.loads(txn.get(b"target_dict"))["atom"] == [
            "charge_hirshfeld",
            "charge_mbis",
        ]
    env.close()


def test_apply_writes_stamp_without_touching_target_dict_and_refuses_conflict(tmp_path):
    lmdb_path = str(tmp_path / "legacy_apply.lmdb")
    _make_legacy_unstamped_lmdb(
        lmdb_path,
        {"atom": ["charge_hirshfeld", "charge_mbis"]},
        np.array([[-0.45, -0.12], [0.22, 0.06]]),
        existing_extra={"custom_note": "keep_me"},
    )

    stamped_order = {"atom": ["charge_mbis", "charge_hirshfeld"]}
    rc = stamp_main(
        [
            "--lmdb",
            lmdb_path,
            "--label_names",
            json.dumps(stamped_order),
            "--apply",
        ]
    )
    assert rc == 0

    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        extra = pickle.loads(txn.get(b"extra_dataset_info"))
        assert extra["custom_note"] == "keep_me"
        assert extract_stored_label_names(txn.get(b"extra_dataset_info")) == stamped_order
        # target_dict MUST remain untouched
        assert pickle.loads(txn.get(b"target_dict")) == {
            "atom": ["charge_hirshfeld", "charge_mbis"]
        }
    env.close()

    # Re-applying the exact same stamp is an idempotent no-op
    assert (
        stamp_main(
            [
                "--lmdb",
                lmdb_path,
                "--label_names",
                json.dumps(stamped_order),
                "--apply",
            ]
        )
        == 0
    )

    # Attempting to overwrite with a different order raises ValueError
    with pytest.raises(ValueError, match="refusing to overwrite"):
        stamp_main(
            [
                "--lmdb",
                lmdb_path,
                "--label_names",
                json.dumps({"atom": ["charge_hirshfeld", "charge_mbis"]}),
                "--apply",
            ]
        )


def test_stamp_rejects_set_mismatch_and_width_mismatch(tmp_path):
    lmdb_path = str(tmp_path / "bad.lmdb")
    _make_legacy_unstamped_lmdb(
        lmdb_path,
        {"atom": ["charge_hirshfeld", "charge_mbis"]},
        np.array([[-0.45, -0.12, 0.99]]),  # width 3 != 2
    )

    # Set mismatch against target_dict
    with pytest.raises(ValueError, match="do not match stored target_dict"):
        stamp_main(
            [
                "--lmdb",
                lmdb_path,
                "--label_names",
                json.dumps({"atom": ["charge_hirshfeld", "charge_adch"]}),
                "--apply",
            ]
        )

    # Set matches target_dict, but first graph's labels width is 3 instead of 2
    with pytest.raises(ValueError, match="width 3 does not match 2"):
        stamp_main(
            [
                "--lmdb",
                lmdb_path,
                "--label_names",
                json.dumps({"atom": ["charge_hirshfeld", "charge_mbis"]}),
                "--apply",
            ]
        )


@pytest.mark.skipif(
    not (_MERGED_DIR / "merged_geom.lmdb").exists(),
    reason="LMDB test fixtures not available",
)
def test_stamp_enables_extending_unstamped_real_converter_lmdb(tmp_path):
    pytest.importorskip("qtaim_embed")
    from qtaim_gen.source.core.converter import GeneralConverter

    out_dir = tmp_path / "extend_legacy"
    cfg_path = out_dir / "config.json"
    old_actual_order = ["charge_mbis", "charge_hirshfeld"]

    cfg1 = {
        "chunk": -1,
        "filter_list": ["scaled", "length"],
        "restart": False,
        "allowed_ring_size": [3, 4, 5, 6, 7, 8],
        "allowed_charges": None,
        "allowed_spins": None,
        "keys_target": {"atom": list(old_actual_order), "bond": [], "global": []},
        "keys_data": {"atom": [], "bond": [], "global": ["n_atoms"]},
        "data_inputs": ["geom", "charge"],
        "charge_filter": ["mbis", "hirshfeld"],
        "charge_dipole_global": False,
        "bonding_scheme": "structural",
        "include_keys": ["orca5", "orca5_rks"],
        "lmdb_path": str(out_dir),
        "lmdb_name": "graphs.lmdb",
        "lmdb_locations": {
            "geom_lmdb": str(_MERGED_DIR / "merged_geom.lmdb"),
            "charge_lmdb": str(_MERGED_DIR / "merged_charge.lmdb"),
        },
        "n_workers": 1,
        "skip_scaling": True,
    }
    conv1 = GeneralConverter(cfg1, config_path=str(cfg_path))
    conv1.process()

    # Simulate a pre-PR #97 LMDB: strip extra_dataset_info
    env = lmdb.open(conv1.file, subdir=False, map_size=50 * 1024 * 1024)
    with env.begin(write=True) as txn:
        assert txn.delete(b"extra_dataset_info") is True
    env.sync()
    env.close()

    # Stamp from saved config.json (reads index_dict["include_names"])
    assert stamp_main(["--lmdb", conv1.file, "--from_config", str(cfg_path), "--apply"]) == 0

    # Now extending with restart=True and keys_target matching stamped order succeeds
    cfg2 = dict(cfg1)
    cfg2.pop("include_keys")
    cfg2["restart"] = True
    conv2 = GeneralConverter(cfg2, config_path=str(cfg_path))
    info2 = conv2.process(return_info=True)
    assert info2["processed_count"] == 2
    assert info2["total_count"] == 4
