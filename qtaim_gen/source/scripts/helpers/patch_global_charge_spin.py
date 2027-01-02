"""
Rewrite the global block of existing, already-scaled graph LMDBs as
[num atoms, num bonds, molecule weight, charge one-hot, spin one-hot].

Every other global column (e.g. the charge_<scheme>_dipole_mag inputs that leak
charge labels) is dropped. The result matches a fresh converter build with
charge_dipole_global=false and the same allowed_charges/allowed_spins, scaled with
a train-fit scaler: the three base columns keep their stored (train-scaled) values,
and each one-hot column is scaled with its train mean p and std sqrt(p (1 - p)),
the population statistics HeteroGraphStandardScalerIterative computes (a column
never set in train gets std 1.0 via guard_std).

Net charge and spin come from each graph's structure.lmdb record, joined on
mol_name like add_pos_z_to_graphs. A key miss, or a charge/spin outside the
allowed lists, aborts before the atomic replace.

Two steps:
  fit_onehot_stats(train graph LMDB)  -> counts, one-hot mean/std
  patch_lmdb(each graph LMDB, ...)    -> rewrite global feats + metadata in place
build_feature_scaler() writes the matching feature scaler (atom/bond untouched).
"""

from glob import glob
import os
import pickle
from typing import Sequence, Union

import lmdb
import numpy as np
import torch
from tqdm import tqdm

from qtaim_embed.data.lmdb import load_graph_from_serialized, serialize_graph
from qtaim_embed.utils.scalers import guard_std
from qtaim_gen.source.scripts.helpers.add_pos_z_to_graphs import StructureLookup, _open_readonly
from qtaim_gen.source.utils.scaling import LMDB_MAP_SIZE, _is_metadata

BASE_GLOBAL = ["num atoms", "num bonds", "molecule weight"]


def _is_charge_dipole_col(col_name: str) -> bool:
    return col_name.startswith("charge_") and col_name.endswith("_dipole_mag")


def new_global_names(allowed_charges, allowed_spins, extra_kept=()):
    """Global feature names in exact GlobalFeaturizerGraph order: base + one-hots + selected_keys."""
    return (
        BASE_GLOBAL
        + ["charge one hot"] * len(allowed_charges)
        + ["spin one hot"] * len(allowed_spins)
        + list(extra_kept)
    )


def charge_spin(lookup: StructureLookup, mol_name: str):
    raw = lookup._get_raw(mol_name)
    if raw is None:
        raise RuntimeError(f"mol_name {mol_name!r} not found in any structure LMDB")
    rec = pickle.loads(raw)
    return int(rec["charge"]), int(rec["spin"])


def onehot(charge, spin, allowed_charges, allowed_spins, mol_name=""):
    if charge not in allowed_charges or spin not in allowed_spins:
        raise RuntimeError(f"{mol_name!r}: charge {charge} / spin {spin} outside the allowed lists")
    v = np.zeros(len(allowed_charges) + len(allowed_spins))
    v[allowed_charges.index(charge)] = 1.0
    v[len(allowed_charges) + allowed_spins.index(spin)] = 1.0
    return v


def _iter_graphs(path, desc):
    env = _open_readonly(path)
    try:
        with env.begin(write=False) as txn:
            total = txn.stat()["entries"]
            for k, v in tqdm(txn.cursor(), total=total, desc=desc, unit="graph"):
                yield k, v
    finally:
        env.close()


def _resolve_train_paths(train_lmdb: Union[str, os.PathLike, Sequence[str]]) -> list[str]:
    if isinstance(train_lmdb, (str, os.PathLike)):
        p = str(train_lmdb)
        if os.path.isdir(p):
            shards = sorted(glob(os.path.join(p, "*.lmdb")))
            if not shards:
                raise FileNotFoundError(f"No .lmdb files found in train directory: {p}")
            return shards
        return [p]
    out: list[str] = []
    for item in train_lmdb:
        out.extend(_resolve_train_paths(item))
    return out


def _read_global_feature_names(lmdb_path: str) -> list[str]:
    src = _open_readonly(lmdb_path)
    try:
        with src.begin(write=False) as t:
            raw_fn = t.get(b"feature_names")
            if raw_fn is None:
                raise RuntimeError(f"{lmdb_path}: missing b'feature_names' metadata")
            meta_names = pickle.loads(raw_fn)
    finally:
        src.close()
    return list(meta_names["global"])


def _compute_keep_indices(old: list[str], lmdb_path: str) -> tuple[list[int], list[str]]:
    if old[:3] != BASE_GLOBAL:
        raise RuntimeError(f"{lmdb_path}: global names start {old[:3]}, expected {BASE_GLOBAL}")
    keep_idx = [0, 1, 2]
    extra_kept: list[str] = []
    for idx in range(3, len(old)):
        col = old[idx]
        if _is_charge_dipole_col(col):
            continue
        if col in ("charge one hot", "spin one hot"):
            raise RuntimeError(
                f"{lmdb_path}: unexpected pre-existing '{col}' column in {old}"
            )
        keep_idx.append(idx)
        extra_kept.append(col)
    return keep_idx, extra_kept


def fit_onehot_stats(train_lmdb, lookup, allowed_charges, allowed_spins):
    """Count charge/spin over one or more train graph LMDBs; return n, counts, one-hot mean and std."""
    train_paths = _resolve_train_paths(train_lmdb)
    if not train_paths:
        raise ValueError("train_lmdb must provide at least one LMDB path")
    old_global = _read_global_feature_names(train_paths[0])
    keep_idx, extra_kept = _compute_keep_indices(old_global, train_paths[0])

    counts = np.zeros(len(allowed_charges) + len(allowed_spins))
    n = 0
    for path in train_paths:
        for k, v in _iter_graphs(path, "fit " + os.path.basename(path)):
            if _is_metadata(k, set()):
                continue
            obj = pickle.loads(v)
            g = load_graph_from_serialized(obj["molecule_graph"] if isinstance(obj, dict) else obj)
            q, s = charge_spin(lookup, g.mol_name)
            counts += onehot(q, s, allowed_charges, allowed_spins, g.mol_name)
            n += 1
    if n == 0:
        raise RuntimeError(f"Cannot fit one-hot stats: 0 graphs found in {train_paths}")
    mean = counts / n
    std = guard_std(torch.tensor(np.sqrt(np.clip(mean - mean ** 2, 0.0, None)), dtype=torch.float64),
                    torch.tensor(mean, dtype=torch.float64)).numpy()
    return {
        "n_graphs": n,
        "counts": counts.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "allowed_charges": list(allowed_charges),
        "allowed_spins": list(allowed_spins),
        "keep_idx": keep_idx,
        "extra_kept": extra_kept,
    }


def build_feature_scaler(old_path, out_path, stats):
    """Old feature scaler with global = base[:3] + one-hot stats + non-dipole extra globals."""
    d = torch.load(old_path, weights_only=False)
    n_old = int(d["dict_node_sizes"]["global"])
    if n_old != stats["n_graphs"]:
        raise RuntimeError(f"old scaler saw {n_old} global nodes, one-hot stats saw {stats['n_graphs']} train graphs")
    extra_idx = stats.get("keep_idx", [0, 1, 2])[3:]
    m = torch.tensor(stats["mean"], dtype=torch.float64)
    s = torch.tensor(stats["std"], dtype=torch.float64)
    c = torch.tensor(stats["counts"], dtype=torch.float64)
    old_mean = d["mean"]["global"].to(torch.float64)
    old_std = d["std"]["global"].to(torch.float64)
    d["mean"]["global"] = torch.cat([old_mean[:3], m, old_mean[extra_idx]])
    d["std"]["global"] = torch.cat([old_std[:3], s, old_std[extra_idx]])
    if d.get("sum_x2") and "global" in d["sum_x2"]:
        old_sx2 = d["sum_x2"]["global"].to(torch.float64)
        d["sum_x2"]["global"] = torch.cat([old_sx2[:3], c, old_sx2[extra_idx]])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(d, out_path)
    return d


def patch_lmdb(graph_lmdb, lookup, stats, batch_size=2000, dry_run=False):
    """Rewrite each graph's global feat and the LMDB metadata in place. Returns counts."""
    ac, asp = stats["allowed_charges"], stats["allowed_spins"]
    mean = np.asarray(stats["mean"])
    std = np.asarray(stats["std"])

    src = _open_readonly(graph_lmdb)
    try:
        with src.begin(write=False) as t:
            raw_fn = t.get(b"feature_names")
            if raw_fn is None:
                raise RuntimeError(f"{graph_lmdb}: missing b'feature_names' metadata")
            meta_names = pickle.loads(raw_fn)
    finally:
        src.close()

    old = list(meta_names["global"])
    expected_extra = stats.get("extra_kept", [])
    names_new = new_global_names(ac, asp, extra_kept=expected_extra)
    if old == names_new:
        return {"patched": 0, "already_patched": True}
    keep_idx, extra_kept = _compute_keep_indices(old, graph_lmdb)
    if "extra_kept" in stats and extra_kept != expected_extra:
        raise RuntimeError(
            f"{graph_lmdb}: kept non-dipole globals {extra_kept} do not match train stats {expected_extra}"
        )
    names_new = new_global_names(ac, asp, extra_kept=extra_kept)
    meta_names = {**meta_names, "global": names_new}
    meta_new = {
        b"feature_names": meta_names,
        b"feature_size": {nt: len(v) for nt, v in meta_names.items()},
        b"allowed_charges": list(ac),
        b"allowed_spins": list(asp),
    }

    tmp = graph_lmdb + ".globalcs.tmp"
    for p in (tmp, tmp + "-lock"):
        if os.path.exists(p):
            os.remove(p)
    dst = None if dry_run else lmdb.open(tmp, map_size=LMDB_MAP_SIZE, subdir=False, meminit=False, map_async=True)
    buf, patched = [], 0

    def flush():
        if buf and not dry_run:
            with dst.begin(write=True) as w:
                for kk, vv in buf:
                    w.put(kk, vv)
        buf.clear()

    try:
        for k, v in _iter_graphs(graph_lmdb, os.path.basename(graph_lmdb)):
            if _is_metadata(k, set()):
                buf.append((k, pickle.dumps(meta_new[k], protocol=-1) if k in meta_new else v))
                continue
            obj = pickle.loads(v)
            is_dict = isinstance(obj, dict)
            g = load_graph_from_serialized(obj["molecule_graph"] if is_dict else obj)
            feat = g["global"].feat
            if feat.shape[1] != len(old):
                raise RuntimeError(f"{g.mol_name!r}: global width {feat.shape[1]} != metadata {len(old)}")
            q, s = charge_spin(lookup, g.mol_name)
            oh = torch.tensor((onehot(q, s, ac, asp, g.mol_name) - mean) / std, dtype=feat.dtype).unsqueeze(0)
            extra_idx = keep_idx[3:]
            g["global"].feat = torch.cat([feat[:, :3], oh, feat[:, extra_idx]], dim=1)
            b = serialize_graph(g, ret=True)
            buf.append((k, pickle.dumps({"molecule_graph": b} if is_dict else b, protocol=-1)))
            patched += 1
            if len(buf) >= batch_size:
                flush()
        flush()
    except Exception:
        if dst is not None:
            dst.close()
            for p in (tmp, tmp + "-lock"):
                if os.path.exists(p):
                    os.remove(p)
        raise

    if not dry_run:
        dst.sync()
        dst.close()
        os.replace(tmp, graph_lmdb)
        if os.path.exists(tmp + "-lock"):
            os.remove(tmp + "-lock")
    return {"patched": patched, "already_patched": False}
