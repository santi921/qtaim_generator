"""
Add atomic dipole vector labels and the raw Becke charge to existing, already
scaled graph LMDBs, writing a NEW LMDB per source. The source is only read.

Per graph (joined on mol_name, like add_pos_z_to_graphs):
  atom.vec_labels            float32 (n_atoms, 2, 3), a.u., [hirshfeld, becke], NaN = missing
  atom.labels                one more column, charge_becke_raw = Z - becke_fuzzy_density,
                             standardized with the train statistics from fit_label_stats
  global.net_charge          int64 (1,)
  global.spin_multiplicity   int64 (1,)
Metadata: target_dict and extra_dataset_info["label_names"] list the label columns in
their stored order plus charge_becke_raw; extra_dataset_info also gets
vector_label_names, vector_label_scale and vector_label_units.

The result matches a fresh GeneralConverter build with atom_vector_labels=true and
charge_becke_raw as the last atom target, scaled with its own train-fit scaler
(tests/test_patch_atom_vector_labels.py).

The stored label order is taken from extra_dataset_info["label_names"], or from the
label_names argument for LMDBs written before that stamp existed. Either way the
first verify_n graphs are unscaled and compared with charge.lmdb, column by column;
a mismatch aborts, so a wrong order cannot be written into the new metadata.

Steps:
  fit_label_stats(train graph LMDB(s))      -> vector scales, raw Becke mean/std, coverage
  build_label_scaler(old scaler, out, stats) -> label scaler with the extra column
  patch_lmdb(src, dst, ...)                  -> the new LMDB

A missing charge record, an element mismatch between the fuzzy record and the graph,
or an unscaled source aborts. A record without an atomic_dipole block is not an error:
its vectors are NaN and it is counted in the returned coverage. The raw Becke charges
of a graph are kept only if every atom has a population and they add up to the net
charge within charge_sum_tol (utils/atom_vector_labels.checked_raw_becke_charges);
otherwise the whole column is NaN for that graph and it is counted.
"""

import os
import pickle
from typing import Optional, Sequence

import lmdb
import numpy as np
import torch
from tqdm import tqdm

from qtaim_embed.data.lmdb import load_graph_from_serialized, serialize_graph
from qtaim_embed.utils.scalers import guard_std
from qtaim_gen.source.scripts.helpers.add_pos_z_to_graphs import StructureLookup, _open_readonly
from qtaim_gen.source.scripts.helpers.patch_global_charge_spin import _resolve_train_paths, charge_spin
from qtaim_gen.source.utils.atom_vector_labels import (
    CHARGE_SUM_TOL,
    RAW_BECKE_NAME,
    VECTOR_LABEL_NAMES,
    VECTOR_LABEL_UNITS,
    atomic_dipole_vectors,
    attach_vector_labels,
    checked_raw_becke_charges,
)
from qtaim_gen.source.utils.label_order import (
    build_extra_dataset_info,
    extract_stored_label_names,
    normalize_label_names,
    resolve_effective_label_names,
)
from qtaim_gen.source.utils.scaling import LMDB_MAP_SIZE, _is_metadata

# a second, loose threshold reported next to charge_sum_tol: it separates garbage
# populations (missing ECP core, overflow) from ordinary integration error
LOOSE_SUM_TOL = 0.5


def _record(lookup: StructureLookup, mol_name: str):
    raw = lookup._get_raw(mol_name)
    return None if raw is None else pickle.loads(raw)


def _targets_for_graph(graph, struct_lookup, charge_lookup, fuzzy_lookup, tol):
    """Targets for one graph: dict with vec (n, T, 3) float32, q (n,) float64 raw Becke
    (all NaN unless usable), the charge record, net charge, multiplicity and the
    raw Becke status fields."""
    atom = graph["atom"]
    n = atom.num_nodes
    if "z" not in atom:
        raise RuntimeError(f"{graph.mol_name!r}: graph has no atom.z; run add_pos_z_to_graphs first")
    rec_c = _record(charge_lookup, graph.mol_name)
    if rec_c is None:
        raise RuntimeError(f"mol_name {graph.mol_name!r} not found in any charge LMDB")
    charge, spin = charge_spin(struct_lookup, graph.mol_name)
    rec_f = _record(fuzzy_lookup, graph.mol_name)
    q, z_rec, status, sum_error = checked_raw_becke_charges(rec_f, n, charge, tol)
    listed = z_rec > 0
    if (z_rec[listed] != atom.z.numpy()[listed]).any():
        raise RuntimeError(
            f"{graph.mol_name!r}: elements in the fuzzy record do not match the graph's atom order"
        )
    return {"vec": atomic_dipole_vectors(rec_c, n), "q": q, "rec_c": rec_c, "charge": charge, "spin": spin,
            "no_fuzzy": rec_f is None, "status": status, "sum_error": sum_error}


def _iter_graph_items(path, desc):
    env = _open_readonly(path)
    try:
        with env.begin(write=False) as txn:
            for k, v in tqdm(txn.cursor(), total=txn.stat()["entries"], desc=desc, unit="graph"):
                yield k, v
    finally:
        env.close()


def _load(value_bytes):
    obj = pickle.loads(value_bytes)
    is_dict = isinstance(obj, dict)
    return load_graph_from_serialized(obj["molecule_graph"] if is_dict else obj), is_dict


def _new_coverage():
    cov = {"graphs": 0, "atoms": 0, "graphs_no_fuzzy_record": 0, "graphs_raw_becke_missing": 0,
           "graphs_raw_becke_partial": 0, "graphs_charge_sum_off": 0, "graphs_charge_sum_error_gt_0p5": 0,
           "atoms_raw_becke_nan": 0, "max_charge_sum_error": 0.0, "max_charge_sum_error_kept": 0.0}
    for name in VECTOR_LABEL_NAMES:
        cov[f"graphs_no_{name}"] = 0
        cov[f"atoms_{name}_nan"] = 0
    return cov


def _count(cov, tg):
    """Add one graph's targets (from _targets_for_graph) to the coverage counters."""
    vec, q, status, err = tg["vec"], tg["q"], tg["status"], tg["sum_error"]
    cov["graphs"] += 1
    cov["atoms"] += len(q)
    cov["graphs_no_fuzzy_record"] += int(tg["no_fuzzy"])
    cov["graphs_raw_becke_missing"] += int(status == "missing")
    cov["graphs_raw_becke_partial"] += int(status == "partial")
    cov["graphs_charge_sum_off"] += int(status == "sum_off")
    cov["atoms_raw_becke_nan"] += int(np.isnan(q).sum())
    for t, name in enumerate(VECTOR_LABEL_NAMES):
        bad = ~np.isfinite(vec[:, t]).all(axis=1)
        cov[f"atoms_{name}_nan"] += int(bad.sum())
        cov[f"graphs_no_{name}"] += int(bad.all())
    if np.isfinite(err):
        cov["max_charge_sum_error"] = max(cov["max_charge_sum_error"], err)
        cov["graphs_charge_sum_error_gt_0p5"] += int(err > LOOSE_SUM_TOL)
        if status == "ok":
            cov["max_charge_sum_error_kept"] = max(cov["max_charge_sum_error_kept"], err)


def fit_label_stats(train_lmdb, struct_lookup, charge_lookup, fuzzy_lookup, charge_sum_tol=CHARGE_SUM_TOL):
    """Train statistics: one scale per vector target and mean/std of the raw Becke charge.

    The vector scale is the RMS component over atoms with a finite vector (no mean
    shift). The raw Becke mean and population std (guard_std) are taken over the
    atoms that keep a label: graphs whose raw Becke charges fail the charge_sum_tol
    check are all NaN before they get here and count neither as values nor as atoms.
    That is what a fresh build with missing_data_strategy "skip" fits, since it drops
    those graphs. (A "sentinel" build keeps them and its iterative scaler counts each
    NaN as 0.0, so its statistics differ slightly.)
    """
    sum_sq = np.zeros(len(VECTOR_LABEL_NAMES))
    n_vec = np.zeros(len(VECTOR_LABEL_NAMES))
    q_sum = q_sum2 = 0.0
    q_n = 0
    cov = _new_coverage()
    for path in _resolve_train_paths(train_lmdb):
        for k, v in _iter_graph_items(path, "fit " + os.path.basename(path)):
            if _is_metadata(k, set()):
                continue
            g, _ = _load(v)
            tg = _targets_for_graph(g, struct_lookup, charge_lookup, fuzzy_lookup, charge_sum_tol)
            vec, q = tg["vec"], tg["q"]
            _count(cov, tg)
            for t in range(len(VECTOR_LABEL_NAMES)):
                ok = np.isfinite(vec[:, t]).all(axis=1)
                sum_sq[t] += float((vec[ok, t].astype(np.float64) ** 2).sum())
                n_vec[t] += int(ok.sum())
            q_ok = q[np.isfinite(q)]
            q_sum += float(q_ok.sum())
            q_sum2 += float((q_ok ** 2).sum())
            q_n += int(q_ok.size)
    n = cov["atoms"]
    if n == 0:
        raise RuntimeError(f"Cannot fit label stats: 0 graphs found in {train_lmdb}")
    if (n_vec == 0).any():
        raise RuntimeError(f"No finite atomic dipoles for {VECTOR_LABEL_NAMES} in {train_lmdb}: {n_vec}")
    if q_n == 0:
        raise RuntimeError(f"No usable raw Becke charge in {train_lmdb}")
    mean = q_sum / q_n
    std = guard_std(
        torch.tensor([np.sqrt(max(q_sum2 / q_n - mean ** 2, 0.0))], dtype=torch.float64),
        torch.tensor([mean], dtype=torch.float64),
    )
    return {
        "n_graphs": cov["graphs"],
        "n_atoms": n,
        "vector_label_names": list(VECTOR_LABEL_NAMES),
        "vector_label_scale": np.sqrt(sum_sq / (3.0 * n_vec)).tolist(),
        "raw_becke_mean": mean,
        "raw_becke_std": float(std[0]),
        "raw_becke_sum_x2": q_sum2,
        "raw_becke_n_atoms": q_n,
        "charge_sum_tol": charge_sum_tol,
        "coverage": cov,
    }


def build_label_scaler(old_path, out_path, stats):
    """Old label scaler with the raw Becke column appended to the atom statistics."""
    d = torch.load(old_path, weights_only=False)
    n_old = int(d["dict_node_sizes"]["atom"])
    if n_old != stats["n_atoms"]:
        raise RuntimeError(f"old label scaler saw {n_old} atoms, the fit saw {stats['n_atoms']}")
    for key, val in (("mean", stats["raw_becke_mean"]), ("std", stats["raw_becke_std"]),
                     ("sum_x2", stats["raw_becke_sum_x2"])):
        if d.get(key) and "atom" in d[key]:
            old = d[key]["atom"].to(torch.float64)
            d[key]["atom"] = torch.cat([old, torch.tensor([val], dtype=torch.float64)])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(d, out_path)
    return d


def _verify_label_order(graph, rec_charge, names, mean, std, atol):
    """Unscale the stored charge columns and compare with the charge record, by name."""
    labels = graph["atom"].labels.to(torch.float64) * std + mean
    for col, name in enumerate(names):
        if not name.startswith("charge_"):
            continue
        block = (rec_charge.get(name[len("charge_"):]) or {}).get("charge") or {}
        for key, val in block.items():
            idx = int(key.split("_")[0]) - 1
            stored = float(labels[idx, col])
            if np.isfinite(val) and np.isfinite(stored) and abs(stored - float(val)) > atol:
                raise RuntimeError(
                    f"{graph.mol_name!r}: label column {col} is not {name!r} "
                    f"(atom {key}: stored {stored:.6f}, charge.lmdb {float(val):.6f}); "
                    f"the label order {names} is wrong for this LMDB"
                )


def patch_lmdb(
    src_lmdb: str,
    dst_lmdb: str,
    struct_lookup: StructureLookup,
    charge_lookup: StructureLookup,
    fuzzy_lookup: StructureLookup,
    stats: dict,
    old_label_scaler: str,
    label_names: Optional[Sequence[str]] = None,
    verify_n: int = 200,
    verify_atol: float = 1e-4,
    batch_size: int = 2000,
    dry_run: bool = False,
):
    """Write dst_lmdb = src_lmdb + vector labels + raw Becke column. Returns coverage counts."""
    if os.path.abspath(src_lmdb) == os.path.abspath(dst_lmdb):
        raise ValueError("dst_lmdb must differ from src_lmdb; the source is never modified")

    src = _open_readonly(src_lmdb)
    try:
        with src.begin(write=False) as t:
            extra_raw = t.get(b"extra_dataset_info")
            target_raw = t.get(b"target_dict")
            scaled_raw = t.get(b"scaled")
    finally:
        src.close()
    if target_raw is None:
        raise RuntimeError(f"{src_lmdb}: missing b'target_dict' metadata")
    # the new label column is written standardized and the order check unscales the old ones
    if scaled_raw is None or pickle.loads(scaled_raw) is not True:
        raise ValueError(f"{src_lmdb}: not a scaled graph LMDB (b'scaled' is not True); scale it first")
    target_dict = pickle.loads(target_raw)
    if label_names is None:
        label_names = resolve_effective_label_names(extra_raw, target_raw, context=src_lmdb).get("atom", [])
    names = [str(n) for n in label_names]
    if sorted(names) != sorted(normalize_label_names(target_dict).get("atom", [])):
        raise ValueError(f"{src_lmdb}: label_names {names} are not the stored atom targets {target_dict.get('atom')}")
    if RAW_BECKE_NAME in names:
        raise RuntimeError(f"{src_lmdb}: already carries {RAW_BECKE_NAME}; patch the unpatched source")

    if os.path.exists(dst_lmdb):
        done = _open_readonly(dst_lmdb)
        try:
            with done.begin(write=False) as t:
                dst_extra = pickle.loads(t.get(b"extra_dataset_info") or pickle.dumps({}))
        finally:
            done.close()
        if "vector_label_names" in dst_extra:
            return {"patched": 0, "already_patched": True}
        raise FileExistsError(f"{dst_lmdb} exists and is not a patched LMDB")

    new_names = names + [RAW_BECKE_NAME]
    new_target = {**target_dict, "atom": new_names}
    # other node types keep their stamped order where there is one, else target_dict's
    stored_names = {**normalize_label_names(target_dict), **(extract_stored_label_names(extra_raw) or {})}
    extra = build_extra_dataset_info({**stored_names, "atom": new_names}, extra_raw)
    extra["vector_label_names"] = {"atom": list(stats["vector_label_names"])}
    extra["vector_label_scale"] = {"atom": list(stats["vector_label_scale"])}
    extra["vector_label_units"] = VECTOR_LABEL_UNITS
    meta_new = {b"target_dict": new_target, b"extra_dataset_info": extra}

    scaler = torch.load(old_label_scaler, weights_only=False)
    mean, std = scaler["mean"]["atom"].to(torch.float64), scaler["std"]["atom"].to(torch.float64)
    if len(mean) != len(names):
        raise RuntimeError(f"{old_label_scaler}: {len(mean)} atom label columns, LMDB has {len(names)}")
    if "charge_sum_tol" not in stats:
        raise ValueError(
            "stats were fitted by a version without the charge-sum check; rerun fit_label_stats "
            "so the statistics match the labels this version writes"
        )
    q_mean, q_std = stats["raw_becke_mean"], stats["raw_becke_std"]
    tol = stats["charge_sum_tol"]

    tmp = dst_lmdb + ".tmp"
    for p in (tmp, tmp + "-lock"):
        if os.path.exists(p):
            os.remove(p)
    dst = None
    if not dry_run:
        os.makedirs(os.path.dirname(dst_lmdb) or ".", exist_ok=True)
        dst = lmdb.open(tmp, map_size=LMDB_MAP_SIZE, subdir=False, meminit=False, map_async=True)
    buf, seen_meta = [], set()
    cov = _new_coverage()

    def flush():
        if buf and not dry_run:
            with dst.begin(write=True) as w:
                for kk, vv in buf:
                    w.put(kk, vv)
        buf.clear()

    try:
        for k, v in _iter_graph_items(src_lmdb, os.path.basename(src_lmdb)):
            if _is_metadata(k, set()):
                seen_meta.add(k)
                buf.append((k, pickle.dumps(meta_new[k], protocol=-1) if k in meta_new else v))
                continue
            g, is_dict = _load(v)
            labels = g["atom"].labels
            if labels.shape[1] != len(names):
                raise RuntimeError(f"{g.mol_name!r}: {labels.shape[1]} label columns, metadata has {len(names)}")
            tg = _targets_for_graph(g, struct_lookup, charge_lookup, fuzzy_lookup, tol)
            if cov["graphs"] < verify_n:
                _verify_label_order(g, tg["rec_c"], names, mean, std, verify_atol)
            _count(cov, tg)
            q_scaled = torch.as_tensor((tg["q"] - q_mean) / q_std, dtype=labels.dtype).unsqueeze(1)
            g["atom"].labels = torch.cat([labels, q_scaled], dim=1)
            attach_vector_labels(g, tg["vec"], tg["charge"], tg["spin"])
            b = serialize_graph(g, ret=True)
            buf.append((k, pickle.dumps({"molecule_graph": b} if is_dict else b, protocol=-1)))
            if len(buf) >= batch_size:
                flush()
        for k in meta_new.keys() - seen_meta:
            buf.append((k, pickle.dumps(meta_new[k], protocol=-1)))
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
        os.replace(tmp, dst_lmdb)
        if os.path.exists(tmp + "-lock"):
            os.remove(tmp + "-lock")
    return {"patched": cov["graphs"], "already_patched": False, **cov}


def vector_label_scale_from_lmdbs(lmdb_paths: Sequence[str]) -> list:
    """RMS component per vector target read from graphs that already carry vec_labels
    (the scale for a fresh converter build; equals fit_label_stats on the same graphs)."""
    sum_sq = n_vec = None
    for path in lmdb_paths:
        for k, v in _iter_graph_items(path, "scale " + os.path.basename(path)):
            if _is_metadata(k, set()):
                continue
            vec = _load(v)[0]["atom"].vec_labels.to(torch.float64)
            if sum_sq is None:
                sum_sq, n_vec = torch.zeros(vec.shape[1], dtype=torch.float64), torch.zeros(vec.shape[1])
            ok = torch.isfinite(vec).all(dim=2)
            sum_sq += (torch.nan_to_num(vec) ** 2 * ok.unsqueeze(2)).sum(dim=(0, 2))
            n_vec += ok.sum(dim=0)
    if sum_sq is None or (n_vec == 0).any():
        raise RuntimeError(f"no finite vec_labels in {list(lmdb_paths)}")
    return torch.sqrt(sum_sq / (3.0 * n_vec)).tolist()
