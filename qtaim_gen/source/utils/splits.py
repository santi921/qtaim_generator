"""
Train/val/test splitting utilities for graph LMDB files.

Provides pure partition functions (testable without LMDB) and an LMDB I/O
wrapper that copies key-value pairs into separate split LMDB files.
"""

import hashlib
import os
import pickle
import random
from dataclasses import dataclass
from typing import Literal

import lmdb


SPLIT_NAMES = ("train", "val", "test")
METADATA_KEYS = {
    "length",
    "length_chunk",
    "scaled",
    "scaler_finalized",
    "processed_source_keys",
    "feature_names",
    "feature_size",
    "target_dict",
    "element_set",
    "allowed_ring_size",
    "allowed_charges",
    "allowed_spins",
    "extra_dataset_info",
    "log_scale_features",
    "split_name",
}
_SCHEMA_META_KEYS = (
    b"feature_names",
    b"feature_size",
    b"target_dict",
    b"element_set",
    b"allowed_ring_size",
    b"allowed_charges",
    b"allowed_spins",
    b"extra_dataset_info",
)


@dataclass(frozen=True)
class SplitConfig:
    method: Literal["random", "composition"]
    ratios: tuple[float, float, float]
    seed: int = 42

    def __post_init__(self):
        if len(self.ratios) != 3:
            raise ValueError(f"split_ratios must have exactly 3 values, got {len(self.ratios)}")
        if any(r <= 0.0 for r in self.ratios):
            raise ValueError(f"All split_ratios must be > 0.0, got {self.ratios}")
        if abs(sum(self.ratios) - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {sum(self.ratios)}")
        if self.method not in ("random", "composition"):
            raise ValueError(f"split_method must be 'random' or 'composition', got '{self.method}'")


def partition_keys_random(
    keys: list[str],
    config: SplitConfig,
) -> dict[str, list[str]]:
    """Partition keys into train/val/test by random shuffle with seed.

    Keys are sorted lexicographically first for deterministic results
    regardless of input order.
    """
    sorted_keys = sorted(keys)
    rng = random.Random(config.seed)
    rng.shuffle(sorted_keys)

    n = len(sorted_keys)
    train_end = int(n * config.ratios[0])
    val_end = train_end + int(n * config.ratios[1])

    return {
        "train": sorted_keys[:train_end],
        "val": sorted_keys[train_end:val_end],
        "test": sorted_keys[val_end:],
    }


def assign_formula_to_split(
    formula: str,
    ratios: tuple[float, float, float],
    seed: int,
    split_names: tuple[str, ...] = SPLIT_NAMES,
) -> str:
    """Hash a single formula to a split name deterministically.

    Uses SHA-256 of "{formula}_{seed}" mapped to [0, 1) via modular
    arithmetic, then assigned to a split via cumulative ratio thresholds.
    """
    hash_input = f"{formula}_{seed}"
    hash_val = int(hashlib.sha256(hash_input.encode()).hexdigest(), 16) % 10000 / 10000.0
    cumulative = 0.0
    for i, ratio in enumerate(ratios):
        cumulative += ratio
        if hash_val < cumulative:
            return split_names[i]
    return split_names[-1]


def partition_keys_by_composition(
    keys: list[str],
    formula_map: dict[str, str],
    config: SplitConfig,
) -> dict[str, list[str]]:
    """Partition keys by molecular formula - all molecules with the same
    formula land in the same split.
    """
    formula_to_keys: dict[str, list[str]] = {}
    missing_formulas = []
    for key in keys:
        formula = formula_map.get(key)
        if formula is None:
            missing_formulas.append(key)
            continue
        formula_to_keys.setdefault(formula, []).append(key)

    if missing_formulas:
        print(f"Warning: {len(missing_formulas)} keys missing from formula_map, assigning to train")

    result: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for formula, formula_keys in formula_to_keys.items():
        split = assign_formula_to_split(formula, config.ratios, config.seed)
        result[split].extend(formula_keys)

    result["train"].extend(missing_formulas)
    return result


def build_formula_map_from_structure_lmdb(
    structure_lmdb_path: str,
) -> dict[str, str]:
    """Read a structure LMDB (single file or directory of shard LMDBs) and return {key: molecular_formula}."""
    from glob import glob

    if os.path.isdir(structure_lmdb_path):
        lmdb_files = sorted(glob(os.path.join(structure_lmdb_path, "*geom*.lmdb")))
        if not lmdb_files:
            lmdb_files = sorted(glob(os.path.join(structure_lmdb_path, "*.lmdb")))
        if not lmdb_files:
            raise FileNotFoundError(
                f"No structure LMDB files found in directory: {structure_lmdb_path}"
            )
    else:
        lmdb_files = [structure_lmdb_path]

    formula_map = {}
    for path in lmdb_files:
        env = lmdb.open(
            path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False,
        )
        try:
            with env.begin(write=False) as txn:
                for key_bytes, value_bytes in txn.cursor():
                    key_str = key_bytes.decode("ascii")
                    if key_str in METADATA_KEYS:
                        continue
                    try:
                        value = pickle.loads(value_bytes)
                        mol_graph = value["molecule_graph"]
                        formula = mol_graph.molecule.composition.formula.replace(" ", "")
                        formula_map[key_str] = formula
                    except Exception as e:
                        print(f"Warning: could not extract formula for key '{key_str}': {e}")
        finally:
            env.close()

    return formula_map


def _clean_source_id(key_str: str) -> str:
    if "'" in key_str:
        return key_str.split("'")[1]
    if '"' in key_str:
        return key_str.split('"')[1]
    return key_str


def _resolve_formula_for_graph_key(
    key_str: str,
    value_bytes: bytes,
    formula_map: dict[str, str],
    cleaned_formula_map: dict[str, str],
) -> tuple[str | None, str | None]:
    """Resolve a graph LMDB key (either named or Converter integer index) to (formula, mol_name)."""
    if key_str in formula_map:
        return formula_map[key_str], key_str

    try:
        from qtaim_embed.data.lmdb import load_graph_from_serialized

        raw = pickle.loads(value_bytes)
        if isinstance(raw, dict) and "molecule_graph" in raw:
            g = load_graph_from_serialized(raw["molecule_graph"])
            for attr in ("mol_name", "id"):
                val = getattr(g, attr, None)
                if val is not None:
                    sval = str(val)
                    if sval in formula_map:
                        return formula_map[sval], sval
                    if sval in cleaned_formula_map:
                        return cleaned_formula_map[sval], sval
    except Exception:
        pass
    return None, None


def partition_lmdb_into_splits(
    src_path: str,
    out_dir: str,
    base_name: str,
    config: SplitConfig,
    formula_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Split a graph LMDB into train/val/test LMDB files.

    Preserves converter schema metadata across every split, resolves integer
    converter keys to source molecule keys for composition splitting, and
    renumbers converter integer keys contiguously (`0..count-1`) per split so
    `LMDBMoleculeDataset` can index each split directly.
    """
    if config.method == "composition" and formula_map is None:
        raise ValueError("formula_map is required for composition-based splitting")

    env_src = lmdb.open(
        src_path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=True,
        meminit=False,
    )

    all_keys = []
    schema_meta: dict[bytes, bytes] = {}
    resolved_formula_map: dict[str, str] = {}
    resolved_source_key: dict[str, str] = {}
    cleaned_formula_map = (
        {_clean_source_id(k): v for k, v in formula_map.items()}
        if formula_map is not None
        else {}
    )

    with env_src.begin(write=False) as txn:
        for mk in _SCHEMA_META_KEYS:
            mv = txn.get(mk)
            if mv is not None:
                schema_meta[mk] = mv

        cursor = txn.cursor()
        for key_bytes, val_bytes in cursor:
            key_str = key_bytes.decode("ascii")
            if key_str in METADATA_KEYS:
                continue
            all_keys.append(key_str)
            if config.method == "composition" and formula_map is not None:
                f_str, src_name = _resolve_formula_for_graph_key(
                    key_str, val_bytes, formula_map, cleaned_formula_map
                )
                if f_str is not None:
                    resolved_formula_map[key_str] = f_str
                if src_name is not None:
                    resolved_source_key[key_str] = src_name

    print(f"Total keys to split: {len(all_keys)}")

    if config.method == "random":
        partitions = partition_keys_random(all_keys, config)
    else:
        partitions = partition_keys_by_composition(all_keys, resolved_formula_map, config)

    for name in SPLIT_NAMES:
        count = len(partitions[name])
        pct = count / len(all_keys) * 100 if all_keys else 0
        print(f"  {name}: {count} ({pct:.1f}%)")

    renumber_int_keys = bool(all_keys) and all(k.isdigit() for k in all_keys)

    split_paths = {}
    for split_name in SPLIT_NAMES:
        split_key_list = partitions[split_name]
        if not split_key_list:
            continue

        split_file = os.path.join(out_dir, f"{base_name}_{split_name}.lmdb")
        if os.path.exists(split_file):
            os.remove(split_file)
        lock_file = split_file + "-lock"
        if os.path.exists(lock_file):
            os.remove(lock_file)

        env_out = lmdb.open(
            split_file,
            map_size=int(1099511627776 * 2),
            subdir=False,
            meminit=False,
            map_async=True,
        )

        count = 0
        split_psk: set[str] = set()

        with env_src.begin(write=False) as txn_in:
            with env_out.begin(write=True) as txn_out:
                if renumber_int_keys:
                    ordered_keys = sorted(split_key_list, key=int)
                    for old_k in ordered_keys:
                        val_bytes = txn_in.get(old_k.encode("ascii"))
                        if val_bytes is None:
                            continue
                        txn_out.put(f"{count}".encode("ascii"), val_bytes)
                        if old_k in resolved_source_key:
                            split_psk.add(resolved_source_key[old_k])
                        count += 1
                else:
                    split_keys_set = set(split_key_list)
                    for key_bytes, value_bytes in txn_in.cursor():
                        key_str = key_bytes.decode("ascii")
                        if key_str in split_keys_set:
                            txn_out.put(key_bytes, value_bytes)
                            count += 1

                for mk, mv in schema_meta.items():
                    txn_out.put(mk, mv)
                if split_psk:
                    txn_out.put(b"processed_source_keys", pickle.dumps(split_psk, protocol=-1))
                txn_out.put(b"length", pickle.dumps(count, protocol=-1))
                txn_out.put(b"scaled", pickle.dumps(False, protocol=-1))
                txn_out.put(b"split_name", pickle.dumps(split_name, protocol=-1))

        env_out.sync()
        env_out.close()
        split_paths[split_name] = split_file

    env_src.close()
    return split_paths
