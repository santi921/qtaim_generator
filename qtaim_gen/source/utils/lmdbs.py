import os
import lmdb
import json
import logging
import pickle
from typing import Dict, List, Tuple, Any, Optional, Union
from glob import glob
from dataclasses import dataclass
import numpy as np
from pymatgen.core import Molecule
from pymatgen.analysis.graphs import MoleculeGraph

logger = logging.getLogger(__name__)

from qtaim_gen.source.utils.io import (
    get_bonds_from_coords,
    parse_orca_inp_to_molecule_data,
)
from qtaim_gen.source.core.parse_qtaim import (
    get_spin_charge_from_orca_inp,
    orca_inp_to_dict,
)
from qtaim_gen.source.core.parse_orca import ORCA_PARSER_VERSION


# Left out of qtaim.lmdb and graph features. Multiwfn 3.8(dev) builds 2024-Oct-6 and 2025-Jun-26 give
# different delta_g_promolecular (IGM, promolecular density) for every element, and OMol4M mixes both
# builds; every other qtaim field agrees. delta_g_hirsh (IGMH, the real density) is the alternative.
DROPPED_QTAIM_FIELDS = ("delta_g_promolecular",)


def drop_qtaim_fields(record: dict) -> dict:
    """The qtaim.json record without the DROPPED_QTAIM_FIELDS at any critical point,
    and without its "_meta" provenance block (not a critical point; qtaim.lmdb keeps
    the CP-keyed schema every reader expects)."""
    return {k: ({f: x for f, x in v.items() if f not in DROPPED_QTAIM_FIELDS} if isinstance(v, dict) else v)
            for k, v in record.items() if k != "_meta"}


class StaleOrcaParseError(ValueError):
    """orca.json was written by an older parser than the caller requires."""


def _derive_lmdb_key(folder_path: str, root_dir: str) -> str:
    """Derive a deterministic LMDB key from a job folder path.

    For folder-list mode: key = relpath(folder, root_dir) with os.sep replaced by '__'.
    Falls back to the absolute path (encoded the same way, leading sep stripped) when
    the folder is not under root_dir.

    Examples:
        root='/data/omol/', folder='/data/omol/sub/job/step0' -> 'sub__job__step0'
        root='/data/foo/',  folder='/elsewhere/job'           -> 'elsewhere__job' (warns)
    """
    norm_root = os.path.normpath(root_dir)
    norm_folder = os.path.normpath(folder_path)
    rel = os.path.relpath(norm_folder, norm_root)
    if rel == ".." or rel.startswith(".." + os.sep):
        logger.warning(
            "folder '%s' is not under root_dir '%s'; using absolute-path key fallback.",
            folder_path,
            root_dir,
        )
        rel = norm_folder.lstrip(os.sep)
    return rel.replace(os.sep, "__")


def convert_inp_to_xyz(orca_path, output_path):
    """
    Convert an ORCA input file to an XYZ file.
    Takes:
        orca_path: path to ORCA input file
        output_path: path to write XYZ file to
    Returns:
        None
    """
    charge, spin = get_spin_charge_from_orca_inp(orca_path)
    pos = orca_inp_to_dict(orca_path)

    mol_dict = {"mol": pos, "charge": charge, "spin": spin}

    n_atoms = len(mol_dict["mol"])

    xyz_str = "{}\n".format(n_atoms)
    spin_charge_line = "{} {}\n".format(mol_dict["charge"], mol_dict["spin"])
    xyz_str += spin_charge_line
    # write the atom positions
    for ind, atom in mol_dict["mol"].items():

        atom_line = "{} {} {} {}\n".format(
            atom["element"], atom["pos"][0], atom["pos"][1], atom["pos"][2]
        )
        xyz_str += atom_line

    with open(output_path, "w") as f:
        f.write(xyz_str)


def running_average(
    old_avg: float, new_value: float, n: int, n_new: Optional[int] = 1
) -> float:
    """simple running average
    Args:
        old_avg (float): old average
        new_value (float): new value
        n (int): number of samples
        n_new (Optional[int]): number of new samples
    """
    return old_avg + (new_value - old_avg) * n_new / n


def write_lmdb(
    data: dict[dict],
    lmdb_dir: str,
    lmdb_name: str,
    global_values: Optional[Dict[str, float]] = {},
):
    """General method to write data to an LMDB file.
    Args:
        data (dict[dict]): Data to write to the LMDB file.
        lmdb_dir (str): Directory to write the LMDB file.
        lmdb_name (str): Name of the LMDB file.
        global_values (Optional[Dict[str, float]], optional): Global values to write to the LMDB file. Defaults to {}.
    """

    if not os.path.exists(lmdb_dir):
        os.makedirs(lmdb_dir, exist_ok=True)

    db = lmdb.open(
        os.path.join(lmdb_dir, lmdb_name),
        map_size=int(1099511627776 * 2),
        subdir=False,
        meminit=False,
        map_async=True,
    )

    # write samples
    for ind, sample in data.items():
        # print(ind)
        sample_index = ind
        txn = db.begin(write=True)
        txn.put(
            f"{sample_index}".encode("ascii"),
            pickle.dumps(sample, protocol=-1),
        )

        txn.commit()

    txn = db.begin(write=True)
    txn.put("length".encode("ascii"), pickle.dumps(len(data), protocol=-1))
    txn.commit()

    if global_values != {}:
        for key, value in global_values.items():
            txn = db.begin(write=True)
            txn.put(key.encode("ascii"), pickle.dumps(value, protocol=-1))
            txn.commit()

    db.sync()
    db.close()


def merge_lmdbs(db_paths: str, out_path: str, output_file: str):
    # Remove existing merged LMDB to avoid stale key accumulation
    merged_path = os.path.join(out_path, output_file)
    if os.path.exists(merged_path):
        os.remove(merged_path)
    merged_lock = merged_path + "-lock"
    if os.path.exists(merged_lock):
        os.remove(merged_lock)

    env_out = lmdb.open(
        merged_path,
        map_size=1099511627776 * 2,
        subdir=False,
        meminit=False,
        map_async=True,
    )

    idx = 0

    for db_path in db_paths:
        # print("merge in {}".format(db_path))
        env_in = lmdb.open(
            str(db_path),
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False,
        )

        # should set indexes so that properties do not writtent down as well.
        with env_out.begin(write=True) as txn_out, env_in.begin(write=False) as txn_in:
            cursor = txn_in.cursor()
            for key, value in cursor:
                key_str = key.decode("ascii")
                if key_str != "length":
                    # key is already bytes, use it directly
                    txn_out.put(key, value)
                    idx += 1
        env_in.close()

    # update length
    txn_out = env_out.begin(write=True)
    txn_out.put("length".encode("ascii"), pickle.dumps(idx, protocol=-1))
    txn_out.commit()

    print(f"Merged {len(db_paths)} chunks -> {os.path.join(out_path, output_file)} ({idx} keys)")

    env_out.sync()
    env_out.close()


def cleanup_lmdb_files(directory: str, pattern: str, dry_run: Optional[bool] = False):
    """
    Clean LMDB files in a directory that match a pattern.
    Args:
        directory (str): Directory to search for files.
        pattern (str): Pattern to match files.
        dry_run (Optional[bool], optional): If True, do not delete files. Defaults to False.
    """
    file_list = glob(os.path.join(directory, pattern))

    for file_path in file_list:
        try:
            if not dry_run:
                os.remove(file_path)
                # print(f"Deleted file: {file_path}")
            else:
                print(f"Dry run, would delete file: {file_path}")
        except OSError as e:
            print(f"Error deleting file: {file_path}. {str(e)}")


def split_list(lst: list, chunk_size: int):
    """Split without overlap"""
    # print(lst)
    if chunk_size == -1:
        yield lst

    elif chunk_size < len(lst):
        for i in range(0, len(lst), chunk_size):
            # print(lst[i:i + chunk_size])
            yield lst[i : i + chunk_size]
        # for i in range(0, len(lst), chunk_size):
        #    yield lst[i:i + chunk_size]
    else:
        yield lst


def json_2_lmdbs(
    root_dir: str,
    out_dir: str,
    data_type: str,
    out_lmdb: str,
    chunk_size: int,
    clean: Optional[bool] = True,
    merge: Optional[bool] = True,
    move_files: Optional[bool] = False,
    limit: Optional[int] = None,
    shard_folders: Optional[List[str]] = None,
    folder_paths: Optional[List[str]] = None,
):
    """Converts folders of output json files to lmdb files.
    Args:
        root_dir (str): Root directory containing the json files (also used as the
            relpath prefix for key derivation in folder_paths mode).
        out_dir (str): Output directory for the lmdb files.
        data_type (str): Data type to convert. Options are "charge", "bond", "other", "qtaim".
        out_lmdb (str): Output lmdb file.
        chunk_size (int): Size of the chunks to split the data into.
        clean (Optional[bool], optional): If True, delete the json files. Defaults to False.
        move_files (Optional[bool], optional): If files were moved into separate ./generator/ folders in each job
        limit (Optional[int], optional): Limit number of files to process (for debugging).
        shard_folders (Optional[List[str]], optional): If set, only process these folder names (legacy flat-glob mode).
        folder_paths (Optional[List[str]], optional): If set, iterate this explicit list of job folder
            paths instead of globbing. LMDB keys are derived from each folder's relpath under root_dir
            (os.sep replaced by '__'). Use this for jagged hierarchies. Mutually exclusive with shard_folders.
    """
    if folder_paths is not None and shard_folders is not None:
        raise ValueError("folder_paths and shard_folders are mutually exclusive")

    chunk_ind = 1
    if folder_paths is not None:
        files_target = []
        for folder in folder_paths:
            if move_files:
                candidate = os.path.join(folder, "generator", f"{data_type}.json")
            else:
                candidate = os.path.join(folder, f"{data_type}.json")
            if os.path.exists(candidate):
                files_target.append(candidate)
    elif shard_folders is not None:
        # Only glob files from the assigned shard folders
        files_target = []
        for folder in shard_folders:
            if move_files:
                pattern = os.path.join(root_dir, folder, "generator", f"{data_type}.json")
            else:
                pattern = os.path.join(root_dir, folder, f"{data_type}.json")
            files_target.extend(glob(pattern))
    elif move_files:
        files_target = glob(
            root_dir + "*/generator/{}.json".format(data_type)
        )
    else:
        files_target = glob(root_dir + "*/{}.json".format(data_type))

    # Apply limit for debug mode
    if limit is not None:
        files_target = files_target[:min(limit, len(files_target))]

    for chunk in split_list(files_target, chunk_size):
        data_dict = {}
        for file in chunk:
            with open(file, "r") as f:
                data = json.load(f)
                if data_type == "qtaim":
                    data = drop_qtaim_fields(data)
                if folder_paths is not None:
                    # Folder-list mode: key from full job-folder relpath under root_dir
                    job_folder = os.path.dirname(os.path.dirname(file)) if move_files else os.path.dirname(file)
                    name = _derive_lmdb_key(job_folder, root_dir)
                else:
                    # Legacy mode: leaf folder name
                    # When move_files=True, path is root/job/generator/file.json -> use [-3]
                    # When move_files=False, path is root/job/file.json -> use [-2]
                    name = file.split("/")[-3] if move_files else file.split("/")[-2]
                data_dict[name] = data

        write_lmdb(data_dict, out_dir, f"{data_type}_{chunk_ind}.lmdb")
        chunk_ind += 1

    # Use [0-9]* to match only numbered chunks (e.g., charge_1.lmdb)
    # and avoid matching the shard merged file (e.g., charge_shard_0.lmdb)
    files_out = glob("{}/{}_[0-9]*.lmdb".format(out_dir, data_type))

    if merge:
        merge_lmdbs(files_out, out_dir, out_lmdb)

        cleanup_lmdb_files(
            directory=out_dir, pattern="{}_[0-9]*.lmdb".format(data_type), dry_run=not clean
        )
        cleanup_lmdb_files(
            directory=out_dir,
            pattern="{}_[0-9]*.lmdb-lock".format(data_type),
            dry_run=not clean,
        )


def inp_files_2_lmdbs(
    root_dir: str,
    out_dir: str,
    out_lmdb: str,
    chunk_size: int,
    clean: Optional[bool] = True,
    merge: Optional[bool] = True,
    limit: Optional[int] = None,
    shard_folders: Optional[List[str]] = None,
    folder_paths: Optional[List[str]] = None,
):
    """
    Converts orca inp files into lmdbs at scale.
    Args:
        root_dir (str): Root directory containing the input files (also used as the
            relpath prefix for key derivation in folder_paths mode).
        out_dir (str): Output directory for the lmdb files.
        out_lmdb (str): Output lmdb file.
        chunk_size (int): Size of the chunks to split the data into.
        clean (Optional[bool], optional): If True, delete the input files. Defaults to False.
        limit (Optional[int], optional): Limit number of files to process (for debugging).
        merge (Optional[bool], optional): If True, merge the lmdb files after creation. Defaults to True.
        shard_folders (Optional[List[str]], optional): If set, only process these folder names (legacy flat-glob mode).
        folder_paths (Optional[List[str]], optional): If set, iterate this explicit list of job folder
            paths instead of globbing. LMDB keys are derived from each folder's relpath under root_dir.
            Mutually exclusive with shard_folders.
    """
    if folder_paths is not None and shard_folders is not None:
        raise ValueError("folder_paths and shard_folders are mutually exclusive")

    if folder_paths is not None:
        files = []
        for folder in folder_paths:
            files.extend(glob(os.path.join(folder, "*.inp")))
    elif shard_folders is not None:
        files = []
        for folder in shard_folders:
            files.extend(glob(os.path.join(root_dir, folder, "*.inp")))
    else:
        files = glob(root_dir + "*/*.inp")

    # Apply limit for debug mode
    if limit is not None:
        files = files[:min(limit, len(files))]

    chunk_ind = 1

    for chunk in split_list(files, chunk_size):

        data_dict = {}

        for file in chunk:
            # Parse ORCA input directly to get species, coords, charge, spin
            species, coords, charge, spin = parse_orca_inp_to_molecule_data(file)

            # Construct pymatgen Molecule directly (no file I/O)
            molecule = Molecule(
                species=species,
                coords=coords,
                charge=charge,
                spin_multiplicity=spin,
            )

            molecule_graph = MoleculeGraph.from_empty_graph(molecule)

            if folder_paths is not None:
                identifier = _derive_lmdb_key(os.path.dirname(file), root_dir)
            else:
                identifier = file.split("/")[-2]

            # Get bonds directly from coords (no xyz file needed)
            bonds = get_bonds_from_coords(species, coords)
            for bond in bonds:
                molecule_graph.add_edge(bond[0], bond[1])

            data_dict[identifier] = {
                "molecule": molecule,
                "molecule_graph": molecule_graph,
                "ids": identifier,
                "bonds": bonds,
                "spin": int(spin),
                "charge": int(charge),
            }

        write_lmdb(data_dict, out_dir, f"geom_{chunk_ind}.lmdb")
        chunk_ind += 1

    files_out = glob("{}/geom_[0-9]*.lmdb".format(out_dir))

    if merge:
        merge_lmdbs(files_out, out_dir, out_lmdb)

        cleanup_lmdb_files(
            directory=out_dir, pattern="{}_[0-9]*.lmdb".format("geom"), dry_run=not clean
        )
        cleanup_lmdb_files(
            directory=out_dir,
            pattern="{}_[0-9]*.lmdb-lock".format("geom"),
            dry_run=not clean,
        )


def get_elements_from_structure_lmdb(structure_lmdb: lmdb.Environment) -> set:
    """
    Get the elements from the structure lmdb
    Takes:
        structure_lmdb: lmdb file containing the structure data
    Returns:
        element_set: set of elements in the structure lmdb
    """
    element_set = set()
    with structure_lmdb.begin(write=False) as txn_in:
        cursor = txn_in.cursor()
        for key, value in cursor:  # first loop for gathering statistics and averages
            if key.decode("ascii") != "length":
                value_structure = pickle.loads(value)

                element_list = [
                    str(site.species.elements).split(" ")[-1].split("]")[0]
                    for site in value_structure["molecule"]
                ]
                element_set.update(element_list)
    return element_set


def get_elements_from_structure_lmdb_folder_list(list_lmdb: List[str]):
    """
    Get the elements from the structure lmdb
    Takes:
        list_lmdb: list of lmdb files containing the structure data
    Returns:
        element_set: set of elements in the structure lmdb
    """
    element_set = set()
    for lmdb_path in list_lmdb:
        with lmdb.open(
            lmdb_path, 
            readonly=True, 
            lock=False, 
            subdir=False
        ) as structure_lmdb:
            element_set.update(get_elements_from_structure_lmdb(structure_lmdb))

    return element_set


@dataclass
class config_converter:
    lmdb_locations: Dict[str, str]
    lmdb_paths: Dict[str, str]
    lmdb_names: Dict[str, str]
    allowed_ring_size: List[int]
    allowed_charges: List[int]
    allowed_spins: List[int]
    filter_list: List[str]
    graphs_types: List[str] = None
    element_set: List[str] = None
    chunk: int = None
    restart: bool = False
    save_scaler: bool = False


def parse_config_gen_to_embed(
    config_path: str,
    restart: Optional[bool] = False,
) -> Tuple[Dict[str, lmdb.Environment], Dict[str, Any]]:
    """
    Parse the config file for generating qtaim_embed data.

    Args:
        config_path (str): Path to the config file in JSON format.

    Returns:
        Dict[str, Any]]:
            - A dictionary containing the configuration parameters.
    """
    with open(config_path, "r") as f:
        config_dict = json.load(f)
    config_dict["restart"] = restart

    if "allowed_ring_size" not in config_dict.keys():
        config_dict["allowed_ring_size"] = [4, 5, 6, 8]

    if "allowed_charges" not in config_dict.keys():
        config_dict["allowed_charges"] = None

    if "allowed_spins" not in config_dict.keys():
        config_dict["allowed_spins"] = None

    # Split config defaults
    if "split_method" not in config_dict:
        config_dict["split_method"] = "random"
    if "split_ratios" not in config_dict:
        config_dict["split_ratios"] = [0.8, 0.1, 0.1]
    if "split_seed" not in config_dict:
        config_dict["split_seed"] = 42

    # Validate split + sharding mutual exclusivity
    total_shards = config_dict.get("total_shards", 1)
    if total_shards > 1 and config_dict.get("_split_enabled", False):
        raise ValueError(
            "Splitting and sharding are mutually exclusive. "
            f"Got total_shards={total_shards} with --split enabled."
        )

    return config_dict


# charge schemes whose records carry a molecular dipole (charge_<scheme>_dipole_mag)
CHARGE_DIPOLE_SCHEMES = ("hirshfeld", "adch", "cm5", "becke", "vdd", "ddec6")


def parse_charge_data( 
    dict_charge:dict, 
    n_atoms:int,
    charge_filter: Optional[List[str]] = None,
    fill_missing: Optional[float] = None,
    include_dipoles: bool = True,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float]]:
    """
    Parse charge-related data and update atom features.

    Takes:
        dict_charge (dict): Dictionary containing charge-related data.
        n_atoms (int): Number of atoms in the structure.
        charge_filter (Optional[List[str]]): List of charge types to filter. Defaults to None. An inclusion filter.
        fill_missing (Optional[float]): with a charge_filter, a filtered scheme absent from
            the record (or with no charges) gets this value (e.g. NaN) for every atom, and
            its dipole for CHARGE_DIPOLE_SCHEMES; every filtered scheme gets a global flag
            missing_charge_<scheme> (1.0 missing, 0.0 present), so all records share one
            feature set. None (default) leaves absent schemes out.
        include_dipoles (bool): False omits the charge_<scheme>_dipole_mag globals. They are
            computed from the same charges, so they leak the labels when a charge is a target.
    Returns:
        atom_feats_charge (Dict[int, Dict[str, Any]]): Dictionary containing atom features related
        to charge and spin information.
        global_dipole_feats (Dict[str, float]): Dictionary containing global dipole features.
    """
    atom_feats_charge = {i: {} for i in range(n_atoms)}
    global_dipole_feats: Dict[str, float] = {}

    for charge_type, data in dict_charge.items():
        if charge_filter is not None and charge_type not in charge_filter:
            continue

        # charges
        charge_dict = data.get("charge", {})
        for k, v in charge_dict.items():
            try:
                idx = int(k.split("_")[0]) - 1
            except Exception:
                continue
            if 0 <= idx < n_atoms:
                atom_feats_charge[idx]["charge_" + charge_type] = float(v)

        # dipole (global)
        dip = data.get("dipole")
        if include_dipoles and isinstance(dip, dict) and "mag" in dip:
            global_dipole_feats["charge_"+ charge_type + "_dipole_mag"] = float(dip["mag"])

        # spin
        spin_dict = data.get("spin", {})
        for k, v in spin_dict.items():
            try:
                idx = int(k.split("_")[0]) - 1
            except Exception:
                continue
            if 0 <= idx < n_atoms:
                atom_feats_charge[idx]["spin_" + charge_type] = float(v)

    if fill_missing is not None and charge_filter is not None:
        for scheme in charge_filter:
            data = dict_charge.get(scheme)
            missing = not isinstance(data, dict) or not data.get("charge")
            global_dipole_feats["missing_charge_" + scheme] = float(missing)
            if missing:
                for idx in range(n_atoms):
                    atom_feats_charge[idx]["charge_" + scheme] = float(fill_missing)
                if include_dipoles and scheme in CHARGE_DIPOLE_SCHEMES:
                    global_dipole_feats["charge_" + scheme + "_dipole_mag"] = float(fill_missing)

    return atom_feats_charge, global_dipole_feats


def parse_fuzzy_data(dict_fuzzy: dict, n_atoms: int, fuzzy_filter: Optional[List[str]] = None,
                     fill_missing: Optional[float] = None) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float]]:
    """
    Parse fuzzy-related data and update atom features.
    Takes:
        dict_fuzzy: dict, dictionary containing fuzzy data
        n_atoms: int, number of atoms in the molecule
        fuzzy_filter: list of str, list of keys to filter in the fuzzy data, inclusion filter
        fill_missing: with a fuzzy_filter, a filtered scheme absent from the record gets this
            value for every atom and for its sum/abs_sum, and every filtered scheme a global
            flag missing_fuzzy_<scheme> (1.0 missing, 0.0 present); None leaves them out
    Returns:
        atom_feats_fuzzy: dict, dictionary containing atom features related to fuzzy data
        global_fuzzy_feats: dict, dictionary containing global features related to fuzzy data
    """
    atom_feats_fuzzy = {i: {} for i in range(n_atoms)}
    global_fuzzy_feats: Dict[str, float] = {}
    
    for fuzzy_type, payload in dict_fuzzy.items():
        if fuzzy_filter is not None and fuzzy_type not in fuzzy_filter:
            continue

        # extract global keys 'sum' and 'abs_sum' if present without mutating caller's dict
        for gk in ("sum", "abs_sum"):
            if gk in payload:
                global_fuzzy_feats[f"fuzzy_{fuzzy_type}_{gk}"] = float(payload[gk])

        # atom-level entries: keys like '1_xxx', '2_yyy' -> parse once and assign
        for k, v in payload.items():
            if k in ("sum", "abs_sum"):
                continue
            try:
                idx = int(k.split("_")[0]) - 1
            except Exception:
                continue
            if 0 <= idx < n_atoms:
                atom_feats_fuzzy[idx][f"fuzzy_{fuzzy_type}"] = float(v)

    if fill_missing is not None and fuzzy_filter is not None:
        for scheme in fuzzy_filter:
            missing = not isinstance(dict_fuzzy.get(scheme), dict) or not dict_fuzzy.get(scheme)
            global_fuzzy_feats[f"missing_fuzzy_{scheme}"] = float(missing)
            if missing:
                for idx in range(n_atoms):
                    atom_feats_fuzzy[idx][f"fuzzy_{scheme}"] = float(fill_missing)
                for gk in ("sum", "abs_sum"):
                    global_fuzzy_feats[f"fuzzy_{scheme}_{gk}"] = float(fill_missing)

    return atom_feats_fuzzy, global_fuzzy_feats


def parse_qtaim_data(
        dict_qtaim: dict, 
        atom_feats: Dict[int, Dict[str, Any]],
        bond_feats: Dict[Tuple[int, int], Dict[str, Any]],
        atom_keys: Optional[List[str]] = None, 
        bond_keys: Optional[List[str]] = None
    ) -> Tuple[List[str], List[str], Dict[int, Dict[str, Any]], Dict[Tuple[int, int], Dict[str, Any]], List[Tuple[int, int]]]:
    """
    Parse QTAIM-related data and update atom and bond features from incoming dictionaries. If no keys are provided, 
    all keys will be extracted from the input dictionaries. We also return the list of keys used for atom and bond 
    features, as well as the list of connected bond paths.

    Takes:
        dict_qtaim (dict): Dictionary containing QTAIM-related data.
        atom_feats (Dict[int, Dict[str, Any]]): Dictionary containing atom features to be updated with QTAIM data.
        bond_feats (Dict[Tuple[int, int], Dict[str, Any]]): Dictionary containing bond features to be updated with QTAIM data.
        atom_keys (Optional[List[str]]): List of keys to extract for atom features. If None, all keys will be extracted. Defaults to None.
        bond_keys (Optional[List[str]]): List of keys to extract for bond features. If None, all keys will be extracted. Defaults to None.  
        DROPPED_QTAIM_FIELDS are left out in both cases.

    Returns:
        atom_keys (List[str]): List of keys used for atom features.
        bond_keys (List[str]): List of keys used for bond features.
        atom_feats (Dict[int, Dict[str, Any]]): Updated dictionary containing atom features with
        QTAIM data.
        bond_feats (Dict[Tuple[int, int], Dict[str, Any]]): Updated dictionary containing bond features with QTAIM data.
        connected_bond_paths (List[Tuple[int, int]]): List of tuples representing connected bond paths.
    """

    # determine atom_keys and bond_keys robustly (avoid errors on empty inputs)
    if atom_keys is None:
        atom_keys = []
        for k, v in dict_qtaim.items():
            if k != "_meta" and "_" not in k:
                atom_keys = list(v.keys())
                break
        for rem in ("cp_num", "element", "number", "pos_ang"):
            if rem in atom_keys:
                atom_keys.remove(rem)

    if bond_keys is None:
        bond_keys = []
        for k, v in dict_qtaim.items():
            # "_meta" (record provenance) also has an underscore; its fields are not bond features
            if k != "_meta" and "_" in k:
                bond_keys = list(v.keys())
                break
        for rem in ("cp_num", "connected_bond_paths", "pos_ang"):
            if rem in bond_keys:
                bond_keys.remove(rem)

    # never a feature, even when the caller lists it (LMDBs built before the drop carry it)
    atom_keys = [k for k in atom_keys if k not in DROPPED_QTAIM_FIELDS]
    bond_keys = [k for k in bond_keys if k not in DROPPED_QTAIM_FIELDS]

    # Build integer-keyed maps to avoid repeated str/int conversions while updating
    qtaim_atoms_int: Dict[int, Dict[str, Any]] = {}
    qtaim_bonds_conv: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for k, v in dict_qtaim.items():
        if k == "_meta":
            continue
        if "_" not in k:
            try:
                ik = int(k)
            except Exception:
                # leave non-integer atom keys out
                continue
            qtaim_atoms_int[ik] = get_several_keys(v, atom_keys)
        else:
            try:
                a, b = k.split("_")
                key_conv = tuple(sorted([int(a), int(b)]))
            except Exception:
                continue
            qtaim_bonds_conv[key_conv] = get_several_keys(v, bond_keys)

    # Update atom_feats with parsed values (create or update keys)
    for key, vals in qtaim_atoms_int.items():
        if key in atom_feats:
            atom_feats[key].update(vals)
        else:
            atom_feats[key] = vals

    # Update bond_feats with converted tuple keys
    for key_conv, vals in qtaim_bonds_conv.items():
        bond_feats[key_conv] = vals

    # filter out degenerate self-bonds and collect connected bond paths
    bond_feats = {k: v for k, v in bond_feats.items() if k[0] != k[1]}
    connected_bond_paths = list(bond_feats.keys())

    return (
        atom_keys, 
        bond_keys, 
        atom_feats, 
        bond_feats, 
        connected_bond_paths
    )


def parse_other_data(dict_other: dict, other_filter: Optional[List[str]] = None, clean=True) -> Dict[str, Any]:
    """
    Parse other-related data and update atom features.
    Takes:
        dict_other: dict, dictionary containing other data
        other_filter: list of str, list of keys to filter in the other data
        clean: bool, whether to clean nan None, inf values from the data. Set them to 0 
    """
    global_other_feats = {}
    for k, v in dict_other.items():
        if other_filter is not None and k not in other_filter:
            continue
        if clean:
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                v = 0.0
        global_other_feats["other_" + k] = float(v)
    return global_other_feats


def get_several_keys(di: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    """
    Get several keys from a dictionary.

    Args:
        di (Dict[str, Any]): The input dictionary.
        keys (List[str]): List of keys to extract from the dictionary.

    Returns:
        Dict[str, Any]: A dictionary containing only the specified keys.
    """
    return {k: di.get(k, None) for k in keys}


def gather_structure_info(value_structure: dict) -> Tuple[MoleculeGraph, Dict[str, float]]:
    """
    Gather structure information from the input dictionary.
    Args:
        value_structure (dict): Dictionary containing the structure information.
    Returns:
        mol_graph (MoleculeGraph): The molecule graph extracted from the input dictionary.
        global_feats (Dict[str, float]): A dictionary containing global features such as charge, spin, number of atoms, and number of bonds.
    """
    mol_graph = value_structure["molecule_graph"]
    global_feats = {
        "charge": value_structure["charge"],
        "spin": value_structure["spin"],
        "n_atoms": len(mol_graph),
        "n_bonds": len(value_structure["bonds"]),
    }
    # initialize atom_feats with dictionary whos keys are atom inds and empty dict as values
    
    return mol_graph, global_feats


def parse_bond_data(
        dict_bond: dict, 
        bond_filter: Optional[List[str]] = None, 
        cutoff: Optional[float] = None, 
        bond_list_definition="fuzzy", 
        bond_feats=None, 
        clean=True, 
        as_lists=True, 
    ) -> Dict[str, Any]:
    """
    Parse bond-related data and update bond features.
    struct of inputs is {'ibsi_bond': {'1_O_to_2_C': 1.28196, '1_O_to_3_C': 0.05902, ...}, "fuzzy_bond": {'1_O_to_2_C': 0.5, '1_O_to_3_C': 0.1, ...}, ...}
    structure of bond_feats is {(0, 1): {'ibsi_bond': 1.28196, 'fuzzy_bond': 0.5}, (0, 2): {'ibsi_bond': 0.05902, 'fuzzy_bond': 0.1}, ...}
    Takes:
        dict_bond (dict): Dictionary containing bond-related data.
        bond_filter (Optional[List[str]]): List of bond types to filter. Defaults to None
        cutoff (Optional[float]): Cutoff value for bond features. Defaults to None.
        bond_list_definition (str): Definition of bond list to use. Defaults to "fuzzy".
        bond_feats (Optional[Dict[Tuple[int, int], Dict[str, Any]]]): Existing bond features to update. Defaults to None.
        clean (bool): Whether to clean nan, None, inf values from the data. Set them to 0. Defaults to True.
        as_lists (bool): Whether to return bond_list as lists instead of tuples. Defaults to True.
    """
    
    # assert that bond_list_definition is in dict_bond keys
    if bond_list_definition not in dict_bond.keys() and bond_list_definition+"_bond" not in dict_bond.keys():
        raise ValueError(f"Bond list definition {bond_list_definition} not found in dict_bond keys")
    # assert that bond_list_definition is also in bond_filter if bond_filter is not None
    if bond_filter is not None and (bond_list_definition not in bond_filter and bond_list_definition+"_bond" not in bond_filter):
        raise ValueError(f"Bond list definition {bond_list_definition} cannot be in bond_filter")
    
    def clean_string_for_bond_key(s: str, as_lists: bool = False):
        # parse '1_O_to_2_C' style keys robustly and cheaply
        try:
            left, right = s.split("_to_")
            a = int(left.split("_")[0]) - 1
            b = int(right.split("_")[0]) - 1
        except Exception:
            raise ValueError(f"Malformed bond key: {s}")
        if as_lists:
            return list(sorted([a, b]))
        return tuple(sorted([a, b]))

    if bond_feats is None:
        bond_feats = {}
    bond_list: List[Tuple[int, int]] = []

    # prepare allowed bond-list keys for fast membership checks
    bond_list_keys = {bond_list_definition, bond_list_definition + "_bond"}

    for k, v in dict_bond.items():
        # filter by bond_filter if provided (allow both 'fuzzy' and 'fuzzy_bond')
        if bond_filter is not None:
            if k in bond_filter:
                pass
            elif k.endswith("_bond") and k[:-5] in bond_filter:
                pass
            else:
                continue

        # if this entry lists bonds (e.g., 'fuzzy' or 'fuzzy_bond'), capture bond_list
        if k in bond_list_keys:
            # v is a dict with keys like '1_O_to_2_C'
            bond_list = [clean_string_for_bond_key(i, as_lists=as_lists) for i in v.keys()]

        # put the bond features in the bond_feats dict with keys as tuples of atom indices
        for bond_key, bond_value in v.items():
            try:
                bond_key_tuple = clean_string_for_bond_key(bond_key)
            except ValueError:
                # skip malformed bond keys
                continue

            if clean and isinstance(bond_value, float) and (np.isnan(bond_value) or np.isinf(bond_value)):
                bond_value = 0.0

            if bond_key_tuple not in bond_feats:
                bond_feats[bond_key_tuple] = {}

            # Normalize key: strip _bond suffix for consistent naming
            # (some LMDB sources store 'ibsi_bond' while others store 'ibsi')
            normalized_k = k[:-5] if k.endswith("_bond") else k
            bond_feats[bond_key_tuple][normalized_k] = float(bond_value)

    # If a cutoff is provided, or a bond_filter is provided, do a second pass
    # to filter bond_feats and bond_list based on the feature used to define
    # the bond_list (e.g., 'fuzzy' if bond_list_definition == 'fuzzy').
    # - cutoff (float): keep bonds where feature >= cutoff
    # - bond_filter (list): if cutoff is None, fall back to presence/non-zero behavior
    if cutoff is not None or bond_filter is not None:
        # determine the filter key using the normalized form (without _bond suffix)
        # since bond_feats keys are now normalized
        filter_key = bond_list_definition  # already normalized (e.g. 'fuzzy', 'ibsi')

        allowed = set()
        for b in bond_list:
            normalized = tuple(sorted(b))
            feats = bond_feats.get(normalized)
            if feats is None:
                continue
            if filter_key is None or filter_key not in feats:
                # if no filter key available, skip this bond for safety
                continue

            val = feats[filter_key]
            # if cutoff is provided: require numeric comparison >= cutoff
            if cutoff is not None:
                try:
                    if isinstance(val, (int, float)) and not np.isnan(val) and not np.isinf(val):
                        if val >= cutoff:
                            allowed.add(normalized)
                except Exception:
                    # if comparison fails, skip the bond
                    continue
            else:
                # fallback presence/non-zero behavior when only bond_filter provided
                try:
                    if isinstance(val, (int, float)):
                        if not np.isclose(val, 0.0):
                            allowed.add(normalized)
                    elif val is not None:
                        allowed.add(normalized)
                except Exception:
                    allowed.add(normalized)

        # filter bond_feats to only include allowed bonds
        bond_feats = {k: v for k, v in bond_feats.items() if tuple(sorted(k)) in allowed}

        # update bond_list to reflect the filtering; preserve as_lists semantics
        if as_lists:
            bond_list = [list(b) for b in allowed]
        else:
            bond_list = [tuple(b) for b in allowed]
    

    return bond_feats, bond_list


_ORCA_PER_ATOM_NAME_MAP = {
    "mulliken_charges":  "orca_charge_mulliken",
    "mulliken_spins":    "orca_spin_mulliken",
    "loewdin_charges":   "orca_charge_loewdin",
    "loewdin_spins":     "orca_spin_loewdin",
    "mayer_charges":     "orca_charge_mayer",
}
# Per-atom keys whose values are nested dicts of named sub-features
# (e.g. mayer_population emits {"va": ..., "bva": ...} per atom).
_ORCA_PER_ATOM_NESTED = {
    "mayer_population": ("orca_population_mayer", ("va", "bva")),
}
_ORCA_PER_BOND_NAME_MAP = {
    "loewdin_bond_orders": "orca_bond_order_loewdin",
    "mayer_bond_orders":   "orca_bond_order_mayer",
}
_ORCA_GLOBAL_SCALAR_KEYS = (
    "scf_cycles", "n_alpha", "n_beta", "n_total", "n_electrons", "n_orbitals",
    "n_electrons_nel", "n_electrons_alpha", "n_electrons_beta",
    "s_squared", "final_energy_eh",
    "homo_eh", "homo_ev", "lumo_eh", "lumo_ev", "homo_lumo_gap_eh",
    "homo_eh_alpha", "homo_ev_alpha", "lumo_eh_alpha", "lumo_ev_alpha", "homo_lumo_gap_eh_alpha",
    "homo_eh_beta", "homo_ev_beta", "lumo_eh_beta", "lumo_ev_beta", "homo_lumo_gap_eh_beta",
    "gradient_norm", "gradient_rms", "gradient_max", "dipole_magnitude_au",
)
_ORCA_GLOBAL_DICT_PREFIX = {
    "energy_components": "energy",
    "scf_convergence":   "scf",
}
_ORCA_GLOBAL_VECTOR_SUFFIXES = {
    "dipole_au":                ("x", "y", "z"),
    "rotational_constants_cm1": ("a", "b", "c"),
    "quadrupole_au":            ("xx", "yy", "zz", "xy", "xz", "yz"),
}

DEFAULT_ORCA_FILTER = [
    "final_energy_eh",
    "homo_eh", "homo_ev", "lumo_eh", "lumo_ev", "homo_lumo_gap_eh",
    "s_squared",
    "dipole_magnitude_au",
    "gradient_rms",
    "energy_components",
    "dipole_au",
    "rotational_constants_cm1",
    "quadrupole_au",
]


def _orca_clean_scalar(v, clean: bool = True) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if clean and (np.isnan(fv) or np.isinf(fv)):
        return 0.0
    return fv


def parse_orca_data(
    dict_orca: dict,
    n_atoms: int,
    orca_filter: Optional[List[str]] = None,
    clean: bool = True,
    min_parser_version: Optional[int] = None,
) -> Tuple[
    Dict[int, Dict[str, Any]],
    Dict[Tuple[int, int], Dict[str, Any]],
    Dict[str, float],
]:
    """
    Parse orca.json into atom/bond/global feature dicts.

    Takes:
        dict_orca (dict): Parsed orca.json content.
        n_atoms (int): Number of atoms in the structure.
        orca_filter (Optional[List[str]]): Inclusive list of top-level orca.json
            keys to surface. None falls back to DEFAULT_ORCA_FILTER (chemistry
            globals only — per-atom and per-bond data are opt-in).
        clean (bool): Coerce NaN/inf scalars to 0.0.
        min_parser_version (Optional[int]): Raise StaleOrcaParseError when the
            row's orca_parser_version (1 if absent) is below this. None or 0
            disables the check. Rows written before ORCA_PARSER_VERSION 2 carry
            alpha-only n_electrons and HOMO/LUMO for UKS runs, so a mixed LMDB
            must not surface them next to current rows.

    Returns:
        atom_feats (Dict[int, Dict[str, Any]]): {atom_idx: {feat_name: value}}
        bond_feats (Dict[Tuple[int, int], Dict[str, Any]]): {(i,j) sorted: {feat_name: value}}
        global_feats (Dict[str, float]): {feat_name: value}
    """
    if min_parser_version:
        version = dict_orca.get("orca_parser_version", 1)
        if version < min_parser_version:
            raise StaleOrcaParseError(
                f"orca.json parser version {version} < required {min_parser_version}; "
                f"re-run the ORCA parse (current parser is {ORCA_PARSER_VERSION})"
            )
    if orca_filter is None:
        orca_filter = DEFAULT_ORCA_FILTER

    atom_feats: Dict[int, Dict[str, Any]] = {i: {} for i in range(n_atoms)}
    bond_feats: Dict[Tuple[int, int], Dict[str, Any]] = {}
    global_feats: Dict[str, float] = {}

    allowed = set(orca_filter)

    # global scalars
    for k in _ORCA_GLOBAL_SCALAR_KEYS:
        if k not in allowed:
            continue
        if dict_orca.get(k) is None:
            continue
        cv = _orca_clean_scalar(dict_orca[k], clean=clean)
        if cv is not None:
            global_feats[f"orca_{k}"] = cv

    # global nested dicts (energy_components -> orca_energy_*; scf_convergence -> orca_scf_*)
    for top, prefix in _ORCA_GLOBAL_DICT_PREFIX.items():
        if top not in allowed:
            continue
        sub = dict_orca.get(top)
        if not isinstance(sub, dict):
            continue
        for sk, sv in sub.items():
            cv = _orca_clean_scalar(sv, clean=clean)
            if cv is not None:
                global_feats[f"orca_{prefix}_{sk}"] = cv

    # global vector lists
    for top, suffixes in _ORCA_GLOBAL_VECTOR_SUFFIXES.items():
        if top not in allowed:
            continue
        vec = dict_orca.get(top)
        if not isinstance(vec, list) or len(vec) != len(suffixes):
            continue
        for s, v in zip(suffixes, vec):
            cv = _orca_clean_scalar(v, clean=clean)
            if cv is not None:
                global_feats[f"orca_{top}_{s}"] = cv

    # per-atom scalars
    for top, feat_name in _ORCA_PER_ATOM_NAME_MAP.items():
        if top not in allowed:
            continue
        d = dict_orca.get(top)
        if not isinstance(d, dict) or not d:
            continue  # skip empty (e.g. RKS spin dicts)
        for k, v in d.items():
            try:
                idx = int(k.split("_")[0]) - 1
            except (ValueError, IndexError, AttributeError):
                continue
            if 0 <= idx < n_atoms:
                cv = _orca_clean_scalar(v, clean=clean)
                if cv is not None:
                    atom_feats[idx][feat_name] = cv

    # per-atom nested dict (e.g. mayer_population -> {va, bva})
    for top, (prefix, subkeys) in _ORCA_PER_ATOM_NESTED.items():
        if top not in allowed:
            continue
        d = dict_orca.get(top)
        if not isinstance(d, dict) or not d:
            continue
        for k, v in d.items():
            try:
                idx = int(k.split("_")[0]) - 1
            except (ValueError, IndexError, AttributeError):
                continue
            if not (0 <= idx < n_atoms) or not isinstance(v, dict):
                continue
            for sk in subkeys:
                if sk not in v:
                    continue
                cv = _orca_clean_scalar(v[sk], clean=clean)
                if cv is not None:
                    atom_feats[idx][f"{prefix}_{sk}"] = cv

    # per-atom vector (gradient -> orca_gradient_x/y/z per atom)
    if "gradient" in allowed:
        d = dict_orca.get("gradient")
        if isinstance(d, dict):
            for k, v in d.items():
                try:
                    idx = int(k.split("_")[0]) - 1
                except (ValueError, IndexError, AttributeError):
                    continue
                if not (0 <= idx < n_atoms):
                    continue
                if not isinstance(v, list) or len(v) != 3:
                    continue
                cleaned = [_orca_clean_scalar(c, clean=clean) for c in v]
                if any(c is None for c in cleaned):
                    continue
                atom_feats[idx]["orca_gradient_x"] = cleaned[0]
                atom_feats[idx]["orca_gradient_y"] = cleaned[1]
                atom_feats[idx]["orca_gradient_z"] = cleaned[2]

    # per-bond scalars
    for top, feat_name in _ORCA_PER_BOND_NAME_MAP.items():
        if top not in allowed:
            continue
        d = dict_orca.get(top)
        if not isinstance(d, dict):
            continue
        for k, v in d.items():
            try:
                a_str, b_str = k.split("_to_")
                a = int(a_str.split("_")[0]) - 1
                b = int(b_str.split("_")[0]) - 1
            except (ValueError, IndexError, AttributeError):
                continue
            if a == b or a < 0 or b < 0 or a >= n_atoms or b >= n_atoms:
                continue
            cv = _orca_clean_scalar(v, clean=clean)
            if cv is None:
                continue
            key_conv = tuple(sorted([a, b]))
            bond_feats.setdefault(key_conv, {})[feat_name] = cv

    return atom_feats, bond_feats, global_feats


def filter_bond_feats(
        bond_feats: Dict[Tuple[int, int], Dict[str, Any]], 
        bond_list: Union[List[Tuple[int, int]], Dict[Tuple[int, int], Any]]
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """
    Filter bond features to only include bonds that are in the provided bond_list.
    
    Args:
        bond_feats (Dict[Tuple[int, int], Dict[str, Any]]): Dictionary of bond features 
            where keys are tuples of atom indices (e.g., (0, 1)) and values are 
            dictionaries containing bond properties.
        bond_list (List[Tuple[int, int]] | Dict[Tuple[int, int], Any]): Either a list 
            of bond tuples or a dictionary with bond tuples as keys. Bonds should be 
            represented as tuples of two atom indices.
    
    Returns:
        Dict[Tuple[int, int], Dict[str, Any]]: Filtered bond_feats dictionary containing 
            only bonds that appear in bond_list.
    
    Example:
        >>> bond_feats = {(0, 1): {'ibsi': 1.2}, (0, 2): {'ibsi': 0.5}, (1, 2): {'ibsi': 0.3}}
        >>> bond_list = [(0, 1), (1, 2)]
        >>> filtered = filter_bond_feats(bond_feats, bond_list)
        >>> filtered
        {(0, 1): {'ibsi': 1.2}, (1, 2): {'ibsi': 0.3}}
    """
    # Convert bond_list to a set of tuples for efficient lookup
    # Handle both list and dict inputs
    if isinstance(bond_list, dict):
        bond_set = set(bond_list.keys())
    else:
        bond_set = set(bond_list)
    
    # Also normalize the bonds to handle both (a, b) and (b, a) representations
    # by ensuring they are sorted tuples
    normalized_bond_set = set()
    for bond in bond_set:
        if isinstance(bond, (list, tuple)) and len(bond) == 2:
            normalized_bond_set.add(tuple(sorted(bond)))
    
    # Filter bond_feats to only include bonds in the bond_list
    filtered_bond_feats = {}
    for bond_key, bond_value in bond_feats.items():
        # Normalize the bond key for comparison
        if isinstance(bond_key, (list, tuple)) and len(bond_key) == 2:
            normalized_key = tuple(sorted(bond_key))
            if normalized_key in normalized_bond_set:
                filtered_bond_feats[bond_key] = bond_value
    
    return filtered_bond_feats