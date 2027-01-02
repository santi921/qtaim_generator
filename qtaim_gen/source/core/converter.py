"""
CLASSES for converting qtaim_gen lmdb files to qtaim_embed format. This includes the following classes:
- Converter: Base class for converting qtaim_gen lmdb files to qtaim_embed format. This class contains methods for connecting to lmdb files, pulling lmdb files, and scaling
graphs.
- QTAIMConverter: Class for converting qtaim_gen lmdb files to qtaim_embed format. This class inherits from Converter and contains methods for processing the lmdb files and generating the graphs.
- GeneralConverter: Class for converting qtaim_gen lmdb files to qtaim_embed format. This class inherits from Converter and contains methods for processing the lmdb files and generating the graphs.
- ASELMDBConverter: Class for converting ase_lmdb formatted files to qtaim_embed format. This class inherits from Converter and contains methods for processing the lmdb files and generating the graphs.
"""

import os
import pickle
import lmdb
import json
from glob import glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import Dict, List, Tuple, Union, Any, Optional
import bisect
import logging
from logging.handlers import RotatingFileHandler


from qtaim_embed.data.processing import (
    HeteroGraphStandardScalerIterative,
    HeteroGraphLogMagnitudeScaler,
)
from qtaim_embed.core.molwrapper import MoleculeWrapper
from qtaim_embed.utils.grapher import get_grapher
from qtaim_embed.data.lmdb import serialize_graph, load_graph_from_serialized

from qtaim_gen.source.utils.lmdbs import (
    get_elements_from_structure_lmdb,
    get_elements_from_structure_lmdb_folder_list,
    parse_charge_data,
    parse_qtaim_data,
    parse_fuzzy_data,
    parse_other_data,
    parse_bond_data,
    parse_orca_data,
    gather_structure_info,
    StaleOrcaParseError,
    DROPPED_QTAIM_FIELDS,
)
from qtaim_gen.source.core.parse_orca import ORCA_PARSER_VERSION
from qtaim_gen.source.utils.atom_vector_labels import (
    RAW_BECKE_FUZZY_KEY,
    RAW_BECKE_LEAK_ATOM,
    RAW_BECKE_LEAK_GLOBAL,
    RAW_BECKE_NAME,
    VECTOR_LABEL_NAMES,
    VECTOR_LABEL_UNITS,
    atomic_dipole_vectors,
    attach_vector_labels,
    checked_raw_becke_charges,
)
from qtaim_gen.source.utils.label_order import (
    build_extra_dataset_info,
    resolve_effective_label_names,
    validate_label_names_against_expected,
)
from qtaim_gen.source.core.qtaim_embed import (
    split_graph_labels,
    get_include_exclude_indices,
    build_and_featurize_graph,
)

serial_func = serialize_graph


def clean_id(key: bytes) -> str:
    """
    Clean the ID of the molecule.

    Args:
        key (bytes): The ID of the molecule in bytes.

    Returns:
        str: The cleaned ID as a string.
    """
    if "'" in key.decode("ascii"):
        id = key.decode("ascii").split("'")[1]
    elif '"' in key.decode("ascii"):
        id = key.decode("ascii").split('"')[1]
    else:
        id = key.decode("ascii")
    return id


def setup_logger(lmdb_path: str, logger_name: str = "Converter") -> logging.Logger:
    """
    Setup logger for the converter class.

    Args:
        lmdb_path (str): The path to the LMDB directory where logs will be saved.
        logger_name (str): The name of the logger.

    Returns:
        logging.Logger: The configured logger instance.
    """
    logger = logging.getLogger(logger_name)
    
    # Remove existing handlers to avoid duplicate logs
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    
    # Create logs directory if it doesn't exist (race-safe across shard workers)
    logs_dir = os.path.join(lmdb_path, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    
    # Create file handler - use provided logger_name (sanitize extension if present)
    base_name = os.path.splitext(logger_name)[0]
    log_file = os.path.join(logs_dir, f"{base_name}.log")
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10*1024*1024, backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def load_scaler(scaler_path: str, features_tf: bool):
    """Helper to load a scaler from file."""
    from qtaim_embed.data.processing import HeteroGraphStandardScalerIterative
    return HeteroGraphStandardScalerIterative(
        features_tf=features_tf,
        load=True,
        load_path=scaler_path
    )


_CONVERTER_META_KEYS = frozenset({
    b"length",
    b"length_chunk",
    b"scaled",
    b"scaler_finalized",
    b"processed_source_keys",
    b"feature_names",
    b"feature_size",
    b"target_dict",
    b"element_set",
    b"allowed_ring_size",
    b"allowed_charges",
    b"allowed_spins",
    b"extra_dataset_info",
    b"log_scale_features",
    b"split_name",
})


def _validate_and_log_scaler(scaler, name, logger=None):
    """Log per-node-type std stats and raise on a degenerate std.

    A zero std divides by zero at apply time (Inf); a non-finite std means a
    raw feature contained NaN/Inf and poisoned the fit. Either silently
    corrupts every scaled graph, so surface it here before applying.
    """
    import torch

    if logger is None:
        logger = logging.getLogger("Scaler")

    if not hasattr(scaler, "_std"):
        for sub_attr in ("old", "new"):
            sub = getattr(scaler, sub_attr, None)
            if sub is not None and hasattr(sub, "_std"):
                _validate_and_log_scaler(sub, f"{name}.{sub_attr}", logger)
        return

    if getattr(scaler, "features_tf", False) and not scaler._std:
        raise RuntimeError(
            f"{name} scaler has empty _std (unfitted or unfinalized scaler). "
            "Refusing to apply."
        )

    bad = []
    for nt, std in scaler._std.items():
        finite = torch.isfinite(std)
        n_zero = int((std == 0).sum())
        n_bad = int((~finite).sum())
        if bool(finite.any()):
            smin = float(std[finite].min())
            smax = float(std[finite].max())
        else:
            smin = smax = float("nan")
        logger.info(
            f"{name} scaler [{nt}]: dim={std.numel()} std_min={smin:.3e} "
            f"std_max={smax:.3e} zeros={n_zero} nonfinite={n_bad}"
        )
        if n_zero or n_bad:
            bad.append(f"{nt} (zeros={n_zero}, nonfinite={n_bad})")
    if bad:
        raise RuntimeError(
            f"{name} scaler has degenerate std for: {', '.join(bad)}. "
            "Refusing to apply (would write Inf/NaN). This indicates a broken "
            "scaler merge or NaN/Inf in raw features."
        )


class Converter:
    def __init__(self, config_dict: Dict[str, Any], config_path: str = None):
        self.config_dict = config_dict
        self.config_path = config_path
        self.restart = config_dict["restart"]
        self._processed_source_keys: set = set()
        self.existing_keys: set = set()
        self.existing_skipped_keys: set = set()
        self.existing_graph_count: int = 0
        self.has_schema_meta: bool = False
        self._existing_extra_raw: Optional[bytes] = None
        self._existing_target_raw: Optional[bytes] = None
        self.scaled: bool = False
        self._closed_sources: bool = False
        
        
        # Setup logging
        self.logger = self._setup_logger(
            config_dict["lmdb_path"], 
            logger_name=config_dict.get("lmdb_name", "converter")
        )

        # keys
        config_dict.setdefault("keys_data", {})
        config_dict.setdefault("keys_target", {})
        for nt in ("atom", "bond", "global"):
            config_dict["keys_data"].setdefault(nt, [])
            config_dict["keys_target"].setdefault(nt, [])

        self.keys_target = config_dict["keys_target"]
        self.keys_data = config_dict["keys_data"]
        # a config written before the drop still lists the field; the grapher would expect it
        for node_type in ("atom", "bond"):
            self.keys_data[node_type] = [
                k for k in self.keys_data.get(node_type, []) if k not in DROPPED_QTAIM_FIELDS
            ]

        self.index_dict = {}
        
        # data
        self.single_lmdb_in = True # TODO allow multiple lmdb inputs
        self.lmdb_dict = self.pull_lmdbs()
        
        # grapher        
        self.grapher = None

        # scaler settings
        if "save_scaler" in self.config_dict.keys():
            self.save_scaler = self.config_dict["save_scaler"]
        else:
            self.save_scaler = False

        self.skip_keys = list(
            dict.fromkeys(
                list(config_dict.get("filter_list", ["length", "scaled"]))
                + [k.decode("ascii") for k in _CONVERTER_META_KEYS]
            )
        )

        # Parallelization settings
        self.n_workers = config_dict.get("n_workers", 8)
        self.batch_size = config_dict.get("batch_size", 500)

        # Sharding settings for parallel processing of large datasets
        self.shard_index = config_dict.get("shard_index", 0)
        self.total_shards = config_dict.get("total_shards", 1)
        self.skip_scaling = config_dict.get("skip_scaling", False)
        self.save_unfinalized_scaler = config_dict.get(
            "save_unfinalized_scaler", self.total_shards > 1
        )
        self.auto_merge = config_dict.get("auto_merge", False)

        # Optional key filtering for multi-vertical pipeline
        raw_include = config_dict.get("include_keys")
        self.include_keys: set | None = set(raw_include) if raw_include is not None else None

        if self.total_shards > 1:
            self.logger.info(f"Sharding enabled: shard {self.shard_index + 1} of {self.total_shards}")
            if self.auto_merge:
                self.logger.info("Auto-merge enabled: last completed shard will merge all shards")

        ####################### Element Set ########################
        if "element_set" in self.config_dict.keys():
            element_set = self.config_dict["element_set"]
        else:
            geom_info = self.lmdb_dict["geom_lmdb"]
            if "lmdb_paths" in geom_info:
                element_set = get_elements_from_structure_lmdb_folder_list(
                    geom_info["lmdb_paths"]
                )
            else:
                element_set = get_elements_from_structure_lmdb(geom_info["env"])
        #print(f"Element set: {element_set}")
        self.element_set = sorted(list(element_set))
        self.logger.info(f"Element set: {self.element_set}")


        ####################### LMDB Dir Stuff ########################
        # make directory for lmdb (race-safe across shard workers)
        if not os.path.exists(self.config_dict["lmdb_path"]):
            os.makedirs(self.config_dict["lmdb_path"], exist_ok=True)
            self.logger.info(f"Created LMDB directory: {self.config_dict['lmdb_path']}")

        if "filter_list" not in self.config_dict.keys():
            self.config_dict["filter_list"] = ["scaled", "length"]

        if "chunk" not in self.config_dict.keys():
            self.config_dict["chunk"] = -1
        
        # output lmdb file handling - supports sharding for parallel processing
        lmdb_name = self.config_dict["lmdb_name"]
        if self.total_shards > 1:
            base_name = lmdb_name.replace(".lmdb", "")
            lmdb_name = f"{base_name}_shard_{self.shard_index}.lmdb"
            self.logger.info(f"Shard output file: {lmdb_name}")

        self.file = os.path.join(
            self.config_dict["lmdb_path"],
            lmdb_name if lmdb_name.endswith(".lmdb") else f"{lmdb_name}.lmdb"
        )
        self._skipped_sidecar = f"{self.file}.skipped_keys.json"

        if not self.restart:
            for stale_path in (self.file, self.file + "-lock", self._skipped_sidecar):
                if os.path.exists(stale_path):
                    os.remove(stale_path)
                    self.logger.info(f"Removed existing file: {stale_path}")
            if self.total_shards > 1:
                done_path = os.path.join(
                    self.config_dict["lmdb_path"], f"shard_{self.shard_index}.done"
                )
                if os.path.exists(done_path):
                    os.remove(done_path)
                merge_lock = os.path.join(
                    os.path.dirname(os.path.normpath(self.config_dict["lmdb_path"])),
                    ".auto_merge.lock",
                )
                if os.path.exists(merge_lock):
                    try:
                        os.remove(merge_lock)
                    except OSError:
                        pass

        existed_before_open = os.path.exists(self.file)
        self.db = self.connect_db(self.file)
        self.logger.info(f"Connected to output LMDB: {self.file}")

        if self.restart and existed_before_open:
            if os.path.isfile(self._skipped_sidecar):
                try:
                    with open(self._skipped_sidecar, "r") as sfh:
                        self.existing_skipped_keys = set(json.load(sfh).get("skipped_keys", []))
                except Exception:
                    self.existing_skipped_keys = set()

            with self.db.begin(write=False) as txn:
                self._existing_extra_raw = txn.get(b"extra_dataset_info")
                self._existing_target_raw = txn.get(b"target_dict")
                self.has_schema_meta = (
                    txn.get(b"feature_names") is not None
                    and self._existing_target_raw is not None
                )
                psk_raw = txn.get(b"processed_source_keys")
                if psk_raw is not None:
                    self.existing_keys = set(pickle.loads(psk_raw))

                existing_graph_count = 0
                recovered_keys = set()
                for key, val in txn.cursor():
                    key_str = key.decode("ascii")
                    if key in _CONVERTER_META_KEYS or key_str in self.skip_keys:
                        continue
                    existing_graph_count += 1
                    if psk_raw is None:
                        if not key_str.isdigit():
                            recovered_keys.add(key_str)
                        else:
                            try:
                                raw_obj = pickle.loads(val)
                                ser = raw_obj["molecule_graph"] if isinstance(raw_obj, dict) else raw_obj
                                g = load_graph_from_serialized(ser)
                                mol_id = getattr(g, "mol_name", None) or getattr(g, "id", None)
                                if mol_id:
                                    recovered_keys.add(str(mol_id))
                            except Exception:
                                pass

                if psk_raw is None:
                    self.existing_keys = recovered_keys
                self.existing_graph_count = existing_graph_count
                self._processed_source_keys = set(self.existing_keys)

                scaled_entry = txn.get(b"scaled")
                self.scaled = bool(pickle.loads(scaled_entry)) if scaled_entry is not None else False
                if self.scaled:
                    self.logger.info(
                        f"Existing LMDB file '{self.file}' is already scaled ({existing_graph_count} graphs)."
                    )
                else:
                    self.logger.info(
                        f"Existing LMDB file '{self.file}' is not scaled ({existing_graph_count} graphs). "
                        "Will scale after processing."
                    )

        # construct scalers for features and labels
        self.feature_scaler_iterative = HeteroGraphStandardScalerIterative(
            features_tf=True, mean={}, std={}
        )
        self.label_scaler_iterative = HeteroGraphStandardScalerIterative(
            features_tf=False, mean={}, std={}
        )

    def _setup_logger(self, lmdb_path: str, logger_name: str) -> logging.Logger:
        """
        Setup logger for the converter instance.

        Args:
            lmdb_path (str): The path to the LMDB directory where logs will be saved.

        Returns:
            logging.Logger: The configured logger instance.
        """
        return setup_logger(lmdb_path, logger_name=logger_name)
        

    def pull_lmdbs(self) -> Dict[str, Any]:
        """
        General method for pulling LMDB files from the config file. This method checks
        if the paths in the config file are valid and returns a dictionary of LMDB environments.
        This should work for any of the converters as long as the keys in the config file are correct.

        Returns:
            Dict[str, Any]: A dictionary containing the LMDB environments and related information.
        """

        lmdb_dict = {}

        assert (
            "geom_lmdb" in self.config_dict["lmdb_locations"].keys()
        ), "The config file must contain a key 'geom_lmdb'"

        for key in self.config_dict["lmdb_locations"].keys():

            lmdb_path = self.config_dict["lmdb_locations"][key]

            # check if the path is a file or directory
            if not os.path.exists(lmdb_path):
                raise ValueError(f"Path '{lmdb_path}' does not exist.")

            if os.path.isdir(lmdb_path):
                self.logger.info(f"Connecting to LMDB folder: {lmdb_path} (key: {key})")
                # if the path is a directory, check if it contains lmdb files
                lmdb_dict[key] = self.connect_folder_of_dbs(
                    db_path=lmdb_path, key=key.split("_")[0]
                )
                self.single_lmdb_in = False
            else:
                # single lmdb file
                self.logger.info(f"Connecting to single LMDB file: {lmdb_path} (key: {key})")
                lmdb_dict[key] = self.connect_db(lmdb_path, with_meta=True)

        for key, info in lmdb_dict.items():
            if "env" in info:
                assert (
                    info["env"].stat()["entries"] > 0
                ), f"The LMDB file is empty: {info}"
            else:
                assert (
                    info["num_samples"] > 0
                ), f"The LMDB folder is empty: {info}"

        self.logger.info(f"Successfully loaded {len(lmdb_dict)} LMDB source(s)")
        return lmdb_dict

    def close(self) -> None:
        """Close open source and output LMDB environments idempotently."""
        if getattr(self, "_closed_sources", False):
            return
        self._closed_sources = True
        for info in getattr(self, "lmdb_dict", {}).values():
            if isinstance(info, dict):
                if "env" in info:
                    try:
                        info["env"].close()
                    except Exception:
                        pass
                for sub in info.get("envs", ()):
                    try:
                        sub["env"].close()
                    except Exception:
                        pass
        db = getattr(self, "db", None)
        if db is not None:
            try:
                db.close()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def connect_db(
        self,
        lmdb_path=None,
        map_size=int(1099511627776 * 2),
        with_meta=False,
        skip_keys=("length", "scaled"),
    ):
        if with_meta:
            env = lmdb.open(
                str(lmdb_path),
                subdir=False,
                readonly=True,
                lock=False,
                readahead=True,
                meminit=False,
                max_readers=126,
            )
            _keys = []
            with env.begin(write=False) as txn:
                raw_len = txn.get(b"length")
                length_entry = pickle.loads(raw_len) if raw_len is not None else None
                for key, _ in txn.cursor():
                    if key not in _CONVERTER_META_KEYS and key.decode("ascii") not in skip_keys:
                        _keys.append(key)
            if length_entry is None:
                length_entry = len(_keys)
            return {
                "env": env,
                "keys": _keys,
                "num_samples": length_entry,
                "lmdb_path": lmdb_path,
            }

        return lmdb.open(
            str(lmdb_path),
            subdir=False,
            readonly=False,
            lock=False,
            readahead=True,
            meminit=False,
            max_readers=126,
            map_async=True,
            map_size=map_size,
        )


    def connect_folder_of_dbs(self, db_path, key=None, skip_keys=("length", "scaled")):
        """
        Connect to a folder of LMDB files and return environments plus key-to-env lookup.
        """
        if os.path.isdir(db_path):
            db_paths = sorted(glob(f"{db_path}/*{key}*.lmdb"))
            assert len(db_paths) > 0, f"No LMDBs found in '{db_path}'"
            self.logger.info(f"Found {len(db_paths)} LMDB files in {db_path}")

            _keys = []
            flat_keys: List[bytes] = []
            key_to_env: Dict[bytes, Any] = {}
            envs = []
            for shard_path in db_paths:
                self.logger.debug(f"Connecting to LMDB: {shard_path}")
                cur_env = self.connect_db(shard_path, with_meta=True, skip_keys=skip_keys)
                envs.append(cur_env)
                shard_keys = list(cur_env["keys"])
                _keys.append(shard_keys)
                for rk in shard_keys:
                    if rk not in key_to_env:
                        flat_keys.append(rk)
                    key_to_env[rk] = cur_env["env"]

            keylens = [len(k) for k in _keys]
            _keylen_cumulative = np.cumsum(keylens).tolist()
            num_samples = len(flat_keys)
            self.logger.info(f"Total samples across all LMDBs: {num_samples}")
            return {
                "envs": envs,
                "keys": flat_keys,
                "key_to_env": key_to_env,
                "keys_raw": _keys,
                "keylens": keylens,
                "keylen_cumulative": _keylen_cumulative,
                "num_samples": num_samples,
                "lmdb_paths": db_paths,
            }
        else:
            raise ValueError(f"Path '{db_path}' is a file, not a directory.")


    def scale_graphs_single(
        self,
        lmdb_file: lmdb,
        label_scaler: Union[
            HeteroGraphStandardScalerIterative, HeteroGraphLogMagnitudeScaler
        ],
        feature_scaler: Union[
            HeteroGraphStandardScalerIterative, HeteroGraphLogMagnitudeScaler
        ],
        return_info=False,
    ) -> None:
        """
        Scale the graphs using the provided scaler. Read from LMDB file and apply the scaler to each graph.
        """

        with lmdb_file.begin(write=False) as txn_in:
            # go through keys first and check that "scaled" isn't true, if so skip scaling
            scaled_entry = txn_in.get("scaled".encode("ascii"))
            #print("scaled entry: ", pickle.loads(scaled_entry))

            if scaled_entry is not None:
                scaled = pickle.loads(scaled_entry)
                if scaled:
                    self.logger.info("Graphs are already scaled. Skipping scaling.")
                    return

            cursor = txn_in.cursor()
            items = list(cursor)
            scaled_count = 0

            # Diagnostic logging: report key counts and examples
            try:
                key_strs = [k.decode("ascii") if isinstance(k, bytes) else str(k) for k, _ in items]
            except Exception:
                key_strs = [str(k) for k, _ in items]
            self.logger.debug(f"scale_graphs_single: total keys in cursor: {len(key_strs)}")
            self.logger.debug(f"scale_graphs_single: example keys: {key_strs[:20]}")

            skipped_by_skip_keys = 0
            skipped_by_filter_list = 0

            for key, value in items:
                # normalize key to string so comparisons and writes are consistent
                if isinstance(key, bytes):
                    key_str = key.decode("ascii")
                else:
                    key_str = str(key)
                if key_str in self.skip_keys:
                    skipped_by_skip_keys += 1
                    self.logger.debug(f"Skipping key {key_str} as it is in the skip list.")
                    continue

                if key_str not in self.config_dict["filter_list"]:
                    # process graph
                    try:
                        raw = pickle.loads(value)
                        if isinstance(raw, dict):
                            graph = load_graph_from_serialized(raw["molecule_graph"])
                        else:
                            graph = load_graph_from_serialized(raw)
                    except Exception as e:
                        self.logger.exception(f"Failed to load graph for key {key_str}: {e}")
                        continue
                    # apply scalers
                    graph = feature_scaler([graph])
                    graph = label_scaler(graph)

                    txn = lmdb_file.begin(write=True)
                    txn.put(
                        f"{key_str}".encode("ascii"),
                        pickle.dumps(
                            {"molecule_graph": serialize_graph(graph[0], ret=True)}, protocol=-1
                        ),
                    )
                    txn.commit()
                    scaled_count += 1
                else:
                    skipped_by_filter_list += 1

            # Report diagnostics
            self.logger.debug(f"scale_graphs_single: processed {scaled_count} keys; skipped_by_skip_keys={skipped_by_skip_keys}, skipped_by_filter_list={skipped_by_filter_list}")

            # set the scaled flag to True in the LMDB file and on the class 
            self.scaled = True
            txn = lmdb_file.begin(write=True)
            txn.put(
                "scaled".encode("ascii"),
                pickle.dumps(True, protocol=-1),
            )
            txn.commit()
            self.logger.info(f"Scaled {scaled_count} graphs.")
            if return_info:
                return {
                    "scaled_count": scaled_count,
                    "total_count": len(items),
                }


    def scale_graph_lmdb(self, return_info=False) -> None:
        # If the converter already knows the LMDB is scaled (e.g. restart mode), skip scaling
        if getattr(self, "scaled", False):
            self.logger.info("Existing LMDB already scaled. Skipping scaling.")
            if return_info:
                return None
            return

        if self.config_dict["chunk"] == -1:
            from qtaim_gen.source.utils.scaling import apply_scalers_to_lmdb_inplace

            probe_env = lmdb.open(
                self.file, subdir=False, readonly=True, lock=False, meminit=False
            )
            try:
                with probe_env.begin(write=False) as rtxn:
                    scaled_raw = rtxn.get(b"scaled")
                    if scaled_raw is not None and bool(pickle.loads(scaled_raw)):
                        self.scaled = True
                        self.logger.info("Graphs are already scaled. Skipping scaling.")
                        return None
                    total_entries = rtxn.stat()["entries"]
            finally:
                probe_env.close()

            self.logger.info("Starting graph scaling...")
            _validate_and_log_scaler(self.feature_scaler_iterative, "feature", self.logger)
            _validate_and_log_scaler(self.label_scaler_iterative, "label", self.logger)
            scaled_count = apply_scalers_to_lmdb_inplace(
                self.file,
                self.feature_scaler_iterative,
                self.label_scaler_iterative,
                set(self.skip_keys) | set(self.config_dict.get("filter_list", ["length", "scaled"])),
            )
            self.scaled = True
            self.logger.info(f"Scaled {scaled_count} graphs.")
            if return_info:
                return {
                    "scaled_count": scaled_count,
                    "total_count": total_entries,
                }

            self.logger.info("Graph scaling completed.")

        else:
            # TODO: implement chunking for folder of LMDBs
            self.logger.error("Scaling/Chunking for folder of LMDBs is not implemented yet.")
            raise NotImplementedError("Scaling/Chunking for folder of LMDBs is not implemented yet.")
            """for key in self.lmdb_dict[key_lmdb]["lmdb_paths"]:
                print(f"Scaling LMDB file: {key}")
                db = lmdb.open(
                    key,
                    map_size=int(1099511627776 * 2),
                    subdir=False,
                    meminit=False,
                    map_async=True,
                )

                self.scale_graphs_single(
                    lmdb_file=db,
                    label_scaler=self.label_scaler_iterative_qtaim,
                    feature_scaler=self.feature_scaler_iterative_qtaim,
                )"""


    def _partition_keys(self, keys: list) -> list:
        """
        Filter and partition keys for processing.

        When include_keys is set (multi-vertical pipeline), only keys in
        that set are kept. Then sharding is applied if total_shards > 1.

        Args:
            keys: List of all keys from source LMDB

        Returns:
            List of keys assigned to this job
        """
        if self.include_keys is not None:
            keys = [
                k for k in keys
                if (k.decode("ascii") if isinstance(k, bytes) else str(k))
                in self.include_keys
            ]
            self.logger.info(f"include_keys filter: {len(keys)} keys retained")

        if self.total_shards <= 1:
            return keys

        partitioned = [k for i, k in enumerate(keys) if i % self.total_shards == self.shard_index]
        self.logger.info(f"Shard {self.shard_index}: {len(partitioned)} keys (of {len(keys)} total)")
        return partitioned


    def _extra_dataset_info_bytes(self) -> bytes:
        return pickle.dumps(
            build_extra_dataset_info(self.keys_target, self._existing_extra_raw),
            protocol=-1,
        )

    def _commit_write_buffer(self, write_buffer: list, total_graph_count: int) -> None:
        """Commit buffered graphs along with restart/provenance metadata atomically."""
        if not write_buffer:
            return
        txn = self.db.begin(write=True)
        for buf_key, buf_value in write_buffer:
            txn.put(buf_key, buf_value)
        txn.put(
            b"processed_source_keys",
            pickle.dumps(self._processed_source_keys, protocol=-1),
        )
        txn.put(b"extra_dataset_info", self._extra_dataset_info_bytes())
        txn.put(b"length", pickle.dumps(total_graph_count, protocol=-1))
        txn.commit()
        self.logger.debug(f"Committed batch of {len(write_buffer)} items")
        write_buffer.clear()

    def _replay_existing_unscaled_graphs(self) -> None:
        if self.existing_graph_count <= 0:
            return
        self.logger.info(
            f"Replaying {self.existing_graph_count} existing unscaled graph(s) into scalers..."
        )
        with self.db.begin(write=False) as txn:
            for key, value in txn.cursor():
                key_str = key.decode("ascii")
                if key in _CONVERTER_META_KEYS or key_str in self.skip_keys:
                    continue
                raw = pickle.loads(value)
                ser = raw["molecule_graph"] if isinstance(raw, dict) else raw
                g = load_graph_from_serialized(ser)
                self.feature_scaler_iterative.update([g])
                self.label_scaler_iterative.update([g])

    def _prepare_restart_state(self, keys_to_iterate: list) -> Tuple[list, bool]:
        """Validate restart state, replay existing unscaled graphs into scalers, and return pending keys."""
        if not self.restart:
            return keys_to_iterate, False

        if (
            self.existing_graph_count > 0
            or self._existing_extra_raw is not None
            or self._existing_target_raw is not None
        ):
            try:
                validate_label_names_against_expected(
                    self._existing_extra_raw,
                    self._existing_target_raw,
                    self.keys_target,
                    context=self.file,
                )
            except Exception:
                self.close()
                raise

        if self.scaled:
            # Already-scaled LMDB cannot accept unscaled graphs: treat previously
            # skipped keys as already accounted for, but reject genuinely new keys.
            attempted = self.existing_keys | self.existing_skipped_keys
            new_keys = [
                k for k in keys_to_iterate
                if (k.decode("ascii") if isinstance(k, bytes) else str(k)) not in attempted
            ]
            if new_keys:
                self.db.close()
                raise RuntimeError(
                    f"Cannot append {len(new_keys)} new key(s) in restart mode to already-scaled LMDB "
                    f"'{self.file}' (would mix scaled and unscaled graphs). Run with skip_scaling=True "
                    "until all keys are built, or rebuild with restart=False."
                )
            skipped_in_iter = [
                k for k in keys_to_iterate
                if (k.decode("ascii") if isinstance(k, bytes) else str(k)) in self.existing_skipped_keys
            ]
            if skipped_in_iter:
                self.logger.warning(
                    f"Restart mode on already-scaled LMDB '{self.file}': leaving "
                    f"{len(skipped_in_iter)} previously skipped key(s) untouched "
                    "(rebuild with restart=False or skip_scaling=True to retry them)."
                )
            pending = []
        else:
            # Unscaled LMDB: retry previously failed/skipped keys so backfilled
            # descriptor records are picked up on --restart.
            pending = [
                k for k in keys_to_iterate
                if (k.decode("ascii") if isinstance(k, bytes) else str(k)) not in self.existing_keys
            ]

        if not pending:
            # If a prior run crashed before finalize() wrote schema metadata, run Phase 1 + finalize()
            if self.existing_graph_count > 0 and not self.has_schema_meta:
                self.logger.info(
                    "Restart mode: recovering missing schema metadata for pre-finalize checkpoint..."
                )
                if not self.scaled:
                    self._replay_existing_unscaled_graphs()
                return [], False

            # If existing LMDB is unscaled, replay and finalize scalers so subsequent scale_graph_lmdb() works
            if not self.scaled and self.existing_graph_count > 0:
                self._replay_existing_unscaled_graphs()
                lmdb_path = self.config_dict["lmdb_path"]
                shard_suffix = f"_shard_{self.shard_index}" if self.total_shards > 1 else ""
                if self.save_unfinalized_scaler:
                    self.feature_scaler_iterative.save_scaler(
                        f"{lmdb_path}/feature_scaler_unfinalized{shard_suffix}.pt"
                    )
                    self.label_scaler_iterative.save_scaler(
                        f"{lmdb_path}/label_scaler_unfinalized{shard_suffix}.pt"
                    )
                self.feature_scaler_iterative.finalize()
                self.label_scaler_iterative.finalize()
                if self.save_scaler:
                    self.feature_scaler_iterative.save_scaler(
                        f"{lmdb_path}/feature_scaler_iterative{shard_suffix}.pt"
                    )
                    self.label_scaler_iterative.save_scaler(
                        f"{lmdb_path}/label_scaler_iterative{shard_suffix}.pt"
                    )

            self.logger.info(
                f"Restart mode: all {len(keys_to_iterate)} keys already handled. Nothing to do."
            )
            self.db.close()
            if self.total_shards > 1:
                done_path = os.path.join(
                    self.config_dict["lmdb_path"], f"shard_{self.shard_index}.done"
                )
                with open(done_path, "w") as fh:
                    fh.write("done\n")
            return [], True

        if self.total_shards > 1:
            done_path = os.path.join(
                self.config_dict["lmdb_path"], f"shard_{self.shard_index}.done"
            )
            if os.path.exists(done_path):
                os.remove(done_path)
            merge_lock = os.path.join(
                os.path.dirname(os.path.normpath(self.config_dict["lmdb_path"])),
                ".auto_merge.lock",
            )
            if os.path.exists(merge_lock):
                try:
                    os.remove(merge_lock)
                except OSError:
                    pass

        self._replay_existing_unscaled_graphs()
        return pending, False

    def _auto_merge_shards(self):
        """
        Automatically merge all shards once every shard has written its ``shard_{i}.done`` sentinel.

        Uses an atomic ``O_CREAT | O_EXCL`` lockfile in ``parent_dir`` so whichever
        shard finishes last performs the merge exactly once.
        """
        base_lmdb_path = os.path.normpath(self.config_dict["lmdb_path"])
        parent_dir = os.path.dirname(base_lmdb_path)

        shard_dirs = []
        incomplete_shards = []
        for i in range(self.total_shards):
            shard_dir = os.path.join(parent_dir, f"shard_{i}")
            done_file = os.path.join(shard_dir, f"shard_{i}.done")
            if os.path.exists(shard_dir) and os.path.exists(done_file):
                shard_dirs.append(shard_dir)
            else:
                incomplete_shards.append(i)

        if incomplete_shards or len(shard_dirs) != self.total_shards:
            self.logger.info(
                f"Auto-merge: {len(shard_dirs)}/{self.total_shards} shards ready "
                f"(waiting on {incomplete_shards}); deferring merge to last finishing shard."
            )
            return

        merged_dir = os.path.join(parent_dir, "merged")
        merged_lmdb_file = os.path.join(merged_dir, "merged.lmdb")
        lock_path = os.path.join(parent_dir, ".auto_merge.lock")

        def _claim_lock() -> bool:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()}\nshard_{self.shard_index}\n".encode("ascii"))
                os.close(fd)
                return True
            except FileExistsError:
                return False

        if not _claim_lock():
            # If merged output already exists, another shard completed the merge for this wave.
            if os.path.exists(merged_lmdb_file):
                self.logger.info("Auto-merge already completed by a sibling shard; skipping.")
                return
            # Otherwise check whether the lock holder PID died mid-merge (e.g. SIGKILL).
            stale_lock = False
            try:
                with open(lock_path, "r") as lfh:
                    first_line = lfh.readline().strip()
                holder_pid = int(first_line)
                try:
                    os.kill(holder_pid, 0)
                except ProcessLookupError:
                    stale_lock = True
                except PermissionError:
                    stale_lock = False
            except Exception:
                stale_lock = True

            if not stale_lock:
                self.logger.info("Auto-merge already claimed by a live sibling shard; skipping.")
                return

            self.logger.warning(f"Clearing stale auto-merge lock at {lock_path} and retrying.")
            try:
                os.remove(lock_path)
            except OSError:
                pass
            if not _claim_lock():
                self.logger.info("Auto-merge claimed by another shard during stale-lock recovery; skipping.")
                return

        self.logger.info("=" * 60)
        self.logger.info("AUTO-MERGE: Starting automatic shard merging...")
        self.logger.info("=" * 60)
        self.logger.info(f"Merging {len(shard_dirs)} shards into: {merged_dir}")

        try:
            merged_path = self.__class__.merge_shards(
                shard_dirs=shard_dirs,
                output_dir=merged_dir,
                output_name="merged.lmdb",
                skip_scaling=self.skip_scaling,
                logger=self.logger,
            )
            self.logger.info("=" * 60)
            self.logger.info(f"AUTO-MERGE COMPLETE: {merged_path}")
            self.logger.info("=" * 60)
        except BaseException as e:
            try:
                os.remove(lock_path)
            except OSError:
                pass
            if not isinstance(e, Exception):
                raise
            self.logger.error(f"Auto-merge failed: {e}", exc_info=True)
            self.logger.error("You can manually merge with: Converter.merge_shards()")


    def finalize(self, return_info=False, keys_to_iterate=None, processed_count=0, total_graph_count=None):
        lmdb_path = self.config_dict["lmdb_path"]
        if total_graph_count is None:
            total_graph_count = processed_count

        # For sharded runs, save unfinalized scalers for later merging
        if self.save_unfinalized_scaler:
            shard_suffix = f"_shard_{self.shard_index}" if self.total_shards > 1 else ""
            self.feature_scaler_iterative.save_scaler(
                f"{lmdb_path}/feature_scaler_unfinalized{shard_suffix}.pt"
            )
            self.label_scaler_iterative.save_scaler(
                f"{lmdb_path}/label_scaler_unfinalized{shard_suffix}.pt"
            )
            self.logger.info(f"Saved unfinalized scalers for merging (shard {self.shard_index})")

        # Finalize scalers (compute final mean/std)
        self.feature_scaler_iterative.finalize()
        self.label_scaler_iterative.finalize()

        if self.save_scaler:
            shard_suffix = f"_shard_{self.shard_index}" if self.total_shards > 1 else ""
            self.feature_scaler_iterative.save_scaler(
                f"{lmdb_path}/feature_scaler_iterative{shard_suffix}.pt"
            )
            self.label_scaler_iterative.save_scaler(
                f"{lmdb_path}/label_scaler_iterative{shard_suffix}.pt"
            )

        # write metadata required by qtaim_embed's LMDBBaseDataset
        txn = self.db.begin(write=True)
        txn.put("length".encode("ascii"), pickle.dumps(total_graph_count, protocol=-1))
        txn.put("scaled".encode("ascii"), pickle.dumps(False, protocol=-1))
        txn.put("processed_source_keys".encode("ascii"), pickle.dumps(self._processed_source_keys, protocol=-1))
        if self.grapher is not None and self.grapher.feat_names is not None:
            feat_names = self.grapher.feat_names
            exclude_names = (self.index_dict or {}).get("exclude_names")
            if exclude_names is not None:
                feat_names = {
                    nt: exclude_names.get(nt, names)
                    for nt, names in feat_names.items()
                }
            feature_size = {k: len(v) for k, v in feat_names.items()}
            txn.put("feature_names".encode("ascii"), pickle.dumps(feat_names, protocol=-1))
            txn.put("feature_size".encode("ascii"), pickle.dumps(feature_size, protocol=-1))
        txn.put("target_dict".encode("ascii"), pickle.dumps(self.keys_target, protocol=-1))
        txn.put("extra_dataset_info".encode("ascii"), self._extra_dataset_info_bytes())
        txn.put("element_set".encode("ascii"), pickle.dumps(self.element_set, protocol=-1))
        txn.put("allowed_ring_size".encode("ascii"), pickle.dumps(
            self.config_dict.get("allowed_ring_size"), protocol=-1))
        txn.put("allowed_charges".encode("ascii"), pickle.dumps(
            self.config_dict.get("allowed_charges"), protocol=-1))
        txn.put("allowed_spins".encode("ascii"), pickle.dumps(
            self.config_dict.get("allowed_spins"), protocol=-1))
        txn.commit()
        self.db.close()

        existing_keys = set(getattr(self, "existing_keys", set())) if self.restart else set()
        failed_keys = set()
        for fail_list in self.fail_log_dict.values():
            failed_keys.update(fail_list)
        skipped = 0
        unaccounted = []
        for k in keys_to_iterate:
            k_str = k.decode("ascii") if isinstance(k, bytes) else str(k)
            if k_str in existing_keys:
                skipped += 1
                continue
            if k_str in self._processed_source_keys or k_str in failed_keys:
                continue
            unaccounted.append(k_str)
        if unaccounted:
            self.fail_log_dict.setdefault("unaccounted", []).extend(unaccounted)
            failed_keys.update(unaccounted)

        all_skipped = (
            set(getattr(self, "existing_skipped_keys", set())) | failed_keys
        ) - self._processed_source_keys
        if all_skipped:
            with open(self._skipped_sidecar, "w") as sfh:
                json.dump({"skipped_keys": sorted(all_skipped)}, sfh, indent=2)
        elif os.path.exists(self._skipped_sidecar):
            try:
                os.remove(self._skipped_sidecar)
            except OSError:
                pass

        print("error dict stats:")
        for key in self.fail_log_dict.keys():
            print(f"{key}: \t\t {len(self.fail_log_dict[key])} errors")
            if len(self.fail_log_dict[key]) > 0:
                print(f"error keys: \t{self.fail_log_dict[key]}")

        print(f"Total number of keys in LMDB: {len(keys_to_iterate)}")

        eligible = len(keys_to_iterate) - skipped
        if len(keys_to_iterate) > 0 and total_graph_count == 0:
            failed = sum(len(v) for v in self.fail_log_dict.values())
            raise RuntimeError(
                f"Converter built 0 graphs but {eligible} keys were eligible "
                f"({failed} failures, of which {len(unaccounted)} were "
                f"silently consumed during phase-1 init). Environment or "
                f"config is broken."
            )

        if self.total_shards > 1:
            done_path = os.path.join(lmdb_path, f"shard_{self.shard_index}.done")
            with open(done_path, "w") as fh:
                fh.write("done\n")

        if return_info:
            return {
                "fail_log_dict": self.fail_log_dict,
                "keys_to_iterate": keys_to_iterate,
                "processed_count": processed_count,
                "total_count": total_graph_count,
            }


    def overwrite_config(self, file_location=None):
        """
        Overwrite the config file with the current config_dict.
        """
        if file_location is None:
            file_location = self.config_path
        if file_location is None:
            return
        self.logger.info(f"Overwriting config file at {file_location}")
        with open(file_location, "w") as f:
            json.dump(self.config_dict, f, indent=4)
            

    
    def __getitem__(self, key_lmdb, idx):
        """
        Retrieve an item from a single LMDB or a folder of LMDBs.

        Supports molecule key bytes/str in both modes so descriptor LMDBs join
        by exact molecule key rather than positional index, while still
        accepting integer indices in folder mode for backwards compatibility.
        """
        lmdb_info = self.lmdb_dict[key_lmdb]
        if "key_to_env" in lmdb_info:
            if isinstance(idx, int):
                db_idx = bisect.bisect_right(lmdb_info["keylen_cumulative"], idx)
                idx_in_db = idx if db_idx == 0 else idx - lmdb_info["keylen_cumulative"][db_idx - 1]
                key_in_db = lmdb_info["keys_raw"][db_idx][idx_in_db]
                with lmdb_info["envs"][db_idx]["env"].begin(write=False) as txn:
                    datapoint_pickled = txn.get(key_in_db)
                if datapoint_pickled is None:
                    self.logger.warning(f"Key {key_in_db} not found in LMDB {key_lmdb} at index {idx}.")
                    return None
                return pickle.loads(datapoint_pickled)

            key_bytes = idx if isinstance(idx, bytes) else str(idx).encode("ascii")
            target_env = lmdb_info["key_to_env"].get(key_bytes)
            if target_env is None:
                self.logger.warning(f"Key {key_bytes} not found in LMDB folder {key_lmdb}.")
                return None
            with target_env.begin(write=False) as txn:
                datapoint_pickled = txn.get(key_bytes)
            if datapoint_pickled is None:
                self.logger.warning(f"Key {key_bytes} not found in LMDB {key_lmdb}.")
                return None
            return pickle.loads(datapoint_pickled)
        else:
            key_bytes = idx if isinstance(idx, bytes) else str(idx).encode("ascii")
            with lmdb_info["env"].begin(write=False) as txn:
                datapoint_pickled = txn.get(key_bytes)
            if datapoint_pickled is None:
                self.logger.warning(f"Key {idx} not found in LMDB {key_lmdb}.")
                return None
            return pickle.loads(datapoint_pickled)


    @classmethod
    def merge_shards(
        cls,
        shard_dirs: List[str],
        output_dir: str,
        output_name: str = "merged.lmdb",
        skip_scaling: bool = False,
        logger: Optional[logging.Logger] = None
    ) -> str:
        """
        Merge multiple sharded converter outputs into a single LMDB.

        Args:
            shard_dirs: List of shard directory paths to merge
            output_dir: Output directory for merged LMDB
            output_name: Name of output LMDB file (default: "merged.lmdb")
            skip_scaling: Skip applying merged scalers to LMDB (default: False)
            logger: Logger instance (creates new one if None)

        Returns:
            Path to merged LMDB file

        Example:
            >>> shard_dirs = ["output/shard_0", "output/shard_1", "output/shard_2"]
            >>> merged_path = QTAIMConverter.merge_shards(
            ...     shard_dirs=shard_dirs,
            ...     output_dir="output/merged"
            ... )
        """
        from qtaim_embed.data.processing import merge_scalers

        if logger is None:
            logger = logging.getLogger("MergeShards")
            logger.setLevel(logging.INFO)
            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter(
                    "%(asctime)s - %(levelname)s - %(message)s"
                ))
                logger.addHandler(handler)

        os.makedirs(output_dir, exist_ok=True)

        # Find LMDB files in shard directories
        logger.info(f"Merging {len(shard_dirs)} shards...")
        shard_lmdbs = []
        for shard_dir in shard_dirs:
            lmdb_files = list(glob(os.path.join(shard_dir, "*.lmdb")))
            if not lmdb_files:
                logger.warning(f"No LMDB files found in {shard_dir}, skipping")
                continue
            shard_lmdbs.append(lmdb_files[0])

        if not shard_lmdbs:
            raise ValueError("No LMDB files found in any shard directory")

        # Create merged LMDB
        output_path = os.path.join(output_dir, output_name)
        # Keep .lmdb extension for consistency
        logger.info(f"Creating merged LMDB: {output_path}")

        # Pre-validate schema and label column ordering across all shards BEFORE
        # creating merged_env or copying any graphs.
        _merge_skip = set(_CONVERTER_META_KEYS)
        _copy_meta = {
            b"feature_names", b"feature_size", b"target_dict", b"element_set",
            b"allowed_ring_size", b"allowed_charges", b"allowed_spins",
            b"extra_dataset_info",
        }
        _schema_check_keys = (b"feature_names", b"feature_size", b"target_dict", b"element_set")

        total_entries = 0
        first_shard_meta: dict = {}
        first_shard_path: Optional[str] = None
        shard_order_checks: List[Tuple[str, Optional[bytes], Optional[bytes], bool]] = []
        any_target_meta = False

        for lmdb_path in shard_lmdbs:
            env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
            try:
                with env.begin() as txn:
                    total_entries += txn.stat()["entries"]
                    shard_meta = {}
                    for mk in _copy_meta:
                        v = txn.get(mk)
                        if v is not None:
                            shard_meta[mk] = v
                    has_graphs = any(k not in _merge_skip for k, _ in txn.cursor())

                    if shard_meta:
                        for sk in _schema_check_keys:
                            if sk in first_shard_meta and sk in shard_meta:
                                v_ref = pickle.loads(first_shard_meta[sk])
                                v_cur = pickle.loads(shard_meta[sk])
                                if v_ref != v_cur:
                                    raise ValueError(
                                        f"Schema mismatch on '{sk.decode('ascii')}' between "
                                        f"'{first_shard_path}' ({v_ref}) and '{lmdb_path}' ({v_cur})"
                                    )
                        for mk, mv in shard_meta.items():
                            if mk not in first_shard_meta:
                                first_shard_meta[mk] = mv
                        if first_shard_path is None:
                            first_shard_path = lmdb_path

                    extra_raw = shard_meta.get(b"extra_dataset_info")
                    target_raw = shard_meta.get(b"target_dict")
                    if extra_raw is not None or target_raw is not None:
                        any_target_meta = True
                    shard_order_checks.append((lmdb_path, extra_raw, target_raw, has_graphs))
            finally:
                env.close()

        if any_target_meta:
            ref_label_order: Optional[Dict[str, List[str]]] = None
            ref_label_shard: Optional[str] = None
            for lmdb_path, extra_raw, target_raw, has_graphs in shard_order_checks:
                if not has_graphs and extra_raw is None and target_raw is None:
                    continue
                cur_order = resolve_effective_label_names(
                    extra_raw, target_raw, context=lmdb_path
                )
                if ref_label_order is None:
                    ref_label_order = cur_order
                    ref_label_shard = lmdb_path
                elif cur_order != ref_label_order:
                    raise ValueError(
                        f"Label column order mismatch between '{ref_label_shard}' "
                        f"(label_names={ref_label_order}) and '{lmdb_path}' "
                        f"(label_names={cur_order})"
                    )

        logger.info(f"Total entries to merge: {total_entries}")

        # Create output LMDB (remove stale merged output first so old keys cannot linger)
        for stale_p in (output_path, output_path + "-lock"):
            if os.path.exists(stale_p):
                os.remove(stale_p)
        map_size = max(1099511627776, total_entries * 100000)
        merged_env = lmdb.open(
            output_path,
            subdir=False,
            map_size=map_size,
            writemap=True,
            map_async=True
        )

        # Copy all entries from shards, re-numbering graph keys
        total_copied = 0
        global_idx = 0
        merged_psk: set = set()
        try:
            with merged_env.begin(write=True) as dst_txn:
                for i, lmdb_path in enumerate(shard_lmdbs):
                    logger.info(f"Copying shard {i+1}/{len(shard_lmdbs)}")
                    src_env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False)
                    try:
                        with src_env.begin() as src_txn:
                            shard_psk_raw = src_txn.get(b"processed_source_keys")
                            if shard_psk_raw is not None:
                                merged_psk.update(pickle.loads(shard_psk_raw))

                            cursor = src_txn.cursor()
                            for key, value in cursor:
                                if key in _merge_skip:
                                    continue
                                dst_txn.put(f"{global_idx}".encode("ascii"), value)
                                global_idx += 1
                                total_copied += 1
                    finally:
                        src_env.close()
                dst_txn.put(b"length", pickle.dumps(global_idx, protocol=-1))
                dst_txn.put(b"scaled", pickle.dumps(False, protocol=-1))
                if merged_psk:
                    dst_txn.put(b"processed_source_keys", pickle.dumps(merged_psk, protocol=-1))
                for mk, mv in first_shard_meta.items():
                    dst_txn.put(mk, mv)
        finally:
            merged_env.close()
        logger.info(f"Merged {total_copied} entries")

        # Merge scalers
        logger.info("Merging feature scalers...")
        feature_scaler_paths = []
        for shard_dir in shard_dirs:
            scaler_path = os.path.join(shard_dir, "feature_scaler_unfinalized.pt")
            if not os.path.exists(scaler_path):
                pattern = os.path.join(shard_dir, "feature_scaler_unfinalized_shard_*.pt")
                matches = glob(pattern)
                if matches:
                    scaler_path = matches[0]
            if os.path.exists(scaler_path):
                feature_scaler_paths.append(scaler_path)

        if feature_scaler_paths:
            scalers = [load_scaler(p, features_tf=True) for p in feature_scaler_paths]
            merged_feature_scaler = merge_scalers(scalers, features_tf=True, finalize_merged=True)
            feature_out = os.path.join(output_dir, "feature_scaler_iterative.pt")
            merged_feature_scaler.save_scaler(feature_out)
            logger.info("Saved merged feature scaler")
        else:
            logger.warning("No feature scalers found")
            merged_feature_scaler = None

        # Merge label scalers
        logger.info("Merging label scalers...")
        label_scaler_paths = []
        for shard_dir in shard_dirs:
            scaler_path = os.path.join(shard_dir, "label_scaler_unfinalized.pt")
            if not os.path.exists(scaler_path):
                pattern = os.path.join(shard_dir, "label_scaler_unfinalized_shard_*.pt")
                matches = glob(pattern)
                if matches:
                    scaler_path = matches[0]
            if os.path.exists(scaler_path):
                label_scaler_paths.append(scaler_path)

        if label_scaler_paths:
            scalers = [load_scaler(p, features_tf=False) for p in label_scaler_paths]
            merged_label_scaler = merge_scalers(scalers, features_tf=False, finalize_merged=True)
            label_out = os.path.join(output_dir, "label_scaler_iterative.pt")
            merged_label_scaler.save_scaler(label_out)
            logger.info("Saved merged label scaler")
        else:
            logger.warning("No label scalers found")
            merged_label_scaler = None

        # Validate merged scalers before applying: a zero or non-finite std
        # would silently write Inf/NaN into every graph. Fail loudly instead.
        if merged_feature_scaler is not None:
            _validate_and_log_scaler(merged_feature_scaler, "feature", logger)
        if merged_label_scaler is not None:
            _validate_and_log_scaler(merged_label_scaler, "label", logger)

        # Apply scalers atomically to merged LMDB
        if not skip_scaling and merged_feature_scaler and merged_label_scaler:
            from qtaim_gen.source.utils.scaling import apply_scalers_to_lmdb_inplace

            logger.info("Applying merged scalers to LMDB...")
            count = apply_scalers_to_lmdb_inplace(
                output_path, merged_feature_scaler, merged_label_scaler, set()
            )
            logger.info(f"Applied scalers to {count} graphs")

        # Merge configs
        first_config = os.path.join(shard_dirs[0], "config.json")
        if os.path.exists(first_config):
            with open(first_config, "r") as f:
                config = json.load(f)
            config.pop("shard_index", None)
            config.pop("total_shards", None)
            config.pop("skip_scaling", None)
            config.pop("save_unfinalized_scaler", None)
            config["lmdb_path"] = os.path.abspath(output_dir)
            config["lmdb_name"] = output_name
            with open(os.path.join(output_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)

        logger.info(f"Merge complete: {output_path}")
        return output_path


class BaseConverter(Converter):
    def __init__(self, config_dict: Dict[str, Any], config_path: str = None):

        super().__init__(config_dict, config_path)
        self.fail_log_dict = {
            "structure": [],
            "graph": [],
            "scaler": [],
        }

    
        key = "geom_lmdb"
        
        assert (
            key in self.config_dict["lmdb_locations"].keys()
        ), f"The config file must contain a key '{key}'"

    def _build_graph_for_key_base(
        self,
        key: bytes,
        grapher,
        index_dict: dict,
    ) -> Tuple[str, Optional[Any], Dict[str, List[str]]]:
        """Build a graph for a single key. Thread-safe for parallel processing."""
        failures = {k: [] for k in self.fail_log_dict.keys()}

        if isinstance(key, bytes):
            key_str = key.decode("ascii")
        else:
            key_str = str(key)

        if self.restart and key_str in self.existing_keys:
            return (key_str, None, failures)

        try:
            value_structure = self.__getitem__("geom_lmdb", key)
            if value_structure is None:
                failures["structure"].append(key_str)
                return (key_str, None, failures)

            mol_graph, global_feats = gather_structure_info(value_structure)
            bond_feats = {}
            atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
            bonds = value_structure["bonds"]
            bond_list = {tuple(sorted(b)): None for b in bonds if b[0] != b[1]}
            id = clean_id(key) if isinstance(key, bytes) else key_str
        except Exception:
            failures["structure"].append(key_str)
            return (key_str, None, failures)

        try:
            mol_wrapper = MoleculeWrapper(
                mol_graph, functional_group=None, free_energy=None, id=id,
                bonds=bond_list, non_metal_bonds=bond_list,
                atom_features=atom_feats, bond_features=bond_feats,
                global_features=global_feats, original_atom_ind=None, original_bond_mapping=None,
            )
            graph = build_and_featurize_graph(grapher, mol_wrapper)
            split_graph_labels(
                graph,
                include_names=index_dict["include_names"],
                include_locs=index_dict["include_locs"],
                exclude_locs=index_dict["exclude_locs"],
            )
            return (key_str, graph, failures)
        except Exception:
            failures["graph"].append(key_str)
            return (key_str, None, failures)

    def _bond_keys_for_source(self, source: str, all_bond_keys: set) -> set:
        """Return bond feature keys attributable to ``source`` ('bond', 'qtaim', 'orca')."""
        known = set(self._bond_keys_by_source.get(source, ()))
        unclaimed = (
            all_bond_keys
            - self._bond_keys_by_source["bond"]
            - self._bond_keys_by_source["qtaim"]
            - self._bond_keys_by_source["orca"]
        )
        for fk in unclaimed:
            if fk.startswith("orca_"):
                if source == "orca":
                    known.add(fk)
            elif fk in ("fuzzy", "laplace", "ibsi") or (
                self.bond_filter and fk in self.bond_filter
            ):
                if source == "bond":
                    known.add(fk)
            elif source == "bond" and "qtaim" not in self.data_inputs:
                known.add(fk)
            elif source == "qtaim" and "qtaim" in self.data_inputs:
                known.add(fk)
        return known

    def process(
        self,
        return_info=False,
    ) -> Dict[
        str, Union[HeteroGraphStandardScalerIterative, HeteroGraphLogMagnitudeScaler]
    ]:
        """
        Main loop for processing the LMDB files and generating the graphs.
        Uses parallel processing with ThreadPoolExecutor.
        """
        self.logger.info("Starting BaseConverter processing...")
        all_source_keys = self.lmdb_dict["geom_lmdb"]["keys"]
        self.logger.info(f"Total keys before partitioning: {len(all_source_keys)}")

        keys_to_iterate = self._partition_keys(all_source_keys)
        self.logger.info(f"Keys to process in this shard: {len(keys_to_iterate)}")
        self.logger.info(f"Using {self.n_workers} workers for parallel processing")

        pending_keys, all_done = self._prepare_restart_state(keys_to_iterate)
        if all_done:
            if self.auto_merge and self.total_shards > 1:
                self._auto_merge_shards()
            if return_info:
                return {
                    "fail_log_dict": self.fail_log_dict,
                    "keys_to_iterate": keys_to_iterate,
                    "processed_count": 0,
                    "total_count": self.existing_graph_count,
                }
            return

        write_buffer = []
        processed_count = 0
        next_graph_idx = self.existing_graph_count

        # Phase 1: Initialize grapher schema deterministically from source keys
        self.logger.info("Phase 1: Initializing grapher...")
        for key in all_source_keys:
            try:
                value_structure = self.__getitem__("geom_lmdb", key)
                if value_structure is None:
                    continue
                mol_graph, global_feats = gather_structure_info(value_structure)
                bond_feats = {}
                atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
                bonds = value_structure["bonds"]
                bond_list = {tuple(sorted(b)): None for b in bonds if b[0] != b[1]}
                id_str = clean_id(key) if isinstance(key, bytes) else str(key)
                mol_wrapper = MoleculeWrapper(
                    mol_graph, functional_group=None, free_energy=None, id=id_str,
                    bonds=bond_list, non_metal_bonds=bond_list,
                    atom_features=atom_feats, bond_features=bond_feats,
                    global_features=global_feats, original_atom_ind=None, original_bond_mapping=None,
                )
                grapher_candidate = get_grapher(
                    element_set=self.element_set,
                    atom_keys=self.keys_data["atom"],
                    bond_keys=self.keys_data["bond"],
                    global_keys=self.keys_data["global"],
                    allowed_ring_size=self.config_dict["allowed_ring_size"],
                    allowed_charges=self.config_dict["allowed_charges"],
                    allowed_spins=self.config_dict["allowed_spins"],
                    self_loop=True,
                    atom_featurizer_tf=True,
                    bond_featurizer_tf=True,
                    global_featurizer_tf=True,
                )
                probe_graph = build_and_featurize_graph(grapher_candidate, mol_wrapper)
                self.index_dict = get_include_exclude_indices(
                    feat_names=grapher_candidate.feat_names,
                    target_dict=self.keys_target,
                )
                split_graph_labels(
                    probe_graph,
                    include_names=self.index_dict["include_names"],
                    include_locs=self.index_dict["include_locs"],
                    exclude_locs=self.index_dict["exclude_locs"],
                )
                self.grapher = grapher_candidate
                self.config_dict["index_dict"] = self.index_dict
                self.overwrite_config()
                self.logger.info(f"Grapher initialized with element_set: {self.element_set}")
                break
            except Exception as e:
                self.logger.debug(f"Failed to initialize with probe key {key}: {e}")
                continue

        if self.grapher is None:
            self.logger.error("Failed to initialize grapher with any key")
            return self.finalize(
                return_info=return_info,
                keys_to_iterate=keys_to_iterate,
                processed_count=0,
                total_graph_count=next_graph_idx,
            )

        # Phase 2: Process all pending keys in parallel
        self.logger.info(f"Phase 2: Processing {len(pending_keys)} pending keys with {self.n_workers} workers...")

        def process_key(key):
            return self._build_graph_for_key_base(key, self.grapher, self.index_dict)

        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(process_key, key): key for key in pending_keys}

            for future in as_completed(futures):
                try:
                    key_str, graph, failures = future.result()

                    for fail_type, fail_list in failures.items():
                        self.fail_log_dict[fail_type].extend(fail_list)

                    if graph is not None:
                        self.feature_scaler_iterative.update([graph])
                        self.label_scaler_iterative.update([graph])

                        write_buffer.append((
                            f"{next_graph_idx}".encode("ascii"),
                            pickle.dumps({"molecule_graph": serialize_graph(graph, ret=True)}, protocol=-1),
                        ))
                        self._processed_source_keys.add(key_str)
                        next_graph_idx += 1
                        processed_count += 1

                        if len(write_buffer) >= self.batch_size:
                            self._commit_write_buffer(write_buffer, next_graph_idx)

                except Exception as e:
                    self.logger.warning(f"Error processing future: {e}")

        if write_buffer:
            self._commit_write_buffer(write_buffer, next_graph_idx)

        ret_dict = self.finalize(
            return_info=return_info,
            keys_to_iterate=keys_to_iterate,
            processed_count=processed_count,
            total_graph_count=next_graph_idx,
        )

        # Auto-merge shards if this is the last shard
        if self.auto_merge and self.total_shards > 1:
            self._auto_merge_shards()

        if return_info:
            return ret_dict


class QTAIMConverter(Converter):
    def __init__(self, config_dict: Dict[str, Any], config_path: str = None):

        super().__init__(config_dict, config_path)

        self.fail_log_dict = {
            "structure": [],
            "qtaim": [],
            "graph": [],
            "scaler": [],
        }

        for data_input in ["geom", "qtaim"]:
            key = f"{data_input}_lmdb"
            
            assert (
                key in self.config_dict["lmdb_locations"].keys()
            ), f"The config file must contain a key '{key}'"
   
    def _build_graph_for_key_qtaim(
        self,
        key: bytes,
        grapher,
        index_dict: dict,
    ) -> Tuple[str, Optional[Any], Dict[str, List[str]]]:
        """Build a graph for a single key. Thread-safe for parallel processing."""
        failures = {k: [] for k in self.fail_log_dict.keys()}

        if isinstance(key, bytes):
            key_str = key.decode("ascii")
        else:
            key_str = str(key)

        if self.restart and key_str in self.existing_keys:
            return (key_str, None, failures)

        try:
            value_structure = self.__getitem__("geom_lmdb", key)
            if value_structure is None:
                failures["structure"].append(key_str)
                return (key_str, None, failures)

            mol_graph, global_feats = gather_structure_info(value_structure)
            bond_feats = {}
            atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
            id = clean_id(key) if isinstance(key, bytes) else key_str
        except Exception:
            failures["structure"].append(key_str)
            return (key_str, None, failures)

        try:
            dict_qtaim_raw = self.__getitem__("qtaim_lmdb", key)
            if dict_qtaim_raw is None:
                failures["qtaim"].append(key_str)
                return (key_str, None, failures)

            (_, _, atom_feats, bond_feats, connected_bond_paths) = parse_qtaim_data(
                dict_qtaim_raw, atom_feats, bond_feats,
                atom_keys=self.keys_data["atom"] or None,
                bond_keys=self.keys_data["bond"] or None,
            )
        except Exception:
            failures["qtaim"].append(key_str)
            return (key_str, None, failures)

        try:
            mol_wrapper = MoleculeWrapper(
                mol_graph, functional_group=None, free_energy=None, id=id,
                bonds=connected_bond_paths, non_metal_bonds=connected_bond_paths,
                atom_features=atom_feats, bond_features=bond_feats,
                global_features=global_feats, original_atom_ind=None, original_bond_mapping=None,
            )
            graph = build_and_featurize_graph(grapher, mol_wrapper)
            split_graph_labels(
                graph,
                include_names=index_dict["include_names"],
                include_locs=index_dict["include_locs"],
                exclude_locs=index_dict["exclude_locs"],
            )
            return (key_str, graph, failures)
        except Exception:
            failures["graph"].append(key_str)
            return (key_str, None, failures)

    def _bond_keys_for_source(self, source: str, all_bond_keys: set) -> set:
        """Return bond feature keys attributable to ``source`` ('bond', 'qtaim', 'orca')."""
        known = set(self._bond_keys_by_source.get(source, ()))
        unclaimed = (
            all_bond_keys
            - self._bond_keys_by_source["bond"]
            - self._bond_keys_by_source["qtaim"]
            - self._bond_keys_by_source["orca"]
        )
        for fk in unclaimed:
            if fk.startswith("orca_"):
                if source == "orca":
                    known.add(fk)
            elif fk in ("fuzzy", "laplace", "ibsi") or (
                self.bond_filter and fk in self.bond_filter
            ):
                if source == "bond":
                    known.add(fk)
            elif source == "bond" and "qtaim" not in self.data_inputs:
                known.add(fk)
            elif source == "qtaim" and "qtaim" in self.data_inputs:
                known.add(fk)
        return known

    def process(
        self,
        return_info=False,
    ) -> Dict[
        str, Union[HeteroGraphStandardScalerIterative, HeteroGraphLogMagnitudeScaler],
    ]:
        """
        Main loop for processing the LMDB files and generating the graphs.
        Uses parallel processing with ThreadPoolExecutor.
        """
        self.logger.info("Starting QTAIMConverter processing...")
        all_source_keys = self.lmdb_dict["geom_lmdb"]["keys"]
        self.logger.info(f"Total keys before partitioning: {len(all_source_keys)}")

        keys_to_iterate = self._partition_keys(all_source_keys)
        self.logger.info(f"Keys to process in this shard: {len(keys_to_iterate)}")
        self.logger.info(f"Using {self.n_workers} workers for parallel processing")

        pending_keys, all_done = self._prepare_restart_state(keys_to_iterate)
        if all_done:
            if self.auto_merge and self.total_shards > 1:
                self._auto_merge_shards()
            if return_info:
                return {
                    "fail_log_dict": self.fail_log_dict,
                    "keys_to_iterate": keys_to_iterate,
                    "processed_count": 0,
                    "total_count": self.existing_graph_count,
                }
            return

        write_buffer = []
        processed_count = 0
        next_graph_idx = self.existing_graph_count

        # Phase 1: Initialize grapher schema deterministically from source keys
        self.logger.info("Phase 1: Initializing grapher...")
        fallback_wrapper = None
        for probe_idx, key in enumerate(all_source_keys):
            try:
                value_structure = self.__getitem__("geom_lmdb", key)
                if value_structure is None:
                    continue
                mol_graph, global_feats = gather_structure_info(value_structure)
                bond_feats = {}
                atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
                id_str = clean_id(key) if isinstance(key, bytes) else str(key)

                dict_qtaim_raw = self.__getitem__("qtaim_lmdb", key)
                if dict_qtaim_raw is None:
                    continue

                (disc_atom, disc_bond, atom_feats, bond_feats, connected_bond_paths) = parse_qtaim_data(
                    dict_qtaim_raw, atom_feats, bond_feats,
                    atom_keys=self.keys_data["atom"] or None,
                    bond_keys=self.keys_data["bond"] or None,
                )
                if not self.keys_data["atom"] and disc_atom:
                    self.keys_data["atom"].extend(disc_atom)
                if not self.keys_data["bond"] and disc_bond:
                    self.keys_data["bond"].extend(disc_bond)

                mol_wrapper = MoleculeWrapper(
                    mol_graph, functional_group=None, free_energy=None, id=id_str,
                    bonds=connected_bond_paths, non_metal_bonds=connected_bond_paths,
                    atom_features=atom_feats, bond_features=bond_feats,
                    global_features=global_feats, original_atom_ind=None, original_bond_mapping=None,
                )
                if not connected_bond_paths and not self.keys_data["bond"] and probe_idx < 64:
                    if fallback_wrapper is None:
                        fallback_wrapper = mol_wrapper
                    continue
                fallback_wrapper = mol_wrapper
                break
            except Exception as e:
                self.logger.debug(f"Failed QTAIM probe on key {key}: {e}")
                continue

        if fallback_wrapper is not None:
            try:
                grapher_candidate = get_grapher(
                    element_set=self.element_set,
                    atom_keys=self.keys_data["atom"],
                    bond_keys=self.keys_data["bond"],
                    global_keys=self.keys_data["global"],
                    allowed_ring_size=self.config_dict["allowed_ring_size"],
                    allowed_charges=self.config_dict["allowed_charges"],
                    allowed_spins=self.config_dict["allowed_spins"],
                    self_loop=True,
                    atom_featurizer_tf=True,
                    bond_featurizer_tf=True,
                    global_featurizer_tf=True,
                )
                probe_graph = build_and_featurize_graph(grapher_candidate, fallback_wrapper)
                self.index_dict = get_include_exclude_indices(
                    feat_names=grapher_candidate.feat_names,
                    target_dict=self.keys_target,
                )
                split_graph_labels(
                    probe_graph,
                    include_names=self.index_dict["include_names"],
                    include_locs=self.index_dict["include_locs"],
                    exclude_locs=self.index_dict["exclude_locs"],
                )
                self.grapher = grapher_candidate
                self.config_dict["index_dict"] = self.index_dict
                self.overwrite_config()
                self.logger.info(f"Grapher initialized with element_set: {self.element_set}")
            except Exception as e:
                self.logger.error(f"Failed to initialize QTAIM grapher: {e}")

        if self.grapher is None:
            self.logger.error("Failed to initialize grapher with any key")
            return self.finalize(
                return_info=return_info,
                keys_to_iterate=keys_to_iterate,
                processed_count=0,
                total_graph_count=next_graph_idx,
            )

        # Phase 2: Process pending keys in parallel
        self.logger.info(f"Phase 2: Processing {len(pending_keys)} pending keys with {self.n_workers} workers...")

        def process_key(key):
            return self._build_graph_for_key_qtaim(key, self.grapher, self.index_dict)

        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(process_key, key): key for key in pending_keys}

            for future in as_completed(futures):
                try:
                    key_str, graph, failures = future.result()

                    for fail_type, fail_list in failures.items():
                        self.fail_log_dict[fail_type].extend(fail_list)

                    if graph is not None:
                        self.feature_scaler_iterative.update([graph])
                        self.label_scaler_iterative.update([graph])

                        write_buffer.append((
                            f"{next_graph_idx}".encode("ascii"),
                            pickle.dumps({"molecule_graph": serialize_graph(graph, ret=True)}, protocol=-1),
                        ))
                        self._processed_source_keys.add(key_str)
                        next_graph_idx += 1
                        processed_count += 1

                        if len(write_buffer) >= self.batch_size:
                            self._commit_write_buffer(write_buffer, next_graph_idx)

                except Exception as e:
                    self.logger.warning(f"Error processing future: {e}")

        if write_buffer:
            self._commit_write_buffer(write_buffer, next_graph_idx)

        ret_info = self.finalize(
            return_info=return_info,
            keys_to_iterate=keys_to_iterate,
            processed_count=processed_count,
            total_graph_count=next_graph_idx,
        )

        # Auto-merge shards if this is the last shard
        if self.auto_merge and self.total_shards > 1:
            self._auto_merge_shards()

        if return_info:
            return ret_info


class GeneralConverter(Converter):
    def __init__(self, config_dict: Dict[str, Any], config_path: str = None):

        super().__init__(config_dict, config_path)

        self.fail_log_dict = {
            "structure": [],
            "graph": [],
            "scaler": [],
            "qtaim": [], # possible set of dicts to draw from
            "charge": [],
            "fuzzy_full": [],
            "bonds": [],
            "other": [],
            "orca": [],
        }

        self.bonding_scheme = self.config_dict.get("bonding_scheme", "structural")

        # Auto-detect data_inputs from available LMDB sources if not explicitly set
        # This ensures Phase 1 (grapher init) and Phase 2 (parallel processing) read
        # the same data sources consistently.
        _lmdb_to_data_input = {
            "geom_lmdb": "geom",
            "qtaim_lmdb": "qtaim",
            "charge_lmdb": "charge",
            "fuzzy_full_lmdb": "fuzzy",
            "fuzzy_lmdb": "fuzzy",
            "other_lmdb": "other",
            "bond_lmdb": "bond",
            "bonds_lmdb": "bond",
            "orca_lmdb": "orca",
        }
        if "data_inputs" in self.config_dict:
            self.data_inputs = self.config_dict["data_inputs"]
        else:
            available_lmdbs = set(self.config_dict.get("lmdb_locations", {}).keys())
            auto_detected = []
            for lmdb_key, data_name in _lmdb_to_data_input.items():
                if lmdb_key in available_lmdbs and data_name not in auto_detected:
                    auto_detected.append(data_name)
            self.data_inputs = auto_detected if auto_detected else ["geom", "qtaim", "charge"]

        self.charge_filter = config_dict.get("charge_filter", None)

        # Optional filters for fuzzy and other data
        self.fuzzy_filter = config_dict.get("fuzzy_filter", None)
        self.other_filter = config_dict.get("other_filter", None)
        # orca_filter=None falls back to DEFAULT_ORCA_FILTER inside parse_orca_data.
        self.orca_filter = config_dict.get("orca_filter", None)
        # Rows whose orca.json predates this parser version are treated as missing
        # orca data (so missing_data_strategy applies). 0 or null disables the gate.
        self.orca_min_parser_version = config_dict.get("orca_min_parser_version", ORCA_PARSER_VERSION)

        # Double-dip warning: parse_orca.merge_orca_into_charge_json copies
        # mulliken/loewdin/mayer charges from orca.out into charge.json, so
        # surfacing both via charge.lmdb and orca.lmdb produces duplicate features.
        if (
            config_dict.get("charge_filter") is not None
            and config_dict.get("orca_filter") is not None
        ):
            self.logger.warning(
                "Both charge_filter and orca_filter are set. orca.out partial charges "
                "are merged into charge.json by parse_orca.py, so you may end up with "
                "duplicate Mulliken/Loewdin/Mayer features. Pick one source per scheme."
            )

        # Bond parsing options (for bonding_scheme="bonding")
        self.bond_filter = config_dict.get("bond_filter", None)  # e.g., ["fuzzy", "ibsi"]
        self.bond_cutoff = config_dict.get("bond_cutoff", None)  # e.g., 0.3 for fuzzy threshold
        self.bond_list_definition = config_dict.get("bond_list_definition", "fuzzy")  # which bond type defines connectivity

        # Missing data strategy: "skip" (default) or "sentinel" (fill with NaN)
        self.missing_data_strategy = config_dict.get("missing_data_strategy", "skip")
        self.sentinel_value = config_dict.get("sentinel_value", float("nan"))
        # Per scheme within a record: a charge_filter/fuzzy_filter scheme the record lacks (e.g.
        # MBIS recorded as permanently skipped) gets sentinel_value and a missing_<kind>_<scheme>
        # flag instead of leaving the record without those features
        self.fill_missing_schemes = bool(config_dict.get("fill_missing_schemes", False))
        self._scheme_fill = self.sentinel_value if self.fill_missing_schemes else None
        if self.fill_missing_schemes and self.charge_filter is None and self.fuzzy_filter is None:
            self.logger.warning("fill_missing_schemes needs charge_filter/fuzzy_filter to know the expected schemes")
        # charge_<scheme>_dipole_mag globals are computed from the charges, so they must stay out of
        # the inputs whenever a charge is a target; False drops them even if keys_data lists them
        self.charge_dipole_global = bool(config_dict.get("charge_dipole_global", True))
        if not self.charge_dipole_global:
            self.keys_data["global"] = [
                k for k in self.keys_data["global"]
                if not (k.startswith("charge_") and k.endswith("_dipole_mag"))
            ]

        # Build reverse mapping: data_input name -> actual LMDB key in lmdb_dict
        # This resolves naming inconsistencies (e.g. "fuzzy" -> "fuzzy_full_lmdb" or "fuzzy_lmdb")
        self._bond_keys_by_source: Dict[str, set] = {
            "bond": set(),
            "qtaim": set(),
            "orca": set(),
        }
        self._data_input_to_lmdb_key = {}
        available_lmdbs = set(self.config_dict.get("lmdb_locations", {}).keys())
        for lmdb_key, data_name in _lmdb_to_data_input.items():
            if lmdb_key in available_lmdbs and data_name not in self._data_input_to_lmdb_key:
                self._data_input_to_lmdb_key[data_name] = lmdb_key

        missing_sources = [m for m in self.data_inputs if m not in self._data_input_to_lmdb_key]
        if missing_sources:
            self.close()
            raise ValueError(
                f"data_inputs requests {missing_sources} but no matching LMDB location was configured "
                f"in lmdb_locations ({list(available_lmdbs)})"
            )

        # Atomic dipole vectors on atom.vec_labels plus raw net charge / multiplicity on the
        # global store (utils/atom_vector_labels.py)
        self.atom_vector_labels = bool(config_dict.get("atom_vector_labels", False))
        # charge_becke_raw = Z - becke_fuzzy_density is derived from the fuzzy record whenever
        # keys_data lists it; a fuzzy_filter of [] reads the record without adding fuzzy inputs
        self._derive_raw_becke = RAW_BECKE_NAME in self.keys_data["atom"]
        for needed, why in (("charge", self.atom_vector_labels), ("fuzzy", self._derive_raw_becke)):
            if why and needed not in self.data_inputs:
                self.close()
                raise ValueError(
                    f"{'atom_vector_labels' if needed == 'charge' else RAW_BECKE_NAME} needs "
                    f"'{needed}' in data_inputs ({self.data_inputs})"
                )
        # the Becke population (and its sum) would hand the model a raw Becke target
        self._raw_becke_is_target = RAW_BECKE_NAME in self.keys_target["atom"]
        if self._raw_becke_is_target:
            leaked = [k for k in self.keys_data["atom"] if k == RAW_BECKE_LEAK_ATOM]
            leaked += [k for k in self.keys_data["global"] if k in RAW_BECKE_LEAK_GLOBAL]
            if leaked:
                self.logger.warning(f"{RAW_BECKE_NAME} is a target: dropping the inputs {leaked}")
            self.keys_data["atom"] = [k for k in self.keys_data["atom"] if k != RAW_BECKE_LEAK_ATOM]
            self.keys_data["global"] = [k for k in self.keys_data["global"] if k not in RAW_BECKE_LEAK_GLOBAL]
        if self.restart and self.existing_graph_count > 0:
            # a restart must not mix graphs with and without the vector labels; an LMDB
            # without the stamp was built before the option existed, so without them
            extra = pickle.loads(self._existing_extra_raw) if self._existing_extra_raw is not None else None
            stored = "vector_label_names" in (extra or {})
            if stored != self.atom_vector_labels:
                self.close()
                raise ValueError(
                    f"{self.file}: existing graphs were built with atom_vector_labels={stored}, "
                    f"this run asks for {self.atom_vector_labels}; rebuild with restart=False"
                )
            # nor graphs that still carry the inputs this version drops for a raw Becke target
            if self._raw_becke_is_target:
                with self.db.begin(write=False) as txn:
                    names_raw = txn.get(b"feature_names")
                names = pickle.loads(names_raw) if names_raw is not None else {}
                stale = [k for k in names.get("atom", []) if k == RAW_BECKE_LEAK_ATOM]
                stale += [k for k in names.get("global", []) if k in RAW_BECKE_LEAK_GLOBAL]
                if stale:
                    self.close()
                    raise ValueError(
                        f"{self.file}: existing graphs have the inputs {stale}, which leak the "
                        f"{RAW_BECKE_NAME} target and are no longer built; rebuild with restart=False"
                    )

    @staticmethod
    def _is_closed_shell_spin_feature(feat_key: str) -> bool:
        """True for spin-only descriptors that are physically 0.0 on RKS singlets (spin == 1)."""
        if feat_key.startswith("spin_"):
            return True
        if feat_key.startswith("fuzzy_") and (
            feat_key.endswith("_fuzzy_spin") or "_fuzzy_spin_" in feat_key
        ):
            return True
        if feat_key in ("orca_s_squared", "orca_spin_mulliken", "orca_spin_loewdin"):
            return True
        return False

    def _fill_closed_shell_spin_zeros(
        self, atom_feats: Dict[int, Dict[str, Any]], global_feats: Dict[str, Any]
    ) -> None:
        """Backfill sentinel_value for skipped charge schemes' spin keys first, then
        populate 0.0 for remaining open-shell-only spin keys on singlets (spin == 1).
        """
        if self.fill_missing_schemes and self.charge_filter:
            atom_keys_set = set(self.keys_data.get("atom", ()))
            for scheme in self.charge_filter:
                spin_key = f"spin_{scheme}"
                if spin_key in atom_keys_set and global_feats.get(f"missing_charge_{scheme}") == 1.0:
                    for af in atom_feats.values():
                        af.setdefault(spin_key, self.sentinel_value)

        if global_feats.get("spin") == 1:
            for fk in self.keys_data.get("atom", ()):
                if self._is_closed_shell_spin_feature(fk):
                    for af in atom_feats.values():
                        af.setdefault(fk, 0.0)
            for fk in self.keys_data.get("global", ()):
                if self._is_closed_shell_spin_feature(fk):
                    global_feats.setdefault(fk, 0.0)

    def _parse_fuzzy(self, dict_fuzzy: dict, n_atoms: int):
        """parse_fuzzy_data with this converter's filter, minus the inputs that leak a raw Becke target."""
        if self._raw_becke_is_target:
            # the population is the target in disguise: the parser never sees it, so it
            # neither becomes an input nor fails the record on an unreadable value
            dict_fuzzy = {k: v for k, v in dict_fuzzy.items() if k != RAW_BECKE_FUZZY_KEY}
        atom_feats_fuzzy, global_fuzzy_feats = parse_fuzzy_data(
            dict_fuzzy, n_atoms, self.fuzzy_filter, fill_missing=self._scheme_fill
        )
        if self._raw_becke_is_target:
            for feats in atom_feats_fuzzy.values():
                feats.pop(RAW_BECKE_LEAK_ATOM, None)
            for key in (*RAW_BECKE_LEAK_GLOBAL, "missing_fuzzy_" + RAW_BECKE_FUZZY_KEY):
                global_fuzzy_feats.pop(key, None)
        return atom_feats_fuzzy, global_fuzzy_feats

    def _extra_dataset_info_bytes(self) -> bytes:
        info = build_extra_dataset_info(self.keys_target, self._existing_extra_raw)
        # carried-over metadata must describe this build, not an earlier one
        for key in ("vector_label_names", "vector_label_units", "vector_label_scale"):
            info.pop(key, None)
        if self.atom_vector_labels:
            info["vector_label_names"] = {"atom": list(VECTOR_LABEL_NAMES)}
            info["vector_label_units"] = VECTOR_LABEL_UNITS
        return pickle.dumps(info, protocol=-1)

    def _build_graph_for_key(
        self,
        key: bytes,
        grapher,
        index_dict: dict,
        ignore_restart: bool = False,
    ) -> Tuple[str, Optional[Any], Dict[str, List[str]]]:
        """
        Build a graph for a single key. Thread-safe for parallel processing.

        Returns:
            Tuple of (key_str, graph or None, failures_dict)
        """
        failures = {k: [] for k in self.fail_log_dict.keys()}

        if isinstance(key, bytes):
            key_str = key.decode("ascii")
        else:
            key_str = str(key)

        # Check restart
        if not ignore_restart and self.restart and key_str in self.existing_keys:
            return (key_str, None, failures)

        try:
            # Structure
            value_structure = self.__getitem__(self._data_input_to_lmdb_key["geom"], key)
            if value_structure is None:
                failures["structure"].append(key_str)
                return (key_str, None, failures)

            mol_graph, global_feats = gather_structure_info(value_structure)
            bond_feats = {}
            atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
            bonds = value_structure["bonds"]
            bond_list = {tuple(sorted(b)): None for b in bonds if b[0] != b[1]}

            id = clean_id(key) if isinstance(key, bytes) else key_str
        except Exception as e:
            logging.error(f"Error parsing structure for key {key_str}: {e}")
            failures["structure"].append(key_str)
            return (key_str, None, failures)

        dict_charge_raw = None
        dict_fuzzy_raw = None

        # Charge data
        if "charge" in self.data_inputs:
            try:
                dict_charge_raw = self.__getitem__(self._data_input_to_lmdb_key["charge"], key)
                if dict_charge_raw is not None:
                    atom_feats_charge, global_dipole_feats = parse_charge_data(
                        dict_charge_raw, global_feats["n_atoms"], self.charge_filter, fill_missing=self._scheme_fill,
                        include_dipoles=self.charge_dipole_global,
                    )
                    global_feats.update(global_dipole_feats)
                    for atom_idx, charge_feats in atom_feats_charge.items():
                        if atom_idx in atom_feats:
                            atom_feats[atom_idx].update(charge_feats)
                        else:
                            atom_feats[atom_idx] = charge_feats
                else:
                    failures["charge"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing charge data for key {key_str}: {e}")
                failures["charge"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # QTAIM data
        connected_bond_paths = None
        if "qtaim" in self.data_inputs:
            try:
                dict_qtaim_raw = self.__getitem__(self._data_input_to_lmdb_key["qtaim"], key)
                if dict_qtaim_raw is not None:
                    (_, _, atom_feats, bond_feats, connected_bond_paths) = parse_qtaim_data(
                        dict_qtaim_raw, atom_feats, bond_feats,
                        atom_keys=None,
                        bond_keys=None,
                    )
                else:
                    failures["qtaim"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing QTAIM data for key {key_str}: {e}")
                failures["qtaim"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # Fuzzy data
        if "fuzzy" in self.data_inputs:
            try:
                dict_fuzzy_raw = self.__getitem__(self._data_input_to_lmdb_key["fuzzy"], key)
                if dict_fuzzy_raw is not None:
                    if self._derive_raw_becke:
                        q_raw, _, status, _ = checked_raw_becke_charges(
                            dict_fuzzy_raw, global_feats["n_atoms"], global_feats["charge"]
                        )
                        if status != "ok":
                            # unusable Becke populations count as missing fuzzy data
                            failures["fuzzy_full"].append(key_str)
                            if self.missing_data_strategy == "skip":
                                return (key_str, None, failures)
                        for atom_idx, q in enumerate(q_raw):
                            atom_feats[atom_idx][RAW_BECKE_NAME] = float(q)
                    atom_feats_fuzzy, global_fuzzy_feats = self._parse_fuzzy(dict_fuzzy_raw, global_feats["n_atoms"])
                    global_feats.update(global_fuzzy_feats)
                    for atom_idx, fuzzy_feats in atom_feats_fuzzy.items():
                        if atom_idx in atom_feats:
                            atom_feats[atom_idx].update(fuzzy_feats)
                        else:
                            atom_feats[atom_idx] = fuzzy_feats
                else:
                    failures["fuzzy_full"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing fuzzy data for key {key_str}: {e}")
                failures["fuzzy_full"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # Other data
        if "other" in self.data_inputs:
            try:
                dict_other_raw = self.__getitem__(self._data_input_to_lmdb_key["other"], key)
                if dict_other_raw is not None:
                    global_other_feats = parse_other_data(dict_other_raw, self.other_filter)
                    global_feats.update(global_other_feats)
                else:
                    failures["other"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing other data for key {key_str}: {e}")
                failures["other"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # Orca data
        if "orca" in self.data_inputs:
            try:
                dict_orca_raw = self.__getitem__(self._data_input_to_lmdb_key["orca"], key)
                if dict_orca_raw is not None:
                    orca_atom_feats, orca_bond_feats, global_orca_feats = parse_orca_data(
                        dict_orca_raw, global_feats["n_atoms"], self.orca_filter,
                        min_parser_version=self.orca_min_parser_version,
                    )
                    global_feats.update(global_orca_feats)
                    for atom_idx, of in orca_atom_feats.items():
                        atom_feats.setdefault(atom_idx, {}).update(of)
                    for bond_key, bf in orca_bond_feats.items():
                        bond_feats.setdefault(bond_key, {}).update(bf)
                else:
                    failures["orca"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except StaleOrcaParseError:
                # stale orca.json is missing data, not a parse error
                failures["orca"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing orca data for key {key_str}: {e}")
                failures["orca"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # Bonds LMDB
        bonds_from_lmdb = None
        if "bond" in self.data_inputs:
            try:
                dict_bonds_raw = self.__getitem__(self._data_input_to_lmdb_key["bond"], key)
                if dict_bonds_raw is not None:
                    bond_feats_from_lmdb, bonds_from_lmdb = parse_bond_data(
                        dict_bonds_raw,
                        bond_filter=self.bond_filter,
                        cutoff=self.bond_cutoff,
                        bond_list_definition=self.bond_list_definition,
                        bond_feats=None,
                        clean=True,
                        as_lists=False,
                    )
                    if bond_feats_from_lmdb:
                        for bond_key, bond_value in bond_feats_from_lmdb.items():
                            if bond_key in bond_feats:
                                bond_feats[bond_key].update(bond_value)
                            else:
                                bond_feats[bond_key] = bond_value
                else:
                    failures["bonds"].append(key_str)
                    if self.missing_data_strategy == "skip":
                        return (key_str, None, failures)
            except Exception as e:
                logging.error(f"Error parsing bonds for key {key_str}: {e}")
                failures["bonds"].append(key_str)
                if self.missing_data_strategy == "skip":
                    return (key_str, None, failures)

        # Select bond definitions
        if self.bonding_scheme == "qtaim":
            selected_bond_definitions = connected_bond_paths
        elif self.bonding_scheme == "bonding":
            if bonds_from_lmdb is not None:
                selected_bond_definitions = {tuple(sorted(b)): None for b in bonds_from_lmdb}
            else:
                selected_bond_definitions = bond_list
        else:
            selected_bond_definitions = bond_list

        # Ensure all selected bonds have expected features (fill missing with 0.0
        # ONLY for bond descriptor sources that actually loaded for this molecule;
        # under missing_data_strategy == "sentinel", missing bond sources must stay
        # unset here so the sentinel backfill below writes sentinel_value instead).
        bond_keys_expected = set(self.keys_data.get("bond", ()))
        for bf in bond_feats.values():
            bond_keys_expected.update(bf.keys())
        missing_bond_keys: set = set()
        if self.missing_data_strategy == "sentinel":
            if failures["bonds"]:
                missing_bond_keys.update(self._bond_keys_for_source("bond", bond_keys_expected))
            if failures["qtaim"]:
                missing_bond_keys.update(self._bond_keys_for_source("qtaim", bond_keys_expected))
            if failures["orca"]:
                missing_bond_keys.update(self._bond_keys_for_source("orca", bond_keys_expected))
        zero_fill_bond_keys = bond_keys_expected - missing_bond_keys
        if zero_fill_bond_keys and selected_bond_definitions:
            for bond_def in selected_bond_definitions:
                bond_tuple = tuple(sorted(bond_def)) if not isinstance(bond_def, tuple) else bond_def
                if bond_tuple not in bond_feats:
                    bond_feats[bond_tuple] = {k: 0.0 for k in zero_fill_bond_keys}
                else:
                    for k in zero_fill_bond_keys:
                        if k not in bond_feats[bond_tuple]:
                            bond_feats[bond_tuple][k] = 0.0

        # Ensure closed-shell singlets carry 0.0 for any spin features discovered on UKS records
        self._fill_closed_shell_spin_zeros(atom_feats, global_feats)

        # When missing_data_strategy == 'sentinel', backfill any absent expected keys with sentinel_value
        if self.missing_data_strategy == "sentinel":
            for fk in self.keys_data.get("atom", ()):
                for af in atom_feats.values():
                    af.setdefault(fk, self.sentinel_value)
            expected_bond_keys = self.keys_data.get("bond", ())
            if expected_bond_keys and selected_bond_definitions:
                for bond_def in selected_bond_definitions:
                    bt = tuple(sorted(bond_def)) if not isinstance(bond_def, tuple) else bond_def
                    bf_entry = bond_feats.setdefault(bt, {})
                    for fk in expected_bond_keys:
                        bf_entry.setdefault(fk, self.sentinel_value)
            for fk in self.keys_data.get("global", ()):
                global_feats.setdefault(fk, self.sentinel_value)

        # Build graph
        try:
            mol_wrapper = MoleculeWrapper(
                mol_graph,
                functional_group=None,
                free_energy=None,
                id=id,
                bonds=selected_bond_definitions,
                non_metal_bonds=selected_bond_definitions,
                atom_features=atom_feats,
                bond_features=bond_feats,
                global_features=global_feats,
                original_atom_ind=None,
                original_bond_mapping=None,
            )

            graph = build_and_featurize_graph(grapher, mol_wrapper)

            split_graph_labels(
                graph,
                include_names=index_dict["include_names"],
                include_locs=index_dict["include_locs"],
                exclude_locs=index_dict["exclude_locs"],
            )

            if self.atom_vector_labels:
                attach_vector_labels(
                    graph,
                    atomic_dipole_vectors(dict_charge_raw, global_feats["n_atoms"]),
                    global_feats["charge"],
                    global_feats["spin"],
                )

            return (key_str, graph, failures)
        except Exception as e:
            self.logger.error(f"Error building graph for key {key_str}: {e}", exc_info=True)
            failures["graph"].append(key_str)
            return (key_str, None, failures)

    def _bond_keys_for_source(self, source: str, all_bond_keys: set) -> set:
        """Return bond feature keys attributable to ``source`` ('bond', 'qtaim', 'orca')."""
        known = set(self._bond_keys_by_source.get(source, ()))
        unclaimed = (
            all_bond_keys
            - self._bond_keys_by_source["bond"]
            - self._bond_keys_by_source["qtaim"]
            - self._bond_keys_by_source["orca"]
        )
        for fk in unclaimed:
            if fk.startswith("orca_"):
                if source == "orca":
                    known.add(fk)
            elif fk in ("fuzzy", "laplace", "ibsi") or (
                self.bond_filter and fk in self.bond_filter
            ):
                if source == "bond":
                    known.add(fk)
            elif source == "bond" and "qtaim" not in self.data_inputs:
                known.add(fk)
            elif source == "qtaim" and "qtaim" in self.data_inputs:
                known.add(fk)
        return known

    def process(
        self,
        return_info=False,
    ) -> Dict[
        str, Union[HeteroGraphStandardScalerIterative, HeteroGraphLogMagnitudeScaler],

    ]:
        """
        Main loop for processing the LMDB files and generating the graphs.
        Uses parallel processing with ThreadPoolExecutor.
        """
        self.logger.info("Starting GeneralConverter processing...")

        all_source_keys = self.lmdb_dict["geom_lmdb"]["keys"]
        self.logger.info(f"Total keys before partitioning: {len(all_source_keys)}")

        keys_to_iterate = self._partition_keys(all_source_keys)
        self.logger.info(f"Keys to process in this shard: {len(keys_to_iterate)}")
        self.logger.info(f"Using {self.n_workers} workers for parallel processing")

        pending_keys, all_done = self._prepare_restart_state(keys_to_iterate)
        if all_done:
            if self.auto_merge and self.total_shards > 1:
                self._auto_merge_shards()
            if return_info:
                return {
                    "fail_log_dict": self.fail_log_dict,
                    "keys_to_iterate": keys_to_iterate,
                    "processed_count": 0,
                    "total_count": self.existing_graph_count,
                }
            return

        write_buffer = []
        processed_count = 0
        next_graph_idx = self.existing_graph_count

        # Phase 1: Deterministically discover feature schema across source keys (gated on self.data_inputs)
        self.logger.info("Phase 1: Discovering schema and initializing grapher...")
        valid_probe_keys = []
        saw_bonded = False
        saw_open_shell = False
        needs_bond_discovery = any(m in self.data_inputs for m in ("qtaim", "bond", "orca"))
        needs_spin_discovery = any(m in self.data_inputs for m in ("charge", "fuzzy", "orca"))

        for probe_idx, key in enumerate(all_source_keys):
            key_str = key.decode("ascii") if isinstance(key, bytes) else str(key)
            try:
                value_structure = self.__getitem__(self._data_input_to_lmdb_key["geom"], key)
                if value_structure is None:
                    continue
                mol_graph, global_feats = gather_structure_info(value_structure)
                bond_feats = {}
                atom_feats = {i: {} for i in range(global_feats["n_atoms"])}
                bonds = value_structure["bonds"]
                bond_list = {tuple(sorted(b)): None for b in bonds if b[0] != b[1]}

                connected_bond_paths = None
                if "qtaim" in self.data_inputs:
                    dict_qtaim_raw = self.__getitem__(self._data_input_to_lmdb_key["qtaim"], key)
                    if dict_qtaim_raw is not None:
                        (_, _, atom_feats, bond_feats, connected_bond_paths) = parse_qtaim_data(
                            dict_qtaim_raw, atom_feats, bond_feats, atom_keys=None, bond_keys=None
                        )
                        sample_atom = next((v for v in atom_feats.values() if v), {})
                        for feat_key in sample_atom.keys():
                            if feat_key not in self.keys_data["atom"]:
                                self.keys_data["atom"].append(feat_key)
                        sample_bond = next((v for v in bond_feats.values() if v), {})
                        for feat_key in sample_bond.keys():
                            self._bond_keys_by_source["qtaim"].add(feat_key)
                            if feat_key not in self.keys_data["bond"]:
                                self.keys_data["bond"].append(feat_key)
                    elif self.missing_data_strategy == "skip":
                        continue

                if "charge" in self.data_inputs:
                    dict_charge_raw = self.__getitem__(self._data_input_to_lmdb_key["charge"], key)
                    if dict_charge_raw is not None:
                        atom_feats_charge, global_dipole_feats = parse_charge_data(
                            dict_charge_raw, global_feats["n_atoms"], self.charge_filter,
                            fill_missing=self._scheme_fill, include_dipoles=self.charge_dipole_global,
                        )
                        for feat_key in atom_feats_charge.get(0, {}).keys():
                            if feat_key not in self.keys_data["atom"]:
                                self.keys_data["atom"].append(feat_key)
                        for feat_key in global_dipole_feats.keys():
                            if feat_key not in self.keys_data["global"]:
                                self.keys_data["global"].append(feat_key)
                    elif self.missing_data_strategy == "skip":
                        continue

                if "fuzzy" in self.data_inputs:
                    dict_fuzzy_raw = self.__getitem__(self._data_input_to_lmdb_key["fuzzy"], key)
                    if dict_fuzzy_raw is not None:
                        # a record the build will skip for its Becke populations is no probe
                        if (
                            self._derive_raw_becke
                            and self.missing_data_strategy == "skip"
                            and checked_raw_becke_charges(
                                dict_fuzzy_raw, global_feats["n_atoms"], global_feats["charge"]
                            )[2] != "ok"
                        ):
                            continue
                        atom_feats_fuzzy, global_fuzzy_feats = self._parse_fuzzy(dict_fuzzy_raw, global_feats["n_atoms"])
                        for feat_key in atom_feats_fuzzy.get(0, {}).keys():
                            if feat_key not in self.keys_data["atom"]:
                                self.keys_data["atom"].append(feat_key)
                        for feat_key in global_fuzzy_feats.keys():
                            if feat_key not in self.keys_data["global"]:
                                self.keys_data["global"].append(feat_key)
                    elif self.missing_data_strategy == "skip":
                        continue

                if "other" in self.data_inputs:
                    dict_other_raw = self.__getitem__(self._data_input_to_lmdb_key["other"], key)
                    if dict_other_raw is not None:
                        global_other_feats = parse_other_data(dict_other_raw, self.other_filter)
                        for feat_key in global_other_feats.keys():
                            if feat_key not in self.keys_data["global"]:
                                self.keys_data["global"].append(feat_key)
                    elif self.missing_data_strategy == "skip":
                        continue

                if "orca" in self.data_inputs:
                    dict_orca_raw = self.__getitem__(self._data_input_to_lmdb_key["orca"], key)
                    if dict_orca_raw is not None:
                        try:
                            orca_atom_feats, orca_bond_feats, global_orca_feats = parse_orca_data(
                                dict_orca_raw, global_feats["n_atoms"], self.orca_filter,
                                min_parser_version=self.orca_min_parser_version,
                            )
                            for feat_key in orca_atom_feats.get(0, {}).keys():
                                if feat_key not in self.keys_data["atom"]:
                                    self.keys_data["atom"].append(feat_key)
                            sample_orca_bond = next(iter(orca_bond_feats.values()), {})
                            for feat_key in sample_orca_bond.keys():
                                self._bond_keys_by_source["orca"].add(feat_key)
                                if feat_key not in self.keys_data["bond"]:
                                    self.keys_data["bond"].append(feat_key)
                            for feat_key in global_orca_feats.keys():
                                if feat_key not in self.keys_data["global"]:
                                    self.keys_data["global"].append(feat_key)
                        except StaleOrcaParseError:
                            if self.missing_data_strategy == "skip":
                                continue
                    elif self.missing_data_strategy == "skip":
                        continue

                bonds_from_lmdb = None
                if "bond" in self.data_inputs:
                    dict_bonds_raw = self.__getitem__(self._data_input_to_lmdb_key["bond"], key)
                    if dict_bonds_raw is not None:
                        bond_feats_from_lmdb, bonds_from_lmdb = parse_bond_data(
                            dict_bonds_raw, bond_filter=self.bond_filter,
                            cutoff=self.bond_cutoff, bond_list_definition=self.bond_list_definition,
                            bond_feats=None, clean=True, as_lists=False,
                        )
                        if bond_feats_from_lmdb:
                            sample_bond = next(iter(bond_feats_from_lmdb.values()), {})
                            for feat_key in sample_bond.keys():
                                self._bond_keys_by_source["bond"].add(feat_key)
                                if feat_key not in self.keys_data["bond"]:
                                    self.keys_data["bond"].append(feat_key)
                    elif self.missing_data_strategy == "skip":
                        continue

                if self.bonding_scheme == "qtaim":
                    sel_bonds = connected_bond_paths
                elif self.bonding_scheme == "bonding" and bonds_from_lmdb is not None:
                    sel_bonds = {tuple(sorted(b)): None for b in bonds_from_lmdb}
                else:
                    sel_bonds = bond_list

                valid_probe_keys.append(key)
                if sel_bonds:
                    saw_bonded = True
                if global_feats.get("spin", 1) != 1:
                    saw_open_shell = True

                # Stop probing once we have seen representative bonded + open-shell records (or hit cap)
                if (not needs_bond_discovery or saw_bonded) and (not needs_spin_discovery or saw_open_shell):
                    break
                if len(valid_probe_keys) >= 64 or probe_idx >= 256:
                    if needs_spin_discovery and not saw_open_shell:
                        # Scan remaining structures cheaply for an open-shell record before giving up
                        for rem_key in all_source_keys[probe_idx + 1 :]:
                            rem_struct = self.__getitem__(self._data_input_to_lmdb_key["geom"], rem_key)
                            if rem_struct is not None and rem_struct.get("spin", 1) != 1:
                                if "charge" in self.data_inputs:
                                    rc = self.__getitem__(self._data_input_to_lmdb_key["charge"], rem_key)
                                    if rc is not None:
                                        ac, gd = parse_charge_data(
                                            rc, len(rem_struct["molecule_graph"]), self.charge_filter,
                                            fill_missing=self._scheme_fill, include_dipoles=self.charge_dipole_global,
                                        )
                                        for fk in ac.get(0, {}).keys():
                                            if fk not in self.keys_data["atom"]:
                                                self.keys_data["atom"].append(fk)
                                        for fk in gd.keys():
                                            if fk not in self.keys_data["global"]:
                                                self.keys_data["global"].append(fk)
                                if "fuzzy" in self.data_inputs:
                                    rf = self.__getitem__(self._data_input_to_lmdb_key["fuzzy"], rem_key)
                                    if rf is not None:
                                        afz, gfz = self._parse_fuzzy(rf, len(rem_struct["molecule_graph"]))
                                        for fk in afz.get(0, {}).keys():
                                            if fk not in self.keys_data["atom"]:
                                                self.keys_data["atom"].append(fk)
                                        for fk in gfz.keys():
                                            if fk not in self.keys_data["global"]:
                                                self.keys_data["global"].append(fk)
                                break
                    break
            except Exception as e:
                self.logger.debug(f"Key {key_str}: schema probe skipped ({e})")
                continue

        # Re-apply charge_dipole_global guard in case keys_data had manual entries
        if not self.charge_dipole_global:
            self.keys_data["global"] = [
                k for k in self.keys_data["global"]
                if not (k.startswith("charge_") and k.endswith("_dipole_mag"))
            ]

        # Build grapher and verify featurization on the first valid probe molecule
        for probe_key in valid_probe_keys:
            try:
                grapher_candidate = get_grapher(
                    element_set=self.element_set,
                    atom_keys=self.keys_data["atom"],
                    bond_keys=self.keys_data["bond"],
                    global_keys=self.keys_data["global"],
                    allowed_ring_size=self.config_dict["allowed_ring_size"],
                    allowed_charges=self.config_dict["allowed_charges"],
                    allowed_spins=self.config_dict["allowed_spins"],
                    self_loop=True,
                    atom_featurizer_tf=True,
                    bond_featurizer_tf=True,
                    global_featurizer_tf=True,
                )
                empty_index = {"include_names": {}, "include_locs": {}, "exclude_locs": {}}
                _, probe_graph, _ = self._build_graph_for_key(
                    probe_key, grapher_candidate, empty_index, ignore_restart=True
                )
                if probe_graph is None:
                    continue
                self.index_dict = get_include_exclude_indices(
                    feat_names=grapher_candidate.feat_names,
                    target_dict=self.keys_target,
                )
                split_graph_labels(
                    probe_graph,
                    include_names=self.index_dict["include_names"],
                    include_locs=self.index_dict["include_locs"],
                    exclude_locs=self.index_dict["exclude_locs"],
                )
                self.grapher = grapher_candidate
                self.config_dict["index_dict"] = self.index_dict
                self.overwrite_config()
                self.logger.info(f"Grapher initialized with keys_data: {self.keys_data}")
                break
            except Exception as e:
                self.logger.warning(f"Failed grapher initialization on probe {probe_key}: {e}", exc_info=True)
                continue

        if self.grapher is None:
            self.logger.error("Failed to initialize grapher with any key")
            return self.finalize(
                return_info=return_info,
                keys_to_iterate=keys_to_iterate,
                processed_count=0,
                total_graph_count=next_graph_idx,
            )

        # Phase 2: Process all pending keys in parallel
        self.logger.info(f"Phase 2: Processing {len(pending_keys)} pending keys with {self.n_workers} workers...")

        def process_key(key):
            return self._build_graph_for_key(key, self.grapher, self.index_dict)

        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(process_key, key): key for key in pending_keys}

            for future in as_completed(futures):
                try:
                    key_str, graph, failures = future.result()

                    for fail_type, fail_list in failures.items():
                        self.fail_log_dict[fail_type].extend(fail_list)

                    if graph is not None:
                        self.feature_scaler_iterative.update([graph])
                        self.label_scaler_iterative.update([graph])

                        write_buffer.append((
                            f"{next_graph_idx}".encode("ascii"),
                            pickle.dumps({"molecule_graph": serialize_graph(graph, ret=True)}, protocol=-1),
                        ))
                        self._processed_source_keys.add(key_str)
                        next_graph_idx += 1
                        processed_count += 1

                        if len(write_buffer) >= self.batch_size:
                            self._commit_write_buffer(write_buffer, next_graph_idx)

                except Exception as e:
                    self.logger.warning(f"Error processing future: {e}")

        if write_buffer:
            self._commit_write_buffer(write_buffer, next_graph_idx)

        ret_info = self.finalize(
            return_info=return_info,
            keys_to_iterate=keys_to_iterate,
            processed_count=processed_count,
            total_graph_count=next_graph_idx,
        )

        # Auto-merge shards if this is the last shard
        if self.auto_merge and self.total_shards > 1:
            self._auto_merge_shards()

        if return_info:
            return ret_info


class ASELMDBConverter:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "ASELMDBConverter is not implemented and is deprecated; use GeneralConverter instead."
        )
