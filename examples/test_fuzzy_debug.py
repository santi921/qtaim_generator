#!/usr/bin/env python3
"""Debug fuzzy bonds converter"""

import json
import os
import pickle
import shutil
import traceback
import lmdb


def main():
    from qtaim_gen.source.core.converter import GeneralConverter, _CONVERTER_META_KEYS
    from qtaim_embed.data.lmdb import load_graph_from_serialized

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_file = os.path.join(
        repo_root,
        "qtaim_gen/source/scripts/helpers/configs_converter/general_fuzzy_bonds.json",
    )

    with open(config_file) as f:
        config = json.load(f)

    print("Config loaded:")
    print(f"  bond_filter: {config.get('bond_filter')}")
    print(f"  bond_list_definition: {config.get('bond_list_definition')}")
    print(f"  fuzzy_filter: {config.get('fuzzy_filter')}")
    print(f"  charge_filter: {config.get('charge_filter')}")

    if os.path.exists(config["lmdb_path"]):
        shutil.rmtree(config["lmdb_path"])

    os.makedirs(config["lmdb_path"], exist_ok=True)
    config_path = os.path.join(config["lmdb_path"], "config.json")

    print("\nCreating converter...")
    try:
        converter = GeneralConverter(config, config_path=config_path)
        print("Converter created successfully")

        print("\nRunning process...")
        converter.process()

        print("\nOK: Process completed")

        output_lmdb = os.path.join(config["lmdb_path"], config["lmdb_name"])
        env = lmdb.open(output_lmdb, readonly=True, subdir=False, lock=False)
        with env.begin() as txn:
            cursor = txn.cursor()
            all_keys = [k for k, _ in cursor]
            graph_keys = [k for k in all_keys if k not in _CONVERTER_META_KEYS]
            print(f"\nGraphs created: {len(graph_keys)}/{len(all_keys)}")

            if graph_keys:
                raw = pickle.loads(txn.get(graph_keys[0]))
                graph = load_graph_from_serialized(
                    raw["molecule_graph"] if isinstance(raw, dict) else raw
                )
                print(f"Sample graph: {graph_keys[0].decode('ascii')}")
                print(f"  Node types: {graph.node_types}, Edge types: {graph.edge_types}")
        env.close()

    except Exception as e:
        print(f"\nERROR: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
