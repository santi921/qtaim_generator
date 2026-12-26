from typing import Dict, List, Union, Any

from qtaim_embed.utils.grapher import get_grapher


def get_include_exclude_indices(
    feat_names: Dict[str, List[str]], target_dict: Dict[str, List[str]]
) -> Dict[str, Dict[str, Union[List[int], List[str]]]]:
    """
    Get the indices of the features to include (labels) and exclude (inputs).

    Preserves the exact column order specified in ``target_dict[node_type]`` for
    ``include_locs`` and ``include_names`` so multi-target regression labels
    align 1-to-1 with ``target_dict`` metadata.

    Args:
        feat_names (Dict[str, List[str]]): Dictionary of feature names per node type.
        target_dict (Dict[str, List[str]]): Dictionary of target feature names per node type.

    Returns:
        Dict[str, Dict[str, Union[List[int], List[str]]]]:
            A dictionary containing include and exclude indices and names.
    """
    target_dict = target_dict or {}
    for node_type, value_list in target_dict.items():
        if value_list and node_type not in feat_names:
            raise ValueError(
                f"Target node_type '{node_type}' not present in feat_names {list(feat_names.keys())}"
            )

    include_locs, exclude_locs = {}, {}
    include_names, exclude_names = {}, {}

    for node_type, value_list in feat_names.items():
        targets = target_dict.get(node_type, [])
        if targets:
            locs = [value_list.index(value) for value in targets]
            include_locs[node_type] = locs
            include_names[node_type] = list(targets)
            target_idx_set = set(locs)
        else:
            target_idx_set = set()

        excl_i = []
        excl_n = []
        for i, value in enumerate(value_list):
            if i not in target_idx_set:
                excl_i.append(i)
                excl_n.append(value)
        if excl_i or node_type in include_names:
            exclude_locs[node_type] = excl_i
            exclude_names[node_type] = excl_n

    return {
        "include_locs": include_locs,
        "exclude_locs": exclude_locs,
        "include_names": include_names,
        "exclude_names": exclude_names,
    }


def split_graph_labels(
    graph: Any,
    include_names: Dict[str, List[str]],
    include_locs: Dict[str, List[int]],
    exclude_locs: Dict[str, List[int]],
) -> None:
    """
    Splits the graph into features and labels.

    For each node type that has a 'feat' attribute, extracts label columns
    (include_locs) into a 'labels' attribute and keeps the remaining columns
    (exclude_locs) as 'feat'.

    Works with PyG HeteroData: features are at graph[node_type].feat.
    """
    for ntype in list(graph.node_types):
        if not hasattr(graph[ntype], "feat"):
            continue
        feat_tensor = graph[ntype].feat
        if ntype in include_names:
            graph[ntype].feat = feat_tensor[:, exclude_locs.get(ntype, [])]
            graph[ntype].labels = feat_tensor[:, include_locs[ntype]]


def initialize_grapher(
    grapher, element_set, atom_keys, bond_keys, global_keys, config_dict
):
    """
    Initialize the grapher object if not already initialized.
    """
    if not grapher:
        grapher = get_grapher(
            element_set=element_set,
            atom_keys=atom_keys,
            bond_keys=bond_keys,
            global_keys=global_keys,
            allowed_ring_size=config_dict["allowed_ring_size"],
            allowed_charges=config_dict["allowed_charges"],
            allowed_spins=config_dict["allowed_spins"],
            self_loop=True,
            atom_featurizer_tf=True,
            bond_featurizer_tf=True,
            global_featurizer_tf=True,
        )
    return grapher


def build_and_featurize_graph(grapher, mol_wrapper):
    """
    Build and featurize a graph using the grapher.
    """
    graph = grapher.build_graph(mol_wrapper)
    graph, _ = grapher.featurize(graph, mol_wrapper, ret_feat_names=True)
    return graph


def split_and_scale_graph(graph, index_dict, feature_scaler, label_scaler):
    """
    Split the graph into features and labels, and update scalers.
    """
    split_graph_labels(
        graph,
        include_names=index_dict["include_names"],
        include_locs=index_dict["include_locs"],
        exclude_locs=index_dict["exclude_locs"],
    )
    feature_scaler.update([graph])
    label_scaler.update([graph])
