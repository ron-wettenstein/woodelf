from itertools import combinations
from typing import Tuple, Generator, List, Dict, Any, Union

import numpy as np
import pandas as pd

from woodelf.core.trees.decision_trees_ensemble import DecisionTreeNode
from woodelf.core.utils import data_to_dict
from woodelf.simple_woodelf import (
    GPU_get_int_dtype_from_depth, get_int_dtype_from_depth
)

try:
    import cupy as cp
    IMPORTED_CP = True
except ModuleNotFoundError as e:
    cp = None
    IMPORTED_CP = False


def init_patterns_dict(tree: DecisionTreeNode, data: Dict[Any, np.ndarray], GPU: bool, int_dtype):
    data_length = len(data[list(data.keys())[0]])
    if GPU:
        root_pattern = cp.zeros(data_length, dtype=int_dtype)
    else:
        root_pattern = np.zeros(data_length, dtype=int_dtype)
    return {tree.index: root_pattern}

def add_children_patterns(patterns_dict, node, path_features, data: Dict[Any, np.ndarray], GPU: bool, int_dtype=int, ignore_neighbor_leaf: bool = False):
    """
    Compute the pattern of the provided node given the cahced patterns in the patterns_dict.
    We assume its parent pattern is in this patterns_dict.

    Compute unique_features_decision_pattern. i.e:
    - If the feature was not appear in the path, do the regular stuff: shift left and add the condition bit
    - If the feature appear in the path, find its relevant bit in the pattern and update it to be an 'and' operation
    between the bit already there and the new condition bit (implement it using masking, creating numbers that are
    all 1's except for the location of the condition bit and then 'and' them.)
    """
    if node.is_leaf():
        return

    left_condition = node.shall_go_left(data, GPU)
    ignore_right = node.feature_name not in path_features and ignore_neighbor_leaf and node.right.is_leaf() and node.left.is_leaf()
    right_condition = None
    if not ignore_right:
        right_condition = ~left_condition
        if not GPU:
            right_condition = right_condition.astype(int_dtype)

    if not GPU:
        left_condition = left_condition.astype(int_dtype)
    my_pattern = patterns_dict[node.index]

    if node.feature_name not in path_features:
        shifted_my_pattern = (my_pattern << 1)
        patterns_dict[node.left.index] = shifted_my_pattern + left_condition

        if not ignore_right:
            patterns_dict[node.right.index] = shifted_my_pattern + right_condition
    else:
        unique_features = []
        for feature in path_features:
            if feature not in unique_features:
                unique_features.append(feature)

        current_feature_bit = 2 ** (len(unique_features) - 1 - unique_features.index(node.feature_name))
        mask = ((2 ** len(unique_features) - 1) - current_feature_bit)
        patterns_dict[node.left.index] = my_pattern & (mask + left_condition*current_feature_bit)
        patterns_dict[node.right.index] = my_pattern & (mask + right_condition*current_feature_bit)

def clean_old_patterns(patterns_dict, node):
    """
    Delete the node patterns and all its children patterns from the cache
    """
    if node is not None and patterns_dict is not None:
        for n in node.bfs():
            if n.index in patterns_dict:
                patterns_dict.pop(n.index)


def ignore_right_neighbor(left_leaf, path, use_neighbor_leaf_trick):
    path_features = [n.feature_name for n in path]
    # It is an ignored right leaf situation if:
    ignored_neighbor = (
            use_neighbor_leaf_trick and  # 1. We allow this trick.
            left_leaf.parent is not None and left_leaf == left_leaf.parent.left and left_leaf.parent.right.is_leaf() and  # 2. This is left leaf with a right neighbor leaf
            left_leaf.parent.parent is not None and  # 3. The parent is not the tree root (see tree.depth <= 1 in decision_patterns_generator)
            left_leaf.parent.feature_name not in path_features[:-1]  # 4. The feature of the current leaf does not repeat in the path
    )
    return ignored_neighbor


def _build_subtree_features(root: DecisionTreeNode) -> Dict[int, frozenset]:
    """Post-order traversal: each node maps to the set of split features in its subtree (including itself)."""
    subtree_feats: Dict[int, frozenset] = {}
    stack = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if node.is_leaf():
            subtree_feats[node.index] = frozenset()
        elif visited:
            subtree_feats[node.index] = (
                frozenset([node.feature_name])
                | subtree_feats[node.left.index]
                | subtree_feats[node.right.index]
            )
        else:
            stack.append((node, True))
            stack.append((node.right, False))
            stack.append((node.left, False))
    return subtree_feats


def decision_patterns_generator_for_feature_subset(
        tree: DecisionTreeNode, data: Union[Dict[Any, np.ndarray], pd.DataFrame], features: List[str], GPU: bool = False,
        ignore_neighbor_leaf: bool = False
) -> Generator[Tuple[DecisionTreeNode, np.array], None, None]:
    """
    Like decision_patterns_generator but only yields leaves whose root-to-leaf path contains at least one
    feature from `features`.

    Preprocessing (post-order) builds a subtree-features map so entire subtrees with no target features
    are skipped in O(1). Once a target feature is encountered on the current path (already_met=True),
    all descendant leaves are yielded without further checks.

    The data is a dict of columns or a DataFrame, as in decision_patterns_generator.
    """
    data = data_to_dict(data, GPU)
    features_set = set(features)
    subtree_feats = _build_subtree_features(tree)

    nodes_to_visit_left = [(tree, False)]  # (node, already_met)
    nodes_to_visit_right = []

    if tree.depth <= 1:
        ignore_neighbor_leaf = False

    all_features = list(data.keys())
    effective_max_decision_pattern_length = min(tree.depth, len(all_features))
    int_dtype = GPU_get_int_dtype_from_depth(effective_max_decision_pattern_length) if GPU else get_int_dtype_from_depth(effective_max_decision_pattern_length)
    patterns = init_patterns_dict(tree, data, GPU, int_dtype)
    nodes_to_path = tree.get_nodes_to_path_dict()

    while nodes_to_visit_left or nodes_to_visit_right:
        if nodes_to_visit_left:
            node, already_met = nodes_to_visit_left.pop()
        else:
            node, already_met = nodes_to_visit_right.pop()
            clean_old_patterns(patterns, node.parent.left)

        if not already_met and len(subtree_feats[node.index] & features_set) == 0:
            if node.index in patterns:
                patterns.pop(node.index)
            continue

        path = nodes_to_path[node.index]
        path_features = [n.feature_name for n in path]

        add_children_patterns(patterns, node, path_features, data, GPU, int_dtype, ignore_neighbor_leaf)

        if node.is_leaf():
            if node.index in patterns:
                yield node, patterns[node.index]
        else:
            child_already_met = already_met or (node.feature_name in features_set)
            nodes_to_visit_left.append((node.left, child_already_met))
            nodes_to_visit_right.append((node.right, child_already_met))


def get_value_keys_and_decision_pattern_bits(features_in_path: List, interaction_values: bool) -> List[Tuple]:
    """
    The output key of every feature of a path with unique features (of every pair of features when interaction_values
    is True), with its bit (bits) in the decision patterns. Pairs come as (low bit, high bit) and their key is the
    sorted pair of features.
    """
    depth = len(features_in_path)
    bits = [1 << (depth - 1 - index) for index in range(depth)] # the first feature in the path is the most significant bit
    if not interaction_values:
        return [(features_in_path[index], (bits[index],)) for index in range(depth)]
    return [
        (tuple(sorted([features_in_path[index1], features_in_path[index2]])), (bits[index2], bits[index1]))
        for index1, index2 in combinations(range(depth), 2)
    ]


def decision_patterns_generator(
        tree: DecisionTreeNode, data: Union[Dict[Any, np.ndarray], pd.DataFrame], GPU: bool = False,
        ignore_neighbor_leaf: bool = False
) -> Generator[Tuple[DecisionTreeNode, np.array], None, None]:
    """
    Compute the decision patterns of the provided data for all the root-to-leaf paths in the provided tree.
    This generator will return one leaf at a time, it will return a tuple with the leaf index as the first item
    and this leaf's decision patterns as the second item.

    This implementation is RAM efficient. In the naive implementation all the pattern of all the nodes of the
    trees are saved in the RAM (its O(L2^D) RAM). In this implementation only the patterns of the nodes
    of the current path (and their imminent children) as same, achieving an O(D2^D) memory complexity.

    The data is a dict mapping between columns and NumPy arrays, or CuPy arrays when GPU is True. A DataFrame is also
    accepted and converted here (see data_to_dict), on every call, so callers that run many trees convert it once
    beforehand.
    """
    data = data_to_dict(data, GPU)
    nodes_to_visit_left = [tree]
    nodes_to_visit_right = []

    if tree.depth <= 1:
        ignore_neighbor_leaf = False

    # As we use unique feature decision patterns the length of each pattern can not be longer by the max_depth or the number of unique feature in the dataset
    features = list(data.keys())
    effective_max_decision_pattern_length = min(tree.depth, len(features))
    int_dtype = GPU_get_int_dtype_from_depth(effective_max_decision_pattern_length) if GPU else get_int_dtype_from_depth(effective_max_decision_pattern_length)
    patterns = init_patterns_dict(tree, data, GPU, int_dtype)
    nodes_to_path = tree.get_nodes_to_path_dict()
    while len(nodes_to_visit_left) > 0 or len(nodes_to_visit_right) > 0: # Implements a DFS
        if len(nodes_to_visit_left) > 0:
            node = nodes_to_visit_left.pop()
        else:
            node = nodes_to_visit_right.pop()
            clean_old_patterns(patterns, node.parent.left)

        path = nodes_to_path[node.index]
        path_features = [n.feature_name for n in path]

        add_children_patterns(patterns, node, path_features, data, GPU, int_dtype, ignore_neighbor_leaf)
        if node.is_leaf():
            if node.index in patterns: # In case of ignored right leaf the node won't be in patterns
                yield node, patterns[node.index]
        else:
            nodes_to_visit_left.append(node.left)
            nodes_to_visit_right.append(node.right)
