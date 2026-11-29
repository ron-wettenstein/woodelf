import math
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from woodelf.core.cube_metric import CubeMetric, ShapleyValues, BanzhafValues, ShapleyInteractionValues, \
    BanzhafInteractionValues, CardinalityInteractionIndicesMetric, GeneralShapleyInteractionValues, \
    GeneralBanzhafInteractionValues
from woodelf.core.decision_patterns import decision_patterns_generator, ignore_right_neighbor
from woodelf.core.path_to_s_vectors.base_p2s import PathToSVectors
from woodelf.core.path_to_s_vectors.lts_recursive_p2s import LTSRecursivePathToSVectors
from woodelf.core.path_to_s_vectors.mn_background_p2s import MNBackgroundMatrixMultiplicationFasterPathToSVectors
from woodelf.core.path_to_s_vectors.mn_background_cii_p2s import MNBackgroundCIIPathToSVectors
from woodelf.core.path_to_s_vectors.woodelfhd_v2_p2s import HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors
from woodelf.core.trees.decision_trees_ensemble import DecisionTreeNode
from woodelf.core.trees.parse_models import load_decision_tree_ensemble_model
from woodelf.core.utils import get_unique_features_in_path, get_covers_vector, consumer_and_background_to_dict, \
    get_max_unique_features_in_path
from woodelf.high_depth_woodelf import woodelf_for_high_depth
from woodelf.simple_woodelf import fill_mirror_pairs

try:
    import cupy as cp
    IMPORTED_CP = True
except ModuleNotFoundError:
    cp = None
    IMPORTED_CP = False

# The thresholds were benchmarked on a Colab CPU against woodelf main 8c90f32 (WoodelfHD v2 and v2 CII), see
# docs/woodelf_hybrid_thresholds_29_11_2026.html
_MAX_DEPTH_FOR_HIGH_WOODELF = 25  # deeper, WoodelfHD's O(2^D) vectors per leaf take gigabytes
_HIGH_WOODELF_VALUES_DEPTH_OFFSET = 9  # values: sparse WOODELF once depth > 9 + log2(background rows)
_HIGH_WOODELF_INTERACTIONS_DEPTH_OFFSET = 15  # interaction values and CII metrics: once depth > 15 + log2(background rows)
_HIGH_WOODELF_CII_DEPTH_OFFSET = 7  # a CardinalityInteractionIndicesMetric that v2 CII does not support runs on WoodelfHD v1
_MAX_DEPTH_FOR_CII_HIGH_WOODELF = 18  # v1 keeps a diagonal per pair: O(D^2 * 2^D) memory
_MAX_DEPTH_FOR_PATH_DEPENDENT_HIGH_WOODELF = {ShapleyValues: 15, ShapleyInteractionValues: 22, BanzhafValues: 7}
_SUPPORTED_SPARSE_BACKGROUND_METRICS = (ShapleyValues, BanzhafValues, CardinalityInteractionIndicesMetric,
                                        ShapleyInteractionValues, BanzhafInteractionValues)
_SUPPORTED_SPARSE_PATH_DEPENDENT_METRICS = (ShapleyValues, BanzhafValues, ShapleyInteractionValues)


def use_sparse_approach(depth, metric, is_background, background_size=None):
    """
    True when sparse WOODELF is expected to be faster than WoodelfHD on trees whose decision patterns are at most
    depth long. In background mode it also depends on the number of background rows: sparse WOODELF pays for every
    pair of distinct consumer and background patterns in a leaf, WoodelfHD pays O(D * 2^D) whatever their number is.
    The thresholds and the measurements behind them are explained in docs/woodelf_hybrid_thresholds_29_11_2026.html.
    """
    if is_background:
        assert background_size is not None, "use_sparse_approach needs the background size in background mode"
        if not isinstance(metric, _SUPPORTED_SPARSE_BACKGROUND_METRICS):
            return False
        if depth > _MAX_DEPTH_FOR_HIGH_WOODELF:
            return True
        if isinstance(metric, CardinalityInteractionIndicesMetric) and \
                not HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors.supports_metric(metric):
            return depth > min(_HIGH_WOODELF_CII_DEPTH_OFFSET + math.log2(background_size), _MAX_DEPTH_FOR_CII_HIGH_WOODELF)
        if metric.INTERACTION_VALUE:  # WoodelfHD v2: three shared s vectors give every pair (v2 CII: k + 1 give every k-subset)
            return depth > _HIGH_WOODELF_INTERACTIONS_DEPTH_OFFSET + math.log2(background_size)
        return depth > _HIGH_WOODELF_VALUES_DEPTH_OFFSET + math.log2(background_size)
    for metric_class, max_depth in _MAX_DEPTH_FOR_PATH_DEPENDENT_HIGH_WOODELF.items():
        if isinstance(metric, metric_class):
            return depth > max_depth
    return False


def _accumulate(values: Dict, s_matrix: Dict, indices: np.ndarray, GPU: bool):
    for feature, s_vec in s_matrix.items():
        s_vec = cp.asarray(s_vec) if GPU else np.ascontiguousarray(s_vec)
        feature_values = s_vec[indices]
        if feature not in values:
            values[feature] = feature_values
        else:
            values[feature] += feature_values


def sparse_background_single_tree(
    tree: DecisionTreeNode,
    consumer_data: pd.DataFrame,
    background_data: pd.DataFrame,
    values: Dict[Any, float],
    mn_p2s: Optional[PathToSVectors],
    GPU: bool,
    use_neighbor_leaf_trick: bool,
):
    leaves_to_path = tree.get_nodes_to_path_dict()
    consumer_gen    = decision_patterns_generator(tree, consumer_data,    GPU, use_neighbor_leaf_trick)
    background_gen  = decision_patterns_generator(tree, background_data,  GPU, use_neighbor_leaf_trick)

    for leaf, consumer_patterns in consumer_gen:
        path = leaves_to_path[leaf.index]
        features_in_path = get_unique_features_in_path(path)
        w_neighbor = leaf.parent.right.value if ignore_right_neighbor(leaf, path, use_neighbor_leaf_trick) else None

        leaf_b, background_patterns = next(background_gen)
        # assert leaf_b.index == leaf.index

        inverse, unique_c = pd.factorize(consumer_patterns, sort=False)
        s_matrix = mn_p2s.get_background_s_matrix(
            features_in_path, unique_c,
            background_patterns, leaf.value, w_neighbor
        )
        _accumulate(values, s_matrix, inverse, GPU)


def sparse_path_dependent_single_tree(
    tree: DecisionTreeNode,
    consumer_data: pd.DataFrame,
    values: Dict[Any, float],
    lts_p2s: Optional[LTSRecursivePathToSVectors],
    GPU: bool,
    use_neighbor_leaf_trick: bool,
):
    leaves_to_path = tree.get_nodes_to_path_dict()
    consumer_gen = decision_patterns_generator(tree, consumer_data, GPU, use_neighbor_leaf_trick)

    for leaf, consumer_patterns in consumer_gen:
        path = leaves_to_path[leaf.index]
        features_in_path = get_unique_features_in_path(path)
        w_neighbor = leaf.parent.right.value if ignore_right_neighbor(leaf, path, use_neighbor_leaf_trick) else None
        covers = np.array(get_covers_vector(path + [leaf], features_in_path))

        inverse, unique_c = pd.factorize(consumer_patterns, sort=False)
        s_matrix = lts_p2s.get_path_dependent_s_matrix(
            features_in_path, unique_c, covers, leaf.value, w_neighbor
        )
        _accumulate(values, s_matrix, inverse, GPU)


def linear_tree_shap_meets_woodelf(
    model,
    consumer_data: pd.DataFrame,
    metric: CubeMetric,
    GPU: bool = False,
    use_neighbor_leaf_trick: bool = True,
    model_was_loaded: bool = False,
    verbose: bool = True,
):
    assert isinstance(metric, _SUPPORTED_SPARSE_PATH_DEPENDENT_METRICS), (
        f"linear_tree_shap_meets_woodelf supports only {[m.__name__ for m in _SUPPORTED_SPARSE_PATH_DEPENDENT_METRICS]}. Got {type(metric).__name__}."
    )
    return woodelf_sparse(
        model, consumer_data, None, metric,
        GPU=GPU, use_neighbor_leaf_trick=use_neighbor_leaf_trick,
        model_was_loaded=model_was_loaded, verbose=verbose
    )


def woodelf_sparse(
    model,
    consumer_data: pd.DataFrame,
    background_data: Optional[pd.DataFrame],
    metric: CubeMetric,
    GPU: bool = False,
    use_neighbor_leaf_trick: bool = True,
    model_was_loaded: bool = False,
    mn_p2s_class=None,
    verbose: bool = True,
):
    """
    Sparse WOODELF: uses pattern-factorized sparse algorithms for all leaves.

    Background mode (background_data provided): MNBackgroundMatrixMultiplicationFasterPathToSVectors (default),
    MNBackgroundCIIPathToSVectors (default for CardinalitySymmetricInteractionMetric metrics)
    or mn_p2s_class. The pairwise interaction metrics (ShapleyInteractionValues, BanzhafInteractionValues)
    are computed through their order 2 CII equivalent, followed by mirroring.
    Path-dependent mode (background_data is None): LTSRecursivePathToSVectors.
    """
    if not model_was_loaded:
        model = load_decision_tree_ensemble_model(model, list(consumer_data.keys()))

    effective_depth = min(model.max_depth, len(consumer_data.keys()))
    is_background = background_data is not None

    if isinstance(metric, CardinalityInteractionIndicesMetric):
        assert is_background, (
            "CardinalitySymmetricInteractionMetric metrics are supported only in background mode "
            "(background_data must be provided)."
        )

    mirror_pairs = False
    if is_background:
        if isinstance(metric, ShapleyInteractionValues):
            metric = GeneralShapleyInteractionValues(2,2, shap_convention=True)
            mirror_pairs = True
        elif isinstance(metric, BanzhafInteractionValues):
            metric = GeneralBanzhafInteractionValues(2,2)
            mirror_pairs = True

    mn_p2s, lts_p2s = None, None
    if is_background:
        if mn_p2s_class is None:
            if isinstance(metric, CardinalityInteractionIndicesMetric):
                mn_p2s_class = MNBackgroundCIIPathToSVectors
            else:
                mn_p2s_class = MNBackgroundMatrixMultiplicationFasterPathToSVectors
        mn_p2s  = mn_p2s_class(metric=metric, max_depth=effective_depth)
    else:
        lts_p2s = LTSRecursivePathToSVectors(metric=metric, max_depth=effective_depth, GPU=GPU)

    if isinstance(metric, ShapleyInteractionValues) and not is_background:
        use_neighbor_leaf_trick = False # Linear TreeSHAP doesn't support the neighbor_leaf_trick for interaction values

    consumer_data, background_data = consumer_and_background_to_dict(consumer_data, background_data, GPU, model)

    values = {}
    for tree in tqdm(model.trees, desc=f"Computing {metric.__class__.__name__} using WOODELF",
                     disable=not verbose):
        if is_background:
            sparse_background_single_tree(
                tree, consumer_data, background_data, values,
                mn_p2s, GPU, use_neighbor_leaf_trick
            )
        else:
            sparse_path_dependent_single_tree(
                tree, consumer_data, values,
                lts_p2s, GPU, use_neighbor_leaf_trick
            )

    if mirror_pairs:
        fill_mirror_pairs(values)

    if verbose:
        if mn_p2s is not None:
            mn_p2s.present_statistics()
        if lts_p2s is not None:
            lts_p2s.present_statistics()

    return values


def hybrid_woodelf(
        model,
        consumer_data: pd.DataFrame,
        background_data: Optional[pd.DataFrame],
        metric: CubeMetric,
        GPU: bool = False,
        use_neighbor_leaf_trick: bool = True,
        model_was_loaded: bool = False,
        mn_p2s_class=None,
        verbose: bool = True,
):
    """
    Hybrid WOODELF: selects the best computation strategy (sparse woodelf or woodelf_for_high_depths) considering the tree depth and metric.
    """
    if not model_was_loaded:
        model = load_decision_tree_ensemble_model(model, list(consumer_data.keys()))

    effective_depth = min(model.max_depth, len(consumer_data.keys()))
    is_background = background_data is not None
    background_size = None
    if is_background:
        background_size = len(background_data) if isinstance(background_data, pd.DataFrame) else len(next(iter(background_data.values())))

    use_sparse = use_sparse_approach(effective_depth, metric, is_background, background_size)
    if use_sparse:
        # min(max_depth, features) only bounds the longest decision pattern, which is what WoodelfHD's cost depends on
        # (a feature that repeats along a path shares one bit of the pattern). Compute it before choosing sparse WOODELF.
        longest_decision_pattern = max(get_max_unique_features_in_path(tree) for tree in model.trees)
        use_sparse = use_sparse_approach(longest_decision_pattern, metric, is_background, background_size)

    if use_sparse:
        return woodelf_sparse(
            model, consumer_data, background_data, metric, GPU=GPU,
            use_neighbor_leaf_trick=use_neighbor_leaf_trick, model_was_loaded=True,
            mn_p2s_class=mn_p2s_class, verbose=verbose
        )
    else:
        return woodelf_for_high_depth(
            model, consumer_data, background_data, metric, GPU=GPU,
            use_neighbor_leaf_trick=use_neighbor_leaf_trick, model_was_loaded=True,
            verbose=verbose,
        )