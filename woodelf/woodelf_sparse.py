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
from woodelf.core.path_to_s_vectors.lts_recursive_p2s import LTSRecursivePathToSVectors, AbsLeavesLTSPathToSVectors
from woodelf.core.path_to_s_vectors.archive.quadrature_shap_p2s import QuadratureSHAPPathToSVectors
from woodelf.core.path_to_s_vectors.archive.lts_polynomial_multiplication import (
    ABS_STRATEGY_NORMAL, ABS_STRATEGY_LEAVES, ABS_STRATEGY_BANZHAF_CURVE_ENSEMBLE, ABS_STRATEGIES,
)
from woodelf.core.path_to_s_vectors.mn_background_p2s import MNBackgroundValidPairsPathToSVectors
from woodelf.core.path_to_s_vectors.mn_background_cii_p2s import MNBackgroundCIIValidPairsPathToSVectors
from woodelf.core.path_to_s_vectors.woodelfhd_v2_p2s import HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors
from woodelf.core.trees.decision_trees_ensemble import DecisionTreeNode
from woodelf.core.trees.parse_models import load_decision_tree_ensemble_model
from woodelf.core.utils import get_unique_features_in_path, get_covers_vector, consumer_and_background_to_dict, \
    get_max_unique_features_in_path, fetch_and_add_contributions
from woodelf.high_depth_woodelf import woodelf_for_high_depth
from woodelf.simple_woodelf import fill_mirror_pairs

try:
    import cupy as cp
    IMPORTED_CP = True
except ModuleNotFoundError:
    cp = None
    IMPORTED_CP = False

# The thresholds are explained in docs/woodelf_hybrid_thresholds_latest.html. The background thresholds of values,
# interaction values and v2 CII metrics were benchmarked there on a Colab CPU against woodelf 0.5.3 (sparse WOODELF on
# the valid pairs only), with 100 to 100,000 background rows and 1,000 to 100,000 consumers. The values floor of 100
# consumers comes from a laptop check of Shapley values with 1 to 1,000 consumers
_MAX_DEPTH_FOR_HIGH_WOODELF = 25  # deeper, WoodelfHD's O(2^D) vectors per leaf take gigabytes
_HIGH_WOODELF_VALUES_DEPTH_OFFSET = -0.75  # values: sparse WOODELF once depth > -0.75 + log2(background rows) + 0.5 * log2(consumers)
_HIGH_WOODELF_VALUES_CONSUMERS_FACTOR = 0.5  # the factor of log2(consumers) in the values threshold
_MIN_CONSUMERS_IN_VALUES_THRESHOLD = 100  # fewer consumers count as 100: below it the switch point barely moves
_HIGH_WOODELF_INTERACTIONS_DEPTH_OFFSET = 2  # interaction values and CII metrics: once depth > 2 + log2(background rows)
_HIGH_WOODELF_CII_DEPTH_OFFSET = 7  # a CardinalityInteractionIndicesMetric that v2 CII does not support runs on WoodelfHD v1
_MAX_DEPTH_FOR_CII_HIGH_WOODELF = 18  # v1 keeps a diagonal per pair: O(D^2 * 2^D) memory
_MAX_DEPTH_FOR_PATH_DEPENDENT_HIGH_WOODELF = {ShapleyValues: 15, ShapleyInteractionValues: 22, BanzhafValues: 7}
_SUPPORTED_SPARSE_BACKGROUND_METRICS = (ShapleyValues, BanzhafValues, CardinalityInteractionIndicesMetric,
                                        ShapleyInteractionValues, BanzhafInteractionValues)
_SUPPORTED_SPARSE_PATH_DEPENDENT_METRICS = (ShapleyValues, BanzhafValues, ShapleyInteractionValues)


def use_sparse_approach(depth, metric, is_background, background_size=None, consumer_size=None, GPU=False):
    """
    True when sparse WOODELF is expected to be faster than WoodelfHD on trees whose decision patterns are at most
    depth long. In background mode it also depends on the number of background rows: sparse WOODELF pays for every
    pair of distinct consumer and background patterns in a leaf, WoodelfHD pays O(D * 2^D) whatever their number is.
    For Shapley and Banzhaf values it also depends on the number of consumers (at least 100 are counted): with more
    consumers sparse WOODELF's pairs grow faster than WoodelfHD's work. For interaction values and indices the number of
    consumers moved the measured switch point too little to be worth a term.
    The thresholds and the measurements behind them are explained in docs/woodelf_hybrid_thresholds_latest.html.
    Always False on GPU: sparse WOODELF does not support GPU yet.
    """
    if GPU:
        return False
    if is_background:
        assert background_size is not None and consumer_size is not None, \
            "use_sparse_approach needs the background and consumer sizes in background mode"
        if not isinstance(metric, _SUPPORTED_SPARSE_BACKGROUND_METRICS):
            return False
        if depth > _MAX_DEPTH_FOR_HIGH_WOODELF:
            return True
        if isinstance(metric, CardinalityInteractionIndicesMetric) and \
                not HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors.supports_metric(metric):
            return depth > min(_HIGH_WOODELF_CII_DEPTH_OFFSET + math.log2(background_size), _MAX_DEPTH_FOR_CII_HIGH_WOODELF)
        if metric.INTERACTION_VALUE:  # WoodelfHD v2: three shared s vectors give every pair (v2 CII: k + 1 give every k-subset)
            return depth > _HIGH_WOODELF_INTERACTIONS_DEPTH_OFFSET + math.log2(background_size)
        consumers = max(consumer_size, _MIN_CONSUMERS_IN_VALUES_THRESHOLD)
        return depth > _HIGH_WOODELF_VALUES_DEPTH_OFFSET + math.log2(background_size) + \
            _HIGH_WOODELF_VALUES_CONSUMERS_FACTOR * math.log2(consumers)
    for metric_class, max_depth in _MAX_DEPTH_FOR_PATH_DEPENDENT_HIGH_WOODELF.items():
        if isinstance(metric, metric_class):
            return depth > max_depth
    return False


def _accumulate(values: Dict, s_matrix: Dict, indices: np.ndarray, GPU: bool):
    for feature, s_vec in s_matrix.items():
        s_vec = cp.asarray(s_vec) if GPU else np.ascontiguousarray(s_vec)
        fetch_and_add_contributions(values, feature, s_vec, indices)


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
    abs_strategy: str = ABS_STRATEGY_NORMAL,
    verbose: bool = True,
):
    """
    Sparse WOODELF: uses pattern-factorized sparse algorithms for all leaves.

    Background mode (background_data provided): MNBackgroundValidPairsPathToSVectors (default),
    MNBackgroundCIIValidPairsPathToSVectors (default for CardinalitySymmetricInteractionMetric metrics)
    or mn_p2s_class. The pairwise interaction metrics (ShapleyInteractionValues, BanzhafInteractionValues)
    are computed through their order 2 CII equivalent, followed by mirroring.
    Path-dependent mode (background_data is None): LTSRecursivePathToSVectors.

    @param abs_strategy: Controls absolute-value handling of contributions (path-dependent mode only):
        "normal" (default): compute ∫BZ_i(p)dp = Shapley values (exact, via LTSRecursivePathToSVectors).
        "abs_leaves": per leaf, abs the EXACT metric contribution then sum over leaves: Σ_leaves |metric_i^leaf|.
            Respects the metric — with BanzhafValues this is the |Banzhaf value (p=0.5)| per leaf; with
            ShapleyValues it is |Shapley contribution| per leaf. No quadrature/integral.
        "abs_banzhaf_curve_leaves": per leaf compute ∫|BZ_i(p)|dp (abs the banzhaf curve before the
            Gauss-Legendre integral), then sum over leaves. Approximated, because |BZ_i(p)| is not a polynomial.
        "abs_banzhaf_curve": ∫|Σ_leaves BZ_i(p)|dp — abs the whole-ensemble banzhaf curve (abs deferred until
            all leaves are summed), then integrate. Approximated.
        The abs strategies require background_data to be None.
    """
    if GPU:
        raise NotImplementedError("Sparse WOODELF does not support GPU yet. Pass GPU=False, or use woodelf_for_high_depth "
                                  "on GPU.")
    if not model_was_loaded:
        model = load_decision_tree_ensemble_model(model, list(consumer_data.keys()))

    effective_depth = min(model.max_depth, len(consumer_data.keys()))
    is_background = background_data is not None

    assert abs_strategy in ABS_STRATEGIES, f"abs_strategy must be one of {ABS_STRATEGIES}, got {abs_strategy!r}"
    assert abs_strategy == ABS_STRATEGY_NORMAL or not is_background, "abs strategies are only supported in path-dependent mode (background_data must be None)"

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
                mn_p2s_class = MNBackgroundCIIValidPairsPathToSVectors
            else:
                mn_p2s_class = MNBackgroundValidPairsPathToSVectors
        mn_p2s  = mn_p2s_class(metric=metric, max_depth=effective_depth)
    else:
        if abs_strategy == ABS_STRATEGY_LEAVES:
            # |metric_i| per leaf on the exact path (e.g. abs of the Banzhaf value in each leaf).
            lts_p2s = AbsLeavesLTSPathToSVectors(metric=metric, max_depth=effective_depth, GPU=GPU)
        elif abs_strategy != ABS_STRATEGY_NORMAL:
            lts_p2s = QuadratureSHAPPathToSVectors(metric=metric, max_depth=effective_depth, GPU=GPU, abs_strategy=abs_strategy)
        else:
            lts_p2s = LTSRecursivePathToSVectors(metric=metric, max_depth=effective_depth, GPU=GPU)

    if abs_strategy == ABS_STRATEGY_LEAVES:
        use_neighbor_leaf_trick = False  # abs each physical leaf separately; the neighbor trick combines siblings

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

    if abs_strategy == ABS_STRATEGY_BANZHAF_CURVE_ENSEMBLE:
        # Each values[feature] holds the accumulated per-node whole-ensemble banzhaf curve (n_consumers, n_quad).
        # Apply |.| to the full curve, then the Gauss-Legendre weighted average: ∫|Σ_leaves BZ_i(p)|dp.
        xp = cp if GPU else np
        weights = xp.asarray(lts_p2s.get_ensemble_quad_weights())
        for feature in values:
            values[feature] = (xp.abs(values[feature]) * weights).sum(axis=-1)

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

    is_background = background_data is not None
    background_size = None
    if is_background:
        background_size = len(background_data) if isinstance(background_data, pd.DataFrame) else len(next(iter(background_data.values())))
    consumer_size = len(consumer_data) if isinstance(consumer_data, pd.DataFrame) else len(next(iter(consumer_data.values())))

    longest_decision_pattern = max(get_max_unique_features_in_path(tree) for tree in model.trees)
    use_sparse = use_sparse_approach(longest_decision_pattern, metric, is_background, background_size, consumer_size, GPU)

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