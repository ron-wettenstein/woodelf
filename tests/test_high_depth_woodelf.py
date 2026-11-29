import time

import pandas as pd
import shap
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor, RandomForestRegressor, \
    ExtraTreesRegressor, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, \
    IsolationForest, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from woodelf.core.cube_metric import ShapleyValues, ShapleyInteractionValues, GeneralShapleyInteractionValues, \
    GeneralBanzhafInteractionValues, MobiusCoefficients, FaithfulShapleyInteractionValues, PDIVOrder1Or2, CPDVMetric
from woodelf.core.path_to_s_vectors.woodelfhd_v1_p2s import HighDepthWoodelfV1PathToSVectors
from woodelf.core.path_to_s_vectors.woodelfhd_v2_p2s import HighDepthWoodelfV2PathToSVectors, \
    HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors
from woodelf.core.path_to_s_vectors.simple_p2s import SimpleWoodelfPathToSVectors
from woodelf.core.path_to_s_vectors.archive.woodelfhd_paper_version_p2s import HighDepthWoodelfPaperVersionPathToSVectors
from woodelf.core.trees.decision_trees_ensemble import DecisionTreeNode, DecisionTreesEnsemble
from woodelf.core.utils import get_covers_vector
from woodelf.high_depth_woodelf import woodelf_for_high_depth, create_high_depth_woodelf_p2s
from woodelf.core.decision_patterns import decision_patterns_generator
import numpy as np
import pytest
import xgboost as xgb

from shared_fixtures_and_utils import trainset, testset, xgb_model, xgb_model_depth_16, \
    assert_shap_package_is_same_as_woodelf, assert_shap_package_is_same_as_woodelf_on_interaction_values
from woodelf.core.trees.parse_models import load_decision_tree_ensemble_model

from woodelf.core.path_to_s_vectors.base_p2s import WoodelfPathToSVectors, compute_f_from_patterns
from woodelf.simple_woodelf import calculate_background_metric, calculate_path_dependent_metric, \
    path_dependent_frequencies
import lightgbm as lgb


FIXTURES = [trainset, testset, xgb_model, xgb_model_depth_16]

TOLERANCE = 0.00001


def leaf(value, cover=None, index=None):
    return DecisionTreeNode(None, value, left=None, right=None, cover=cover, index=index)

@pytest.fixture
def simple_path():
    # (a<5) -cover=0.5-> (b<3) -cover=0.6-> (a<1) -cover=0.2-> (leaf: 4)
    root = DecisionTreeNode("a", 5, index=1, right=leaf(-1, cover=500, index=2), cover=1000,
        left=DecisionTreeNode("b", 3, index=3, right=leaf(-1, cover=200, index=4), cover=500,
              left=DecisionTreeNode("a", 1, index=5,
                                    right=leaf(-1, cover=240, index=6),
                                    left=leaf(4, cover=60, index=7), cover=300)
              )
        )
    path = [root, root.left, root.left.left, root.left.left.left]

    root.left.parent = root
    root.right.parent = root
    root.left.left.parent = root.left
    root.left.right.parent = root.left
    root.left.left.left.parent = root.left.left
    root.left.left.right.parent = root.left.left
    return path



def test_compute_path_dependent_f(simple_path):
    covers = np.array(get_covers_vector(simple_path, ["a", "b"]))
    f = WoodelfPathToSVectors.compute_f_from_covers(covers)
    np.testing.assert_allclose(f, np.array([0.36, 0.54, 0.04, 0.06]))


def test_compute_path_dependent_f_on_a_full_model(trainset, xgb_model):
    model_obj = load_decision_tree_ensemble_model(xgb_model, list(trainset.columns))
    for tree in model_obj.trees:
        simple_woodelf_fs = path_dependent_frequencies(tree)
        index_to_node = {n.index: n for n in tree.bfs()}
        for node_index, path in tree.get_nodes_to_path_dict().items():
            # On paths with unique features the simple woodelf impl is identical to the high depth impl
            if len(set([n.feature_name for n in path])) == len(path):
                node = index_to_node[node_index]
                if node.is_leaf():
                    unique_features_in_path = []
                    for n in path:
                        if n.feature_name not in unique_features_in_path:
                            unique_features_in_path.append(n.feature_name)

                    covers = np.array(get_covers_vector(path + [node], unique_features_in_path))
                    pd_f = WoodelfPathToSVectors.compute_f_from_covers(covers)
                    np.testing.assert_allclose(pd_f, simple_woodelf_fs[node.index])


def test_compute_patterns_generator(simple_path):
    data = pd.DataFrame({"a": [7,8,4,3,0,-1], "b": [4,2,5,2,9,1]})
    simple_path[0].depth = 3
    patterns = {l.index: p for l, p in decision_patterns_generator(simple_path[0], data)}
    np.testing.assert_equal(patterns[7], np.array([0,1,0,1,2,3]))
    np.testing.assert_equal(patterns[6], np.array([0,1,2,3,0,1]))
    np.testing.assert_equal(patterns[4], np.array([1,0,3,2,3,2]))
    np.testing.assert_equal(patterns[2], np.array([1,1,0,0,0,0]))


def test_compute_f(simple_path):
    data = pd.DataFrame({"a": [7, 8, 4, 3, 0, -1], "b": [4, 2, 5, 2, 9, 1]})
    simple_path[0].depth = 3
    patterns = {l.index: p for l, p in decision_patterns_generator(simple_path[0], data)}
    f_leaf_7 = compute_f_from_patterns(patterns[7], depth=2)
    f_leaf_6 = compute_f_from_patterns(patterns[6], depth=2)
    np.testing.assert_allclose(f_leaf_7, np.array([2,2,1,1]) / 6)
    np.testing.assert_allclose(f_leaf_6, np.array([2,2,1,1]) / 6)

# def test_compute_f_of_neighbor(simple_path):
#     data = pd.DataFrame({"a": [7, 8, 4, 3, 0, -1], "b": [4, 2, 5, 2, 9, 1]})
#
#     # (a<5) -cover=0.5-> (b<3) -cover=0.6-> (leaf: 4)
#     new_leaf = leaf(4, index=5, cover=simple_path[0].left.left.cover)
#     unique_feature_path = [simple_path[0], simple_path[1], new_leaf]
#     simple_path[0].depth = 2
#     simple_path[1].left = new_leaf
#     new_leaf.parent = simple_path[1].left
#
#     patterns = {l.index: p for l, p in decision_patterns_generator(simple_path[0], data)}
#     f_leaf_5 = compute_f(patterns[5], path_depth=2)
#     f_leaf_4 = compute_f(patterns[4], path_depth=2)
#     np.testing.assert_allclose(f_leaf_4, compute_f_of_neighbor(f_leaf_5, GPU=False))


@pytest.mark.parametrize("use_neighbor_leaf_trick, metric_cls", [
    (False, ShapleyValues),
    (True, ShapleyValues),
    (False, ShapleyInteractionValues),
    (True, ShapleyInteractionValues),
],
    ids=["SHAP use_neighbor_leaf_trick=False", "SHAP use_neighbor_leaf_trick=True",
         "SHAP IV use_neighbor_leaf_trick=False", "SHAP IV use_neighbor_leaf_trick=True"])
def test_calculate_background_metric_for_high_depth(trainset, testset, xgb_model, use_neighbor_leaf_trick, metric_cls):
    start_time = time.time()
    simple_woodelf_values = calculate_background_metric(
        xgb_model, testset, trainset, metric=metric_cls()
    )
    print("simple woodelf took: ", time.time() - start_time)

    start_time = time.time()
    high_depth_woodelf_values = woodelf_for_high_depth(
        xgb_model, testset, trainset, metric=metric_cls(), use_neighbor_leaf_trick=use_neighbor_leaf_trick
    )
    print("high depth woodelf took: ", time.time() - start_time)

    for feature in simple_woodelf_values:
        np.testing.assert_allclose(simple_woodelf_values[feature], high_depth_woodelf_values[feature], atol=TOLERANCE)



def test_calculate_background_metric_for_high_depth_paper_version(trainset, testset, xgb_model):
    start_time = time.time()
    simple_woodelf_values = calculate_background_metric(
        xgb_model, testset, trainset, metric=ShapleyValues()
    )
    print("simple woodelf took: ", time.time() - start_time)

    start_time = time.time()
    model_obj = load_decision_tree_ensemble_model(xgb_model, list(trainset.columns))
    p2m = HighDepthWoodelfPaperVersionPathToSVectors(metric=ShapleyValues(), max_depth=model_obj.max_depth, GPU=False)
    high_depth_woodelf_values = woodelf_for_high_depth(
        xgb_model, testset, trainset, metric=ShapleyValues(), use_neighbor_leaf_trick=True,
        path_to_matrices_calculator = p2m
    )
    print("high depth woodelf took: ", time.time() - start_time)

    for feature in simple_woodelf_values:
        np.testing.assert_allclose(simple_woodelf_values[feature], high_depth_woodelf_values[feature], atol=TOLERANCE)


@pytest.mark.parametrize("use_neighbor_leaf_trick, metric_cls", [
    (False, ShapleyValues),
    (True, ShapleyValues),
    (False, ShapleyInteractionValues),
    (True, ShapleyInteractionValues),
],
    ids=["SHAP use_neighbor_leaf_trick=False", "SHAP use_neighbor_leaf_trick=True",
         "SHAP IV use_neighbor_leaf_trick=False", "SHAP IV use_neighbor_leaf_trick=True"])
def test_calculate_path_dependent_metric_for_high_depth(
        trainset, testset, xgb_model, use_neighbor_leaf_trick, metric_cls
):
    start_time = time.time()
    simple_woodelf_values = calculate_path_dependent_metric(
        xgb_model, testset, metric=metric_cls()
    )
    print("simple woodelf took: ", time.time() - start_time)

    start_time = time.time()
    high_depth_woodelf_values = woodelf_for_high_depth(
        xgb_model, testset, background_data=None, metric=metric_cls(), use_neighbor_leaf_trick=use_neighbor_leaf_trick
    )
    print("high depth woodelf took: ", time.time() - start_time)

    for feature in simple_woodelf_values:
        np.testing.assert_allclose(simple_woodelf_values[feature], high_depth_woodelf_values[feature], atol=TOLERANCE)


def test_path_dependent_shap_on_depth_16_xgboost(testset, xgb_model_depth_16):
    start_time = time.time()
    explainer = shap.TreeExplainer(xgb_model_depth_16)
    shap_package_values = explainer.shap_values(testset)
    print("shap took: ", time.time() - start_time)

    print(testset.shape)
    start_time = time.time()
    high_depth_woodelf_values = woodelf_for_high_depth(
        xgb_model_depth_16, testset, background_data=None, metric=ShapleyValues()
    )
    print("high depth woodelf took: ", time.time() - start_time)

    assert_shap_package_is_same_as_woodelf(high_depth_woodelf_values, shap_package_values, testset, TOLERANCE)


def test_background_shap_on_depth_16_xgboost(testset, trainset, xgb_model_depth_16):
    start_time = time.time()
    explainer = shap.TreeExplainer(xgb_model_depth_16, trainset.head(10))
    shap_package_values = explainer.shap_values(testset)
    print("shap took: ", time.time() - start_time)

    print(testset.shape)
    start_time = time.time()
    high_depth_woodelf_values = woodelf_for_high_depth(
        xgb_model_depth_16, testset, background_data=trainset.head(10), metric=ShapleyValues()
    )
    print("high depth woodelf took: ", time.time() - start_time)

    assert_shap_package_is_same_as_woodelf(high_depth_woodelf_values, shap_package_values, testset, TOLERANCE)


def test_only_unique_feature_paths_are_passed_to_path_to_matrices_calculator(trainset, testset, xgb_model):
    p2v = SimpleWoodelfPathToSVectors(metric=ShapleyValues(), max_depth=6, GPU=False)
    woodelf_for_high_depth(
        xgb_model, testset, background_data=None, metric=ShapleyValues(), use_neighbor_leaf_trick=True,
        path_to_matrices_calculator=p2v
    )

    assert p2v.cache_miss <= 6, "As all feature paths are unique, there is up to 6 of these (the depth is 6)"

    p2v_shap_iv = SimpleWoodelfPathToSVectors(metric=ShapleyInteractionValues(), max_depth=6, GPU=False)
    woodelf_for_high_depth(
        xgb_model, testset, background_data=None, metric=ShapleyValues(), use_neighbor_leaf_trick=True,
        path_to_matrices_calculator=p2v_shap_iv
    )

    assert p2v_shap_iv.cache_miss <= 6, "As all feature paths are unique, there is up to 6 of these (the depth is 6)"


def test_global_importance_flag(trainset, testset, xgb_model):
    values = woodelf_for_high_depth(
        xgb_model, testset, background_data=trainset, metric=ShapleyValues(), global_importance=False
    )
    global_values = woodelf_for_high_depth(
        xgb_model, testset, background_data=trainset, metric=ShapleyValues(), global_importance=True
    )
    for feature in values:
        assert abs(np.mean(values[feature]) - global_values[feature]) < TOLERANCE

@pytest.mark.parametrize("metric", [
    ShapleyValues(), ShapleyInteractionValues(), GeneralShapleyInteractionValues(2, 2)
], ids=["SHAP", "SHAP IV", "GeneralShapley(2,2)"])
@pytest.mark.parametrize("path_dependent", [True, False], ids=["Path Dependent", "Background"])
def test_consumers_chunks_do_not_change_the_values(trainset, testset, xgb_model, monkeypatch, metric, path_dependent):
    # With more than CONSUMERS_CHUNK_SIZE consumers, the values of a leaf are added a chunk of consumers at a time
    # (see add_at_patterns). The 1,000 test rows fit in one chunk, so the second run forces chunks of 100
    trainset = trainset if not path_dependent else None
    values = woodelf_for_high_depth(xgb_model, testset, trainset, metric=metric)
    monkeypatch.setattr("woodelf.core.utils.CONSUMERS_CHUNK_SIZE", 100)
    chunked_values = woodelf_for_high_depth(xgb_model, testset, trainset, metric=metric)
    assert values.keys() == chunked_values.keys()
    for key in values:
        np.testing.assert_array_equal(chunked_values[key], values[key])


def test_single_leaf_tree(trainset, testset):

    leaf = DecisionTreeNode(feature_name=None, value=5, right=None, left=None, index=0, cover=1)
    leaf.depth = 1
    leaf.parent = None
    single_leaf_tree = DecisionTreesEnsemble(trees=[leaf])

    values = woodelf_for_high_depth(
        single_leaf_tree, testset, background_data=trainset, metric=ShapleyValues(), model_was_loaded=True
    )
    for feature in values:
        assert np.sum(np.abs(values[feature])) == 0

    pd_values = woodelf_for_high_depth(
        single_leaf_tree, testset, background_data=None, metric=ShapleyValues(), model_was_loaded=True
    )
    for feature in pd_values:
        assert np.sum(np.abs(values[feature])) == 0


@pytest.mark.parametrize("model_type, params", [
    (HistGradientBoostingRegressor, dict(max_iter=10,max_depth=6,max_leaf_nodes=None,random_state=42)),
    (GradientBoostingRegressor, dict(n_estimators=10,max_depth=6,random_state=42)),
    (RandomForestRegressor, dict(n_estimators=10,max_depth=6, random_state=42)),
    (xgb.sklearn.XGBRegressor, dict(n_estimators=10,max_depth=6, random_state=42, learning_rate=0.01, n_jobs=1)),
    (ExtraTreesRegressor, dict(n_estimators=10,max_depth=6,random_state=42)),
    (DecisionTreeRegressor, dict(max_depth=6, random_state=42)),
    (lgb.LGBMRegressor, dict(n_estimators=10, max_depth=6, random_state=42, learning_rate=0.01, n_jobs=1))
], ids=["HistGradientBoostingRegressor", "GradientBoostingRegressor",
        "RandomForestRegressor", "xgb.sklearn.XGBRegressor", "ExtraTreesRegressor", "DecisionTreeRegressor", "LGBMRegressor"])
def test_woodelf_high_depths_against_shap_on_sklearn_regressor_model(model_type, params):
    X, y = shap.datasets.california(n_points=110)
    X_train = X.head(100)
    y_train = y[:100]
    X_test = X.tail(10)
    model = model_type(**params)
    model.fit(X_train, y_train)

    # background shap
    explainer = shap.TreeExplainer(model, X_test, model_output="raw")
    shap_package_values = explainer.shap_values(X_test)
    woodelf_values = woodelf_for_high_depth(model, X_test, X_test, metric=ShapleyValues())
    assert_shap_package_is_same_as_woodelf(
        woodelf_values, shap_package_values, X_test, TOLERANCE
    )

    # path dependent shap
    explainer = shap.TreeExplainer(model)
    shap_package_values = explainer.shap_values(X_test)
    woodelf_values = woodelf_for_high_depth(model, X_test, None, metric=ShapleyValues())
    assert_shap_package_is_same_as_woodelf(
        woodelf_values, shap_package_values, X_test, TOLERANCE
    )

    # path dependent iv shap
    explainer = shap.TreeExplainer(model)
    shap_package_values = explainer.shap_interaction_values(X_test)
    woodelf_values = woodelf_for_high_depth(model, X_test, None, metric=ShapleyInteractionValues())

    assert_shap_package_is_same_as_woodelf_on_interaction_values(
        woodelf_values, shap_package_values, X_test, TOLERANCE
    )


@pytest.mark.parametrize("model_type, params", [
    (HistGradientBoostingClassifier,dict(max_iter=10,max_depth=6,max_leaf_nodes=None,random_state=42)),
    (GradientBoostingClassifier,dict(n_estimators=10, max_depth=6, random_state=42)),
    (ExtraTreesClassifier,dict(n_estimators=10, max_depth=6, random_state=42)),
    (RandomForestClassifier, dict(n_estimators=10,max_depth=6, random_state=42)),
    (xgb.sklearn.XGBClassifier, dict(n_estimators=10,max_depth=6,random_state=42,learning_rate=0.01,
        base_score=0.5,eval_metric="logloss",use_label_encoder=False, n_jobs=1)),
    (IsolationForest, dict(n_estimators=10,contamination=0.2,random_state=42)),
    (DecisionTreeClassifier,  dict(max_depth=6, random_state=42)),
    (lgb.LGBMClassifier, dict(n_estimators=10, max_depth=6, random_state=42, learning_rate=0.01, n_jobs=1)),
], ids=["HistGradientBoostingClassifier",
        "GradientBoostingClassifier",
        "ExtraTreesClassifier",
        "RandomForestClassifier",
        "xgb.sklearn.XGBClassifier",
        "IsolationForest",
        "DecisionTreeClassifier",
        "LGBMClassifier"])
def test_woodelf_high_depths_against_shap_on_sklearn_classifier_model(model_type, params):
    # Toy binary classification task
    X, y = make_classification(n_samples=100, n_features=12, n_informative=6, n_redundant=2, n_classes=2, class_sep=1.0, random_state=42)

    model = model_type(**params)
    model.fit(X, y)

    features = [f"x{i}" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=features)

    # background shap
    explainer = shap.TreeExplainer(model, X, model_output="raw")
    shap_package_values = explainer.shap_values(X)
    woodelf_values = woodelf_for_high_depth(model, X, X, metric=ShapleyValues())

    # these models are treated a mutli target classifiers and get Shapley value for their 0 class and 1 class. I choose the values of the 0 class
    if isinstance(model, (ExtraTreesClassifier, DecisionTreeClassifier, RandomForestClassifier)):
        shap_package_values = shap_package_values[:, :, 0]
    assert_shap_package_is_same_as_woodelf(
        woodelf_values, shap_package_values, X, TOLERANCE
    )

    # path dependent shap
    explainer = shap.TreeExplainer(model)
    shap_package_values = explainer.shap_values(X)
    woodelf_values = woodelf_for_high_depth(model, X, None, metric=ShapleyValues())
    if isinstance(model, (ExtraTreesClassifier, DecisionTreeClassifier, RandomForestClassifier)):
        shap_package_values = shap_package_values[:, :, 0]
    assert_shap_package_is_same_as_woodelf(
        woodelf_values, shap_package_values, X, TOLERANCE
    )

    # path dependent iv shap
    explainer = shap.TreeExplainer(model)
    shap_package_values = explainer.shap_interaction_values(X)
    woodelf_values = woodelf_for_high_depth(model, X, None, metric=ShapleyInteractionValues())

    if isinstance(model, (ExtraTreesClassifier, DecisionTreeClassifier, RandomForestClassifier)):
        shap_package_values = shap_package_values[:, :, :, 0]
    assert_shap_package_is_same_as_woodelf_on_interaction_values(
        woodelf_values, shap_package_values, X, TOLERANCE
    )


@pytest.mark.parametrize("model_type, params", [
    (ExtraTreesClassifier, dict(n_estimators=10, max_depth=6, random_state=42)),
    (RandomForestClassifier, dict(n_estimators=10, max_depth=6, random_state=42)),
    (DecisionTreeClassifier, dict(max_depth=6, random_state=42)),
    (xgb.sklearn.XGBClassifier, dict(n_estimators=10, max_depth=6, random_state=42, learning_rate=0.1,
                                     eval_metric="mlogloss", n_jobs=1)),
    (lgb.LGBMClassifier, dict(n_estimators=10, max_depth=6, random_state=42, verbose=-1, n_jobs=1)),
], ids=["ExtraTreesClassifier", "RandomForestClassifier", "DecisionTreeClassifier",
        "xgb.sklearn.XGBClassifier", "lgb.LGBMClassifier"])
@pytest.mark.parametrize("class_index", [0, 1, 2, 3],
                         ids=["class_0", "class_1", "class_2", "class_3"])
def test_woodelf_high_depths_against_shap_on_multi_class_sklearn_classifier_model(model_type, params, class_index):
    # Toy multi class classification task
    X, y = make_classification(n_samples=100, n_features=12, n_informative=6, n_redundant=2, n_classes=4, class_sep=1.0, random_state=42)

    model = model_type(**params)
    model.fit(X, y)

    features = [f"x{i}" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=features)

    explainer = shap.TreeExplainer(model, X, model_output="raw")
    shap_package_values = explainer.shap_values(X)

    loaded_model = load_decision_tree_ensemble_model(model, features, class_index=class_index)
    woodelf_values = woodelf_for_high_depth(loaded_model, X, X, metric=ShapleyValues(), model_was_loaded=True)

    # these models are treated a mutli target classifiers and get a Shapley value per class, and
    # class_index is the class the parsed model carries - the scikit-learn ones hold one leaf value per
    # class so every tree is kept, while xgboost and lightgbm grow a separate tree per class so only this
    # class' trees are, which leaves both families with one tree per round either way
    assert len(loaded_model.trees) == getattr(model, "n_estimators", 1)
    shap_package_values = shap_package_values[:, :, class_index]
    assert_shap_package_is_same_as_woodelf(
        woodelf_values, shap_package_values, X, TOLERANCE
    )


@pytest.mark.parametrize("path_dependent", [True, False],
                         ids=["Path Dependent SHAP", "Background SHAP"])
def test_general_interaction_value_classes(trainset, testset, xgb_model, path_dependent):
    trainset = trainset if not path_dependent else None
    woodelf_values = woodelf_for_high_depth(xgb_model, testset, trainset, metric=ShapleyValues())
    woodelf_iv = woodelf_for_high_depth(xgb_model, testset, trainset, metric=ShapleyInteractionValues())
    woodelf_general_shapley_iv = woodelf_for_high_depth(
        xgb_model, testset, trainset,
        metric=GeneralShapleyInteractionValues(1,2, shap_convention=True)
    )

    for features in woodelf_general_shapley_iv:
        if len(features) == 1:
            np.testing.assert_allclose(woodelf_values[features[0]], woodelf_general_shapley_iv[features], atol=TOLERANCE)
        else:
            np.testing.assert_allclose(woodelf_iv[features], woodelf_general_shapley_iv[features], atol=TOLERANCE)


@pytest.mark.parametrize("metric", [
    GeneralShapleyInteractionValues(1, 3), GeneralBanzhafInteractionValues(3, 4), MobiusCoefficients(1, None),
    FaithfulShapleyInteractionValues(1, 2),
], ids=["GeneralShapley(1,3)", "GeneralBanzhaf(3,4)", "Mobius(1,None)", "FaithfulShapley(1,2)"])
@pytest.mark.parametrize("path_dependent", [True, False], ids=["Path Dependent", "Background"])
def test_v2cii_matches_v1(trainset, testset, xgb_model, metric, path_dependent):
    trainset = trainset if not path_dependent else None
    testset = testset.head(200)
    model_obj = load_decision_tree_ensemble_model(xgb_model, list(testset.columns))
    model_obj = DecisionTreesEnsemble(model_obj.trees[:3]) # the first 3 of the 10 trees, to keep the test short
    v1_values = woodelf_for_high_depth(
        model_obj, testset, trainset, metric=metric, model_was_loaded=True,
        path_to_matrices_calculator=HighDepthWoodelfV1PathToSVectors(metric=metric, max_depth=model_obj.max_depth)
    )
    v2cii_values = woodelf_for_high_depth(model_obj, testset, trainset, metric=metric, model_was_loaded=True) # the default p2s
    assert v1_values.keys() == v2cii_values.keys()
    for subset in v1_values:
        np.testing.assert_allclose(v2cii_values[subset], v1_values[subset], atol=TOLERANCE)


def test_create_high_depth_woodelf_p2s_picks_the_p2s_class_of_the_metric():
    for metric, p2s_cls in [
        (ShapleyValues(), HighDepthWoodelfV2PathToSVectors),
        (ShapleyInteractionValues(), HighDepthWoodelfV2PathToSVectors),
        (GeneralShapleyInteractionValues(1, 2, shap_convention=True), HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors),
        (MobiusCoefficients(1, None), HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors),
        (FaithfulShapleyInteractionValues(1, 2), HighDepthWoodelfV2CardinalityInteractionIndicesPathToSVectors),
        (PDIVOrder1Or2(), HighDepthWoodelfV1PathToSVectors),
        (CPDVMetric(), HighDepthWoodelfV1PathToSVectors),
    ]:
        assert type(create_high_depth_woodelf_p2s(metric, max_depth=4)) is p2s_cls, type(metric).__name__
