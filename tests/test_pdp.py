from itertools import combinations

import numpy as np
import shap
import sklearn

from shared_fixtures_and_utils import trainset, testset, hist_gradient_boosting_model, \
    california_hist_gradient_boosting_model
from woodelf.pdp import woodelf_fast_pdp, build_points_for_pdp, woodelf_pdp_joint

FIXTURES = [testset, trainset, hist_gradient_boosting_model, california_hist_gradient_boosting_model]

TOLERANCE = 0.00001

def test_woodelf_pdp_vs_sklearn(california_hist_gradient_boosting_model):
    X, y = shap.datasets.california(n_points=1100)
    X_train = X.head(1000) # the rows california_hist_gradient_boosting_model was trained on
    points_df = build_points_for_pdp(california_hist_gradient_boosting_model, X_train, k=5)
    pdp_woodelf_fast_values = woodelf_fast_pdp(
        california_hist_gradient_boosting_model, consumer_data=points_df, background_data=X_train,
        GPU=False, model_was_loaded = False, centered = False, use_woodelfhd=False
    )
    pdp_woodelfhd_values = woodelf_fast_pdp(
        california_hist_gradient_boosting_model, consumer_data=points_df, background_data=X_train,
        GPU=False, model_was_loaded=False, centered=False, use_woodelfhd=True
    )

    for f in X_train.columns:
        pdp_result_sklean = sklearn.inspection.partial_dependence(
            estimator=california_hist_gradient_boosting_model, X=X_train, features=[f], feature_names=[f],
            custom_values={f: points_df[f]},
            method='brute', kind='average'
        )
        if f not in pdp_woodelf_fast_values and f not in pdp_woodelfhd_values:
            # pdv should be all the mean prediction, so std should be zero
            assert np.std(np.abs(pdp_result_sklean['average'][0])) < TOLERANCE
        else:
            assert np.max(np.abs(pdp_result_sklean['average'][0] - pdp_woodelf_fast_values[f])) < TOLERANCE
            assert np.max(np.abs(pdp_result_sklean['average'][0] - pdp_woodelfhd_values[f])) < TOLERANCE


def test_woodelf_pdp_estimation_vs_sklearn(trainset, hist_gradient_boosting_model):
    points_df = build_points_for_pdp(hist_gradient_boosting_model, trainset, k=5)
    pdp_woodelf_fast_values = woodelf_fast_pdp(
        hist_gradient_boosting_model, consumer_data=points_df, background_data=trainset, GPU=False,
        model_was_loaded=False, centered=True, accurate=False, use_woodelfhd=False
    )
    pdp_woodelfhd_values = woodelf_fast_pdp(
        hist_gradient_boosting_model, consumer_data=points_df, background_data=trainset,
        GPU=False, model_was_loaded=False, centered=True, accurate=False, use_woodelfhd=True
    )

    for f in trainset.columns:
        estimated_pdp_result_sklean = sklearn.inspection.partial_dependence(
            estimator=hist_gradient_boosting_model, X=trainset, features=[f], feature_names=[f],
            custom_values={f: points_df[f]},
            method='recursion', kind='average'
        )
        if f not in pdp_woodelf_fast_values and f not in pdp_woodelfhd_values:
            # pdv should be all the mean prediction, so std should be zero
            assert np.std(np.abs(estimated_pdp_result_sklean['average'][0])) < TOLERANCE
        else:
            assert np.max(np.abs(estimated_pdp_result_sklean['average'][0] - pdp_woodelf_fast_values[f])) < TOLERANCE
            assert np.max(np.abs(estimated_pdp_result_sklean['average'][0] - pdp_woodelfhd_values[f])) < TOLERANCE


def test_pdp_iv_vs_naive_algorithm(california_hist_gradient_boosting_model):
    X, y = shap.datasets.california(n_points=1100)
    X_train = X.head(1000) # the rows california_hist_gradient_boosting_model was trained on
    pdp_iv_woodelf_fast, f1_points, f2_points = woodelf_pdp_joint(
        california_hist_gradient_boosting_model, data=X_train, k=5, accurate=True, GPU=False, seed=42,
        use_woodelfhd=False
    )

    pdp_iv_woodelfhd, _, _ = woodelf_pdp_joint(
        california_hist_gradient_boosting_model, data=X_train, k=5, accurate=True, GPU=False, seed=42,
        use_woodelfhd=True
    )

    # All the 28 pairs of the 8 features
    for feature_1, feature_2 in combinations(X_train.columns, 2):
        for i, (v1, v2) in enumerate(zip(f1_points[(feature_1, feature_2)], f2_points[(feature_1, feature_2)])):
            current_train = X_train.copy()
            current_train[feature_1] = v1
            current_train[feature_2] = v2
            direct_computation = california_hist_gradient_boosting_model.predict(current_train).mean()
            if (feature_1, feature_2) in pdp_iv_woodelf_fast:
                woodelf_fast_computation = pdp_iv_woodelf_fast[(feature_1, feature_2)][i]
                woodelfhd_computation = pdp_iv_woodelfhd[(feature_1, feature_2)][i]
            else:
                woodelf_fast_computation = 0
                woodelfhd_computation = 0

            assert abs(direct_computation - woodelf_fast_computation) < TOLERANCE, f"{(feature_1, feature_2)} pdv do not agree: {direct_computation} != {woodelf_fast_computation}  ({v1=}, {v2=})"
            assert abs(direct_computation - woodelfhd_computation) < TOLERANCE, f"{(feature_1, feature_2)} pdv do not agree: {direct_computation} != {woodelfhd_computation}  ({v1=}, {v2=})"