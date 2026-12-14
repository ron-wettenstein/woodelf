import numpy as np
import pytest

from woodelf.core.cube_metric import ShapleyValues, BanzhafValues, \
    GeneralShapleyInteractionValues, GeneralBanzhafInteractionValues
from woodelf.core.path_to_s_vectors.mn_background_p2s import MNBackgroundPathToSVectors
from woodelf.core.path_to_s_vectors.mn_background_cii_p2s import MNBackgroundCIIPathToSVectors, \
    MNBackgroundCIIFasterPathToSVectors, MNBackgroundCIIValidPairsPathToSVectors

# The any-order metrics themselves are tested against the direct computation framework in
# tests/core/test_cube_metric.py. This module tests the path-to-s-vectors classes that compute them.
# The end-to-end runs through woodelf_sparse live in tests/test_woodelf_sparse.py.

EXACT_TOLERANCE = 1e-9

D = 8

def test_cii_contribution_tables_match_order_1_contribution_matrices():
    for order_1_metric, general_metric in [
        (ShapleyValues(), GeneralShapleyInteractionValues(1, 1)),
        (BanzhafValues(), GeneralBanzhafInteractionValues(1, 1)),
    ]:
        pos_matrix, neg_matrix = MNBackgroundPathToSVectors._build_contribution_matrices(order_1_metric, D)
        tables = MNBackgroundCIIPathToSVectors._build_contribution_tables(general_metric, D)
        assert set(tables) == {1}
        np.testing.assert_allclose(tables[1][1], pos_matrix, atol=EXACT_TOLERANCE)
        np.testing.assert_allclose(tables[1][0], neg_matrix, atol=EXACT_TOLERANCE)


def test_cii_faster_matches_naive_on_random_patterns():
    rng = np.random.default_rng(4)
    features_in_path = [f"f{i}" for i in range(D)]
    consumer_patterns = rng.integers(0, 2 ** D, size=40)
    background_patterns = rng.integers(0, 2 ** D, size=60)
    metric = GeneralShapleyInteractionValues(1, 3)  # an order range, so several orders are covered at once

    naive_s_matrix = MNBackgroundCIIPathToSVectors(metric, max_depth=D).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
    )
    faster_s_matrix = MNBackgroundCIIFasterPathToSVectors(metric, max_depth=D).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
    )

    assert set(naive_s_matrix) == set(faster_s_matrix)
    for subset in naive_s_matrix:
        np.testing.assert_allclose(
            naive_s_matrix[subset], faster_s_matrix[subset], atol=EXACT_TOLERANCE
        )


def test_cii_order_range_s_matrix_is_the_union_of_the_fixed_order_s_matrices():
    rng = np.random.default_rng(11)
    features_in_path = [f"f{i}" for i in range(D)]
    consumer_patterns = rng.integers(0, 2 ** D, size=30)
    background_patterns = rng.integers(0, 2 ** D, size=40)

    range_p2s = MNBackgroundCIIPathToSVectors(GeneralBanzhafInteractionValues(1, None), max_depth=D)
    range_s_matrix = range_p2s.get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
    )
    fixed_s_matrix = {}
    for order in range(1, D + 1):
        fixed_p2s = MNBackgroundCIIPathToSVectors(GeneralBanzhafInteractionValues(order, order), max_depth=D)
        fixed_s_matrix.update(fixed_p2s.get_background_s_matrix(
            features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
        ))
    assert set(range_s_matrix) == set(fixed_s_matrix)
    for subset in range_s_matrix:
        np.testing.assert_allclose(
            range_s_matrix[subset], fixed_s_matrix[subset], atol=EXACT_TOLERANCE
        )


def test_cii_subsets_batches_do_not_change_results():
    rng = np.random.default_rng(6)
    features_in_path = [f"f{i}" for i in range(D)]
    consumer_patterns = rng.integers(0, 2 ** D, size=30)
    background_patterns = rng.integers(0, 2 ** D, size=50)
    metric = GeneralShapleyInteractionValues(1, 3)  # several orders, each split into its own batches of subsets
    p2s = MNBackgroundCIIPathToSVectors(metric, max_depth=D)
    s_matrix = p2s.get_background_s_matrix(features_in_path, consumer_patterns, background_patterns, 2.0, -0.7)
    for batch_elements in [1, 1000]:  # a single subset per batch, and a few subsets per batch with a smaller last batch
        batched_p2s = MNBackgroundCIIPathToSVectors(metric, max_depth=D)
        batched_p2s.SUBSETS_BATCH_ELEMENTS = batch_elements
        batched_s_matrix = batched_p2s.get_background_s_matrix(
            features_in_path, consumer_patterns, background_patterns, 2.0, -0.7
        )
        assert set(s_matrix) == set(batched_s_matrix)
        for subset in s_matrix:
            np.testing.assert_allclose(s_matrix[subset], batched_s_matrix[subset], atol=EXACT_TOLERANCE)


def test_cii_valid_pairs_matches_the_base_class():
    # 2,000+ distinct backgrounds and 150 consumers on a depth 16 path: Z_3 has 560 columns, so it is built in a few
    # batches of BATCH_SIZE values, and the 560 subsets of order 3 are looked up in a few batches too (for the consumers
    # with valid pairs, the ones that are computed)
    rng = np.random.default_rng(7)
    depth = 16
    features_in_path = [f"f{i}" for i in rng.permutation(depth)]
    consumer_patterns = rng.integers(0, 2 ** depth, size=150)
    background_patterns = rng.integers(0, 2 ** depth, size=2100)
    metric = GeneralShapleyInteractionValues(1, 3)
    valid = (consumer_patterns[:, None] | background_patterns[None, :]) == 2 ** depth - 1
    assert len(np.unique(background_patterns)) * 560 > MNBackgroundCIIValidPairsPathToSVectors.BATCH_SIZE
    assert np.count_nonzero(valid.any(axis=1)) * 560 > MNBackgroundCIIValidPairsPathToSVectors.SUBSETS_BATCH_ELEMENTS
    assert not valid.any(axis=1).all()  # and a few consumers without valid pairs

    s_matrix = MNBackgroundCIIValidPairsPathToSVectors(metric, max_depth=depth).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
    )
    reference_s_matrix = MNBackgroundCIIPathToSVectors(metric, max_depth=depth).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 1.5, -0.7
    )
    assert set(s_matrix) == set(reference_s_matrix)
    for subset in s_matrix:
        np.testing.assert_allclose(s_matrix[subset], reference_s_matrix[subset], atol=EXACT_TOLERANCE)


@pytest.mark.parametrize("p2s_cls", [MNBackgroundCIIPathToSVectors, MNBackgroundCIIValidPairsPathToSVectors])
def test_cii_consumers_without_valid_pairs_get_zeros(p2s_cls):
    # A (consumer, background) pair is valid when every bit is 1 in the consumer or in the background, and only the
    # valid pairs are computed. Consumer 0b000 is valid only with the background 0b111, which is not here
    features_in_path = ["f0", "f1", "f2"]
    consumer_patterns = np.array([0b000, 0b011, 0b111])
    background_patterns = np.array([0b011, 0b011, 0b101])
    metric = GeneralBanzhafInteractionValues(1, 3)

    s_matrix = p2s_cls(metric, max_depth=3).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 2.0
    )
    reference_s_matrix = MNBackgroundCIIFasterPathToSVectors(metric, max_depth=3).get_background_s_matrix(
        features_in_path, consumer_patterns, background_patterns, 2.0
    )
    assert set(s_matrix) == set(reference_s_matrix)
    for subset in s_matrix:
        assert s_matrix[subset][0] == 0
        np.testing.assert_allclose(s_matrix[subset], reference_s_matrix[subset], atol=EXACT_TOLERANCE)
    assert any(np.any(s_vector != 0) for s_vector in s_matrix.values())

    # No valid pair at all: every value is 0
    s_matrix = p2s_cls(metric, max_depth=3).get_background_s_matrix(
        features_in_path, np.array([0b000, 0b001]), np.array([0b010, 0b100]), 2.0
    )
    assert len(s_matrix) == 7  # the non empty subsets of the 3 features
    for s_vector in s_matrix.values():
        np.testing.assert_array_equal(s_vector, np.zeros(2))


def test_cii_faster_subset_chunking_does_not_change_results():
    rng = np.random.default_rng(5)
    order = 2
    features_in_path = [f"f{i}" for i in range(D)]
    consumer_patterns = rng.integers(0, 2 ** D, size=30)
    background_patterns = rng.integers(0, 2 ** D, size=50)
    metric = GeneralBanzhafInteractionValues(order, order)
    faster_p2s = MNBackgroundCIIFasterPathToSVectors(metric, max_depth=D)
    chunked_p2s = MNBackgroundCIIFasterPathToSVectors(metric, max_depth=D)
    chunked_p2s.MASK_BATCH = 64  # force many subset-chunks per split level
    s_matrix = faster_p2s.get_background_s_matrix(features_in_path, consumer_patterns, background_patterns, 2.0)
    chunked_s_matrix = chunked_p2s.get_background_s_matrix(features_in_path, consumer_patterns, background_patterns, 2.0)
    for subset in s_matrix:
        np.testing.assert_allclose(s_matrix[subset], chunked_s_matrix[subset], atol=EXACT_TOLERANCE)


