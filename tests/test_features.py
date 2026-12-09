"""Tests for geometric feature engineering from 21 hand landmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from feature_engineering import create_engineered_features as fe_create
from real_time_tester import create_engineered_features as rt_create
from smart_wheelchair.features import (
    ENGINEERED_FEATURE_COLUMNS,
    NUM_ENGINEERED_FEATURES,
    RAW_FEATURE_COUNT,
    RAW_LANDMARK_COLUMNS,
    create_engineered_features,
    extract_feature_vector,
)


def _sample_hand() -> np.ndarray:
    coords = np.zeros((21, 3), dtype=float)
    for idx in range(1, 21):
        coords[idx] = [0.05 * idx, -0.04 * idx, 0.01 * (idx % 3)]
    return coords


def test_feature_vector_count_and_stability() -> None:
    coords = _sample_hand()
    vec = extract_feature_vector(coords)
    assert vec.shape == (NUM_ENGINEERED_FEATURES,)
    assert np.all(np.isfinite(vec))


def test_collinear_segments_produce_no_nans() -> None:
    # Perfectly collinear points can cause dot/norm rounding slightly past +-1.0.
    coords = np.zeros((21, 3), dtype=float)
    for idx in range(1, 21):
        coords[idx] = [0.02 * idx, 0.0, 0.0]
    vec = extract_feature_vector(coords)
    assert np.all(np.isfinite(vec))


def test_translation_invariance_relative_to_wrist() -> None:
    coords = _sample_hand()
    shifted = coords + np.array([1.25, -0.75, 0.5])
    np.testing.assert_allclose(
        extract_feature_vector(coords),
        extract_feature_vector(shifted),
        atol=1e-12,
    )


def test_batch_and_single_wrappers_match() -> None:
    coords = _sample_hand().reshape(-1)
    df = pd.DataFrame([coords, coords * 1.1], columns=list(RAW_LANDMARK_COLUMNS))

    batch_df = fe_create(df)
    assert list(batch_df.columns) == list(ENGINEERED_FEATURE_COLUMNS)
    assert batch_df.shape == (2, NUM_ENGINEERED_FEATURES)

    single_arr = rt_create(coords)
    assert single_arr.shape == (1, NUM_ENGINEERED_FEATURES)
    np.testing.assert_allclose(batch_df.iloc[0].to_numpy(), single_arr[0], atol=1e-12)


def test_invalid_shapes_and_nans_raise() -> None:
    with pytest.raises(ValueError):
        extract_feature_vector(np.zeros(RAW_FEATURE_COUNT - 1))

    bad = _sample_hand()
    bad[5, 1] = np.nan
    with pytest.raises(ValueError):
        extract_feature_vector(bad)

    with pytest.raises(ValueError):
        create_engineered_features(pd.DataFrame([[1.0, 2.0]]))
