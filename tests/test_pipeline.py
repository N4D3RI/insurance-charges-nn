"""Tests for preprocessing and the network shape. No training, so the suite is quick."""
import numpy as np
import pandas as pd
import pytest

from train_insurance_nn import LOCAL_CSV, build_model, preprocess


@pytest.fixture(scope="module")
def data():
    return preprocess(pd.read_csv(LOCAL_CSV))


def test_split_is_80_20(data):
    assert data["X_train"].shape == (1070, 8)
    assert data["X_test"].shape == (268, 8)


def test_scaler_is_fitted_on_train_only(data):
    numeric = data["X_train"][:, :3]
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(numeric.std(axis=0), 1, atol=1e-5)
    assert not np.allclose(data["X_test"][:, :3].mean(axis=0), 0, atol=1e-5)


def test_target_scaling_round_trips(data):
    dollars = data["y_scaler"].inverse_transform(data["y_test"]).ravel()
    assert np.allclose(dollars, data["y_test_raw"], rtol=1e-3)


def test_shipped_architecture_has_161_parameters():
    assert build_model(8, hidden=(16,), dropout=0.0).count_params() == 161
