import numpy as np
import pytest

from lib.metrics import expected_calibration_error, paraphrase_robustness_area


def test_binary_ece_is_zero_for_calibrated_bins():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])

    assert expected_calibration_error(y_true, y_prob, n_bins=2) == pytest.approx(0.0)


def test_binary_ece_uses_positive_class_frequency_not_accuracy():
    y_true = np.array([0, 1])
    y_prob = np.array([0.25, 0.75])

    assert expected_calibration_error(y_true, y_prob, n_bins=1) == pytest.approx(0.0)


def test_binary_ece_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="probabilities"):
        expected_calibration_error(np.array([0, 1]), np.array([-0.1, 1.1]))


def test_pra_is_normalized_trapezoidal_area():
    assert paraphrase_robustness_area([1.0, 0.8, 0.6]) == pytest.approx(0.8)
    assert paraphrase_robustness_area([0.7, 0.7, 0.7]) == pytest.approx(0.7)
