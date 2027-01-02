from numbers import Real

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.stats import norm

from bayesian_rapm import _design_weights
from bayesian_calibration import _weights

def calculate_predictive_variance(X, covariance, noise_variance, weights=None):
    if not sparse.issparse(X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
    X, weights = _design_weights(X, weights)
    covariance = np.asarray(covariance)
    if (covariance.shape != (X.shape[1], X.shape[1]) or covariance.dtype.kind not in "iuf"
            or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T)
            or (np.diag(covariance) < 0).any()):
        raise ValueError("Expected aligned, finite, symmetric covariance with nonnegative variances.")
    if (isinstance(noise_variance, bool) or not isinstance(noise_variance, Real)
            or not np.isfinite(noise_variance) or noise_variance < 0):
        raise ValueError("Noise variance must be finite and nonnegative.")
    # For a fixed intercept, diag(X C X') contains all cross-role and cross-player terms.
    model_variance = np.empty(X.shape[0])
    for first in range(0, len(weights), 512):
        rows = slice(first, first + 512)
        block = X[rows]
        projected = block @ covariance
        if sparse.issparse(block):
            model_variance[rows] = np.asarray(block.multiply(projected).sum(axis=1)).ravel()
        else:
            model_variance[rows] = np.einsum("ij,ij->i", block, projected)
    if not np.isfinite(model_variance).all() or np.any(model_variance < -1e-8):
        raise ValueError("Invalid covariance matrix.")
    return np.maximum(model_variance, 0) + noise_variance / weights

def calculate_prediction_intervals(
    predictions,
    predictive_variance,
    confidence_level=0.95
):
    predictions = np.asarray(predictions, dtype=float)

    predictive_variance = np.asarray(
        predictive_variance,
        dtype=float
    )

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if (predictions.ndim != 1 or not predictions.size or predictions.shape != predictive_variance.shape
            or not np.isfinite(predictions).all() or not np.isfinite(predictive_variance).all()):
        raise ValueError("Predictions and variances must match.")

    if np.any(predictive_variance < 0):
        raise ValueError("Variance cannot be negative.")

    # Calculate standard deviation
    std = np.sqrt(predictive_variance)

    # Calculate critical z-score
    z_score = norm.isf((1 - confidence_level) / 2)

    # Calculate interval boundaries
    lower_bound = predictions - z_score * std
    upper_bound = predictions + z_score * std

    return lower_bound, upper_bound

def calculate_coverage(y_true, lower_bound, upper_bound, weights=None):

    y_true = np.asarray(y_true, dtype=float)
    lower_bound = np.asarray(lower_bound, dtype=float)
    upper_bound = np.asarray(upper_bound, dtype=float)

    if not (y_true.shape == lower_bound.shape == upper_bound.shape):
        raise ValueError("All inputs must have matching shapes.")

    if (y_true.ndim != 1 or not y_true.size or np.any(lower_bound > upper_bound)
            or not all(np.isfinite(a).all() for a in (y_true, lower_bound, upper_bound))):
        raise ValueError("Expected finite outcomes and ordered bounds.")

    # Determine which observations fall inside their intervals
    covered = (
        (y_true >= lower_bound) &
        (y_true <= upper_bound)
    )

    # Calculate proportion of covered observations
    coverage = np.average(covered, weights=_weights(weights, len(covered)))

    return float(coverage)

def calculate_standardized_residuals(
    y_true,
    predictions,
    predictive_variance
):
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    predictive_variance = np.asarray(
        predictive_variance,
        dtype=float
    )

    if not (
        y_true.shape == predictions.shape
        == predictive_variance.shape
    ):
        raise ValueError("All inputs must have matching shapes.")

    if (y_true.ndim != 1 or not y_true.size
            or not all(np.isfinite(a).all() for a in (y_true, predictions, predictive_variance))
            or np.any(predictive_variance <= 0)):
        raise ValueError("Predictive variance must be positive.")

    # Calculate prediction errors
    residuals = y_true - predictions

    # Calculate predicted standard deviations
    std = np.sqrt(predictive_variance)

    # Standardize prediction errors
    standardized_residuals = residuals / std

    return standardized_residuals

def evaluate_calibration(
    y_true,
    predictions,
    predictive_variance,
    confidence_levels=(0.50, 0.80, 0.90, 0.95, 0.99),
    *, weights=None,
):
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    predictive_variance = np.asarray(
        predictive_variance,
        dtype=float
    )

    if not all(
        np.isfinite(arr).all()
        for arr in (y_true, predictions, predictive_variance)
    ):
        raise ValueError("Inputs must contain finite values.")

    confidence_levels = tuple(confidence_levels)
    if not confidence_levels or y_true.ndim != 1:
        raise ValueError("Expected one or more confidence levels and one-dimensional outcomes.")
    weights = _weights(weights, len(y_true))
    results = []

    for level in confidence_levels:

        # Construct prediction intervals
        lower, upper = calculate_prediction_intervals(
            predictions,
            predictive_variance,
            confidence_level=level
        )

        # Calculate observed coverage
        empirical_coverage = calculate_coverage(
            y_true,
            lower,
            upper,
            weights,
        )

        # Calculate calibration error
        calibration_error = abs(
            empirical_coverage - level
        )

        # Calculate average interval width
        average_width = np.average(upper - lower, weights=weights)

        results.append({
            "confidence_level": level,
            "empirical_coverage": empirical_coverage,
            "signed_error": empirical_coverage - level,
            "calibration_error": calibration_error,
            "average_width": average_width
        })

    calibration_table = pd.DataFrame(results)

    standardized_residuals = calculate_standardized_residuals(
        y_true,
        predictions,
        predictive_variance
    )

    residual_mean = np.average(standardized_residuals, weights=weights)
    summary = {
        "mean_calibration_error": float(
            calibration_table["calibration_error"].mean()
        ),
        "mean_standardized_residual": float(
            residual_mean
        ),
        "std_standardized_residual": float(
            np.sqrt(np.average((standardized_residuals - residual_mean)**2, weights=weights))
        )
    }

    return calibration_table, summary

if __name__ == "__main__":

    rng = np.random.default_rng(42)

    # Test predictive variance
    X = np.array([
        [1, 0],
        [0, 1],
        [1, -1]
    ])

    covariance = np.array([
        [2.0, 0.5],
        [0.5, 1.0]
    ])

    noise_variance = 1.0

    variance = calculate_predictive_variance(
        X,
        covariance,
        noise_variance
    )

    print("Predictive variance:")
    print(variance)

    assert np.allclose(
        variance,
        [3.0, 2.0, 3.0]
    )

    # Test prediction intervals
    predictions = np.array([5.0, 3.0, 7.0])

    lower, upper = calculate_prediction_intervals(
        predictions,
        variance
    )

    print("\nLower bounds:")
    print(lower)

    print("\nUpper bounds:")
    print(upper)

    # Test coverage
    actual = np.array([6.0, 8.0, 7.5])

    coverage = calculate_coverage(
        actual,
        lower,
        upper
    )

    print("\nCoverage:", coverage)

    assert np.isclose(coverage, 2 / 3)

    # Test standardized residuals
    residuals = calculate_standardized_residuals(
        actual,
        predictions,
        variance
    )

    print("\nStandardized residuals:")
    print(residuals)

    # Generate a larger synthetic calibration dataset
    n_samples = 10000

    predictions = rng.normal(
        loc=0,
        scale=5,
        size=n_samples
    )

    predictive_variance = np.full(
        n_samples,
        4.0
    )

    actual = predictions + rng.normal(
        loc=0,
        scale=2,
        size=n_samples
    )

    # Evaluate calibration
    calibration_table, summary = evaluate_calibration(
        actual,
        predictions,
        predictive_variance
    )

    print("\nCalibration results:")

    print(
        calibration_table.round(4).to_string(index=False)
    )

    print("\nCalibration summary:")

    for metric, value in summary.items():
        print(f"{metric}: {value:.4f}")

    # Verify expected calibration behavior
    assert summary["mean_calibration_error"] < 0.03

    assert abs(
        summary["mean_standardized_residual"]
    ) < 0.05

    assert np.isclose(
        summary["std_standardized_residual"],
        1.0,
        atol=0.05
    )

    print("\nAll calibration assertions passed!")
