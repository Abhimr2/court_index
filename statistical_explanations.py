import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted

from statistical_model import get_ridge_coefficients


def _rank_explanation(frame):
    return frame.sort_values(
        ["importance", "feature"], ascending=[False, True], ignore_index=True
    )


def get_tree_importances(model):
    tree = model.named_steps["regressor"]
    names = model[:-1].get_feature_names_out() if len(model.steps) > 1 else tree.feature_names_in_
    return _rank_explanation(pd.DataFrame({
        "feature": names,
        "importance": tree.feature_importances_,
    }))


def get_lgbm_importances(model):
    booster = model.named_steps["regressor"].booster_
    gain = booster.feature_importance(importance_type="gain")
    total_gain = gain.sum()
    return _rank_explanation(pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": gain,
        "split_count": booster.feature_importance(importance_type="split"),
        "importance": gain / total_gain if total_gain > 0 else np.zeros_like(gain),
    }))


def explain_model(model):
    if not isinstance(model, Pipeline) or "regressor" not in model.named_steps:
        raise TypeError("Expected a CourtIndex regression pipeline.")
    regressor = model.named_steps["regressor"]
    check_is_fitted(regressor)
    if isinstance(regressor, Ridge):
        return _rank_explanation(get_ridge_coefficients(model))
    if isinstance(regressor, DecisionTreeRegressor):
        return get_tree_importances(model)
    if isinstance(regressor, LGBMRegressor):
        return get_lgbm_importances(model)
    raise TypeError(f"Unsupported regressor: {type(regressor).__name__}")


def permutation_importance_table(model, X, y, *, repeats=5):
    scores = permutation_importance(
        model, X, y, scoring="neg_mean_absolute_error", n_repeats=repeats,
        random_state=42, n_jobs=1,
    )
    return _rank_explanation(pd.DataFrame({
        "feature": X.columns,
        "importance": scores.importances_mean,
        "std": scores.importances_std,
    }))


def shap_summary(model, X):
    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP explanations require the optional shap package. "
            "Install it in this environment with python -m pip install shap."
        ) from error

    if X.empty:
        raise ValueError("SHAP requires a nonempty feature table.")
    sample = X.sample(n=min(20, len(X)), random_state=42)

    def predict(values):
        return model.predict(pd.DataFrame(values, columns=sample.columns))

    explainer = shap.Explainer(predict, sample, algorithm="permutation", seed=42)
    explanations = explainer(sample, max_evals=2 * len(sample.columns) + 1, silent=True)
    return pd.DataFrame({
        "feature": sample.columns,
        "mean_abs_shap": np.abs(explanations.values).mean(axis=0),
    }).sort_values(["mean_abs_shap", "feature"], ascending=[False, True], ignore_index=True)
