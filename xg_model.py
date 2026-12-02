from __future__ import annotations
import warnings
from typing import Tuple
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

XG_FORMULA = "is_goal ~ standardize(distance) * angle + C(body_part) + defender_pressure"


def _fit_logit_with_fallback(
    y_vec: np.ndarray,
    X_clean: pd.DataFrame,
    ridge_alpha: float,
) -> Tuple[bool, pd.Series, pd.DataFrame, pd.Series]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        try:
            fit = sm.Logit(y_vec, X_clean).fit(method="lbfgs", maxiter=1000, disp=False)
            if bool(fit.mle_retvals.get("converged", False)):
                return True, fit.params, fit.conf_int(), fit.pvalues
        except Exception:
            pass

        reg = sm.Logit(y_vec, X_clean).fit_regularized(
            method="l1", alpha=ridge_alpha, L1_wt=0.0, maxiter=1000, disp=False
        )
        params = pd.Series(reg.params, index=X_clean.columns)
        se = np.sqrt(np.clip(np.diag(reg.cov_params()), 1e-12, None))
        ci_df = pd.DataFrame(
            {0: params.values - 1.96 * se, 1: params.values + 1.96 * se},
            index=X_clean.columns,
        )
        pvalues = pd.Series(np.nan, index=X_clean.columns)
        return False, params, ci_df, pvalues


def fit_logit_and_calibrate_xg(shot_df: pd.DataFrame, ridge_alpha: float = 0.05) -> dict:
    train_df, test_df = train_test_split(
        shot_df, test_size=0.25, random_state=42, stratify=shot_df["is_goal"]
    )
    y_train_raw, X_train_raw = patsy.dmatrices(XG_FORMULA, data=train_df, return_type="dataframe")
    y_test_raw, X_test_raw = patsy.dmatrices(XG_FORMULA, data=test_df, return_type="dataframe")

    keep_cols = [
        col for col in X_train_raw.columns
        if col.lower() == "intercept" or X_train_raw[col].nunique() > 1
    ]
    X_train = X_train_raw[keep_cols]
    X_test = X_test_raw.reindex(columns=keep_cols, fill_value=0.0)
    y_train = np.asarray(y_train_raw).ravel()
    y_test = np.asarray(y_test_raw).ravel()

    converged, params, ci_df, pvalues = _fit_logit_with_fallback(y_train, X_train, ridge_alpha)

    odds_ratios = pd.DataFrame({
        "odds_ratio": np.exp(np.clip(params, -20.0, 20.0)),
        "ci_lower": np.exp(np.clip(ci_df[0], -20.0, 20.0)),
        "ci_upper": np.exp(np.clip(ci_df[1], -20.0, 20.0)),
        "p_value": pvalues,
    })

    base_clf = LogisticRegression(max_iter=1000, C=1.0 / max(ridge_alpha, 1e-4))
    calibrated_xg = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
    calibrated_xg.fit(X_train, y_train)

    xg_pred = calibrated_xg.predict_proba(X_test)[:, 1]
    return {
        "converged": converged,
        "odds_ratios": odds_ratios,
        "calibrated_model": calibrated_xg,
        "brier_score": float(brier_score_loss(y_test, xg_pred)),
        "log_loss": float(log_loss(y_test, xg_pred)),
    }
