"""
CUPED & Lin (2013) Regression Adjustment for Variance Reduction (Stretch Requirement).

Applies:
1. Classic single-covariate CUPED (Deng et al., WSDM 2013):
   theta = Cov(Y, X) / Var(X),  Y_cuped = Y - theta * (X - mean(X))
2. Lin (2013) fully interacted regression adjustment with pre-experiment client &
   slot covariates and client-clustered robust standard errors.
3. Translates variance reduction (1 - Var_adj / Var_raw) into exact sample size and
   experiment duration savings (days saved out of the 28-day test).
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def apply_cuped_single(
    df: pd.DataFrame,
    outcome_col: str,
    covariate_col: str,
    cluster_col: str = "randomization_unit_id",
) -> dict[str, float]:
    """Compute single-covariate CUPED estimate, SE, 95% CI, and variance reduction."""
    work = df[[outcome_col, covariate_col, "is_treatment", cluster_col]].dropna().copy()
    y = work[outcome_col].to_numpy(dtype=float)
    x = work[covariate_col].to_numpy(dtype=float)

    var_x = float(np.var(x, ddof=1))
    cov_yx = float(np.cov(y, x, ddof=1)[0, 1])
    theta = cov_yx / var_x if var_x > 1e-12 else 0.0
    corr_yx = float(np.corrcoef(y, x)[0, 1]) if var_x > 1e-12 else 0.0

    x_centered = x - np.mean(x)
    work["y_cuped"] = y - theta * x_centered

    raw_mod = smf.ols(f"{outcome_col} ~ is_treatment", data=work).fit(
        cov_type="cluster", cov_kwds={"groups": work[cluster_col]}
    )
    cuped_mod = smf.ols("y_cuped ~ is_treatment", data=work).fit(
        cov_type="cluster", cov_kwds={"groups": work[cluster_col]}
    )

    raw_ate = float(raw_mod.params["is_treatment"])
    raw_se = float(raw_mod.bse["is_treatment"])
    cuped_ate = float(cuped_mod.params["is_treatment"])
    cuped_se = float(cuped_mod.bse["is_treatment"])

    var_ratio = (cuped_se ** 2) / (raw_se ** 2)
    var_reduction_pct = (1.0 - var_ratio) * 100.0

    return {
        "n_obs": int(len(work)),
        "corr_y_x": round(corr_yx, 4),
        "theta": round(theta, 4),
        "raw_ate": raw_ate,
        "raw_se": raw_se,
        "raw_ci_low": raw_ate - 1.96 * raw_se,
        "raw_ci_high": raw_ate + 1.96 * raw_se,
        "raw_p_value": float(raw_mod.pvalues["is_treatment"]),
        "cuped_ate": cuped_ate,
        "cuped_se": cuped_se,
        "cuped_ci_low": cuped_ate - 1.96 * cuped_se,
        "cuped_ci_high": cuped_ate + 1.96 * cuped_se,
        "cuped_p_value": float(cuped_mod.pvalues["is_treatment"]),
        "variance_reduction_pct": round(var_reduction_pct, 2),
        "equivalent_sample_fraction": round(var_ratio, 4),
    }


def apply_lin_regression_adjustment(
    df: pd.DataFrame,
    outcome_col: str,
    cluster_col: str = "randomization_unit_id",
) -> dict[str, float]:
    """
    Lin (2013) interacted regression adjustment: center all pre-treatment covariates
    and interact them with treatment indicator so the coefficient on `is_treatment`
    remains a consistent, minimum-variance ATE estimator.
    """
    cov_cols = [
        "pre_noshow_covariate",
        "pre_rev_covariate",
        "pre_booked_visits_filled",
        "lead_time_hours",
        "is_weekend",
        "is_vip_member",
        "has_pre_client_history",
    ]
    work = df[[outcome_col, "is_treatment", cluster_col, "outlet_format", "primary_category_clean"] + cov_cols].dropna().copy()

    # One-hot encode categorical covariates (drop first) and center ALL covariates
    dummies = pd.get_dummies(work[["outlet_format", "primary_category_clean"]], drop_first=True, dtype=float)
    dummies.columns = [c.replace(" ", "_").replace("&", "and").replace("/", "_") for c in dummies.columns]

    x_mat = pd.concat([work[cov_cols].astype(float), dummies], axis=1)
    x_centered = x_mat - x_mat.mean(axis=0)
    x_cols = list(x_centered.columns)

    # Build design dataframe with centered main effects and T * centered interactions
    reg_df = pd.DataFrame({"y": work[outcome_col].to_numpy(dtype=float), "T": work["is_treatment"].to_numpy(dtype=float)})
    terms = ["T"]
    for c in x_cols:
        reg_df[c] = x_centered[c].to_numpy(dtype=float)
        inter_col = f"T_x_{c}"
        reg_df[inter_col] = reg_df["T"] * reg_df[c]
        terms.extend([c, inter_col])

    formula = "y ~ " + " + ".join(terms)
    lin_mod = smf.ols(formula, data=reg_df).fit(
        cov_type="cluster", cov_kwds={"groups": work[cluster_col].to_numpy()}
    )
    raw_mod = smf.ols("y ~ T", data=reg_df).fit(
        cov_type="cluster", cov_kwds={"groups": work[cluster_col].to_numpy()}
    )

    raw_se = float(raw_mod.bse["T"])
    lin_ate = float(lin_mod.params["T"])
    lin_se = float(lin_mod.bse["T"])
    var_ratio = (lin_se ** 2) / (raw_se ** 2)
    var_reduction_pct = (1.0 - var_ratio) * 100.0

    return {
        "lin_ate": lin_ate,
        "lin_se": lin_se,
        "lin_ci_low": lin_ate - 1.96 * lin_se,
        "lin_ci_high": lin_ate + 1.96 * lin_se,
        "lin_p_value": float(lin_mod.pvalues["T"]),
        "variance_reduction_pct": round(var_reduction_pct, 2),
        "equivalent_sample_fraction": round(var_ratio, 4),
        "r_squared_adj": round(float(lin_mod.rsquared_adj), 4),
    }


def run_cuped_analysis(ab_df: pd.DataFrame, planned_days: int = 28) -> dict[str, object]:
    """Run CUPED + Lin (2013) on Primary (No-Show) and Revenue per Scheduled Booking."""
    specs = [
        ("is_true_noshow", "pre_noshow_covariate", "True No-Show Rate (Primary)"),
        ("total_visit_revenue_inr", "pre_rev_covariate", "Revenue per Scheduled Booking (INR)"),
    ]
    rows = []
    for outcome_col, cov_col, label in specs:
        c_res = apply_cuped_single(ab_df, outcome_col, cov_col)
        l_res = apply_lin_regression_adjustment(ab_df, outcome_col)

        cuped_days = planned_days * c_res["equivalent_sample_fraction"]
        lin_days = planned_days * l_res["equivalent_sample_fraction"]

        rows.append(
            {
                "metric": label,
                "n_obs": c_res["n_obs"],
                "pre_post_corr": c_res["corr_y_x"],
                "raw_ate": c_res["raw_ate"],
                "raw_se": c_res["raw_se"],
                "raw_ci_low": c_res["raw_ci_low"],
                "raw_ci_high": c_res["raw_ci_high"],
                "cuped_ate": c_res["cuped_ate"],
                "cuped_se": c_res["cuped_se"],
                "cuped_ci_low": c_res["cuped_ci_low"],
                "cuped_ci_high": c_res["cuped_ci_high"],
                "cuped_var_red_pct": c_res["variance_reduction_pct"],
                "cuped_equiv_days": round(cuped_days, 1),
                "cuped_days_saved": round(planned_days - cuped_days, 1),
                "lin_ate": l_res["lin_ate"],
                "lin_se": l_res["lin_se"],
                "lin_ci_low": l_res["lin_ci_low"],
                "lin_ci_high": l_res["lin_ci_high"],
                "lin_var_red_pct": l_res["variance_reduction_pct"],
                "lin_equiv_days": round(lin_days, 1),
                "lin_days_saved": round(planned_days - lin_days, 1),
            }
        )

    # Also evaluate returning-client subset (where true client-level pre-history exists!)
    ret_sub = ab_df[ab_df["has_pre_client_history"] == 1].copy()
    ret_rows = []
    for outcome_col, cov_col, label in specs:
        c_res = apply_cuped_single(ret_sub, outcome_col, cov_col)
        l_res = apply_lin_regression_adjustment(ret_sub, outcome_col)
        ret_rows.append(
            {
                "metric": f"{label} (Returning Clients Only)",
                "n_obs": c_res["n_obs"],
                "pre_post_corr": c_res["corr_y_x"],
                "cuped_var_red_pct": c_res["variance_reduction_pct"],
                "lin_var_red_pct": l_res["variance_reduction_pct"],
                "lin_days_saved_of_28d": round(planned_days * (1.0 - l_res["equivalent_sample_fraction"]), 1),
            }
        )

    return {
        "cuped_summary": pd.DataFrame(rows),
        "cuped_returning_subset": pd.DataFrame(ret_rows),
    }
