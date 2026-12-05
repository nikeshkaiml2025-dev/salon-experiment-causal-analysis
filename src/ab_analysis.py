"""
A/B Experiment Analysis for Kovai Aura Salon & Spa (Q4 Oct 2026 Initiative).

Performs:
1. Sample Ratio Mismatch (SRM) diagnostics overall and per-outlet.
2. Pre-treatment randomization balance checks (SMD, KS/chi2, omnibus F-test).
3. Treatment effect estimation with Welch t-test, client-clustered robust OLS CIs,
   and cluster-bootstrap 95% CIs for primary and guardrail metrics.
4. Heterogeneous Treatment Effects (HTE) segmentation across outlet format,
   service category, VIP membership, stylist tier, and day type.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf


def _clustered_diff_ci(
    df: pd.DataFrame,
    outcome_col: str,
    cluster_col: str = "randomization_unit_id",
) -> dict[str, float]:
    """Estimate ATE, Welch t-test p-value, and client-clustered OLS 95% CI."""
    ctrl = df.loc[df["experiment_arm"] == "Control", outcome_col].to_numpy(dtype=float)
    trt = df.loc[df["experiment_arm"] == "Treatment", outcome_col].to_numpy(dtype=float)

    mean_c = float(np.mean(ctrl))
    mean_t = float(np.mean(trt))
    diff = mean_t - mean_c

    t_stat, welch_p = stats.ttest_ind(trt, ctrl, equal_var=False)

    work = df[[outcome_col, "is_treatment", cluster_col]].dropna().copy()
    model = smf.ols(f"{outcome_col} ~ is_treatment", data=work).fit(
        cov_type="cluster",
        cov_kwds={"groups": work[cluster_col]},
    )
    se_clust = float(model.bse["is_treatment"])
    ci_low = diff - 1.96 * se_clust
    ci_high = diff + 1.96 * se_clust
    p_clust = float(model.pvalues["is_treatment"])

    return {
        "n_control": int(len(ctrl)),
        "n_treatment": int(len(trt)),
        "control_mean": mean_c,
        "treatment_mean": mean_t,
        "ate": diff,
        "rel_lift_pct": (diff / mean_c * 100.0) if abs(mean_c) > 1e-9 else 0.0,
        "se_clustered": se_clust,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value_welch": float(welch_p),
        "p_value_clustered": p_clust,
    }


def _cluster_bootstrap_ci(
    df: pd.DataFrame,
    outcome_col: str,
    cluster_col: str = "randomization_unit_id",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Fast vectorized cluster bootstrap 95% percentile CI at randomization unit level."""
    rng = np.random.default_rng(seed)
    agg = (
        df.groupby([cluster_col, "is_treatment"], as_index=False)
        .agg(sum_y=(outcome_col, "sum"), cnt=(outcome_col, "count"))
    )
    c_agg = agg[agg["is_treatment"] == 0]
    t_agg = agg[agg["is_treatment"] == 1]

    c_sum, c_cnt = c_agg["sum_y"].to_numpy(), c_agg["cnt"].to_numpy()
    t_sum, t_cnt = t_agg["sum_y"].to_numpy(), t_agg["cnt"].to_numpy()
    nc, nt = len(c_sum), len(t_sum)

    boot_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ic = rng.integers(0, nc, size=nc)
        it = rng.integers(0, nt, size=nt)
        mc = c_sum[ic].sum() / c_cnt[ic].sum()
        mt = t_sum[it].sum() / t_cnt[it].sum()
        boot_diffs[b] = mt - mc

    return float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))


def check_srm(ab_df: pd.DataFrame) -> dict[str, object]:
    """Check Sample Ratio Mismatch overall (appointment & client level) and per outlet."""
    n_ctrl = int((ab_df["experiment_arm"] == "Control").sum())
    n_trt = int((ab_df["experiment_arm"] == "Treatment").sum())
    n_tot = n_ctrl + n_trt
    chi2_appt, p_appt = stats.chisquare([n_ctrl, n_trt], f_exp=[n_tot / 2.0, n_tot / 2.0])

    # Randomization-unit (client) level SRM check
    unit_arms = ab_df.drop_duplicates("randomization_unit_id")
    u_ctrl = int((unit_arms["experiment_arm"] == "Control").sum())
    u_trt = int((unit_arms["experiment_arm"] == "Treatment").sum())
    u_tot = u_ctrl + u_trt
    chi2_unit, p_unit = stats.chisquare([u_ctrl, u_trt], f_exp=[u_tot / 2.0, u_tot / 2.0])

    # Per-outlet SRM check
    outlet_rows = []
    for oid, grp in ab_df.groupby("outlet_id"):
        oc = int((grp["experiment_arm"] == "Control").sum())
        ot = int((grp["experiment_arm"] == "Treatment").sum())
        tot = oc + ot
        c2, pv = stats.chisquare([oc, ot], f_exp=[tot / 2.0, tot / 2.0])
        outlet_rows.append(
            {
                "outlet_id": oid,
                "control_n": oc,
                "treatment_n": ot,
                "treatment_share_pct": round(ot / tot * 100.0, 2),
                "chi2": round(float(c2), 3),
                "p_value": round(float(pv), 4),
                "srm_flag_bonferroni": pv < (0.05 / 22.0),
            }
        )
    outlet_srm = pd.DataFrame(outlet_rows)

    return {
        "appointment_level": {
            "control_n": n_ctrl,
            "treatment_n": n_trt,
            "treatment_share_pct": round(n_trt / n_tot * 100.0, 3),
            "chi2": round(float(chi2_appt), 4),
            "p_value": round(float(p_appt), 4),
            "srm_detected": bool(p_appt < 0.01),
        },
        "client_unit_level": {
            "control_units": u_ctrl,
            "treatment_units": u_trt,
            "treatment_share_pct": round(u_trt / u_tot * 100.0, 3),
            "chi2": round(float(chi2_unit), 4),
            "p_value": round(float(p_unit), 4),
            "srm_detected": bool(p_unit < 0.01),
        },
        "outlet_srm_table": outlet_srm,
        "any_outlet_srm_flagged": bool(outlet_srm["srm_flag_bonferroni"].any()),
    }


def check_randomization_balance(ab_df: pd.DataFrame) -> dict[str, object]:
    """Evaluate covariate balance via Standardized Mean Differences (SMD) and omnibus test."""
    numeric_covs = [
        ("pre_noshow_covariate", "Pre-Period No-Show Rate"),
        ("pre_rev_covariate", "Pre-Period Avg Revenue (INR)"),
        ("pre_booked_visits_filled", "Pre-Period Booked Visits"),
        ("lead_time_hours", "Booking Lead Time (hrs)"),
        ("is_weekend", "Weekend Slot Share"),
        ("is_vip_member", "VIP Member Share"),
        ("is_did_treated_region", "Coimbatore Region Share"),
        ("has_pre_client_history", "Returning Client Share"),
    ]
    rows = []
    for col, label in numeric_covs:
        c_vals = ab_df.loc[ab_df["experiment_arm"] == "Control", col].astype(float)
        t_vals = ab_df.loc[ab_df["experiment_arm"] == "Treatment", col].astype(float)
        mc, mt = float(c_vals.mean()), float(t_vals.mean())
        sc, st = float(c_vals.std(ddof=1)), float(t_vals.std(ddof=1))
        pooled_sd = np.sqrt((sc ** 2 + st ** 2) / 2.0)
        smd = (mt - mc) / pooled_sd if pooled_sd > 1e-9 else 0.0
        _, p_val = stats.ttest_ind(t_vals, c_vals, equal_var=False)
        rows.append(
            {
                "covariate": col,
                "label": label,
                "control_mean": round(mc, 4),
                "treatment_mean": round(mt, 4),
                "smd": round(float(smd), 4),
                "abs_smd": round(abs(float(smd)), 4),
                "p_value": round(float(p_val), 4),
                "balanced_lt_0_05": abs(float(smd)) < 0.05,
            }
        )
    bal_df = pd.DataFrame(rows)

    # Categorical balance chi-square tests
    cat_tests = []
    for cat_col in ["outlet_format", "stylist_tier", "booking_channel", "primary_category_clean"]:
        ct = pd.crosstab(ab_df["experiment_arm"], ab_df[cat_col])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        cat_tests.append(
            {
                "feature": cat_col,
                "chi2": round(float(chi2), 3),
                "p_value": round(float(p_val), 4),
                "balanced": bool(p_val > 0.05),
            }
        )

    # Omnibus linear probability model F-test
    omni_mod = smf.ols(
        "is_treatment ~ pre_noshow_covariate + pre_rev_covariate + pre_booked_visits_filled + "
        "lead_time_hours + is_weekend + is_vip_member + is_did_treated_region + C(outlet_format)",
        data=ab_df,
    ).fit()

    return {
        "numeric_balance_table": bal_df,
        "categorical_balance_table": pd.DataFrame(cat_tests),
        "max_abs_smd": round(float(bal_df["abs_smd"].max()), 4),
        "omnibus_f_stat": round(float(omni_mod.fvalue), 4),
        "omnibus_p_value": round(float(omni_mod.f_pvalue), 4),
    }


def run_ab_experiment_analysis(visits: pd.DataFrame) -> dict[str, object]:
    """Execute complete Q4 A/B test evaluation: SRM, Balance, Primary/Guardrail ATEs, HTE."""
    ab_df = visits[visits["experiment_arm"].isin(["Control", "Treatment"])].copy()
    ab_df["is_treatment"] = (ab_df["experiment_arm"] == "Treatment").astype(int)

    srm_res = check_srm(ab_df)
    balance_res = check_randomization_balance(ab_df)

    # Primary & Guardrail metrics
    metrics_spec = [
        ("is_true_noshow", "True No-Show Rate (Primary)", ab_df),
        ("is_early_cancel", "Early / Prior-Notice Cancel Rate (Guardrail)", ab_df),
        ("is_completed", "Appointment Completion Rate (Guardrail)", ab_df),
        ("total_visit_revenue_inr", "Realized Revenue per Scheduled Booking (INR, Guardrail)", ab_df),
        ("total_visit_revenue_inr", "Revenue per Completed Visit (INR, Guardrail)", ab_df[ab_df["is_completed"] == 1]),
        ("has_product_attach", "Retail Product Attach Rate (Completed, Guardrail)", ab_df[ab_df["is_completed"] == 1]),
        ("service_discount_inr", "Discount + Loyalty Credit per Completed Visit (INR)", ab_df[ab_df["is_completed"] == 1]),
    ]

    metric_rows = []
    for col, label, sub_df in metrics_spec:
        res = _clustered_diff_ci(sub_df, col)
        b_low, b_high = _cluster_bootstrap_ci(sub_df, col, n_boot=1000, seed=42)
        res["metric_key"] = col
        res["metric_label"] = label
        res["boot_ci_low_95"] = b_low
        res["boot_ci_high_95"] = b_high
        metric_rows.append(res)
    metrics_table = pd.DataFrame(metric_rows)

    # Heterogeneous Treatment Effects (HTE) on Primary Metric (is_true_noshow) & Scheduled Revenue
    ab_df["vip_label"] = np.where(ab_df["is_vip_member"], "VIP Loyalty Member", "Non-VIP Booked")
    ab_df["day_type"] = np.where(ab_df["is_weekend"] == 1, "Weekend", "Weekday")

    segment_dims = [
        ("outlet_format", "Outlet Format"),
        ("primary_category_clean", "Service Category"),
        ("vip_label", "Client Membership"),
        ("stylist_tier", "Stylist Tier"),
        ("day_type", "Day Type"),
    ]
    hte_rows = []
    for dim_col, dim_label in segment_dims:
        for seg_val, seg_df in ab_df.groupby(dim_col):
            ns_res = _clustered_diff_ci(seg_df, "is_true_noshow")
            rev_res = _clustered_diff_ci(seg_df, "total_visit_revenue_inr")
            hte_rows.append(
                {
                    "dimension": dim_label,
                    "segment": seg_val,
                    "n_bookings": len(seg_df),
                    "noshow_ctrl_pct": round(ns_res["control_mean"] * 100, 2),
                    "noshow_trt_pct": round(ns_res["treatment_mean"] * 100, 2),
                    "noshow_ate_pp": round(ns_res["ate"] * 100, 2),
                    "noshow_ci_low_pp": round(ns_res["ci_low_95"] * 100, 2),
                    "noshow_ci_high_pp": round(ns_res["ci_high_95"] * 100, 2),
                    "noshow_p_value": round(ns_res["p_value_clustered"], 5),
                    "rev_sched_ate_inr": round(rev_res["ate"], 2),
                    "rev_sched_ci_low_inr": round(rev_res["ci_low_95"], 2),
                    "rev_sched_ci_high_inr": round(rev_res["ci_high_95"], 2),
                    "rev_sched_p_value": round(rev_res["p_value_clustered"], 5),
                }
            )
    hte_table = pd.DataFrame(hte_rows)

    return {
        "ab_df": ab_df,
        "srm": srm_res,
        "balance": balance_res,
        "metrics_table": metrics_table,
        "hte_table": hte_table,
    }
