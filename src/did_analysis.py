"""
Difference-in-Differences (DiD) & Parallel Trends analysis for Q3 2026 Coimbatore Launch.

Evaluates the unexperimented Q3 launch (`Peak-Hour Combo & WhatsApp Promo` in 12
Coimbatore outlets vs 10 comparable control-region outlets in Madurai, Trichy, Salem)
using Two-Way Fixed Effects (TWFE) with outlet-clustered SEs, dynamic event-study
parallel-trends verification, in-time placebo tests, leave-one-city-out sensitivity,
and segment-level heterogeneous effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _fit_twfe_did(df: pd.DataFrame, outcome_col: str) -> dict[str, object]:
    """Fit Two-Way Fixed Effects DiD model with outlet-clustered standard errors."""
    work = df[[outcome_col, "is_did_treated_region", "is_post_q3", "did_interaction", "outlet_id", "year_month"]].dropna().copy()
    formula = f"{outcome_col} ~ did_interaction + C(outlet_id) + C(year_month)"
    mod = smf.ols(formula, data=work).fit(
        cov_type="cluster",
        cov_kwds={"groups": work["outlet_id"]},
    )
    est = float(mod.params["did_interaction"])
    se = float(mod.bse["did_interaction"])
    pval = float(mod.pvalues["did_interaction"])
    ci_low, ci_high = est - 1.96 * se, est + 1.96 * se

    # Compute 2x2 cell means
    means = work.groupby(["is_did_treated_region", "is_post_q3"])[outcome_col].mean()
    ctrl_pre = float(means.loc[(0, 0)])
    ctrl_post = float(means.loc[(0, 1)])
    trt_pre = float(means.loc[(1, 0)])
    trt_post = float(means.loc[(1, 1)])

    return {
        "n_obs": int(len(work)),
        "ctrl_pre": ctrl_pre,
        "ctrl_post": ctrl_post,
        "ctrl_diff": ctrl_post - ctrl_pre,
        "trt_pre": trt_pre,
        "trt_post": trt_post,
        "trt_diff_naive": trt_post - trt_pre,
        "trt_naive_pct": (trt_post - trt_pre) / trt_pre * 100.0 if abs(trt_pre) > 1e-9 else 0.0,
        "ctrl_seasonality_pct": (ctrl_post - ctrl_pre) / ctrl_pre * 100.0 if abs(ctrl_pre) > 1e-9 else 0.0,
        "did_estimate": est,
        "did_se_clustered": se,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_value": pval,
        "did_rel_lift_pct": est / trt_pre * 100.0 if abs(trt_pre) > 1e-9 else 0.0,
    }


def run_event_study(df: pd.DataFrame, outcome_col: str = "total_visit_revenue_inr") -> dict[str, object]:
    """
    Estimate monthly event-study coefficients relative to June 2026 (month=6),
    and run a joint Wald F-test on all pre-treatment leads (Jan-May).
    """
    work = df[[outcome_col, "is_did_treated_region", "outlet_id", "month"]].dropna().copy()
    months = sorted(work["month"].unique())  # 1..9
    ref_month = 6
    lead_lag_terms = []
    for m in months:
        if m == ref_month:
            continue
        col = f"treat_m{m}"
        work[col] = ((work["is_did_treated_region"] == 1) & (work["month"] == m)).astype(int)
        lead_lag_terms.append(col)

    formula = f"{outcome_col} ~ " + " + ".join(lead_lag_terms) + " + C(outlet_id) + C(month)"
    mod = smf.ols(formula, data=work).fit(
        cov_type="cluster",
        cov_kwds={"groups": work["outlet_id"]},
    )

    rows = []
    for m in months:
        if m == ref_month:
            rows.append(
                {
                    "month": m,
                    "month_label": pd.Timestamp(2026, m, 1).strftime("%b %Y"),
                    "period": "Pre (Ref)",
                    "coef": 0.0,
                    "se": 0.0,
                    "ci_low_95": 0.0,
                    "ci_high_95": 0.0,
                    "p_value": np.nan,
                }
            )
        else:
            col = f"treat_m{m}"
            coef = float(mod.params[col])
            se = float(mod.bse[col])
            rows.append(
                {
                    "month": m,
                    "month_label": pd.Timestamp(2026, m, 1).strftime("%b %Y"),
                    "period": "Pre" if m < 7 else "Post (Q3)",
                    "coef": coef,
                    "se": se,
                    "ci_low_95": coef - 1.96 * se,
                    "ci_high_95": coef + 1.96 * se,
                    "p_value": float(mod.pvalues[col]),
                }
            )

    # Joint Wald F-test on pre-period leads (months 1..5 = 0)
    pre_terms = [f"treat_m{m} = 0" for m in months if m < ref_month]
    wald_res = mod.wald_test(" , ".join(pre_terms), scalar=True)
    return {
        "event_study_table": pd.DataFrame(rows),
        "pretrend_joint_f_stat": round(float(wald_res.statistic), 4),
        "pretrend_joint_p_value": round(float(wald_res.pvalue), 4),
        "parallel_trends_pass": bool(float(wald_res.pvalue) > 0.05),
    }


def run_did_analysis(visits: pd.DataFrame) -> dict[str, object]:
    """Run full Q3 Difference-in-Differences evaluation, checks, and segmentation."""
    did_df = visits[visits["did_period"].isin(["Pre_Q1_Q2", "Post_Q3"])].copy()
    did_df["is_post_q3"] = (did_df["did_period"] == "Post_Q3").astype(int)
    did_df["did_interaction"] = did_df["is_did_treated_region"] * did_df["is_post_q3"]

    comp_df = did_df[did_df["is_completed"] == 1].copy()
    booked_df = did_df[did_df["is_booked"] == 1].copy()
    ret_df = comp_df[comp_df["retained_30d"].notna()].copy()

    # 1. Core outcomes
    rev_res = _fit_twfe_did(comp_df, "total_visit_revenue_inr")
    ns_res = _fit_twfe_did(booked_df, "is_true_noshow")
    ret_res = _fit_twfe_did(ret_df, "retained_30d")
    attach_res = _fit_twfe_did(comp_df, "has_product_attach")

    # Outlet-day total revenue panel (captures volume + ticket combined)
    daily_panel = (
        comp_df.groupby(["outlet_id", "city", "is_did_treated_region", "appointment_date", "year_month", "is_post_q3", "did_interaction"], as_index=False)
        .agg(
            daily_revenue_inr=("total_visit_revenue_inr", "sum"),
            daily_completed_visits=("appointment_id", "count"),
        )
    )
    daily_rev_res = _fit_twfe_did(daily_panel, "daily_revenue_inr")
    daily_vol_res = _fit_twfe_did(daily_panel, "daily_completed_visits")

    summary_rows = []
    for label, r in [
        ("Revenue per Completed Visit (INR)", rev_res),
        ("Daily Outlet Revenue (INR)", daily_rev_res),
        ("Daily Completed Visits per Outlet", daily_vol_res),
        ("True No-Show Rate (Booked)", ns_res),
        ("30-Day Client Retention (Identifiable)", ret_res),
        ("Product Attach Rate (Completed)", attach_res),
    ]:
        r_copy = dict(r)
        r_copy["outcome"] = label
        summary_rows.append(r_copy)
    did_summary_table = pd.DataFrame(summary_rows)

    # 2. Event study & parallel trends test on Revenue per Completed Visit & Daily Outlet Revenue
    es_rev = run_event_study(comp_df, "total_visit_revenue_inr")
    es_noshow = run_event_study(booked_df, "is_true_noshow")

    # 3. In-time Placebo Test (pretend launch on Apr 1, 2026 inside Jan-Jun Pre-Period)
    pre_only = comp_df[comp_df["month"] <= 6].copy()
    pre_only["is_post_q3"] = (pre_only["month"] >= 4).astype(int)
    pre_only["did_interaction"] = pre_only["is_did_treated_region"] * pre_only["is_post_q3"]
    placebo_rev = _fit_twfe_did(pre_only, "total_visit_revenue_inr")

    # 4. Leave-One-Control-City-Out Sensitivity
    loco_rows = []
    for dropped_city in ["Madurai", "Trichy", "Salem"]:
        sub = comp_df[comp_df["city"] != dropped_city].copy()
        r = _fit_twfe_did(sub, "total_visit_revenue_inr")
        loco_rows.append(
            {
                "dropped_control_city": dropped_city,
                "did_estimate_inr": round(r["did_estimate"], 2),
                "ci_low_95": round(r["ci_low_95"], 2),
                "ci_high_95": round(r["ci_high_95"], 2),
                "p_value": round(r["p_value"], 4),
            }
        )
    loco_table = pd.DataFrame(loco_rows)

    # 5. Segment-level DiD Effects on Revenue per Completed Visit
    comp_df["visit_type"] = np.where(comp_df["is_walkin"] == 1, "Walk-In (No Client ID)", "Booked Appointment")
    seg_rows = []
    for dim_col, dim_label in [
        ("outlet_format", "Outlet Format"),
        ("primary_category_clean", "Service Category"),
        ("visit_type", "Visit Type"),
        ("stylist_tier", "Stylist Tier"),
    ]:
        for seg_val, seg_df in comp_df.groupby(dim_col):
            # Ensure both treated and control regions exist in segment
            if seg_df["is_did_treated_region"].nunique() < 2:
                continue
            r = _fit_twfe_did(seg_df, "total_visit_revenue_inr")
            seg_rows.append(
                {
                    "dimension": dim_label,
                    "segment": seg_val,
                    "n_visits": int(len(seg_df)),
                    "trt_naive_diff_inr": round(r["trt_diff_naive"], 2),
                    "ctrl_season_diff_inr": round(r["ctrl_diff"], 2),
                    "did_estimate_inr": round(r["did_estimate"], 2),
                    "ci_low_95": round(r["ci_low_95"], 2),
                    "ci_high_95": round(r["ci_high_95"], 2),
                    "p_value": round(r["p_value"], 4),
                }
            )
    did_seg_table = pd.DataFrame(seg_rows)

    return {
        "did_summary_table": did_summary_table,
        "event_study_rev": es_rev,
        "event_study_noshow": es_noshow,
        "placebo_rev": placebo_rev,
        "loco_sensitivity": loco_table,
        "did_segment_table": did_seg_table,
        "monthly_region_trends": (
            comp_df.groupby(["month", "is_did_treated_region"], as_index=False)
            .agg(
                mean_rev_per_visit=("total_visit_revenue_inr", "mean"),
                completed_visits=("appointment_id", "count"),
            )
        ),
    }
