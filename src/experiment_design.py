"""
Experiment design and power analysis for Kovai Aura Salon & Spa Q4 A/B Test.

Computes sample size, minimum detectable effect (MDE) curves, client-level cluster
design effect (DEFF) adjustments, and required test duration in days/weekly cycles.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats


def two_proportion_sample_size(
    p0: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> int:
    """
    Calculate per-arm sample size for a two-sided two-proportion z-test.
    `mde_abs` is the absolute change (e.g. -0.020 for a 2.0 pp reduction).
    """
    p1 = p0 + mde_abs
    if not (0 < p1 < 1):
        raise ValueError("Target proportion p0 + mde_abs must lie in (0, 1).")
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    p_bar = (p0 + ratio * p1) / (1.0 + ratio)
    num = (
        z_alpha * math.sqrt((1.0 + 1.0 / ratio) * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p0 * (1.0 - p0) + (p1 * (1.0 - p1)) / ratio)
    ) ** 2
    n_control = math.ceil(num / (mde_abs ** 2))
    return n_control


def continuous_metric_sample_size(
    baseline_sd: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Per-arm sample size for a two-sided two-sample t-test on a continuous KPI."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    n_arm = math.ceil(2.0 * ((z_alpha + z_beta) ** 2) * (baseline_sd ** 2) / (mde_abs ** 2))
    return n_arm


def compute_power_design_plan(visits: pd.DataFrame) -> dict[str, object]:
    """
    Estimate baseline parameters strictly from Pre-Oct (Q1-Q3) booked data
    and produce full power/duration tables for the Q4 A/B test design.
    """
    pre_booked = visits[(visits["appointment_date"] < pd.Timestamp("2026-10-01")) & (visits["is_booked"] == 1)]
    # Use recent 60 days (Aug-Sep) for baseline booking velocity & variance
    recent = pre_booked[pre_booked["appointment_date"] >= pd.Timestamp("2026-08-01")]

    p0_noshow = float(recent["is_true_noshow"].mean())
    rev_sched_mean = float(recent["total_visit_revenue_inr"].mean())
    rev_sched_sd = float(recent["total_visit_revenue_inr"].std(ddof=1))
    rev_comp_mean = float(recent.loc[recent["is_completed"] == 1, "total_visit_revenue_inr"].mean())
    early_cancel_rate = float(recent["is_early_cancel"].mean())

    # Daily booked appointment rate across 22 outlets
    daily_booked = float(recent.groupby("appointment_date")["appointment_id"].count().mean())

    # Client-level clustering metrics (average bookings per client in a 28-day window & ICC)
    m_bar = float(
        recent[recent["has_client_id"] == 1]
        .groupby([recent["appointment_date"].dt.to_period("M"), "client_id"])["appointment_id"]
        .count()
        .mean()
    )
    # Conservative intra-client correlation (ICC) for repeat booking no-shows
    icc_rho = 0.35
    deff = 1.0 + (m_bar - 1.0) * icc_rho

    # Primary Design Target: MDE = -2.0 pp (e.g. 16.2% -> 14.2%), alpha=0.05, power=0.80
    n_arm_srs_80 = two_proportion_sample_size(p0_noshow, -0.020, alpha=0.05, power=0.80)
    n_arm_clust_80 = math.ceil(n_arm_srs_80 * deff)
    n_total_80 = 2 * n_arm_clust_80
    days_80 = math.ceil(n_total_80 / daily_booked)

    # Sensitivity grid across MDEs & Power levels
    mde_grid = []
    for mde_pp in [-1.0, -1.5, -2.0, -2.5, -3.0, -3.5]:
        for pwr in [0.80, 0.90]:
            n_srs = two_proportion_sample_size(p0_noshow, mde_pp / 100.0, alpha=0.05, power=pwr)
            n_adj = math.ceil(n_srs * deff)
            tot = 2 * n_adj
            days_req = math.ceil(tot / daily_booked)
            mde_grid.append(
                {
                    "mde_pp": mde_pp,
                    "power": pwr,
                    "n_per_arm_srs": n_srs,
                    "n_per_arm_clustered": n_adj,
                    "total_bookings_required": tot,
                    "estimated_days": days_req,
                    "recommended_weeks": max(2, math.ceil(days_req / 7)),
                }
            )

    # Secondary Continuous Metric: Revenue per Scheduled Appointment (MDE = +₹55)
    n_arm_rev_80 = continuous_metric_sample_size(rev_sched_sd, 55.0, alpha=0.05, power=0.80)
    n_arm_rev_clust = math.ceil(n_arm_rev_80 * deff)
    days_rev_80 = math.ceil((2 * n_arm_rev_clust) / daily_booked)

    # Subgroup / HTE safety buffer: run 28 days (4 full weekly cycles, ~9,000+ bookings)
    recommended_days = 28
    expected_28d_bookings = round(daily_booked * recommended_days)

    return {
        "baseline_noshow_rate": round(p0_noshow, 4),
        "baseline_early_cancel_rate": round(early_cancel_rate, 4),
        "baseline_rev_per_scheduled_inr": round(rev_sched_mean, 2),
        "baseline_rev_per_scheduled_sd_inr": round(rev_sched_sd, 2),
        "baseline_rev_per_completed_inr": round(rev_comp_mean, 2),
        "daily_booked_appointments": round(daily_booked, 1),
        "avg_bookings_per_client_28d": round(m_bar, 3),
        "assumed_icc": icc_rho,
        "cluster_design_effect": round(deff, 3),
        "primary_design": {
            "alpha": 0.05,
            "power": 0.80,
            "mde_abs_pp": -2.0,
            "n_per_arm_srs": n_arm_srs_80,
            "n_per_arm_clustered": n_arm_clust_80,
            "total_required_bookings": n_total_80,
            "min_days_for_primary": days_80,
            "recommended_duration_days": recommended_days,
            "expected_28d_bookings": expected_28d_bookings,
        },
        "secondary_rev_design": {
            "mde_inr": 55.0,
            "n_per_arm_clustered": n_arm_rev_clust,
            "total_required_bookings": 2 * n_arm_rev_clust,
            "min_days_for_rev": days_rev_80,
        },
        "mde_sensitivity_table": pd.DataFrame(mde_grid),
    }
