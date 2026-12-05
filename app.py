"""
Interactive Streamlit Workbench for Kovai Aura Salon & Spa
Experimentation & Causal Inference Project.

Run with: `streamlit run app.py`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = ROOT_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="Kovai Aura | Salon Experiment & Causal Lab",
    page_icon="✂️",
    layout="wide",
)

st.title("Kovai Aura Salon & Spa — Experimentation & Causal Inference Workbench")
st.caption("22 Outlets (Coimbatore vs. Madurai/Trichy/Salem) | ~319,600 Operational Rows | A/B Design, DiD & CUPED")

summary_path = REPORTS_DIR / "results_summary.json"
if not summary_path.exists():
    st.error("Pipeline outputs not found. Please run `python -m src.run_all` first.")
    st.stop()

with open(summary_path, "r", encoding="utf-8") as f:
    summary = json.load(f)

tab_exec, tab_audit, tab_power, tab_ab, tab_did, tab_cuped = st.tabs([
    "Executive Decision",
    "Data Quality Audit",
    "Power & Design Simulator",
    "Q4 A/B Test & HTE",
    "Q3 DiD & Parallel Trends",
    "CUPED Variance Reduction",
])

with tab_exec:
    st.subheader("Go / No-Go / Extend Recommendations")
    c1, c2 = st.columns(2)
    with c1:
        st.success("### Q4 WhatsApp Interactive Reminder + ₹100 Credit: **GO (Targeted Rollout)**")
        ab_ns = [m for m in summary["ab_metrics"] if m["metric_key"] == "is_true_noshow"][0]
        ab_rev = [m for m in summary["ab_metrics"] if "Scheduled Booking" in m["metric_label"]][0]
        st.metric("Primary: True No-Show Rate ATE", f"{ab_ns['ate']*100:+.2f} pp", f"95% CI [{ab_ns['ci_low_95']*100:+.2f}, {ab_ns['ci_high_95']*100:+.2f}] pp")
        st.metric("Guardrail: Revenue / Scheduled Booking", f"₹{ab_rev['ate']:+.1f}", f"95% CI [₹{ab_rev['ci_low_95']:+.1f}, ₹{ab_rev['ci_high_95']:+.1f}]")
        st.markdown("- **SRM Check:** Passed (p = {:.3f})\n- **Balance:** Passed (Max |SMD| = {:.4f})\n- **Targeting Rule:** Exclude Bridal & Makeup (already manually confirmed) and test ₹50 credit for VIPs.".format(
            summary["ab_srm"]["appointment_level"]["p_value"],
            summary["ab_balance"]["max_abs_smd"],
        ))

    with c2:
        st.warning("### Q3 Unexperimented Coimbatore Promo: **EXTEND / REDESIGN (Stop Blanket Discounts)**")
        did_rev = [d for d in summary["did_summary"] if "Revenue per Completed Visit" in d["outcome"]][0]
        st.metric("Naive Coimbatore Lift", f"{did_rev['trt_naive_pct']:+.1f}%", f"+₹{did_rev['trt_diff_naive']:+.1f} / visit")
        st.metric("True Causal DiD Lift", f"{did_rev['did_rel_lift_pct']:+.1f}%", f"+₹{did_rev['did_estimate']:+.1f} [₹{did_rev['ci_low_95']:+.1f}, ₹{did_rev['ci_high_95']:+.1f}]")
        st.markdown("- **Seasonal Confounding:** Control cities rose {:.1f}% simultaneously (Aadi/Wedding season).\n- **Parallel Trends:** Joint pre-trend F-test p = {:.3f} (Passed).\n- **Recommendation:** Keep Flagship Bridal/Color combos; discontinue Neighborhood Haircut discounts.".format(
            did_rev["ctrl_seasonality_pct"],
            summary["did_parallel_trends"]["rev_pretrend_joint_p"],
        ))

with tab_audit:
    st.subheader("300k-Row Data Cleaning & Entity Resolution")
    aud = summary["audit"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Operational Rows", f"{aud['total_appointments'] + aud['total_service_lines'] + aud['total_product_sales']:,}")
    k2.metric("Rescued Buried No-Shows", f"{aud['reclassified_buried_noshow_count']:,}", f"Raw {aud['raw_booked_noshow_rate_pct']}% -> Clean {aud['cleaned_booked_noshow_rate_pct']}%")
    k3.metric("Service Names Standardized", f"{aud['unique_raw_service_names']} -> {aud['canonical_services_count']}", "100% Mapped")
    k4.metric("Walk-Ins Isolated (No Client ID)", f"{aud['walkin_appointments']:,}", f"{aud['walkin_pct']}% of traffic")
    st.image(str(FIGURES_DIR / "fig1_data_quality_audit.png"), use_container_width=True)

with tab_power:
    st.subheader("Interactive A/B Test Power & CUPED Duration Simulator")
    col_in, col_out = st.columns([1, 2])
    with col_in:
        p0 = st.slider("Baseline No-Show Rate (%)", 8.0, 25.0, float(summary["power_design"]["baseline_noshow_rate"] * 100), 0.2) / 100.0
        mde_pp = st.slider("Target MDE (Percentage Points)", 1.0, 4.0, 2.0, 0.25) / 100.0
        pwr = st.selectbox("Statistical Power", [0.80, 0.85, 0.90], index=0)
        icc = st.slider("Client Cluster ICC (rho)", 0.0, 0.6, 0.35, 0.05)
        cuped_vr = st.slider("Expected CUPED Variance Reduction (%)", 0, 50, 15, 5) / 100.0
    with col_out:
        z_a = stats.norm.ppf(0.975)
        z_b = stats.norm.ppf(pwr)
        p1 = p0 - mde_pp
        pbar = (p0 + p1) / 2.0
        n_srs = math.ceil(((z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2) / (mde_pp ** 2))
        m_bar = summary["power_design"]["avg_bookings_per_client_28d"]
        deff = 1.0 + (m_bar - 1.0) * icc
        n_tot_clust = 2 * math.ceil(n_srs * deff)
        n_tot_cuped = math.ceil(n_tot_clust * (1.0 - cuped_vr))
        daily_vel = summary["power_design"]["daily_booked_appointments"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Cluster-Adjusted Bookings", f"{n_tot_clust:,}", f"DEFF = {deff:.3f}")
        m2.metric("Required Days (Unadjusted)", f"{math.ceil(n_tot_clust / daily_vel)} days")
        m3.metric("Required Days (With CUPED)", f"{math.ceil(n_tot_cuped / daily_vel)} days", f"-{math.ceil(n_tot_clust/daily_vel) - math.ceil(n_tot_cuped/daily_vel)} days saved")
    st.image(str(FIGURES_DIR / "fig2_power_mde_curve.png"), use_container_width=True)

with tab_ab:
    st.subheader("Q4 A/B Experiment Diagnostics & Heterogeneous Effects")
    st.image(str(FIGURES_DIR / "fig3_ab_balance_and_effects.png"), use_container_width=True)
    st.markdown("#### Primary & Guardrail Metric Summary")
    st.dataframe(pd.read_csv(TABLES_DIR / "ab_metrics_summary.csv"), use_container_width=True)
    st.markdown("#### Segment-Level Heterogeneous Treatment Effects (HTE)")
    hte_df = pd.read_csv(TABLES_DIR / "ab_hte_segments.csv")
    dim_filter = st.selectbox("Filter HTE Dimension", ["All"] + sorted(hte_df["dimension"].unique().tolist()))
    if dim_filter != "All":
        hte_df = hte_df[hte_df["dimension"] == dim_filter]
    st.dataframe(hte_df, use_container_width=True)

with tab_did:
    st.subheader("Q3 Coimbatore Promo: Difference-in-Differences & Parallel Trends")
    st.image(str(FIGURES_DIR / "fig4_did_parallel_trends_and_event_study.png"), use_container_width=True)
    st.markdown("#### Two-Way Fixed Effects DiD Summary (Outlet-Clustered SEs)")
    st.dataframe(pd.read_csv(TABLES_DIR / "did_summary.csv"), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Leave-One-Control-City-Out Sensitivity")
        st.dataframe(pd.read_csv(TABLES_DIR / "did_loco_sensitivity.csv"), use_container_width=True)
    with c2:
        st.markdown("#### Segment Winners & Losers (DiD Revenue/Visit)")
        st.dataframe(pd.read_csv(TABLES_DIR / "did_segment_hte.csv"), use_container_width=True)
    st.image(str(FIGURES_DIR / "fig5_segment_hte_comparison.png"), use_container_width=True)

with tab_cuped:
    st.subheader("Stretch: CUPED & Lin (2013) Regression Adjustment")
    st.image(str(FIGURES_DIR / "fig6_cuped_variance_reduction.png"), use_container_width=True)
    st.markdown("#### Full A/B Cohort (Including Cold-Start Bookings)")
    st.dataframe(pd.read_csv(TABLES_DIR / "cuped_summary.csv"), use_container_width=True)
    st.markdown("#### Returning Clients Subset (True Pre-Experiment History Available)")
    st.dataframe(pd.read_csv(TABLES_DIR / "cuped_returning_subset.csv"), use_container_width=True)
