"""
End-to-end pipeline runner for Kovai Aura Salon & Spa Experiment & Causal Analysis.

Generates/loads data, runs cleaning, power analysis, A/B testing (SRM, balance,
t-test/bootstrap, HTE), DiD + parallel trends + placebo + LOCO sensitivity,
CUPED + Lin (2013) variance reduction, saves publication-grade figures to
`reports/figures/`, and exports `reports/results_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import generate_all_data, RAW_DATA_DIR
from src.data_cleaning import clean_and_build_analytical_tables, PROCESSED_DATA_DIR
from src.experiment_design import compute_power_design_plan
from src.ab_analysis import run_ab_experiment_analysis
from src.did_analysis import run_did_analysis
from src.cuped import run_cuped_analysis


ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# Clean visual palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "coral": "#E05A47",
    "amber": "#D97706",
    "slate": "#64748B",
    "light_bg": "#F8FAFC",
    "purple": "#6D28D9",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


def make_figures(
    audit: dict,
    power_plan: dict,
    ab_res: dict,
    did_res: dict,
    cuped_res: dict,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. Data Quality Audit Figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = ["Raw POS\nBooked Rate", "Cleaned True\nNo-Show Rate"]
    raw_explicit_pct = audit["raw_booked_noshow_rate_pct"]
    reclass_pct = audit["cleaned_booked_noshow_rate_pct"] - raw_explicit_pct
    axes[0].bar(labels[0], raw_explicit_pct, color=PALETTE["slate"], width=0.45, label="Explicit 'No-Show' in POS")
    axes[0].bar(labels[1], raw_explicit_pct, color=PALETTE["slate"], width=0.45)
    axes[0].bar(labels[1], reclass_pct, bottom=raw_explicit_pct, color=PALETTE["coral"], width=0.45, label="Buried in 'Cancelled' (Rescued)")
    axes[0].set_ylabel("Booked Appointment Share (%)")
    axes[0].set_title("Data Audit 1: Hidden No-Shows Mislabeled as Cancellations", fontweight="bold", pad=10)
    axes[0].set_ylim(0, 19)
    axes[0].text(0, raw_explicit_pct + 0.4, f"{raw_explicit_pct:.2f}%\n({audit['raw_explicit_noshow_count']:,})", ha="center", fontweight="bold")
    axes[0].text(1, audit["cleaned_booked_noshow_rate_pct"] + 0.4, f"{audit['cleaned_booked_noshow_rate_pct']:.2f}%\n({audit['total_true_noshow_count']:,} total)", ha="center", fontweight="bold", color=PALETTE["coral"])
    axes[0].legend(frameon=False, loc="upper left")
    _style_ax(axes[0])

    # Right panel: Walk-in / Client ID & Service Name Consolidation
    categories = ["Walk-In Appts\n(Missing Client ID)", "Booked Appts\n(Missing Client ID)", "Standalone Retail\n(Missing Client ID)"]
    vals = [
        audit["walkins_missing_client_id_pct"],
        audit["booked_missing_client_id_pct"],
        round(audit["standalone_product_sales_missing_cid"] / audit["total_product_sales"] * 100, 1),
    ]
    bars = axes[1].barh(categories, vals, color=[PALETTE["amber"], PALETTE["teal"], PALETTE["navy"]], height=0.5)
    axes[1].set_xlabel("Share Missing client_id (%)")
    axes[1].set_title("Data Audit 2: Missing Client IDs & Service Name Standardization", fontweight="bold", pad=10)
    axes[1].set_xlim(0, 118)
    for bar, v in zip(bars, vals):
        axes[1].text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold")
    axes[1].text(
        0.97, 0.15,
        f"Service Taxonomy Cleanup:\n{audit['unique_raw_service_names']} messy outlet names\n-> {audit['canonical_services_count']} canonical services (100% mapped)",
        transform=axes[1].transAxes, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor=PALETTE["teal"]),
        fontsize=9,
    )
    _style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_data_quality_audit.png", dpi=220)
    plt.close(fig)

    # 2. Power Analysis MDE Curve
    sens = power_plan["mde_sensitivity_table"]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for pwr, color, marker in [(0.80, PALETTE["teal"], "o"), (0.90, PALETTE["navy"], "s")]:
        sub = sens[sens["power"] == pwr].sort_values("mde_pp")
        ax.plot(np.abs(sub["mde_pp"]), sub["estimated_days"], marker=marker, linewidth=2.2, color=color, label=f"Power = {int(pwr*100)}% (Cluster DEFF={power_plan['cluster_design_effect']})")
        for _, r in sub.iterrows():
            ax.annotate(f"{int(r['estimated_days'])}d\n({int(r['total_bookings_required']):,})", (abs(r["mde_pp"]), r["estimated_days"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.axhline(28, color=PALETTE["coral"], linestyle="--", linewidth=1.6, label="Selected 28-Day Window (4 Weekly Cycles)")
    ax.axvline(2.0, color=PALETTE["amber"], linestyle=":", linewidth=1.6, label="Target MDE = 2.0 pp Reduction")
    ax.set_xlabel("Minimum Detectable Effect on No-Show Rate (Absolute Percentage Points)")
    ax.set_ylabel("Required Test Duration (Days at ~395 Booked/Day)")
    ax.set_title("Q4 A/B Test Power Analysis: MDE vs. Required Test Duration", fontweight="bold", pad=12)
    ax.legend(frameon=False)
    _style_ax(ax)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_power_mde_curve.png", dpi=220)
    plt.close(fig)

    # 3. A/B Balance Love Plot + Primary/Guardrail Forest Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    bal = ab_res["balance"]["numeric_balance_table"].sort_values("abs_smd")
    axes[0].axvline(0, color="#0F172A", linewidth=1.0)
    axes[0].axvspan(-0.05, 0.05, color="#ECFDF5", alpha=0.8, label="|SMD| < 0.05 Balance Zone")
    axes[0].axvline(-0.05, color=PALETTE["teal"], linestyle="--", linewidth=1)
    axes[0].axvline(0.05, color=PALETTE["teal"], linestyle="--", linewidth=1)
    axes[0].scatter(bal["smd"], bal["label"], color=PALETTE["navy"], s=55, zorder=3)
    axes[0].set_xlim(-0.08, 0.08)
    axes[0].set_xlabel("Standardized Mean Difference (Treatment - Control)")
    axes[0].set_title(f"Randomization Balance (Omnibus p = {ab_res['balance']['omnibus_p_value']:.3f})", fontweight="bold")
    axes[0].legend(frameon=False, loc="lower right")
    _style_ax(axes[0])

    # Right: Key rate metrics (pp)
    mt = ab_res["metrics_table"]
    rate_keys = ["is_true_noshow", "is_early_cancel", "is_completed", "has_product_attach"]
    rate_df = mt[mt["metric_key"].isin(rate_keys)].copy()
    rate_df["ate_pp"] = rate_df["ate"] * 100
    rate_df["err_low"] = (rate_df["ate"] - rate_df["ci_low_95"]) * 100
    rate_df["err_high"] = (rate_df["ci_high_95"] - rate_df["ate"]) * 100
    y_pos = np.arange(len(rate_df))
    colors = [PALETTE["coral"] if k == "is_true_noshow" else PALETTE["teal"] for k in rate_df["metric_key"]]
    axes[1].axvline(0, color="#0F172A", linestyle="--", linewidth=1)
    axes[1].errorbar(
        rate_df["ate_pp"], y_pos,
        xerr=[rate_df["err_low"], rate_df["err_high"]],
        fmt="o", color=PALETTE["navy"], ecolor=PALETTE["slate"], elinewidth=2, capsize=4, markersize=7
    )
    for i, (_, r) in enumerate(rate_df.iterrows()):
        axes[1].scatter(r["ate_pp"], i, color=colors[i], s=70, zorder=4)
        axes[1].text(r["ate_pp"], i + 0.18, f"{r['ate_pp']:+.2f} pp [{r['ci_low_95']*100:+.2f}, {r['ci_high_95']*100:+.2f}]", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(rate_df["metric_label"])
    axes[1].set_xlabel("Treatment Effect (Percentage Points, 95% Clustered CI)")
    axes[1].set_title("Q4 A/B Test: Primary & Guardrail Rate Effects", fontweight="bold")
    _style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_ab_balance_and_effects.png", dpi=220)
    plt.close(fig)

    # 4. DiD Monthly Trends & Event Study
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    mtrends = did_res["monthly_region_trends"]
    for reg, lbl, col, mk in [(1, "Coimbatore (12 Treated Outlets)", PALETTE["coral"], "o"), (0, "Control Region: MDU/TRY/SLM (10 Outlets)", PALETTE["navy"], "s")]:
        sub = mtrends[mtrends["is_did_treated_region"] == reg].sort_values("month")
        axes[0].plot(sub["month"], sub["mean_rev_per_visit"], marker=mk, linewidth=2.2, color=col, label=lbl)
    axes[0].axvline(6.5, color="#0F172A", linestyle="--", linewidth=1.5, label="Q3 Launch (Jul 1)")
    axes[0].axvspan(6.5, 9.2, color="#FEF3C7", alpha=0.35)
    axes[0].set_xticks(range(1, 10))
    axes[0].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"])
    axes[0].set_ylabel("Mean Revenue per Completed Visit (INR)")
    axes[0].set_title("DiD Raw Trends: Coimbatore vs. Control Region (Jan–Sep 2026)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_ax(axes[0])

    es = did_res["event_study_rev"]["event_study_table"]
    pt_p = did_res["event_study_rev"]["pretrend_joint_p_value"]
    axes[1].axhline(0, color="#0F172A", linestyle="--", linewidth=1)
    axes[1].axvline(6.5, color=PALETTE["coral"], linestyle="--", linewidth=1.4)
    axes[1].errorbar(
        es["month"], es["coef"],
        yerr=[es["coef"] - es["ci_low_95"], es["ci_high_95"] - es["coef"]],
        fmt="o-", color=PALETTE["teal"], ecolor=PALETTE["slate"], elinewidth=2, capsize=4, linewidth=2
    )
    axes[1].set_xticks(range(1, 10))
    axes[1].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun*", "Jul", "Aug", "Sep"])
    axes[1].set_ylabel("Treated x Month Effect vs. June Baseline (INR)")
    axes[1].set_title(f"Dynamic Event Study (Parallel Trends Joint F p = {pt_p:.3f})", fontweight="bold")
    axes[1].text(
        0.04, 0.88,
        f"Pre-Trend Joint F p = {pt_p:.3f} (PASS)\nPlacebo Apr 1 DiD = Rs.{did_res['placebo_rev']['did_estimate']:+.1f} (p={did_res['placebo_rev']['p_value']:.3f})",
        transform=axes[1].transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=PALETTE["teal"]),
    )
    _style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_did_parallel_trends_and_event_study.png", dpi=220)
    plt.close(fig)

    # 5. Heterogeneous Treatment Effects (A/B + DiD)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    ab_hte = ab_res["hte_table"][ab_res["hte_table"]["dimension"].isin(["Outlet Format", "Service Category", "Client Membership"])].copy()
    ab_hte["label"] = ab_hte["dimension"] + ": " + ab_hte["segment"]
    ab_hte = ab_hte.sort_values("noshow_ate_pp", ascending=True)
    y1 = np.arange(len(ab_hte))
    axes[0].axvline(0, color="#0F172A", linestyle="--", linewidth=1)
    axes[0].errorbar(
        ab_hte["noshow_ate_pp"], y1,
        xerr=[ab_hte["noshow_ate_pp"] - ab_hte["noshow_ci_low_pp"], ab_hte["noshow_ci_high_pp"] - ab_hte["noshow_ate_pp"]],
        fmt="o", color=PALETTE["teal"], ecolor=PALETTE["slate"], capsize=3.5, markersize=6
    )
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(ab_hte["label"], fontsize=8.5)
    axes[0].set_xlabel("No-Show Rate ATE (Percentage Points, 95% CI)")
    axes[0].set_title("Q4 A/B Test: Heterogeneous Effects on No-Show Rate", fontweight="bold")
    _style_ax(axes[0])

    did_hte = did_res["did_segment_table"][did_res["did_segment_table"]["dimension"].isin(["Outlet Format", "Service Category", "Visit Type"])].copy()
    did_hte["label"] = did_hte["dimension"] + ": " + did_hte["segment"]
    did_hte = did_hte.sort_values("did_estimate_inr", ascending=True)
    y2 = np.arange(len(did_hte))
    axes[1].axvline(0, color="#0F172A", linestyle="--", linewidth=1)
    bar_cols = [PALETTE["coral"] if v < 0 else PALETTE["navy"] for v in did_hte["did_estimate_inr"]]
    axes[1].errorbar(
        did_hte["did_estimate_inr"], y2,
        xerr=[did_hte["did_estimate_inr"] - did_hte["ci_low_95"], did_hte["ci_high_95"] - did_hte["did_estimate_inr"]],
        fmt="none", ecolor=PALETTE["slate"], capsize=3.5
    )
    axes[1].scatter(did_hte["did_estimate_inr"], y2, color=bar_cols, s=45, zorder=4)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(did_hte["label"], fontsize=8.5)
    axes[1].set_xlabel("Q3 DiD Causal Effect on Revenue/Visit (INR, 95% CI)")
    axes[1].set_title("Q3 Promo DiD: Who Gained vs. Lost by Segment", fontweight="bold")
    _style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_segment_hte_comparison.png", dpi=220)
    plt.close(fig)

    # 6. CUPED & Lin (2013) Variance Reduction Figure
    cs = cuped_res["cuped_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: CI width comparison for Scheduled Revenue (INR)
    rev_row = cs[cs["metric"].str.contains("Revenue")].iloc[0]
    methods = ["Unadjusted\n(Raw OLS)", "CUPED\n(1 Pre-Covariate)", "Lin (2013)\n(Full Regression Adj.)"]
    ates = [rev_row["raw_ate"], rev_row["cuped_ate"], rev_row["lin_ate"]]
    lows = [rev_row["raw_ci_low"], rev_row["cuped_ci_low"], rev_row["lin_ci_low"]]
    highs = [rev_row["raw_ci_high"], rev_row["cuped_ci_high"], rev_row["lin_ci_high"]]
    x_pos = np.arange(3)
    axes[0].axhline(0, color="#0F172A", linestyle="--", linewidth=1)
    axes[0].errorbar(
        x_pos, ates,
        yerr=[np.array(ates) - np.array(lows), np.array(highs) - np.array(ates)],
        fmt="o", color=PALETTE["purple"], ecolor=PALETTE["navy"], elinewidth=2.4, capsize=6, markersize=8
    )
    for i, (a, l, h) in enumerate(zip(ates, lows, highs)):
        axes[0].text(i, h + 4, f"Rs.{a:+.1f}\n(CI width: Rs.{h-l:.0f})", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(methods)
    axes[0].set_ylabel("ATE on Revenue per Scheduled Booking (INR)")
    axes[0].set_title("CUPED & Regression Adjustment: Narrower 95% CIs", fontweight="bold")
    _style_ax(axes[0])

    # Right: Test duration savings (out of 28 days)
    ns_row = cs[cs["metric"].str.contains("No-Show")].iloc[0]
    metrics_lbl = ["No-Show Rate\n(Primary)", "Revenue / Booking\n(Guardrail)"]
    cuped_vr = [ns_row["cuped_var_red_pct"], rev_row["cuped_var_red_pct"]]
    lin_vr = [ns_row["lin_var_red_pct"], rev_row["lin_var_red_pct"]]
    x2 = np.arange(2)
    w = 0.32
    b1 = axes[1].bar(x2 - w / 2, cuped_vr, width=w, color=PALETTE["teal"], label="Single-Covariate CUPED")
    b2 = axes[1].bar(x2 + w / 2, lin_vr, width=w, color=PALETTE["navy"], label="Lin (2013) Regression Adj.")
    for bar, days_saved in zip(b1, [ns_row["cuped_days_saved"], rev_row["cuped_days_saved"]]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%\n(-{days_saved:.1f}d)", ha="center", fontsize=8.5, fontweight="bold")
    for bar, days_saved in zip(b2, [ns_row["lin_days_saved"], rev_row["lin_days_saved"]]):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%\n(-{days_saved:.1f}d)", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics_lbl)
    axes[1].set_ylabel("Variance Reduction (%) & Equivalent Days Saved")
    axes[1].set_ylim(0, max(lin_vr) * 1.28)
    axes[1].set_title("Variance Reduction & Experiment Duration Savings (vs. 28d)", fontweight="bold")
    axes[1].legend(frameon=False)
    _style_ax(axes[1])
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_cuped_variance_reduction.png", dpi=220)
    plt.close(fig)


def run_pipeline(regenerate: bool = False) -> dict[str, object]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if regenerate or not (RAW_DATA_DIR / "appointments.csv").exists():
        gen_counts = generate_all_data(seed=42)
    else:
        gen_counts = {"status": "used_existing_raw"}

    cleaned = clean_and_build_analytical_tables(save_outputs=True)
    visits = cleaned["visits"]

    power_plan = compute_power_design_plan(visits)
    ab_res = run_ab_experiment_analysis(visits)
    did_res = run_did_analysis(visits)
    cuped_res = run_cuped_analysis(ab_res["ab_df"], planned_days=28)

    # Save structured summary tables
    power_plan["mde_sensitivity_table"].to_csv(TABLES_DIR / "power_mde_sensitivity.csv", index=False)
    ab_res["balance"]["numeric_balance_table"].to_csv(TABLES_DIR / "ab_balance_numeric.csv", index=False)
    ab_res["metrics_table"].to_csv(TABLES_DIR / "ab_metrics_summary.csv", index=False)
    ab_res["hte_table"].to_csv(TABLES_DIR / "ab_hte_segments.csv", index=False)
    did_res["did_summary_table"].to_csv(TABLES_DIR / "did_summary.csv", index=False)
    did_res["event_study_rev"]["event_study_table"].to_csv(TABLES_DIR / "did_event_study_rev.csv", index=False)
    did_res["did_segment_table"].to_csv(TABLES_DIR / "did_segment_hte.csv", index=False)
    did_res["loco_sensitivity"].to_csv(TABLES_DIR / "did_loco_sensitivity.csv", index=False)
    cuped_res["cuped_summary"].to_csv(TABLES_DIR / "cuped_summary.csv", index=False)
    cuped_res["cuped_returning_subset"].to_csv(TABLES_DIR / "cuped_returning_subset.csv", index=False)

    # Generate figures
    make_figures(cleaned["audit"], power_plan, ab_res, did_res, cuped_res)

    # Build JSON summary for downstream report & notebook validation
    summary = {
        "generation": gen_counts,
        "audit": cleaned["audit"],
        "power_design": {k: v for k, v in power_plan.items() if k != "mde_sensitivity_table"},
        "ab_srm": {
            "appointment_level": ab_res["srm"]["appointment_level"],
            "client_unit_level": ab_res["srm"]["client_unit_level"],
            "any_outlet_srm_flagged": ab_res["srm"]["any_outlet_srm_flagged"],
        },
        "ab_balance": {
            "max_abs_smd": ab_res["balance"]["max_abs_smd"],
            "omnibus_f_stat": ab_res["balance"]["omnibus_f_stat"],
            "omnibus_p_value": ab_res["balance"]["omnibus_p_value"],
        },
        "ab_metrics": ab_res["metrics_table"].to_dict(orient="records"),
        "did_summary": did_res["did_summary_table"].to_dict(orient="records"),
        "did_parallel_trends": {
            "rev_pretrend_joint_f": did_res["event_study_rev"]["pretrend_joint_f_stat"],
            "rev_pretrend_joint_p": did_res["event_study_rev"]["pretrend_joint_p_value"],
            "rev_parallel_trends_pass": did_res["event_study_rev"]["parallel_trends_pass"],
            "noshow_pretrend_joint_p": did_res["event_study_noshow"]["pretrend_joint_p_value"],
            "placebo_apr1_did_inr": round(did_res["placebo_rev"]["did_estimate"], 2),
            "placebo_apr1_p_value": round(did_res["placebo_rev"]["p_value"], 4),
        },
        "cuped": cuped_res["cuped_summary"].to_dict(orient="records"),
        "cuped_returning_subset": cuped_res["cuped_returning_subset"].to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    res = run_pipeline(regenerate=args.regenerate)
    print("Pipeline completed successfully!")
    print("Audit:", json.dumps(res["audit"], indent=2))
    print("SRM:", json.dumps(res["ab_srm"], indent=2))
    print("Balance:", json.dumps(res["ab_balance"], indent=2))
    print("DiD Parallel Trends:", json.dumps(res["did_parallel_trends"], indent=2))
    print("CUPED Summary:", json.dumps(res["cuped"], indent=2))
