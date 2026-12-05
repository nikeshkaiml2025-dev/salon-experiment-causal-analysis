"""Automated tests for Kovai Aura Salon & Spa experimentation & causal pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import pytest

from src.data_cleaning import normalize_raw_service_name
from src.experiment_design import two_proportion_sample_size, continuous_metric_sample_size


ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"


def test_normalize_raw_service_name():
    assert normalize_raw_service_name("  Classic Haircut [CBE-01] ") == "classic haircut"
    assert normalize_raw_service_name("Luxury Spa Mani + Gel (MALL)") == "luxury spa mani & gel"


def test_power_sample_size_monotonicity():
    n_small_mde = two_proportion_sample_size(p0=0.15, mde_abs=-0.015, power=0.80)
    n_large_mde = two_proportion_sample_size(p0=0.15, mde_abs=-0.030, power=0.80)
    assert n_small_mde > n_large_mde > 0

    n_90 = two_proportion_sample_size(p0=0.15, mde_abs=-0.020, power=0.90)
    n_80 = two_proportion_sample_size(p0=0.15, mde_abs=-0.020, power=0.80)
    assert n_90 > n_80

    n_cont = continuous_metric_sample_size(baseline_sd=1400.0, mde_abs=60.0)
    assert n_cont > 1000


def test_pipeline_outputs_exist_and_valid():
    summary_path = REPORTS_DIR / "results_summary.json"
    if not summary_path.exists():
        pytest.skip("Run `python -m src.run_all` before running integration checks.")

    with open(summary_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    # 1. Data quality audit checks
    audit = res["audit"]
    assert audit["service_mapping_coverage_pct"] == 100.0
    assert audit["reclassified_buried_noshow_count"] > 5000
    assert audit["walkins_missing_client_id_pct"] == 100.0
    assert audit["total_appointments"] + audit["total_service_lines"] + audit["total_product_sales"] >= 280000

    # 2. A/B SRM & Randomization Balance checks
    assert res["ab_srm"]["appointment_level"]["srm_detected"] is False
    assert res["ab_srm"]["client_unit_level"]["srm_detected"] is False
    assert res["ab_balance"]["max_abs_smd"] < 0.05
    assert res["ab_balance"]["omnibus_p_value"] > 0.05

    # 3. DiD Parallel Trends check
    assert res["did_parallel_trends"]["rev_parallel_trends_pass"] is True
    assert res["did_parallel_trends"]["placebo_apr1_p_value"] > 0.05

    # 4. CUPED variance reduction check
    for row in res["cuped"]:
        assert row["cuped_var_red_pct"] >= 0.0
        assert row["lin_var_red_pct"] >= row["cuped_var_red_pct"]
        assert row["lin_days_saved"] > 0.0

    # 5. All 6 figures exist
    for idx, fname in enumerate([
        "fig1_data_quality_audit.png",
        "fig2_power_mde_curve.png",
        "fig3_ab_balance_and_effects.png",
        "fig4_did_parallel_trends_and_event_study.png",
        "fig5_segment_hte_comparison.png",
        "fig6_cuped_variance_reduction.png",
    ], start=1):
        assert (REPORTS_DIR / "figures" / fname).exists(), f"Missing figure {idx}: {fname}"
