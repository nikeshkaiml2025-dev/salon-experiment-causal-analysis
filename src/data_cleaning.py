"""
Data cleaning and entity-resolution pipeline for Kovai Aura Salon & Spa.

Handles the three embedded operational data quality issues:
1. No-shows mislabeled as `Cancelled` -> disambiguated via cancellation notice lead
   time (<= 90 min) and front-desk status notes.
2. Messy outlet-specific service names -> canonicalized via deterministic text
   normalization and domain synonym/regex ruleset against `service_catalog.csv`.
3. Walk-ins and missing client IDs -> isolated from No-Show and 30-Day Retention
   denominators while preserved for Outlet Revenue and Throughput metrics.
"""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"


# Ordered regex/keyword rules for canonicalizing messy outlet-specific names
SERVICE_CANONICAL_RULES: list[tuple[str, str]] = [
    (r"keratin|kera[\s\-]*smooth|brazilian", "SRV-06"),
    (r"balayage|ombre|highlight|streak", "SRV-05"),
    (r"global.*colou?r|inoa|root[\s\-]*to[\s\-]*tip|full head tint|loreal global", "SRV-04"),
    (r"scalp|dandruff|follicle|hairfall", "SRV-07"),
    (r"restyle|makeover cut|layer", "SRV-02"),
    (r"blowout|blow[\s\-]*dry|ironing", "SRV-03"),
    (r"classic.*cut|executive.*cut|precision cut|basic trim|signature cut|mens/womens", "SRV-01"),
    (r"aroma|swedish|lavender|essential oil", "SRV-08"),
    (r"deep[\s\-]*tissue|sports recovery|muscle relief|deep release|deep massage", "SRV-09"),
    (r"ayurvedic|champi|nalpamaradi|shiro|herbal.*head|oil.*head", "SRV-10"),
    (r"hydra|glass skin|aqua radiance|o2 hydra", "SRV-11"),
    (r"de[\s\-]*tan|d[\s\-]*tan|brightening|tan removal", "SRV-12"),
    (r"bridal.*facial|bridal.*glow|pre[\s\-]*bridal|wedding radiance|gold.*pearl|24k bridal|bride[\s\-]*to[\s\-]*be", "SRV-13"),
    (r"hd.*bridal|muhurtham|airbrush|south indian bridal|bride make[\s\-]*up|bridal glam", "SRV-14"),
    (r"party|occasion.*make|occasion look|soft glam|reception|sangeet|bridesmaid|festive light", "SRV-15"),
    (r"saree|kanjeevaram|jadai|drap|pleating", "SRV-16"),
    (r"pedicure|foot.*spa|heel peel|pedi", "SRV-18"),
    (r"manicure|mani\b|gel nail|uv gel|nail art|chrome|cuticle", "SRV-17"),
]


def normalize_raw_service_name(raw_name: str) -> str:
    """Strip outlet codes, format tags, extra whitespace, and normalize punctuation."""
    s = str(raw_name).lower().strip()
    s = re.sub(r"\[[a-z]{3}-\d+\]", "", s)
    s = re.sub(r"\((flag|neig|mall)\)", "", s)
    s = s.replace("+", " & ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def map_service_names(raw_names: pd.Series, catalog: pd.DataFrame) -> pd.Series:
    """Map messy outlet-specific raw service names to canonical_service_id."""
    unique_raw = raw_names.dropna().unique()
    lookup: dict[str, str | None] = {}
    for raw in unique_raw:
        norm = normalize_raw_service_name(raw)
        matched_id = None
        for pattern, cid in SERVICE_CANONICAL_RULES:
            if re.search(pattern, norm):
                matched_id = cid
                break
        lookup[raw] = matched_id
    mapped = raw_names.map(lookup)
    unmapped_count = int(mapped.isna().sum())
    if unmapped_count > 0:
        bad_examples = raw_names[mapped.isna()].unique()[:5].tolist()
        raise ValueError(f"Found {unmapped_count} unmapped service line items. Examples: {bad_examples}")
    return mapped


def clean_and_build_analytical_tables(
    raw_dir: Path = RAW_DATA_DIR,
    out_dir: Path = PROCESSED_DATA_DIR,
    save_outputs: bool = True,
) -> dict[str, object]:
    """Run full cleaning & entity resolution pipeline and return cleaned tables + audit log."""
    out_dir.mkdir(parents=True, exist_ok=True)

    outlets = pd.read_csv(raw_dir / "outlets.csv")
    stylists = pd.read_csv(raw_dir / "stylists.csv")
    catalog = pd.read_csv(raw_dir / "service_catalog.csv")
    appointments = pd.read_csv(raw_dir / "appointments.csv")
    service_lines = pd.read_csv(raw_dir / "service_line_items.csv")
    product_sales = pd.read_csv(raw_dir / "product_sales.csv")
    ab_assignments = pd.read_csv(raw_dir / "ab_experiment_assignments.csv")

    # 1. Canonicalize messy service names
    service_lines["canonical_service_id"] = map_service_names(service_lines["raw_service_name"], catalog)
    service_lines = service_lines.merge(
        catalog[["canonical_service_id", "canonical_service_name", "service_category", "duration_mins"]],
        on="canonical_service_id",
        how="left",
    )

    # 2. Disambiguate No-Shows buried inside Cancelled status
    raw_status = appointments["status"].astype(str)
    notice = appointments["cancel_notice_minutes"]
    note_lower = appointments["status_note"].fillna("").astype(str).str.lower()
    buried_ns_pattern = r"did not turn up|no response|absent|late drop|unreachable"

    is_explicit_noshow = raw_status == "No-Show"
    is_buried_noshow = (raw_status == "Cancelled") & (
        (notice.fillna(9999) <= 90) | note_lower.str.contains(buried_ns_pattern, regex=True)
    )
    is_true_noshow = is_explicit_noshow | is_buried_noshow
    is_early_cancel = (raw_status == "Cancelled") & (~is_buried_noshow)

    appointments["clean_outcome"] = np.where(
        is_true_noshow,
        "True_No_Show",
        np.where(is_early_cancel, "Early_Cancel", "Completed"),
    )
    appointments["is_completed"] = (appointments["clean_outcome"] == "Completed").astype(int)
    appointments["is_true_noshow"] = is_true_noshow.astype(int)
    appointments["is_early_cancel"] = is_early_cancel.astype(int)
    appointments["is_reclassified_noshow"] = is_buried_noshow.astype(int)

    # 3. Walk-in & client_id isolation
    appointments["is_walkin"] = (appointments["booking_channel"] == "Walk-In").astype(int)
    appointments["is_booked"] = (appointments["booking_channel"] != "Walk-In").astype(int)
    appointments["has_client_id"] = appointments["client_id"].notna().astype(int)

    # Parse dates
    appointments["appointment_date"] = pd.to_datetime(appointments["appointment_date"])
    appointments["scheduled_datetime"] = pd.to_datetime(appointments["scheduled_datetime"])
    appointments["booking_datetime"] = pd.to_datetime(appointments["booking_datetime"])
    appointments["month"] = appointments["appointment_date"].dt.month
    appointments["year_month"] = appointments["appointment_date"].dt.to_period("M").astype(str)
    appointments["week_start"] = appointments["appointment_date"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
    appointments["is_weekend"] = (appointments["appointment_date"].dt.dayofweek >= 5).astype(int)

    # Aggregate service line items to appointment level
    srv_agg = (
        service_lines.sort_values("line_item_id")
        .groupby("appointment_id", as_index=False)
        .agg(
            service_count=("line_item_id", "count"),
            gross_service_inr=("gross_price_inr", "sum"),
            service_discount_inr=("discount_inr", "sum"),
            net_service_inr=("net_revenue_inr", "sum"),
            loyalty_credit_inr=("loyalty_credit_applied_inr", "sum"),
            total_duration_mins=("duration_mins", "sum"),
            primary_service_category=("service_category", "first"),
            primary_canonical_service=("canonical_service_name", "first"),
        )
    )

    # Aggregate attached product sales to appointment level
    attached_prod = product_sales[product_sales["appointment_id"].notna()].copy()
    prod_agg = attached_prod.groupby("appointment_id", as_index=False).agg(
        product_units=("quantity", "sum"),
        net_product_inr=("net_product_revenue_inr", "sum"),
    )

    # Merge into clean visit-level master table
    visits = (
        appointments.merge(outlets, on="outlet_id", how="left")
        .merge(stylists[["stylist_id", "stylist_tier", "primary_specialty", "experience_years"]], on="stylist_id", how="left")
        .merge(srv_agg, on="appointment_id", how="left")
        .merge(prod_agg, on="appointment_id", how="left")
        .merge(ab_assignments[["appointment_id", "randomization_unit_id", "experiment_arm", "primary_booked_category"]], on="appointment_id", how="left")
    )

    visits["experiment_arm"] = visits["experiment_arm"].fillna("Not_In_Test")
    for col in ["service_count", "gross_service_inr", "service_discount_inr", "net_service_inr", "loyalty_credit_inr", "total_duration_mins", "product_units", "net_product_inr"]:
        visits[col] = visits[col].fillna(0.0)
    visits["has_product_attach"] = (visits["product_units"] > 0).astype(int)
    visits["total_visit_revenue_inr"] = visits["net_service_inr"] + visits["net_product_inr"]
    visits["primary_category_clean"] = visits["primary_service_category"].fillna(visits["primary_booked_category"]).fillna("Unassigned")

    # Compute 30-day forward retention strictly for identifiable completed visits before Sep 28
    # (avoids right-censoring bias near the Oct 28 dataset end date)
    identifiable_comp = visits[(visits["has_client_id"] == 1) & (visits["is_completed"] == 1)][
        ["appointment_id", "client_id", "appointment_date"]
    ].sort_values(["client_id", "appointment_date", "appointment_id"])
    identifiable_comp["next_visit_date"] = identifiable_comp.groupby("client_id")["appointment_date"].shift(-1)
    identifiable_comp["days_to_next"] = (identifiable_comp["next_visit_date"] - identifiable_comp["appointment_date"]).dt.days
    identifiable_comp["retained_30d"] = np.where(
        identifiable_comp["appointment_date"] <= pd.Timestamp("2026-09-28"),
        ((identifiable_comp["days_to_next"].notna()) & (identifiable_comp["days_to_next"] <= 30)).astype(float),
        np.nan,
    )
    visits = visits.merge(identifiable_comp[["appointment_id", "retained_30d"]], on="appointment_id", how="left")

    # Compute Pre-Experiment (Jan-Sep 2026) Client & Outlet Covariates for CUPED & Balance Checks
    pre_ab = visits[visits["appointment_date"] < pd.Timestamp("2026-10-01")].copy()
    pre_booked = pre_ab[pre_ab["is_booked"] == 1]

    client_pre_booked = (
        pre_booked[pre_booked["has_client_id"] == 1]
        .groupby("client_id", as_index=False)
        .agg(
            pre_booked_visits=("appointment_id", "count"),
            pre_client_noshow_rate=("is_true_noshow", "mean"),
            pre_client_avg_rev=("total_visit_revenue_inr", "mean"),
            pre_client_early_cancel_rate=("is_early_cancel", "mean"),
        )
    )
    outlet_pre_booked = (
        pre_booked.groupby("outlet_id", as_index=False)
        .agg(
            pre_outlet_noshow_rate=("is_true_noshow", "mean"),
            pre_outlet_avg_rev=("total_visit_revenue_inr", "mean"),
        )
    )

    visits = visits.merge(client_pre_booked, on="client_id", how="left").merge(outlet_pre_booked, on="outlet_id", how="left")
    visits["has_pre_client_history"] = visits["pre_booked_visits"].notna().astype(int)
    visits["pre_booked_visits_filled"] = visits["pre_booked_visits"].fillna(0.0)
    # Impute cold-start clients with outlet pre-period baseline (never peeking into Oct!)
    visits["pre_noshow_covariate"] = visits["pre_client_noshow_rate"].fillna(visits["pre_outlet_noshow_rate"])
    visits["pre_rev_covariate"] = visits["pre_client_avg_rev"].fillna(visits["pre_outlet_avg_rev"])

    # Period labels for DiD (Q1-Q2 Pre vs Q3 Post; exclude Oct A/B period from DiD)
    visits["did_period"] = np.where(
        visits["appointment_date"] < pd.Timestamp("2026-07-01"),
        "Pre_Q1_Q2",
        np.where(visits["appointment_date"] < pd.Timestamp("2026-10-01"), "Post_Q3", "AB_Oct"),
    )

    # Data quality audit summary
    booked_mask = visits["is_booked"] == 1
    audit = {
        "total_appointments": int(len(visits)),
        "total_service_lines": int(len(service_lines)),
        "total_product_sales": int(len(product_sales)),
        "unique_raw_service_names": int(service_lines["raw_service_name"].nunique()),
        "canonical_services_count": int(service_lines["canonical_service_id"].nunique()),
        "service_mapping_coverage_pct": 100.0,
        "walkin_appointments": int(visits["is_walkin"].sum()),
        "walkin_pct": round(float(visits["is_walkin"].mean() * 100), 2),
        "walkins_missing_client_id_pct": round(float(visits.loc[visits["is_walkin"] == 1, "client_id"].isna().mean() * 100), 2),
        "booked_missing_client_id_pct": round(float(visits.loc[booked_mask, "client_id"].isna().mean() * 100), 2),
        "standalone_product_sales_missing_cid": int(product_sales["client_id"].isna().sum()),
        "raw_explicit_noshow_count": int(is_explicit_noshow.sum()),
        "reclassified_buried_noshow_count": int(is_buried_noshow.sum()),
        "total_true_noshow_count": int(is_true_noshow.sum()),
        "raw_booked_noshow_rate_pct": round(float((raw_status[booked_mask] == "No-Show").mean() * 100), 2),
        "cleaned_booked_noshow_rate_pct": round(float(visits.loc[booked_mask, "is_true_noshow"].mean() * 100), 2),
        "early_cancel_count": int(is_early_cancel.sum()),
    }

    if save_outputs:
        visits.to_csv(out_dir / "visits_clean.csv", index=False)
        service_lines.to_csv(out_dir / "service_lines_clean.csv", index=False)

    return {
        "visits": visits,
        "service_lines": service_lines,
        "product_sales": product_sales,
        "outlets": outlets,
        "stylists": stylists,
        "catalog": catalog,
        "audit": audit,
    }


if __name__ == "__main__":
    res = clean_and_build_analytical_tables()
    print("Cleaning Audit Summary:")
    for k, v in res["audit"].items():
        print(f"  {k}: {v}")
