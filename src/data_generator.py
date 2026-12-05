"""
Synthetic multi-table data generator for Kovai Aura Salon & Spa (22 outlets, ~300,000 rows).

Generates realistic operational, experiment, and quasi-experimental records spanning
Jan 1, 2026 to Oct 28, 2026 across 12 Coimbatore outlets (DiD treated region) and
10 comparable Tamil Nadu control-region outlets (Madurai, Trichy, Salem), plus a
4-week client-clustered A/B test in October 2026.

Intentional real-world data messiness embedded:
1. No-shows buried inside `status == 'Cancelled'` (~72% of true no-shows marked as Cancelled
   with last-minute cancel timestamps or absent-related notes).
2. Outlet-specific messy service names in `service_line_items.csv` (inconsistent prefixes,
   abbreviations, casing, duration tags, and outlet codes).
3. Walk-in appointments (~24% of traffic) and standalone retail counter purchases recorded
   with missing `client_id` (`NaN`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
SAMPLE_DATA_DIR = ROOT_DIR / "data" / "sample"


def build_outlets() -> pd.DataFrame:
    """Create the 22-outlet network across Coimbatore (treated) and Control cities."""
    records = [
        # Coimbatore (12 outlets — DiD Treated Region for Q3 promo rollout)
        ("OUT-CBE-01", "Kovai Aura RS Puram", "Coimbatore", "Coimbatore", "Flagship", 1, 1.28, 0.145),
        ("OUT-CBE-02", "Kovai Aura Race Course", "Coimbatore", "Coimbatore", "Flagship", 1, 1.32, 0.140),
        ("OUT-CBE-03", "Kovai Aura Peelamedu", "Coimbatore", "Coimbatore", "Flagship", 1, 1.18, 0.155),
        ("OUT-CBE-04", "Kovai Aura Gandhipuram", "Coimbatore", "Coimbatore", "Flagship", 1, 1.12, 0.165),
        ("OUT-CBE-05", "Kovai Aura Saibaba Colony", "Coimbatore", "Coimbatore", "Neighborhood", 1, 0.96, 0.160),
        ("OUT-CBE-06", "Kovai Aura Vadavalli", "Coimbatore", "Coimbatore", "Neighborhood", 1, 0.88, 0.158),
        ("OUT-CBE-07", "Kovai Aura Singanallur", "Coimbatore", "Coimbatore", "Neighborhood", 1, 0.90, 0.168),
        ("OUT-CBE-08", "Kovai Aura Saravanampatti", "Coimbatore", "Coimbatore", "Neighborhood", 1, 0.95, 0.170),
        ("OUT-CBE-09", "Kovai Aura Thudiyalur", "Coimbatore", "Coimbatore", "Neighborhood", 1, 0.85, 0.162),
        ("OUT-CBE-10", "Kovai Aura Brookefields Mall", "Coimbatore", "Coimbatore", "Mall/TechPark", 1, 1.22, 0.175),
        ("OUT-CBE-11", "Kovai Aura Fun Republic", "Coimbatore", "Coimbatore", "Mall/TechPark", 1, 1.15, 0.178),
        ("OUT-CBE-12", "Kovai Aura Tidel Park", "Coimbatore", "Coimbatore", "Mall/TechPark", 1, 1.08, 0.180),
        # Control Region: Madurai (4), Trichy (3), Salem (3) — 10 comparable outlets
        ("OUT-MDU-01", "Kovai Aura Anna Nagar MDU", "Madurai", "Control_TN", "Flagship", 0, 1.20, 0.150),
        ("OUT-MDU-02", "Kovai Aura KK Nagar MDU", "Madurai", "Control_TN", "Neighborhood", 0, 0.94, 0.160),
        ("OUT-MDU-03", "Kovai Aura Bypass Road MDU", "Madurai", "Control_TN", "Neighborhood", 0, 0.89, 0.165),
        ("OUT-MDU-04", "Kovai Aura Vishal Mall MDU", "Madurai", "Control_TN", "Mall/TechPark", 0, 1.14, 0.176),
        ("OUT-TRY-01", "Kovai Aura Thillai Nagar TRY", "Trichy", "Control_TN", "Flagship", 0, 1.18, 0.152),
        ("OUT-TRY-02", "Kovai Aura Cantonment TRY", "Trichy", "Control_TN", "Neighborhood", 0, 0.92, 0.162),
        ("OUT-TRY-03", "Kovai Aura Srirangam TRY", "Trichy", "Control_TN", "Neighborhood", 0, 0.86, 0.158),
        ("OUT-SLM-01", "Kovai Aura Fairlands SLM", "Salem", "Control_TN", "Flagship", 0, 1.16, 0.148),
        ("OUT-SLM-02", "Kovai Aura Hasthampatti SLM", "Salem", "Control_TN", "Neighborhood", 0, 0.91, 0.164),
        ("OUT-SLM-03", "Kovai Aura Reliance Mall SLM", "Salem", "Control_TN", "Mall/TechPark", 0, 1.10, 0.174),
    ]
    return pd.DataFrame(
        records,
        columns=[
            "outlet_id",
            "outlet_name",
            "city",
            "region_group",
            "outlet_format",
            "is_did_treated_region",
            "price_index",
            "base_noshow_rate",
        ],
    )


def build_stylists(outlets: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create 8 stylists per outlet (176 stylists total)."""
    first_names = [
        "Arjun", "Kavya", "Praveen", "Divya", "Karthik", "Meenakshi", "Surya", "Nithya",
        "Vignesh", "Ananya", "Harish", "Deepika", "Santhosh", "Priya", "Murali", "Shalini",
        "Raghav", "Keerthana", "Balaji", "Swathi", "Dinesh", "Janani", "Naveen", "Aishwarya",
    ]
    tiers = ["Junior", "Junior", "Junior", "Senior", "Senior", "Senior", "Master", "Master"]
    specialties = [
        "Haircut & Styling", "Hair Color & Treatment", "Skin & Facial",
        "Spa & Massage", "Haircut & Styling", "Bridal & Makeup",
        "Hair Color & Treatment", "Nails & Grooming",
    ]
    rows = []
    idx = 1
    for _, outlet in outlets.iterrows():
        for j in range(8):
            tier = tiers[j]
            tier_mult = {"Junior": 0.92, "Senior": 1.04, "Master": 1.22}[tier]
            noshow_adj = {"Junior": 0.014, "Senior": -0.004, "Master": -0.022}[tier]
            rows.append(
                {
                    "stylist_id": f"STY-{idx:03d}",
                    "outlet_id": outlet["outlet_id"],
                    "stylist_name": f"{first_names[(idx + j) % len(first_names)]} {chr(65 + (idx % 20))}.",
                    "stylist_tier": tier,
                    "primary_specialty": specialties[j],
                    "experience_years": int(
                        rng.integers(1, 3) if tier == "Junior" else rng.integers(3, 7) if tier == "Senior" else rng.integers(7, 15)
                    ),
                    "upsell_multiplier": round(tier_mult + float(rng.normal(0, 0.03)), 3),
                    "stylist_noshow_adj": noshow_adj,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def build_service_catalog() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Create 18 canonical services and realistic outlet-level messy name variants."""
    catalog_rows = [
        ("SRV-01", "Classic Haircut", "Haircut & Styling", 450.0, 35, 0.20),
        ("SRV-02", "Creative Restyle Cut", "Haircut & Styling", 750.0, 50, 0.11),
        ("SRV-03", "Blowout & Styling", "Haircut & Styling", 600.0, 40, 0.09),
        ("SRV-04", "Global Hair Color", "Hair Color & Treatment", 2400.0, 90, 0.06),
        ("SRV-05", "Balayage & Highlights", "Hair Color & Treatment", 3800.0, 120, 0.03),
        ("SRV-06", "Keratin Smoothing", "Hair Color & Treatment", 4200.0, 135, 0.03),
        ("SRV-07", "Scalp Detox Ritual", "Hair Color & Treatment", 1100.0, 45, 0.06),
        ("SRV-08", "Aromatherapy Body Spa", "Spa & Massage", 2100.0, 60, 0.05),
        ("SRV-09", "Deep Tissue Massage", "Spa & Massage", 2400.0, 60, 0.04),
        ("SRV-10", "Ayurvedic Head Spa", "Spa & Massage", 850.0, 35, 0.08),
        ("SRV-11", "Hydra Glow Facial", "Skin & Facial", 1950.0, 60, 0.06),
        ("SRV-12", "De-Tan & Brightening", "Skin & Facial", 950.0, 40, 0.07),
        ("SRV-13", "Bridal Pre-Glow Facial", "Skin & Facial", 2800.0, 75, 0.02),
        ("SRV-14", "HD Bridal Makeup", "Bridal & Makeup", 8500.0, 150, 0.015),
        ("SRV-15", "Party & Occasion Makeup", "Bridal & Makeup", 3200.0, 75, 0.025),
        ("SRV-16", "Saree Draping & Hairdo", "Bridal & Makeup", 1500.0, 45, 0.02),
        ("SRV-17", "Gel Manicure & Nail Art", "Nails & Grooming", 1150.0, 50, 0.02),
        ("SRV-18", "Classic Pedicure & Spa", "Nails & Grooming", 900.0, 45, 0.02),
    ]
    catalog = pd.DataFrame(
        catalog_rows,
        columns=[
            "canonical_service_id",
            "canonical_service_name",
            "service_category",
            "base_price_inr",
            "duration_mins",
            "selection_weight",
        ],
    )
    catalog["selection_weight"] = catalog["selection_weight"] / catalog["selection_weight"].sum()

    # Outlet-specific naming templates so raw names genuinely differ across outlets
    alias_templates = {
        "Classic Haircut": [
            "Classic Haircut", "Executive Hair Cut & Wash", "Precision Cut - Std",
            "Basic Trim & Styling", "Kovai Signature Cut", "Mens/Womens Classic Cut",
        ],
        "Creative Restyle Cut": [
            "Creative Restyle Cut", "Designer Layer Restyle", "Master Stylist Makeover Cut",
            "Trendy Restyle & Finish", "Signature Restyle Haircut", "Advance Restyle Cut",
        ],
        "Blowout & Styling": [
            "Blowout & Styling", "Wash & Blow-Dry Finish", "Volume Blowout",
            "Express Ironing / Blowdry", "Party Blow Dry Styling", "Silk Blowout Finish",
        ],
        "Global Hair Color": [
            "Global Hair Color", "Full Root-to-Tip Colour", "Ammonia-Free Global Color",
            "INOA Global Hair Colour", "Full Head Tint", "Loreal Global Color",
        ],
        "Balayage & Highlights": [
            "Balayage & Highlights", "Fashion Streaks & Balayage", "Sun-Kissed Foil Highlights",
            "Custom Ombre / Balayage", "Dimensional Highlights", "Full Foil Highlights",
        ],
        "Keratin Smoothing": [
            "Keratin Smoothing", "Keratin Smoothening 90m", "Brazilian Kera-Smooth",
            "Anti-Frizz Keratin Ritual", "Keratin Protein Infusion", "Pro Keratin Treatment",
        ],
        "Scalp Detox Ritual": [
            "Scalp Detox Ritual", "Dandruff & Scalp Therapy", "Moroccan Scalp Purify",
            "Deep Follicle Detox", "Anti-Hairfall Scalp Spa", "Revitalizing Scalp Cleanse",
        ],
        "Aromatherapy Body Spa": [
            "Aromatherapy Body Spa", "Swedish Aroma Relax 60m", "Essential Oil Full Spa",
            "Calming Aroma Therapy", "Holistic Body Aroma Spa", "Lavender & Lemongrass Spa",
        ],
        "Deep Tissue Massage": [
            "Deep Tissue Massage", "Sports Recovery Deep Massage", "Muscle Relief Therapy 60m",
            "Intense Deep-Tissue Spa", "Back & Neck Deep Release", "Therapeutic Deep Massage",
        ],
        "Ayurvedic Head Spa": [
            "Ayurvedic Head Spa", "Herbal Oil Champi 35m", "Nalpamaradi Head Massage",
            "Traditional Oil Head Spa", "Relaxing Shiro Abhyanga", "Kovai Herbal Head Massage",
        ],
        "Hydra Glow Facial": [
            "Hydra Glow Facial", "HydraFacial Deep Cleanse", "Aqua Radiance Facial",
            "Korean Glass Skin Hydra", "O2 Hydra Glow Ritual", "Clinical Hydra Facial",
        ],
        "De-Tan & Brightening": [
            "De-Tan & Brightening", "O3+ D-Tan Pack & Clean", "Sun-Damage Brightening",
            "Instant Glow DeTan", "Express Fruit D-Tan", "Vitamin-C Tan Removal",
        ],
        "Bridal Pre-Glow Facial": [
            "Bridal Pre-Glow Facial", "Wedding Radiance Facial", "Gold & Pearl Bridal Glow",
            "Pre-Bridal Luminous Ritual", "24K Bridal Skin Prep", "Bride-to-Be Glow Facial",
        ],
        "HD Bridal Makeup": [
            "HD Bridal Makeup", "Muhurtham HD Airbrush Bridal", "Luxury Bridal Glam Package",
            "South Indian Bridal HD", "Signature Bride Make-Up", "Pro HD Bridal Look",
        ],
        "Party & Occasion Makeup": [
            "Party & Occasion Makeup", "Reception / Sangeet Glam", "Evening Party Make-Up",
            "Guest / Bridesmaid Makeup", "Soft Glam Occasion Look", "Festive Light Makeup",
        ],
        "Saree Draping & Hairdo": [
            "Saree Draping & Hairdo", "Kanjeevaram Drape + Jadai", "Bridal Saree Box-Fold & Bun",
            "Traditional Flower Hairdo & Drape", "Occasion Saree Pleating", "Classic Draping & Updo",
        ],
        "Gel Manicure & Nail Art": [
            "Gel Manicure & Nail Art", "UV Gel Polish & French Tip", "Luxury Spa Mani + Gel",
            "Chrome / Nail Art Manicure", "Cuticle Care & Gel Nails", "Express Gel Manicure",
        ],
        "Classic Pedicure & Spa": [
            "Classic Pedicure & Spa", "Heel Peel & Foot Spa", "Rose Salt Spa Pedicure",
            "Refreshing Peppermint Pedi", "Deluxe Foot & Nail Spa", "Signature Pedicure",
        ],
    }
    return catalog, alias_templates


def build_product_catalog() -> pd.DataFrame:
    """Create 10 salon retail SKUs."""
    rows = [
        ("SKU-01", "Keratin Repair Serum 100ml", "Hair Care", 850.0),
        ("SKU-02", "Argan Oil Nourish Mask", "Hair Care", 1150.0),
        ("SKU-03", "Sulfate-Free Color Protect Shampoo", "Hair Care", 720.0),
        ("SKU-04", "Anti-Hairfall Rosemary Tonic", "Hair Care", 680.0),
        ("SKU-05", "Vitamin C Brightening Serum", "Skin Care", 980.0),
        ("SKU-06", "Hyaluronic Barrier Gel Cream", "Skin Care", 890.0),
        ("SKU-07", "SPF 50 Matte Sunscreen", "Skin Care", 590.0),
        ("SKU-08", "Cold-Pressed Beard & Scalp Oil", "Grooming", 540.0),
        ("SKU-09", "Charcoal Detox Face Scrub", "Grooming", 480.0),
        ("SKU-10", "Cuticle & Nail Strengthener", "Nail Care", 420.0),
    ]
    return pd.DataFrame(rows, columns=["sku_id", "product_name", "product_category", "unit_price_inr"])


def generate_all_data(seed: int = 42, output_dir: Path = RAW_DATA_DIR) -> dict[str, int]:
    """Generate the complete ~300,000-row dataset deterministically and save CSVs."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    outlets = build_outlets()
    stylists = build_stylists(outlets, rng)
    catalog, alias_templates = build_service_catalog()
    products = build_product_catalog()

    # Build a deterministic outlet -> canonical service -> messy name lookup
    outlet_alias_map: dict[tuple[str, str], str] = {}
    alias_rows = []
    for o_idx, outlet_id in enumerate(outlets["outlet_id"]):
        short_code = outlet_id.split("-")[-1]
        city_tag = outlet_id.split("-")[1]
        for _, srv in catalog.iterrows():
            cname = srv["canonical_service_name"]
            variants = alias_templates[cname]
            base_variant = variants[(o_idx + hash(cname)) % len(variants)]
            # Add realistic formatting noise by outlet
            if o_idx % 4 == 0:
                messy = f"{base_variant} [{city_tag}-{short_code}]"
            elif o_idx % 4 == 1:
                messy = base_variant.lower() if o_idx % 8 == 1 else f"  {base_variant} "
            elif o_idx % 4 == 2:
                messy = base_variant.replace("&", "+").replace("and", "&")
            else:
                messy = f"{base_variant} ({outlets.loc[o_idx, 'outlet_format'][:4].upper()})"
            outlet_alias_map[(outlet_id, srv["canonical_service_id"])] = messy
            alias_rows.append(
                {
                    "outlet_id": outlet_id,
                    "canonical_service_id": srv["canonical_service_id"],
                    "raw_service_name": messy,
                }
            )
    outlet_aliases_df = pd.DataFrame(alias_rows)

    # Create 15,000 registered clients assigned to primary home outlets (~6-7 visits/client)
    n_clients = 15000
    client_ids = np.array([f"CL-{i:06d}" for i in range(1, n_clients + 1)])
    client_home_outlet_idx = rng.integers(0, len(outlets), size=n_clients)
    client_is_vip = rng.random(n_clients) < 0.24
    # Persistent client preferences for service, punctuality, and spend (realistic CUPED signal)
    client_pref_srv_idx = rng.choice(len(catalog), size=n_clients, p=catalog["selection_weight"].to_numpy())
    client_noshow_latent = rng.normal(0.0, 0.11, size=n_clients) - np.where(client_is_vip, 0.065, 0.0)
    client_spend_latent = np.exp(rng.normal(0.0, 0.42, size=n_clients)) * np.where(client_is_vip, 1.28, 1.0)
    # Randomize every client 50/50 for the Q4 Oct A/B experiment (stratified by home outlet)
    client_ab_arm = np.empty(n_clients, dtype=object)
    for o_i in range(len(outlets)):
        mask = client_home_outlet_idx == o_i
        n_o = int(mask.sum())
        arms = np.array(["Control"] * (n_o // 2) + ["Treatment"] * (n_o - n_o // 2), dtype=object)
        rng.shuffle(arms)
        client_ab_arm[mask] = arms

    # Date grid: Jan 1, 2026 to Oct 28, 2026 (301 days)
    dates = pd.date_range("2026-01-01", "2026-10-28", freq="D")
    n_days = len(dates)

    # Daily volume multipliers: weekend surge + Q3 festive/Aadi/wedding seasonal wave (Jul-Sep)
    dow = dates.dayofweek.to_numpy()  # 0=Mon, 6=Sun
    is_weekend = (dow >= 5).astype(float)
    day_month = dates.month.to_numpy()
    # Realistic Tamil Nadu salon seasonality across Jan-Oct
    month_vol_mult = {
        1: 0.94, 2: 0.92, 3: 0.96,  # Q1 steady
        4: 1.00, 5: 1.03, 6: 0.99,  # Q2 summer / weddings
        7: 1.07, 8: 1.13, 9: 1.15,  # Q3 Aadi + Onam + Wedding peak across ALL TN
        10: 1.28,                   # Q4 Oct (Navratri/Diwali prep festive booking surge)
    }
    month_ticket_mult = {
        1: 0.98, 2: 0.97, 3: 0.99,
        4: 1.00, 5: 1.01, 6: 1.00,
        7: 1.06, 8: 1.11, 9: 1.13,  # +10.5% seasonal ticket lift across ALL TN in Q3!
        10: 1.05,
    }

    # Target ~125,000 appointments total across 22 outlets x 301 days (~18.9 appts/outlet/day)
    outlet_base_daily = outlets["price_index"].to_numpy() * 17.5
    appt_counts = np.zeros((n_days, len(outlets)), dtype=int)
    for d_i in range(n_days):
        m = int(day_month[d_i])
        wk = 1.32 if is_weekend[d_i] else 0.88
        lam = outlet_base_daily * month_vol_mult[m] * wk
        # Coimbatore Q3 promo drove ~+3.5% extra booking volume (mostly lower-intent promo seekers)
        if m in (7, 8, 9):
            lam = np.where(outlets["is_did_treated_region"].to_numpy() == 1, lam * 1.035, lam)
        appt_counts[d_i] = rng.poisson(lam)

    total_appts = int(appt_counts.sum())

    # Flatten date & outlet indices for vectorized appointment synthesis
    d_idx_flat = np.repeat(np.arange(n_days), appt_counts.sum(axis=1))
    # Build outlet index per appointment cleanly
    o_idx_flat = np.concatenate([
        np.repeat(np.arange(len(outlets)), appt_counts[d_i]) for d_i in range(n_days)
    ])

    appt_dates = dates[d_idx_flat]
    appt_months = appt_dates.month.to_numpy()
    appt_dow = appt_dates.dayofweek.to_numpy()
    appt_is_wknd = (appt_dow >= 5).astype(int)

    # Booking channel: 24% Walk-In, 34% App, 24% WhatsApp, 18% Phone
    channels = np.array(["Walk-In", "App", "WhatsApp", "Phone"])
    channel_probs = np.array([0.24, 0.34, 0.24, 0.18])
    appt_channel = rng.choice(channels, size=total_appts, p=channel_probs)
    is_walkin = appt_channel == "Walk-In"

    # Assign clients from the outlet's pool (with 10% cross-outlet visits)
    # First index clients by home outlet for fast sampling
    outlet_client_pools = [np.where(client_home_outlet_idx == o_i)[0] for o_i in range(len(outlets))]
    assigned_client_idx = np.empty(total_appts, dtype=int)
    for o_i in range(len(outlets)):
        mask = o_idx_flat == o_i
        n_m = int(mask.sum())
        pool = outlet_client_pools[o_i]
        assigned_client_idx[mask] = rng.choice(pool, size=n_m, replace=True)

    # Data messiness #3: Walk-ins NEVER have client_id; 3% of Phone bookings also lack client_id
    phone_missing_cid = (appt_channel == "Phone") & (rng.random(total_appts) < 0.03)
    missing_cid_mask = is_walkin | phone_missing_cid

    # Assign stylist at the same outlet
    outlet_stylist_pools = [np.where(stylists["outlet_id"].to_numpy() == outlets.loc[o_i, "outlet_id"])[0] for o_i in range(len(outlets))]
    assigned_stylist_idx = np.empty(total_appts, dtype=int)
    for o_i in range(len(outlets)):
        mask = o_idx_flat == o_i
        pool = outlet_stylist_pools[o_i]
        # Masters & Seniors handle slightly more slots
        weights = np.array([0.09, 0.09, 0.09, 0.14, 0.14, 0.14, 0.155, 0.155])
        assigned_stylist_idx[mask] = rng.choice(pool, size=int(mask.sum()), p=weights)

    # Scheduled hour (10:00 to 20:00)
    hours = rng.choice(np.arange(10, 21), size=total_appts, p=[0.06, 0.09, 0.10, 0.08, 0.08, 0.09, 0.11, 0.13, 0.12, 0.09, 0.05])
    minutes = rng.choice([0, 15, 30, 45], size=total_appts)
    scheduled_dt = pd.to_datetime(appt_dates) + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")

    # Booking lead time (0 hours for walk-in; 2 to 240 hours for booked)
    lead_hours = np.where(
        is_walkin,
        0.0,
        np.round(np.exp(rng.normal(3.1, 0.9, size=total_appts)).clip(1.5, 336.0), 1),
    )
    booking_dt = scheduled_dt - pd.to_timedelta(lead_hours, unit="h")

    # Assign primary service category per appointment (55% persistent client preference, 45% catalog draw)
    srv_weights = catalog["selection_weight"].to_numpy().copy()
    random_srv_idx = rng.choice(len(catalog), size=total_appts, p=srv_weights)
    use_client_pref = (~is_walkin) & (rng.random(total_appts) < 0.55)
    primary_srv_idx = np.where(use_client_pref, client_pref_srv_idx[assigned_client_idx], random_srv_idx)
    # Elevate Bridal & Color share slightly in Q3 across both regions (realistic seasonality)
    q3_mask = np.isin(appt_months, [7, 8, 9])
    boost_bridal = q3_mask & (rng.random(total_appts) < 0.025)
    primary_srv_idx[boost_bridal] = rng.choice([3, 4, 13, 14, 15], size=int(boost_bridal.sum()))

    primary_cat = catalog["service_category"].to_numpy()[primary_srv_idx]
    outlet_format = outlets["outlet_format"].to_numpy()[o_idx_flat]
    is_did_treated_outlet = outlets["is_did_treated_region"].to_numpy()[o_idx_flat]
    stylist_tier = stylists["stylist_tier"].to_numpy()[assigned_stylist_idx]
    stylist_noshow_adj = stylists["stylist_noshow_adj"].to_numpy()[assigned_stylist_idx]
    stylist_upsell = stylists["upsell_multiplier"].to_numpy()[assigned_stylist_idx]
    base_outlet_noshow = outlets["base_noshow_rate"].to_numpy()[o_idx_flat]
    outlet_price_idx = outlets["price_index"].to_numpy()[o_idx_flat]

    # Identify Q4 A/B Test Cohort (Oct 1 - Oct 28, 2026; booked appointments with client_id or phone entity)
    is_oct = appt_months == 10
    is_ab_eligible = is_oct & (~is_walkin)
    # Assign A/B arm from client_ab_arm (for missing-client-id phone bookings, assign 50/50 deterministic hash)
    ab_arm = np.where(
        is_ab_eligible,
        client_ab_arm[assigned_client_idx],
        "Not_In_Test",
    )
    # For the ~3% phone bookings with missing client_id in Oct, assign 50/50 at booking level
    oct_phone_nocid = is_ab_eligible & missing_cid_mask
    ab_arm[oct_phone_nocid] = rng.choice(["Control", "Treatment"], size=int(oct_phone_nocid.sum()))
    is_ab_treated = ab_arm == "Treatment"

    # Compute outcome probabilities for BOOKED appointments (walk-ins always Completed)
    # 1) Early / legitimate cancellation probability (~8.5% baseline)
    p_early_cancel = np.where(is_walkin, 0.0, 0.085 + 0.012 * appt_is_wknd)
    # In A/B Treatment, 1-click WhatsApp reschedule/cancel shifts ~1.1% from ghosting to early cancel
    p_early_cancel = np.where(is_ab_treated, p_early_cancel + 0.011, p_early_cancel)

    # 2) True No-Show probability (~16.2% baseline for booked appointments)
    c_vip = client_is_vip[assigned_client_idx]
    c_ns_lat = client_noshow_latent[assigned_client_idx]
    p_noshow = (
        base_outlet_noshow
        + stylist_noshow_adj
        + c_ns_lat
        + 0.015 * appt_is_wknd
        + 0.012 * (lead_hours > 72).astype(float)
        - 0.045 * (primary_cat == "Bridal & Makeup").astype(float)
    )
    # Q3 Coimbatore unexperimented promo slightly increased no-shows (+0.009) from low-intent promo bookings
    p_noshow = np.where(q3_mask & (is_did_treated_outlet == 1), p_noshow + 0.009, p_noshow)

    # Q4 A/B Treatment Effect on True No-Show (Heterogeneous by segment!)
    ab_ns_effect = np.full(total_appts, -0.036)
    # VIPs already show up -> smaller effect; non-VIPs see larger drop
    ab_ns_effect = np.where(c_vip, -0.014, -0.043)
    # Mall/TechPark & Neighborhood respond stronger than Bridal-heavy Flagship
    ab_ns_effect = np.where(outlet_format == "Mall/TechPark", ab_ns_effect - 0.007, ab_ns_effect)
    # Bridal already gets manual confirmation calls -> negligible effect
    ab_ns_effect = np.where(primary_cat == "Bridal & Makeup", -0.005, ab_ns_effect)
    p_noshow = np.where(is_ab_treated, p_noshow + ab_ns_effect, p_noshow)
    p_noshow = np.where(is_walkin, 0.0, np.clip(p_noshow, 0.02, 0.45))

    # Draw true appointment outcome
    u = rng.random(total_appts)
    true_outcome = np.where(
        u < p_early_cancel,
        "Early_Cancel",
        np.where(u < (p_early_cancel + p_noshow), "True_No_Show", "Completed"),
    )

    # Data Messiness #1: Buried No-Shows!
    # Raw operational POS marks ~72% of True_No_Show as `Cancelled` (with late cancel lead minutes <= 90 or absent note)
    # and ~28% explicitly as `No-Show`.
    raw_status = true_outcome.copy()
    raw_status[true_outcome == "Early_Cancel"] = "Cancelled"
    ns_mask = true_outcome == "True_No_Show"
    bury_mask = ns_mask & (rng.random(total_appts) < 0.72)
    raw_status[bury_mask] = "Cancelled"
    raw_status[ns_mask & (~bury_mask)] = "No-Show"

    # Populate cancel_notice_minutes and raw_status_note realistically
    cancel_notice_mins = np.full(total_appts, np.nan)
    raw_notes = np.full(total_appts, "", dtype=object)

    ec_mask = true_outcome == "Early_Cancel"
    cancel_notice_mins[ec_mask] = np.round(rng.uniform(180.0, 2880.0, size=int(ec_mask.sum())), 0)
    ec_notes = np.array(["Client rescheduled", "Personal conflict - informed early", "WhatsApp 1-click cancel", "Plan changed - prior notice"])
    raw_notes[ec_mask] = rng.choice(ec_notes, size=int(ec_mask.sum()))

    # Buried no-shows have notice <= 90 mins (even negative = after slot start!) or "Client absent / no response" note
    bury_count = int(bury_mask.sum())
    cancel_notice_mins[bury_mask] = np.round(rng.uniform(-45.0, 75.0, size=bury_count), 0)
    ns_notes = np.array(["No response at slot", "Client did not turn up", "Auto-closed absent", "Late drop <1h", "Phone unreachable"])
    raw_notes[bury_mask] = rng.choice(ns_notes, size=bury_count)

    explicit_ns_mask = ns_mask & (~bury_mask)
    cancel_notice_mins[explicit_ns_mask] = 0.0
    raw_notes[explicit_ns_mask] = "Marked no-show by front desk"

    # Build Service Line Items (~140,000 rows for Completed appointments; 1 to 3 services per completed visit)
    comp_idx = np.where(true_outcome == "Completed")[0]
    n_comp = len(comp_idx)
    # Average ~1.43 services per completed visit -> ~140k service line items
    n_srv_per_visit = rng.choice([1, 2, 3], size=n_comp, p=[0.63, 0.30, 0.07])
    # Slightly higher add-on service rate in Q3 Coimbatore promo & Oct A/B Treatment
    comp_q3_cbe = q3_mask[comp_idx] & (is_did_treated_outlet[comp_idx] == 1)
    comp_ab_trt = is_ab_treated[comp_idx]
    extra_addon = (comp_q3_cbe & (rng.random(n_comp) < 0.04)) | (comp_ab_trt & (rng.random(n_comp) < 0.03))
    n_srv_per_visit = np.minimum(3, n_srv_per_visit + extra_addon.astype(int))

    # Build appointment IDs first
    appt_ids = np.array([f"APT-{i:07d}" for i in range(1, total_appts + 1)])

    # Expand completed visits into service line items
    line_appt_pos = np.repeat(comp_idx, n_srv_per_visit)
    n_lines = len(line_appt_pos)

    # First line item uses primary_srv_idx; add-on lines sample from catalog
    is_first_line = np.zeros(n_lines, dtype=bool)
    cum = np.cumsum(n_srv_per_visit)
    starts = np.concatenate(([0], cum[:-1]))
    is_first_line[starts] = True

    line_srv_idx = np.where(
        is_first_line,
        primary_srv_idx[line_appt_pos],
        rng.choice(len(catalog), size=n_lines, p=srv_weights),
    )

    line_outlet_ids = outlets["outlet_id"].to_numpy()[o_idx_flat[line_appt_pos]]
    line_canon_ids = catalog["canonical_service_id"].to_numpy()[line_srv_idx]
    line_base_price = catalog["base_price_inr"].to_numpy()[line_srv_idx]
    line_cats = catalog["service_category"].to_numpy()[line_srv_idx]

    # Map to messy outlet-specific raw_service_name (Data Messiness #2)
    raw_srv_names = np.array([outlet_alias_map[(oid, cid)] for oid, cid in zip(line_outlet_ids, line_canon_ids)], dtype=object)

    # Compute realistic pricing with seasonality, DiD causal effect, and A/B effect
    line_months = appt_months[line_appt_pos]
    line_season_mult = np.array([month_ticket_mult[int(m)] for m in line_months])
    line_outlet_mult = outlet_price_idx[line_appt_pos]
    line_client_mult = client_spend_latent[assigned_client_idx[line_appt_pos]]
    line_stylist_mult = stylist_upsell[assigned_stylist_idx[line_appt_pos]]

    gross_price = (
        line_base_price
        * line_outlet_mult
        * line_season_mult
        * (0.35 + 0.65 * line_client_mult)
        * (0.85 + 0.15 * line_stylist_mult)
    )

    # Q3 DiD Causal Effect (Coimbatore only in Jul-Sep):
    # Flagship & Bridal/Color gained strongly (+₹120 to +₹210 per line), Neighborhood Haircut slightly discounted (-₹20)
    line_q3_cbe = q3_mask[line_appt_pos] & (is_did_treated_outlet[line_appt_pos] == 1)
    line_fmt = outlet_format[line_appt_pos]
    did_price_delta = np.zeros(n_lines)
    did_price_delta = np.where(
        line_q3_cbe & np.isin(line_cats, ["Bridal & Makeup", "Hair Color & Treatment", "Spa & Massage"]),
        gross_price * 0.065 + 45.0,
        did_price_delta,
    )
    did_price_delta = np.where(
        line_q3_cbe & (line_fmt == "Neighborhood") & (line_cats == "Haircut & Styling"),
        -22.0,
        did_price_delta,
    )
    did_price_delta = np.where(
        line_q3_cbe & (line_fmt == "Flagship") & (~np.isin(line_cats, ["Bridal & Makeup", "Hair Color & Treatment", "Spa & Massage"])),
        28.0,
        did_price_delta,
    )

    # Discount amount
    discount_rate = np.where(
        line_q3_cbe & (line_fmt == "Neighborhood"),
        rng.uniform(0.05, 0.12, size=n_lines),
        rng.uniform(0.0, 0.06, size=n_lines),
    )
    # Oct A/B Treatment: ₹100 loyalty credit applied on first line item if timely check-in (85% of treated completed visits)
    line_ab_trt = is_ab_treated[line_appt_pos] & is_first_line
    timely_credit = np.where(line_ab_trt & (rng.random(n_lines) < 0.85), 100.0, 0.0)

    gross_price = np.round(np.maximum(200.0, gross_price + did_price_delta + rng.normal(0, 25.0, size=n_lines)), 0)
    discount_inr = np.round(np.minimum(gross_price * 0.35, gross_price * discount_rate + timely_credit), 0)
    net_service_revenue = np.maximum(150.0, gross_price - discount_inr)

    service_line_items = pd.DataFrame(
        {
            "line_item_id": [f"SRVLINE-{i:07d}" for i in range(1, n_lines + 1)],
            "appointment_id": appt_ids[line_appt_pos],
            "outlet_id": line_outlet_ids,
            "stylist_id": stylists["stylist_id"].to_numpy()[assigned_stylist_idx[line_appt_pos]],
            "raw_service_name": raw_srv_names,
            "gross_price_inr": gross_price,
            "discount_inr": discount_inr,
            "net_revenue_inr": net_service_revenue,
            "loyalty_credit_applied_inr": timely_credit,
        }
    )

    # Build Product Sales (~35,000 rows: ~28k attached to completed visits + ~7k standalone walk-in counter sales)
    attach_prob = 0.27 + 0.03 * is_ab_treated[comp_idx] + 0.02 * (q3_mask[comp_idx] & (is_did_treated_outlet[comp_idx] == 1))
    attached_mask = rng.random(n_comp) < attach_prob
    prod_comp_pos = comp_idx[attached_mask]
    n_attached_prod = len(prod_comp_pos)
    n_standalone_prod = 7200

    # Attached product sales
    att_sku_idx = rng.integers(0, len(products), size=n_attached_prod)
    att_qty = rng.choice([1, 2], size=n_attached_prod, p=[0.86, 0.14])
    att_unit = products["unit_price_inr"].to_numpy()[att_sku_idx]
    att_disc = np.round(att_unit * att_qty * rng.choice([0.0, 0.05, 0.10], size=n_attached_prod, p=[0.65, 0.25, 0.10]), 0)
    att_cid = np.where(missing_cid_mask[prod_comp_pos], None, client_ids[assigned_client_idx[prod_comp_pos]])

    # Standalone counter product sales (no appointment_id, no client_id)
    std_d_idx = rng.integers(0, n_days, size=n_standalone_prod)
    std_o_idx = rng.integers(0, len(outlets), size=n_standalone_prod)
    std_sku_idx = rng.integers(0, len(products), size=n_standalone_prod)
    std_qty = rng.choice([1, 2], size=n_standalone_prod, p=[0.88, 0.12])
    std_unit = products["unit_price_inr"].to_numpy()[std_sku_idx]
    std_disc = np.round(std_unit * std_qty * rng.choice([0.0, 0.05], size=n_standalone_prod, p=[0.8, 0.2]), 0)

    n_prod_total = n_attached_prod + n_standalone_prod
    product_sales = pd.DataFrame(
        {
            "sale_id": [f"PRD-{i:07d}" for i in range(1, n_prod_total + 1)],
            "sale_date": np.concatenate([appt_dates[prod_comp_pos].strftime("%Y-%m-%d"), dates[std_d_idx].strftime("%Y-%m-%d")]),
            "outlet_id": np.concatenate([outlets["outlet_id"].to_numpy()[o_idx_flat[prod_comp_pos]], outlets["outlet_id"].to_numpy()[std_o_idx]]),
            "appointment_id": np.concatenate([appt_ids[prod_comp_pos], np.full(n_standalone_prod, None, dtype=object)]),
            "client_id": np.concatenate([att_cid, np.full(n_standalone_prod, None, dtype=object)]),
            "sku_id": products["sku_id"].to_numpy()[np.concatenate([att_sku_idx, std_sku_idx])],
            "product_name": products["product_name"].to_numpy()[np.concatenate([att_sku_idx, std_sku_idx])],
            "product_category": products["product_category"].to_numpy()[np.concatenate([att_sku_idx, std_sku_idx])],
            "quantity": np.concatenate([att_qty, std_qty]),
            "unit_price_inr": np.concatenate([att_unit, std_unit]),
            "discount_inr": np.concatenate([att_disc, std_disc]),
            "net_product_revenue_inr": np.concatenate([att_unit * att_qty - att_disc, std_unit * std_qty - std_disc]),
        }
    )

    # Assemble appointments DataFrame (with missing client_id for walk-ins & buried no-shows)
    appt_client_ids = np.where(missing_cid_mask, None, client_ids[assigned_client_idx])
    appointments = pd.DataFrame(
        {
            "appointment_id": appt_ids,
            "outlet_id": outlets["outlet_id"].to_numpy()[o_idx_flat],
            "stylist_id": stylists["stylist_id"].to_numpy()[assigned_stylist_idx],
            "client_id": appt_client_ids,
            "booking_channel": appt_channel,
            "booking_datetime": booking_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "scheduled_datetime": scheduled_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "appointment_date": appt_dates.strftime("%Y-%m-%d"),
            "lead_time_hours": lead_hours,
            "status": raw_status,
            "cancel_notice_minutes": cancel_notice_mins,
            "status_note": raw_notes,
            "is_vip_member": np.where(missing_cid_mask, False, c_vip),
        }
    )

    # Build A/B Experiment Assignment Table (Oct 1-28 booked appointments)
    ab_mask = is_ab_eligible
    ab_df = pd.DataFrame(
        {
            "experiment_id": "EXP-2026-Q4-REMINDER",
            "appointment_id": appt_ids[ab_mask],
            "outlet_id": outlets["outlet_id"].to_numpy()[o_idx_flat[ab_mask]],
            "client_id": appt_client_ids[ab_mask],
            "randomization_unit_id": np.where(
                missing_cid_mask[ab_mask],
                appt_ids[ab_mask],
                client_ids[assigned_client_idx[ab_mask]],
            ),
            "experiment_arm": ab_arm[ab_mask],
            "assigned_at": booking_dt[ab_mask].strftime("%Y-%m-%d %H:%M:%S"),
            "primary_booked_category": primary_cat[ab_mask],
        }
    )

    # Save raw CSV files
    outlets.to_csv(output_dir / "outlets.csv", index=False)
    stylists.to_csv(output_dir / "stylists.csv", index=False)
    catalog.drop(columns=["selection_weight"]).to_csv(output_dir / "service_catalog.csv", index=False)
    outlet_aliases_df.to_csv(output_dir / "service_outlet_aliases_reference.csv", index=False)
    products.to_csv(output_dir / "product_catalog.csv", index=False)
    appointments.to_csv(output_dir / "appointments.csv", index=False)
    service_line_items.to_csv(output_dir / "service_line_items.csv", index=False)
    product_sales.to_csv(output_dir / "product_sales.csv", index=False)
    ab_df.to_csv(output_dir / "ab_experiment_assignments.csv", index=False)

    # Save lightweight 1,000-row sample files for GitHub previewing
    outlets.to_csv(SAMPLE_DATA_DIR / "outlets.csv", index=False)
    stylists.to_csv(SAMPLE_DATA_DIR / "stylists.csv", index=False)
    catalog.drop(columns=["selection_weight"]).to_csv(SAMPLE_DATA_DIR / "service_catalog.csv", index=False)
    appointments.head(1000).to_csv(SAMPLE_DATA_DIR / "appointments_sample.csv", index=False)
    service_line_items.head(1000).to_csv(SAMPLE_DATA_DIR / "service_line_items_sample.csv", index=False)
    product_sales.head(1000).to_csv(SAMPLE_DATA_DIR / "product_sales_sample.csv", index=False)
    ab_df.head(1000).to_csv(SAMPLE_DATA_DIR / "ab_experiment_assignments_sample.csv", index=False)

    counts = {
        "outlets": len(outlets),
        "stylists": len(stylists),
        "appointments": len(appointments),
        "service_line_items": len(service_line_items),
        "product_sales": len(product_sales),
        "ab_experiment_assignments": len(ab_df),
        "total_operational_rows": len(appointments) + len(service_line_items) + len(product_sales),
        "total_all_rows": (
            len(outlets) + len(stylists) + len(catalog) + len(products)
            + len(appointments) + len(service_line_items) + len(product_sales) + len(ab_df)
        ),
    }
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic 300k-row salon dataset.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_all_data(seed=args.seed)
    print("Generated Kovai Aura dataset:")
    for k, v in summary.items():
        print(f"  {k}: {v:,}")
