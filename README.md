# Salon Experimentation & Causal Impact Analysis — Kovai Aura Salon & Spa

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Causal Inference](https://img.shields.io/badge/Methods-A%2FB%20%7C%20DiD%20%7C%20CUPED-teal.svg)](#methodology--key-results)

An end-to-end experimentation, causal inference, and revenue analytics project evaluating two business initiatives for **Kovai Aura Salon & Spa**, a fictional 22-outlet chain across Tamil Nadu (**12 Coimbatore outlets** vs. **10 control-region outlets in Madurai, Trichy, and Salem**) with **317,111 operational records** (`128,763` appointments, `152,206` service line items, and `36,142` retail product sales).

---

## Business Objectives & Questions Answered
1. **Forensic POS Data Cleaning:** Recover true no-shows disguised as cancellations, standardize 360 outlet-specific service names into 18 canonical services, and safely isolate anonymous walk-ins lacking `client_id`.
2. **Prospective A/B Test Design (`EXP-2026-Q4-REMINDER`):** Define hypothesis, primary & guardrail metrics, client-level randomization unit, and cluster-adjusted power/duration analysis.
3. **A/B Experiment Analysis:** Run SRM $\chi^2$ diagnostics, covariate balance checks (`SMD`, omnibus F-test), Welch t-tests, client-clustered OLS CIs, and cluster-bootstrap 95% CIs.
4. **Quasi-Experimental Causal Audit (Q3 Coimbatore Promo):** Separate true causal lift from Tamil Nadu seasonal uplift using Two-Way Fixed Effects Difference-in-Differences (DiD), monthly event study (parallel trends), April 1 placebo test, and Leave-One-Control-City-Out sensitivity.
5. **Heterogeneous Treatment Effects (HTE):** Segment winners and losers across outlet formats, service categories, membership tiers, and stylist seniority.
6. **Stretch — Variance Reduction:** Apply **CUPED** and **Lin (2013) regression adjustment** to quantify variance reduction and equivalent experiment days saved.

---

## Methodology & Key Results

### 1. Forensic Data Quality Audit
| Data Distortion | Raw POS State | Cleaned Analytical State |
| :--- | :--- | :--- |
| **Hidden No-Shows** | `4,103` explicit (`4.19%` booked rate) | **`14,858` true no-shows (`15.19%`)** — rescued `10,755` buried in `Cancelled` |
| **Messy Service Names** | `360` inconsistent outlet strings | **`18` canonical services (`100.0%` mapped)** |
| **Missing Client IDs** | `30,955` walk-ins (`24.04%`, `100%` null `client_id`) | Isolated from No-Show & 30-Day Retention denominators |

### 2. Q4 A/B Test (`n = 11,043` Booked Appointments, 28 Days) — **Verdict: GO (Targeted Rollout)**
- **Diagnostics:** SRM Passed (`p = 0.452` appointment-level; `p = 0.786` client-level; 0/22 outlets flagged). Balance Passed (`max |SMD| = 0.0396`, omnibus F `p = 0.668`).
- **True No-Show Rate (Primary):** **`-3.43 pp`** (`15.83% -> 12.41%`, 95% Clustered CI `[-4.74, -2.11] pp`, `p = 3.46e-7`).
- **Completion & Retail Attach Guardrails:** Completion **`+1.78 pp`** (`p = 0.028`); Retail product attach **`+3.51 pp`** (`p = 0.0003`).
- **Realized Revenue / Scheduled Booking:** **`+₹67.63`** (95% CI `[-₹34.26, +₹169.51]`), surging **`+₹377.69`** (`p = 0.0006`) in Mall/TechPark outlets.
- **HTE Targeting Rule:** Roll out to **Non-VIPs (`-4.67 pp`, `p < 0.0001`)** and **Mall/TechPark & Flagship outlets**; strip the ₹100 credit for **VIP Loyalty Members (`+0.78 pp`, `p = 0.525`)** to avoid margin giveaway.

### 3. Q3 Unexperimented Promo DiD (`n = 93,255` Completed Visits) — **Verdict: EXTEND / REDESIGN**
- **Seasonal Confounding Unmasked:** Coimbatore revenue/visit rose **`+18.63%` (`+₹506.91`)**, but control cities rose **`+13.57%` (`+₹349.15`)** simultaneously due to Aadi/wedding seasonality.
- **True Causal DiD Lift:** **`+₹157.99/visit`** (`+5.81%`, 95% CI `[+₹64.11, +₹251.88]`, `p = 0.0010`). Meanwhile, True No-Show Rate worsened by **`+1.38 pp`** (`p = 0.0017`).
- **Parallel Trends & Robustness:** Event-study pre-trend joint F `p = 0.441` (PASS); April 1 placebo DiD `-₹8.10` (`p = 0.857`, PASS); consistent across Leave-One-Control-City-Out checks.
- **Segment HTE:** Keep high-margin `Spa & Massage` (`+₹259.16`) and `Hair Color` (`+₹219.17`) combos; discontinue `Skin & Facial` (`-₹55.05`, `p = 0.584`) and `Neighborhood` (`+₹76.69`, `p = 0.055`) discounts.

### 4. Stretch: CUPED & Lin (2013) Regression Adjustment
- **Revenue per Scheduled Booking:** CUPED cut variance by **11.23%** (`3.1 days` saved); **Lin (2013)** cut variance by **21.24%** (**5.9 days saved**, shortening a 28-day test to **22.1 days**).
- **True No-Show Rate:** Lin (2013) cut variance by **5.25%** (**1.5 days saved**).

---

## Repository Structure
```text
├── app.py                                 # Interactive Streamlit Experimentation & Causal Workbench
├── requirements.txt
├── src/
│   ├── data_generator.py                  # Deterministic 317k-row multi-table salon data generator
│   ├── data_cleaning.py                   # No-show disambiguation, taxonomy mapping, walk-in isolation
│   ├── experiment_design.py               # Cluster-adjusted power analysis & MDE duration curves
│   ├── ab_analysis.py                     # SRM, SMD/omnibus balance, t-test/bootstrap CIs, HTE
│   ├── did_analysis.py                    # TWFE DiD, monthly event study, placebo & LOCO sensitivity
│   ├── cuped.py                           # Single-covariate CUPED & Lin (2013) regression adjustment
│   ├── run_all.py                         # Full pipeline runner exporting tables, figures & JSON summary
│   ├── build_word_report.py               # Generates publication-grade .docx report
│   └── build_and_execute_notebook.py      # Generates & executes Jupyter notebook via ipykernel
├── notebooks/
│   └── 01_salon_experiment_and_causal_analysis.ipynb
├── docs/
│   ├── 01_experiment_design_doc.md
│   ├── 02_one_page_decision_memo.md
│   └── 03_internship_submission_description.md
├── reports/
│   ├── Kovai_Aura_Salon_Experiment_Causal_Report.docx
│   ├── results_summary.json
│   ├── figures/                           # 6 high-DPI analytical plots
│   └── tables/                            # Clean CSV exports of all regression/HTE tables
└── tests/
    └── test_causal_pipeline.py            # Automated pytest verification suite
```

---

## How to Reproduce
```bash
pip install -r requirements.txt

# 1. Generate the 317k-row dataset & run the entire causal/experiment pipeline
python -m src.run_all --regenerate

# 2. Generate the formatted Word internship report (.docx)
python -m src.build_word_report

# 3. Run automated verification tests
pytest -v

# 4. Launch the interactive Streamlit Workbench
streamlit run app.py
```
