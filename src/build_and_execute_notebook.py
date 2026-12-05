"""
Programmatically construct and execute `notebooks/01_salon_experiment_and_causal_analysis.ipynb`
using `nbformat` and `jupyter_client` so every output and inline chart is captured.
"""

from __future__ import annotations

import os
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from jupyter_client import KernelManager


ROOT_DIR = Path(__file__).resolve().parents[1]
NB_PATH = ROOT_DIR / "notebooks" / "01_salon_experiment_and_causal_analysis.ipynb"


def build_notebook() -> nbf.NotebookNode:
    cells = [
        new_markdown_cell(
            "# Kovai Aura Salon & Spa: Experimentation & Causal Inference Analysis\n\n"
            "**Scope:** 22 Outlets across Tamil Nadu (12 Coimbatore Treated vs. 10 Control Outlets in Madurai, Trichy & Salem) | "
            "**317,111 Operational Rows** (Appointments, Service Line Items, Product Sales)\n\n"
            "### Analytical Roadmap\n"
            "1. **Forensic Data Cleaning & Entity Resolution:** Disambiguate no-shows mislabeled as `Cancelled`, standardize 360 outlet-specific messy service names into 18 canonical services, and isolate walk-ins lacking `client_id`.\n"
            "2. **Prospective A/B Test Design & Power Analysis:** Hypothesis, primary/guardrail metrics, client-level cluster DEFF, and MDE sensitivity.\n"
            "3. **Q4 A/B Test Execution:** Sample Ratio Mismatch (SRM), randomization balance (SMD & omnibus F-test), Welch t-tests, client-clustered robust OLS CIs, and cluster-bootstrap CIs.\n"
            "4. **Q3 Launch Causal Audit (Difference-in-Differences):** Separate Coimbatore promo impact from Tamil Nadu festive seasonality using TWFE DiD, dynamic event study (parallel trends), April 1 placebo test, and leave-one-city-out sensitivity.\n"
            "5. **Heterogeneous Treatment Effects (HTE):** Segment winners and losers across both initiatives.\n"
            "6. **Stretch — CUPED & Lin (2013) Regression Adjustment:** Variance reduction and equivalent experiment duration savings."
        ),
        new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n\n"
            "from src.data_cleaning import clean_and_build_analytical_tables\n"
            "from src.experiment_design import compute_power_design_plan\n"
            "from src.ab_analysis import run_ab_experiment_analysis\n"
            "from src.did_analysis import run_did_analysis\n"
            "from src.cuped import run_cuped_analysis\n\n"
            "pd.set_option('display.max_columns', 20)\n"
            "pd.set_option('display.width', 140)\n"
            "print('Workspace root:', ROOT)"
        ),
        new_markdown_cell(
            "## 1. Forensic Data Loading & Cleaning (~317k Operational Records)\n"
            "We load the raw multi-table exports and run our deterministic cleaning pipeline to audit:\n"
            "- **Buried No-Shows:** `Cancelled` bookings with <= 90 minutes notice or absent-related front-desk notes.\n"
            "- **Service Name Fragmentation:** Outlet-specific variations mapped to 18 canonical services.\n"
            "- **Walk-Ins & Missing Client IDs:** Separated from No-Show and 30-Day Retention denominators."
        ),
        new_code_cell(
            "cleaned = clean_and_build_analytical_tables(save_outputs=False)\n"
            "visits = cleaned['visits']\n"
            "audit = cleaned['audit']\n\n"
            "audit_df = pd.DataFrame([{'Audit Metric': k, 'Value': v} for k, v in audit.items()])\n"
            "display(audit_df)\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig1_data_quality_audit.png')))"
        ),
        new_markdown_cell(
            "## 2. Prospective A/B Test Design & Power Analysis\n"
            "Using strictly pre-October baseline data (`2026-01-01` to `2026-09-30`), we size a 50/50 client-clustered "
            "experiment for the **Q4 Interactive WhatsApp 24h+2h Reminder + ₹100 Timely Check-In Credit** initiative."
        ),
        new_code_cell(
            "power_plan = compute_power_design_plan(visits)\n"
            "print('Baseline Booked No-Show Rate:', f\"{power_plan['baseline_noshow_rate']*100:.2f}%\")\n"
            "print('Daily Booked Velocity:', power_plan['daily_booked_appointments'], 'bookings/day')\n"
            "print('Client Cluster DEFF:', power_plan['cluster_design_effect'], '(avg 28d bookings/client =', power_plan['avg_bookings_per_client_28d'], ')')\n"
            "print('Primary Design (MDE = -2.0 pp, 80% power):', power_plan['primary_design'])\n"
            "display(power_plan['mde_sensitivity_table'])\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig2_power_mde_curve.png')))"
        ),
        new_markdown_cell(
            "## 3. Q4 A/B Test Diagnostics: SRM, Randomization Balance & Effect Estimation\n"
            "We test for Sample Ratio Mismatch (SRM) at appointment, client-unit, and outlet levels, check covariate balance "
            "using Standardized Mean Differences (SMD < 0.05) and an omnibus F-test, and estimate Treatment Effects with "
            "Welch t-tests, client-clustered OLS 95% CIs, and 1,000-resample cluster-bootstrap 95% CIs."
        ),
        new_code_cell(
            "ab_res = run_ab_experiment_analysis(visits)\n"
            "print('SRM Check (Appointment Level):', ab_res['srm']['appointment_level'])\n"
            "print('SRM Check (Client-Unit Level):', ab_res['srm']['client_unit_level'])\n"
            "print('Any Outlet SRM Flagged:', ab_res['srm']['any_outlet_srm_flagged'])\n"
            "print('Max |SMD|:', ab_res['balance']['max_abs_smd'], '| Omnibus F p-value:', ab_res['balance']['omnibus_p_value'])\n\n"
            "display(ab_res['balance']['numeric_balance_table'])\n"
            "display(ab_res['metrics_table'][['metric_label', 'n_control', 'n_treatment', 'control_mean', 'treatment_mean', 'ate', 'ci_low_95', 'ci_high_95', 'boot_ci_low_95', 'boot_ci_high_95', 'p_value_clustered']])\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig3_ab_balance_and_effects.png')))"
        ),
        new_markdown_cell(
            "## 4. Q3 Unexperimented Launch: Difference-in-Differences & Parallel Trends\n"
            "Coimbatore outlets launched a Peak-Hour Combo & WhatsApp Promo on July 1, 2026 without an A/B test. "
            "We compare the 12 Coimbatore outlets against 10 comparable Tamil Nadu control outlets (Madurai, Trichy, Salem) "
            "using Two-Way Fixed Effects (`C(outlet_id) + C(year_month)`) with outlet-clustered standard errors, "
            "and verify parallel pre-trends via a monthly event study, joint pre-trend Wald F-test, April 1 placebo test, "
            "and Leave-One-Control-City-Out (LOCO) sensitivity."
        ),
        new_code_cell(
            "did_res = run_did_analysis(visits)\n"
            "display(did_res['did_summary_table'][['outcome', 'trt_diff_naive', 'ctrl_diff', 'did_estimate', 'ci_low_95', 'ci_high_95', 'p_value', 'did_rel_lift_pct']])\n"
            "print('Parallel Trends Joint F-test (Revenue/Visit): F =', did_res['event_study_rev']['pretrend_joint_f_stat'], ', p =', did_res['event_study_rev']['pretrend_joint_p_value'])\n"
            "print('In-Time Placebo Test (Apr 1 Fake Launch): DiD = Rs.', round(did_res['placebo_rev']['did_estimate'], 2), ', p =', round(did_res['placebo_rev']['p_value'], 4))\n"
            "display(did_res['loco_sensitivity'])\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig4_did_parallel_trends_and_event_study.png')))"
        ),
        new_markdown_cell(
            "## 5. Heterogeneous Treatment Effects (Segmentation: Who Gained & Who Lost)\n"
            "We slice both the Q4 A/B Test and Q3 DiD effects across outlet format, service category, membership tier, "
            "visit type, and stylist tier."
        ),
        new_code_cell(
            "print('--- Q4 A/B Test HTE (No-Show Rate & Scheduled Revenue) ---')\n"
            "display(ab_res['hte_table'])\n"
            "print('--- Q3 DiD Promo HTE (Revenue per Completed Visit) ---')\n"
            "display(did_res['did_segment_table'])\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig5_segment_hte_comparison.png')))"
        ),
        new_markdown_cell(
            "## 6. Stretch: CUPED & Lin (2013) Regression Adjustment\n"
            "Using strictly pre-October covariates (`Jan–Sep 2026`), we apply single-covariate CUPED and Lin (2013) "
            "interacted regression adjustment to quantify variance reduction and equivalent test-duration savings."
        ),
        new_code_cell(
            "cuped_res = run_cuped_analysis(ab_res['ab_df'], planned_days=28)\n"
            "display(cuped_res['cuped_summary'])\n"
            "display(cuped_res['cuped_returning_subset'])\n"
            "display(Image(filename=str(ROOT / 'reports' / 'figures' / 'fig6_cuped_variance_reduction.png')))"
        ),
    ]

    nb = new_notebook(cells=cells)
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def execute_notebook(nb: nbf.NotebookNode, cwd: Path) -> nbf.NotebookNode:
    tmp_jup = Path(r"C:\Users\krish\.gemini\antigravity\brain\4e45871d-4836-4918-9561-8643b3cbfd84\scratch\jupyter_tmp")
    (tmp_jup / "ipython").mkdir(parents=True, exist_ok=True)
    (tmp_jup / "runtime").mkdir(parents=True, exist_ok=True)
    (tmp_jup / "data").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["IPYTHONDIR"] = str(tmp_jup / "ipython")
    env["JUPYTER_RUNTIME_DIR"] = str(tmp_jup / "runtime")
    env["JUPYTER_DATA_DIR"] = str(tmp_jup / "data")

    km = KernelManager(kernel_name="python3")
    km.start_kernel(cwd=str(cwd), env=env)
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)

    exec_count = 1
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            msg_id = kc.execute(cell.source)
            outputs = []
            while True:
                msg = kc.get_iopub_msg(timeout=120)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                msg_type = msg["msg_type"]
                content = msg["content"]
                if msg_type == "status" and content.get("execution_state") == "idle":
                    break
                elif msg_type == "stream":
                    outputs.append(nbf.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif msg_type in ("execute_result", "display_data"):
                    out_kwargs = {"data": content["data"], "metadata": content.get("metadata", {})}
                    if msg_type == "execute_result":
                        out_kwargs["execution_count"] = exec_count
                    outputs.append(nbf.v4.new_output(msg_type, **out_kwargs))
                elif msg_type == "error":
                    outputs.append(
                        nbf.v4.new_output(
                            "error",
                            ename=content["ename"],
                            evalue=content["evalue"],
                            traceback=content["traceback"],
                        )
                    )
                    raise RuntimeError(f"Notebook cell failed: {content['ename']}: {content['evalue']}")
            cell.outputs = outputs
            cell.execution_count = exec_count
            exec_count += 1
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

    return nb


if __name__ == "__main__":
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    executed_nb = execute_notebook(nb, cwd=ROOT_DIR)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(executed_nb, f)
    print(f"Executed and saved notebook: {NB_PATH}")
