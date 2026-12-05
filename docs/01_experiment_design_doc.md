# Experiment Design Document — Kovai Aura Salon & Spa (Q4 2026)

**Experiment ID:** `EXP-2026-Q4-REMINDER`  
**Owner:** Data Analytics & Experimentation Team  
**Scope:** All 22 Kovai Aura Outlets (12 Coimbatore + 10 Madurai/Trichy/Salem)  
**Test Window:** October 1 – October 28, 2026 (28 days / 4 full weekly cycles)

---

## 1. Business Problem & Pre-Test Data Readiness
Booked appointments suffer a **15.22% baseline True No-Show Rate** across our recent pre-experiment baseline (Aug–Sep 2026), representing substantial lost stylist chair capacity. Critically, raw POS status logs initially understated no-shows at **4.19%** because **10,755 true no-shows** across Jan–Oct were misclassified as `Cancelled` (with cancellation notice `<= 90 minutes` or absent-related notes). Prior to launching this experiment, we deployed a deterministic cleaning pipeline (`src/data_cleaning.py`) to:
1. Reclassify last-minute (`<= 90 min`) and absent-noted cancellations into `True_No_Show`.
2. Standardize 360 outlet-specific messy service names into 18 canonical services (100% coverage).
3. Exclude anonymous walk-ins (24.04% of visits, 100% missing `client_id`) from booked no-show and client-retention denominators.

---

## 2. Hypothesis
**Primary Hypothesis:**  
Replacing our standard one-way 24-hour SMS reminder (**Control**) with an **Automated Interactive WhatsApp 24h + 2h Reminder (with 1-click reschedule) + ₹100 Timely Check-In Loyalty Credit** (**Treatment**) for booked appointments will reduce **True No-Show Rate** by at least **2.0 percentage points** (from 15.22% to <= 13.22%) by nudging forgetful clients to either attend on time or release slots early, while remaining net-revenue neutral or positive per scheduled booking.

---

## 3. Metric Hierarchy

| Role | Metric | Definition & Denominator | Success / Guardrail Threshold |
| :--- | :--- | :--- | :--- |
| **Primary Metric** | **True No-Show Rate** | Share of **booked** appointments (`booking_channel != 'Walk-In'`) ending in explicit `No-Show` or mislabeled late/absent cancellation (`notice <= 90 min`). | Statistically significant reduction >= 2.0 pp (`p < 0.05`). |
| **Guardrail 1** | **Early Cancellation Rate** | Share of booked appointments cancelled with `> 90 min` prior notice. | Monitor for healthy slot-release substitution vs. friction-driven drop-off. |
| **Guardrail 2** | **Realized Revenue per Scheduled Booking (INR)** | Total net service + attached product revenue divided by *all* scheduled bookings (no-shows contribute ₹0; loyalty credits deducted). | Non-inferiority / positive net lift (`CI lower bound` acceptable within margin tolerance). |
| **Guardrail 3** | **Revenue per Completed Visit (INR)** | Mean net visit revenue among completed visits. | No severe ticket dilution (> 5% drop) from ₹100 credit. |
| **Guardrail 4** | **Retail Product Attach Rate** | Share of completed visits purchasing >= 1 retail SKU. | Non-decreasing (`>= Control`). |
| **Guardrail 5** | **Discount & Credit Cost per Visit (INR)** | Mean service discount + timely credit redeemed per completed visit. | Quantify exact promotional cost against recovered slot revenue. |

*Note on 30-Day Client Retention:* Evaluated strictly on identifiable clients (`has_client_id == 1`, excluding walk-ins) with a 30-day forward observation window (up to Sep 28 for DiD; requires post-Oct 28 follow-up for Q4 A/B test to avoid right-censoring).

---

## 4. Randomization Unit, Assignment & SUTVA Protection
- **Randomization Unit:** `client_id` (stratified 50/50 by primary home outlet), rather than individual appointments. For the ~0.7% of phone bookings lacking `client_id`, assignment occurs deterministically at the booking entity level.
- **Why Client-Level Clustering?** A repeat client visiting twice in October must not receive a ₹100 credit on Tuesday and standard SMS on Sunday; appointment-level randomization would violate SUTVA via expectation spillover and confusion.
- **Exclusion:** Walk-in traffic (`booking_channel == 'Walk-In'`) cannot receive pre-appointment WhatsApp reminders and is excluded prior to assignment.

---

## 5. Power Analysis, Cluster Design Effect & Test Duration
Using strictly pre-October baseline parameters (`src/experiment_design.py`):
- **Baseline True No-Show Rate ($p_0$):** `15.22%`
- **Target MDE:** `-2.0 percentage points` (absolute: `15.22% -> 13.22%`)
- **Type I Error ($\alpha$):** `0.05` (two-sided) | **Power ($1 - \beta$):** `0.80`
- **Simple Random Sampling (SRS) Requirement:** `4,787` bookings per arm (`9,574` total)
- **Cluster Design Effect (DEFF):** Average bookings per client in a 28-day window $\bar{m} = 1.418$; assuming conservative intra-client correlation $\rho = 0.35$:
  $$\text{DEFF} = 1 + (1.418 - 1) \times 0.35 = 1.146$$
- **Cluster-Adjusted Sample Size:** `5,487` bookings per arm (**`10,974` total booked appointments**).
- **Duration Calculation:** At baseline velocity of `358.1` booked appointments/day (`min_days = 31` at Q3 velocity, or `28 days` during October Diwali-prep peak yielding `11,043` actual bookings), a **28-day window (4 complete Monday–Sunday cycles)** meets our 80% power target while balancing day-of-week effects.

### MDE & Power Sensitivity Table (Cluster-Adjusted, DEFF = 1.146)

| Target MDE | Power | N / Arm (SRS) | N / Arm (Clustered) | Total Required | Est. Days (@ 358.1/day) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| -1.0 pp | 80% | 19,651 | 22,527 | 45,054 | 126 days |
| -1.5 pp | 80% | 8,622 | 9,884 | 19,768 | 56 days |
| **-2.0 pp** | **80%** | **4,787** | **5,487** | **10,974** | **31 days (28d Oct peak)** |
| -2.0 pp | 90% | 6,408 | 7,346 | 14,692 | 42 days |
| -2.5 pp | 80% | 3,023 | 3,466 | 6,932 | 20 days |
| -3.0 pp | 80% | 2,071 | 2,374 | 4,748 | 14 days |

*Note on Revenue Power:* Secondary continuous revenue (`SD = ₹2,876`) has much higher variance and would require `98,412` bookings for a `₹55` MDE without variance reduction—motivating our stretch **CUPED / Lin (2013)** analysis, which cuts revenue variance by **21.24%** (saving **5.9 days** out of 28).

---

## 6. Pre-Registered Analysis & Decision Rules
1. **Sanity Gates:** Pass SRM $\chi^2$ test (`p > 0.01` overall and per-outlet Bonferroni) and covariate balance (`max |SMD| < 0.05`, omnibus F `p > 0.05`).
2. **Estimation:** Client-clustered OLS standard errors (`cov_type='cluster'`) + 1,000-resample cluster-bootstrap 95% CIs.
3. **Decision Matrix:**
   - **GO:** Primary no-show reduction significant (`p < 0.05`, lift <= -2.0 pp) AND realized revenue per scheduled booking non-negative (`ATE >= 0`).
   - **EXTEND / TARGETED ROLLOUT:** Primary goal achieved overall, but segment HTE shows zero lift + margin giveaway in specific cohorts (e.g., VIPs).
   - **NO-GO:** No-show reduction fails significance or realized revenue drops materially.
