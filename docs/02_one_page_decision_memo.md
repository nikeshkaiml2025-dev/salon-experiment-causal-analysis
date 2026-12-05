# One-Page Executive Decision Memo — Kovai Aura Salon & Spa

**To:** Executive Leadership & Outlet Operations  
**From:** Data Analytics & Experimentation Team  
**Date:** November 2026  
**Subject:** Causal Audit of Q3 Coimbatore Promo & Decision on Q4 Reminder Initiative

---

## 1. Executive Verdict

| Initiative | Method & Sample | Key Causal Finding (95% CI) | Decision |
| :--- | :--- | :--- | :---: |
| **Q4 Interactive WhatsApp Reminder + ₹100 Credit** | 28-Day Client-Clustered A/B Test (`n = 11,043` booked slots) | **No-Show Rate:** `-3.43 pp` (`15.83% -> 12.41%`, 95% CI `[-4.74, -2.11] pp`, `p = 3.46e-7`)<br>**Revenue / Scheduled Booking:** `+₹67.63` (95% CI `[-₹34.26, +₹169.51]`, `p = 0.193`) | **GO (Targeted Rollout)** |
| **Q3 Unexperimented Coimbatore Combo Promo** | TWFE DiD vs. 10 Control Outlets (`n = 93,255` completed visits) | **Revenue / Visit:** `+₹157.99` (`+5.81%`, 95% CI `[+₹64.11, +₹251.88]`, `p = 0.0010`) — **~69% of raw +₹507 jump was seasonal**<br>**No-Show Rate:** `+1.38 pp` worse (`p = 0.0017`) | **EXTEND / REDESIGN** |

---

## 2. Why Our Raw POS Reports Were Misleading (Data Audit)
Before estimating impact, forensic auditing across **317,111 operational rows** revealed three critical distortions:
- **10,755 Hidden No-Shows:** POS reports showed only **4.19%** no-shows because 72% of no-shows were logged as `Cancelled` with `<= 90 minutes` notice or absent-related notes. True baseline no-show rate is **15.19%** (3.6x higher).
- **360 Messy Service Names:** Outlet-specific labels were mapped 100% into 18 canonical services.
- **30,955 Anonymous Walk-Ins (24.04%):** 100% lacked `client_id` and were excluded from booked no-show and retention denominators.

---

## 3. Q4 A/B Test: GO With Segment Targeting (Do Not Give ₹100 Credits to VIPs)
- **Integrity Passed:** Zero Sample Ratio Mismatch (`50.36%` Treatment, appointment `p = 0.452`, client `p = 0.786`); balanced covariates (`max |SMD| = 0.0396`, omnibus `p = 0.668`).
- **Operational Wins:** Completion rate rose **+1.78 pp** (`p = 0.028`), early slot-releasing cancellations rose **+1.64 pp** (`p = 0.003`), and retail product attachment jumped **+3.51 pp** (`26.34% -> 29.84%`, `p = 0.0003`).
- **Critical Segment Finding:**
  - **Non-VIP Booked (`n = 8,440`):** No-shows dropped **-4.67 pp** (`p < 0.0001`), revenue/booking **+₹85.24**.
  - **Mall/TechPark Outlets (`n = 2,742`):** No-shows dropped **-4.70 pp** (`p = 0.0009`) and realized revenue surged **+₹377.69/booking** (`95% CI [+₹161.31, +₹594.08]`, `p = 0.0006`).
  - **VIP Loyalty Members (`n = 2,603`):** **+0.78 pp** no-show change (`p = 0.525`) — VIPs already attend ~90% of slots, making the ₹100 credit pure margin giveaway.
  - **Neighborhood Outlets (`n = 4,219`):** Muted **-1.22 pp** no-show drop (`p = 0.261`) and **-₹84.97** revenue/booking.
- **Action:** **GO** on full rollout for **Non-VIP clients** and **Mall/TechPark & Flagship** outlets; **strip the ₹100 credit for VIPs** (keep free WhatsApp reminder) and run a follow-up reminder-only test in Neighborhood outlets.

---

## 4. Q3 Coimbatore Launch: Seasonal Illusion & Redesign Plan
- **Seasonality Decomposition:** Coimbatore revenue/visit rose **+18.63% (+₹506.91)** in Q3 vs. Q1–Q2, but control outlets in Madurai, Trichy, and Salem simultaneously rose **+13.57% (+₹349.15)** due to Tamil Nadu Aadi/wedding seasonality.
- **Validated Parallel Trends:** Pre-trend event study passed (Revenue joint F `p = 0.441`; No-Show `p = 0.412`), April 1 placebo test was null (`-₹8.10`, `p = 0.857`), and results held across Leave-One-Control-City-Out checks.
- **Segment Winners vs. Losers:** `Spa & Massage` (`+₹259.16`, `p < 0.001`), `Nails & Grooming` (`+₹263.09`, `p = 0.007`), `Hair Color` (`+₹219.17`, `p = 0.010`), and `Mall/TechPark` (`+₹231.08`, `p = 0.0003`) drove all gains; `Skin & Facial` (`-₹55.05`, `p = 0.584`) and `Neighborhood` (`+₹76.69`, `p = 0.055`) did not justify discounting, while promo bookings raised no-shows by **+1.38 pp** (`p = 0.0017`).
- **Action:** **EXTEND / REDESIGN** — retain high-margin Spa/Color/Nails combos; cancel blanket Neighborhood/Facial discounts.

---

## 5. Variance Reduction Velocity Gain (CUPED & Lin 2013)
Applying pre-experiment covariates via **Lin (2013) regression adjustment** cut variance by **21.24%** on scheduled revenue (equivalent to **5.9 days saved** out of a 28-day test, cutting duration to **22.1 days**) and **5.25%** on binary no-shows (**1.5 days saved**). **Standardize CUPED in all future Kovai Aura experiments.**
