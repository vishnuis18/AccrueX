# High-Precision Bond Pricing Engine

> Deterministic fixed-income valuation, safeguarded YTM root-finding, interest-rate sensitivity, and price elasticity of demand engine engineered in Python (`decimal.Decimal`) with zero external dependencies.

---

## 1. Problem Definition

Fixed-income pricing requires translating bond term sheets, market curves, and demand elasticity parameters into exact present values and risk sensitivities under strict day-count and schedule rules. Naive floating-point math (`float`) or brittle date handling introduces rounding drift, calendar edge-case failures, non-convergence in implied yield solvers, and inconsistent pricing across stress and out-of-sample workloads.

---

## 2. Solution Approach & Use Case

A user or automated evaluation harness supplies bond term sheets (`JSON` or `CSV`), market yield/discount curve data, and demand elasticity inputs through a **single-command CLI/batch runner** (`python -m bond_engine`).

The system:
1. **Validates inputs** strictly and parses numeric fields directly into `Decimal` without binary `float` intermediates.
2. **Builds payment schedules and day-count fractions** (`30/360`, `ACT/360`, `ACT/365`, `ACT/ACT`) with end-of-month preservation and stub proration.
3. **Discounts future cash flows** using controlled 34-digit decimal arithmetic (`Context(prec=34, rounding=ROUND_HALF_EVEN)` via `localcontext`).
4. **Solves implied Yield-to-Maturity (YTM)** via safeguarded Newton-Raphson with automatic bisection fallback, and computes **Duration, Convexity, DV01, and Price Elasticity of Demand**.
5. **Verifies mathematical invariants** across an automated 50-test verification suite and exports deterministic pricing, risk, and throughput telemetry for batch evaluation and live architectural defense.

---

## 3. Architecture & Pipeline

Data flows unidirectionally through modular components backed by two shared foundation layers:

```text
[1. INPUT (JSON/CSV)] → [2. VALIDATOR] → [3. SCHEDULE BUILDER] → [4. PRICING ENGINE] → [5. RISK & ELASTICITY] → [6. OUTPUT / BATCH]
                                                 ▲                        ▲
                                                 │                        │
                                          [Day Count Module]      [Decimal Math Layer]
                                      (30/360, ACT/360/365/ACT)  (34-digit ROUND_HALF_EVEN)
```

### Repository Layout

```text
.
├── SUBMISSION.md
├── examples/
│   ├── sample_bonds.json
│   └── sample_bonds.csv
└── bond_engine/
    ├── __init__.py
    ├── __main__.py                 # Enables `python -m bond_engine`
    ├── main.py                     # Single-command CLI & formatting
    ├── decimal_math.py             # Fixed-context Decimal arithmetic layer
    ├── models/
    │   └── bond.py                 # Bond, CurvePoint, DemandElasticity, DayCountConvention
    ├── io/
    │   ├── reader.py               # JSON (parse_float=Decimal) and CSV loaders
    │   └── validator.py            # Term-sheet & cross-field validation rules
    ├── daycount/
    │   └── conventions.py          # 30/360, ACT/360, ACT/365, ACT/ACT + accrual fractions
    ├── schedule/
    │   └── generator.py            # Backward-anchored schedules, stubs, remaining cash flows
    ├── pricing/
    │   ├── pricer.py               # Flat-yield & piecewise-linear zero-curve discounting
    │   └── yield_solver.py         # Safeguarded Newton-Bisection YTM solver
    ├── risk/
    │   └── sensitivity.py          # Macaulay/Modified Duration, Convexity, DV01, Demand Elasticity
    ├── batch/
    │   └── runner.py               # Deterministic sequential & ProcessPoolExecutor batch runner
    └── tests/
        ├── test_part1_foundation.py
        ├── test_part2_daycount.py
        ├── test_part3_schedule.py
        ├── test_part4_pricing.py
        ├── test_part5_ytm_and_risk.py
        ├── test_part6_batch_and_cli.py
        └── test_part7_invariants.py
```

---

## 4. Core Financial Mathematics & Numerical Safeguards

- **Discounting & Clean/Dirty Pricing:**
  - Present value per future cash flow: $PV_i = \frac{CF_i}{(1 + r_i / f)^{f \cdot t_i}}$ where $f = \max(\text{frequency}, 1)$ and $t_i$ comes from the selected day-count convention.
  - $\text{Dirty Price} = \sum_i PV_i$
  - $\text{Accrued Interest} = \text{Period Coupon} \times \frac{\text{Days Since Last Coupon}}{\text{Days In Period}}$
  - $\text{Clean Price} = \text{Dirty Price} - \text{Accrued Interest}$
- **Market Yield Curves:** Piecewise-linear interpolation on `(tenor_years, zero_rate)` points with flat extrapolation outside curve bounds.
- **Safeguarded YTM Root-Finder:** Maintains a strictly decreasing monotonic bracket $[y_{\text{low}}, y_{\text{high}}] \subset (-f, +\infty)$ around the target dirty/clean price. Analytic Newton-Raphson steps are taken only when they stay strictly inside the bracket and contract smoothly; otherwise, the solver falls back to bisection.
- **Interest-Rate Risk:** Computes exact analytic Macaulay Duration, Modified Duration, Convexity, and DV01 under flat yields, and central parallel-shift effective sensitivities for discount-curve-priced bonds.
- **Price Elasticity of Demand:** Given $(Q_0, P_0, E_d)$, evaluates iso-elastic demand $Q_{\text{iso}}(P) = Q_0 (P / P_0)^{E_d}$, linear point-elasticity demand, yield semi-elasticity of demand ($-E_d \cdot D_{\text{Mod}}$), 1bp yield demand impact, and projected notional volume.

---

## 5. Single-Command Reproducible Execution

All commands run from the workspace root using Python 3.12+ with zero third-party packages:

```bash
# 1. Run the complete unit + invariant test suite (50 tests)
python -m unittest discover -s bond_engine/tests -t . -v

# 2. Run the canonical 3-year reference bond demo (1000 face, 10% coupon, 8% yield -> 1051.54)
python -m bond_engine --demo

# 3. Price a mixed JSON or CSV bond portfolio (flat yield, curve, implied YTM, zero-coupon)
python -m bond_engine -i examples/sample_bonds.json --strict
python -m bond_engine -i examples/sample_bonds.csv --output results.csv --rounded --strict

# 4. Run the built-in 1,000-bond throughput benchmark
python -m bond_engine --benchmark 1000
```

---

## 6. Verification & Benchmark Results

### Automated Test & Invariant Suite
Executed `python -m unittest discover -s bond_engine/tests -t . -v`:
- **Result:** `Ran 50 tests in 0.661s` — **`OK`** (0 failures, 0 errors, 0 skipped).
- **Verified Invariants:**
  - Exact decimal arithmetic isolated from caller `decimal.getcontext()` precision changes and binary float drift.
  - Strict yield monotonicity and convexity across `-10%` to `+35%` rate regimes and all conventions (`30/360`, `ACT/360`, `ACT/365`, `ACT/ACT`).
  - Round-trip YTM parity (`Price -> Solve YTM -> Re-price`) across `-35%` to `+75%` yields, clean/dirty targets, zero-coupon bonds, stubs, and 1-day-to-maturity bonds.
  - Clean/dirty/accrued identity (`Clean + Accrued == Dirty`) and accrued monotonicity across coupon periods.
  - Par/premium/discount coupon-vs-yield ordering across annual, semi-annual, quarterly, and monthly schedules.
  - Demand elasticity invariants (unit-elastic constant notional expenditure, zero-elasticity invariance, curve-shift demand monotonicity).
  - Bit-identical outputs between sequential (`workers=1`) and multi-process (`ProcessPoolExecutor`) execution.

### Observed Throughput Benchmark (`1,000` Mixed Bonds)
Run with `python -m bond_engine --benchmark 1000`:
- **Sequential (`--workers 1`):** `0.944534 s` (**1,058.72 bonds/s**) — `Total Dirty: 918159.46`, `Total Clean: 910068.60`, `Avg ModDur: 5.1590 yrs`.
- **Parallel (`16` workers):** `0.541151 s` (**1,847.91 bonds/s**) — `Total Dirty: 918159.46`, `Total Clean: 910068.60`, `Avg ModDur: 5.1590 yrs` (bit-identical totals).

---

## 7. Aligned Resume & Portfolio Blurb

- Built a deterministic **High-Precision Bond Pricing Engine** in **Python** handling bond term sheets, day-count conventions (`30/360`, `ACT/360`, `ACT/365`, `ACT/ACT`), cash-flow schedules, discount curves, dirty/clean pricing, YTM root-finding, interest-rate risk (Duration, Convexity, DV01), and price elasticity of demand.
- Engineered an isolated 34-digit `decimal.Decimal` math layer (`Context` + `ROUND_HALF_EVEN`) and a safeguarded Newton-Bisection solver to eliminate floating-point rounding drift and guarantee convergence across negative yields, zero-coupons, stubs, and near-maturity edge cases.
- Implemented parallel batch processing (`ProcessPoolExecutor`) and a 50-test automated invariant suite (monotonicity, round-trip YTM parity, clean/dirty identity, curve consistency, and adversarial inputs) runnable via a single CLI command with zero external dependencies.
