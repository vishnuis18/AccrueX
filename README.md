# AccrueX

**Deterministic High-Precision Bond Pricing, Risk & Demand Elasticity Engine** built in pure Python (`decimal.Decimal`) with zero external dependencies.

---

## Overview

**AccrueX** (`bond_engine`) translates fixed-income term sheets, discount curves, and demand elasticity parameters into exact valuations, implied yields, and rate sensitivities without binary IEEE-754 floating-point drift.

### Key Features

- **Isolated 34-Digit Decimal Arithmetic:** Every financial calculation runs inside a fixed `Context(prec=34, rounding=ROUND_HALF_EVEN)` via `localcontext` (`bond_engine/decimal_math.py`), rejecting raw `float` inputs by default.
- **Day-Count & Schedule Engine:** Supports `30/360`, `ACT/360`, `ACT/365`, and `ACT/ACT` with backward-anchored coupon dates, end-of-month preservation, stub proration, and zero-coupon (`frequency=0`) schedules.
- **Flexible Valuation Modes:** Prices bonds from a flat `yield_rate`, a piecewise-linear `discount_curve` (with flat boundary extrapolation), or an observed `market_price`.
- **Safeguarded YTM Solver:** Combines analytic Newton-Raphson with strict monotonic bracketing and automatic bisection fallback (`solve_ytm`) to converge reliably across negative yields, stubs, zero-coupons, and near-maturity bonds.
- **Interest-Rate Risk & Demand Elasticity:** Computes Macaulay Duration, Modified Duration, Convexity, and DV01 (exact analytic under flat yields; central parallel curve shifts under discount curves), along with iso-elastic demand, linear point-elasticity demand, yield semi-elasticity ($-E_d \cdot D_{\text{Mod}}$), 1bp demand impact, and projected notional volume.
- **Batch Processing & CLI:** Evaluates JSON (`parse_float=Decimal`) and CSV portfolios via a single CLI (`python -m bond_engine`) with deterministic sequential and `ProcessPoolExecutor` parallel execution.

---

## Architecture & Project Layout

```text
[Input (JSON/CSV)] ─▶ [Validator] ─▶ [Schedule Builder] ─▶ [Pricing / YTM] ─▶ [Risk & Elasticity] ─▶ [Table / JSON / CSV]
                                             ▲                     ▲
                                             │                     │
                                      [Day Count]           [34-Digit Decimal]
```

```text
.
├── SUBMISSION.md                   # Detailed math formulations & design summary
├── examples/
│   ├── sample_bonds.json           # Sample mixed JSON portfolio (flat, curve, YTM, zero-coupon)
│   └── sample_bonds.csv            # Sample mixed CSV portfolio
└── bond_engine/
    ├── __init__.py
    ├── __main__.py                 # Enables `python -m bond_engine`
    ├── main.py                     # CLI entry point & table/JSON/CSV formatters
    ├── decimal_math.py             # Fixed-context Decimal math & rounding layer
    ├── models/
    │   └── bond.py                 # Bond, CurvePoint, DemandElasticity, DayCountConvention
    ├── io/
    │   ├── reader.py               # JSON (parse_float=Decimal) and CSV loaders
    │   └── validator.py            # Field & cross-field term-sheet validation
    ├── daycount/
    │   └── conventions.py          # 30/360, ACT/360, ACT/365, ACT/ACT year & accrual fractions
    ├── schedule/
    │   └── generator.py            # Payment dates, stubs, remaining future cash flows
    ├── pricing/
    │   ├── pricer.py               # Curve interpolation, discounting, clean/dirty/accrued prices
    │   └── yield_solver.py         # Safeguarded Newton-Bisection YTM root-finder
    ├── risk/
    │   └── sensitivity.py          # Duration, Convexity, DV01, Demand Elasticity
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

## Requirements

- **Python 3.12+**
- **Zero third-party packages** (standard library only)

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/vishnuis18/AccrueX.git
cd AccrueX

# Run the built-in 3-year reference bond demo (1000 face, 10% coupon, 8% yield -> 1051.54)
python -m bond_engine --demo

# Evaluate the sample JSON or CSV portfolios
python -m bond_engine -i examples/sample_bonds.json --strict
python -m bond_engine -i examples/sample_bonds.csv -o results.csv --rounded --strict

# Run the 1,000-bond throughput benchmark
python -m bond_engine --benchmark 1000
```

### Sample Output (`--demo`)

```text
High-Precision Bond Pricing Engine — Batch Summary
  Total Bonds : 1 (succeeded=1, failed=0)
  Workers     : 1
  Elapsed     : 0.000232 s
  Throughput  : 4301.08 bonds/s
  Total Dirty : 1051.54
  Total Clean : 1051.54
  Avg ModDur  : 2.5392 yrs

ID               Status         Dirty        Clean    Accrued    ModDur      DV01      Demand
--------------------------------------------------------------------------------------------
DEMO-REF-3Y      OK           1051.54      1051.54       0.00    2.5392    0.2670      927.39
```

---

## CLI Reference

```bash
python -m bond_engine [SOURCE] [OPTIONS]
```

| Flag | Description |
| :--- | :--- |
| `-i, --input PATH` | Path to an input `.json` or `.csv` bond file |
| `--demo` | Evaluate the reference 3-year 10% coupon / 8% yield bond |
| `--benchmark N` | Generate and evaluate `N` synthetic mixed bonds |
| `-o, --output PATH` | Write output to a `.json` or `.csv` file |
| `-f, --format {table,json,csv}` | Output format (defaults to `table`, or inferred from `--output`) |
| `-w, --workers N` | Worker processes (`1` for sequential, `0` or omitted for auto CPU count) |
| `--parallel-threshold N` | Minimum batch size before spawning worker processes (default: `200`) |
| `--price-type {dirty,clean}` | Price basis used when solving YTM from `market_price` (default: `dirty`) |
| `--elasticity-basis {dirty,clean}` | Price basis used for demand elasticity metrics (default: `dirty`) |
| `--rounded` | Round monetary outputs to 2 decimal places in JSON/CSV exports |
| `--strict` | Exit with code `1` if any bond fails evaluation |

---

## Input Formats

- **Required fields:** `face_value`, `coupon_rate`, `frequency` (`0`, `1`, `2`, `4`, `12`), `issue_date`, `maturity_date` (ISO `YYYY-MM-DD`).
- **Day-count conventions:** `30/360`, `ACT/360`, `ACT/365` (default), `ACT/ACT`.
- **Valuation target:** Supply `yield_rate`, `discount_curve` (`[{"tenor_years": ..., "zero_rate": ...}]` in JSON or `1.0:0.065;3.0:0.070` in CSV), or `market_price` (triggers YTM solving).

See [examples/sample_bonds.json](examples/sample_bonds.json) and [examples/sample_bonds.csv](examples/sample_bonds.csv) for ready-to-run examples covering corporate, curve-priced, implied-YTM, and zero-coupon bonds.

---

## Python API Usage

```python
from datetime import date
from decimal import Decimal

from bond_engine.models.bond import Bond, DayCountConvention, DemandElasticity
from bond_engine.pricing.pricer import price_bond
from bond_engine.pricing.yield_solver import solve_ytm
from bond_engine.risk.sensitivity import compute_risk_metrics

bond = Bond(
    bond_id="CORP-REF-3Y",
    face_value=Decimal("1000"),
    coupon_rate=Decimal("0.10"),
    frequency=1,
    issue_date=date(2026, 1, 1),
    maturity_date=date(2029, 1, 1),
    settlement_date=date(2026, 1, 1),
    day_count=DayCountConvention.THIRTY_360,
    yield_rate=Decimal("0.08"),
    demand_elasticity=DemandElasticity(
        base_demand=Decimal("1000"),
        reference_price=Decimal("1000"),
        elasticity_coefficient=Decimal("-1.5"),
    ),
)

pricing = price_bond(bond)
risk = compute_risk_metrics(bond, pricing)
ytm = solve_ytm(bond, target_price=pricing.dirty_price, price_type="dirty")

print("Dirty Price:", pricing.dirty_price_money)
print("Modified Duration:", risk.modified_duration)
print("DV01:", risk.dv01)
print("Solved YTM:", ytm.yield_rate)
```

---

## Testing

Run the full 50-test unit and mathematical invariant verification suite:

```bash
python -m unittest discover -s bond_engine/tests -t . -v
```

Latest run: `Ran 50 tests in 0.824s` — `OK`.

For detailed mathematical derivations and benchmark notes, see [SUBMISSION.md](SUBMISSION.md).
