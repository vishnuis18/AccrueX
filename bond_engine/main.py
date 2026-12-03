"""Single-command CLI entry point for the High-Precision Bond Pricing Engine."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal
import io
import json
from pathlib import Path
import sys
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bond_engine.batch.runner import BatchRunResult, BondEvaluationResult, run_batch, run_batch_file
from bond_engine.decimal_math import dec_add, dec_mul, dec_sub, quantize, quantize_money
from bond_engine.models.bond import (
    Bond,
    BondValidationError,
    CurvePoint,
    DayCountConvention,
    DemandElasticity,
)

CSV_COLUMNS = (
    "index",
    "bond_id",
    "status",
    "pricing_mode",
    "yield_rate",
    "dirty_price",
    "clean_price",
    "accrued_interest",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "solved_yield_rate",
    "iso_elastic_demand",
    "yield_semi_elasticity_of_demand",
    "error",
)


def build_demo_bond() -> Bond:
    """Create the canonical 3-year 10% coupon / 8% yield reference bond."""
    return Bond(
        bond_id="DEMO-REF-3Y",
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


def generate_benchmark_bonds(count: int) -> list[Bond]:
    """Generate `count` deterministic mixed bonds across conventions, curves, and regimes."""
    if count < 1:
        raise ValueError(f"benchmark count must be >= 1, got {count}")

    conventions = (
        DayCountConvention.THIRTY_360,
        DayCountConvention.ACT_365,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_ACT,
    )
    frequencies = (1, 2, 4, 0)
    bonds: list[Bond] = []

    for idx in range(count):
        conv = conventions[idx % len(conventions)]
        freq = frequencies[idx % len(frequencies)]
        years = 2 + (idx % 10)
        coupon = Decimal("0") if freq == 0 else Decimal(f"0.0{4 + (idx % 6)}")
        yield_val = dec_add("0.04", dec_mul(idx % 50, "0.001"))
        use_curve = (idx % 7 == 0)

        curve = (
            (
                CurvePoint(Decimal("1.0"), dec_sub(yield_val, "0.005")),
                CurvePoint(Decimal("5.0"), yield_val),
                CurvePoint(Decimal("12.0"), dec_add(yield_val, "0.005")),
            )
            if use_curve
            else None
        )

        bonds.append(
            Bond(
                bond_id=f"BENCH-{idx + 1:05d}",
                face_value=Decimal("1000"),
                coupon_rate=coupon,
                frequency=freq,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2026 + years, 1, 1),
                settlement_date=date(2026, 4, 1),
                day_count=conv,
                yield_rate=None if use_curve else yield_val,
                discount_curve=curve,
                demand_elasticity=DemandElasticity(
                    base_demand=Decimal("1000"),
                    reference_price=Decimal("1000"),
                    elasticity_coefficient=Decimal("-1.25"),
                ),
            )
        )

    return bonds


def _format_decimal(value: Decimal | None, places: int = 4) -> str:
    if value is None:
        return "-"
    return str(quantize(value, Decimal(1).scaleb(-places)))


def format_json_output(batch: BatchRunResult, *, rounded: bool = False) -> str:
    """Format BatchRunResult as deterministic pretty-printed JSON."""
    return json.dumps(batch.to_dict(rounded=rounded), indent=2)


def format_csv_output(batch: BatchRunResult, *, rounded: bool = False) -> str:
    """Format BatchRunResult rows as CSV."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()

    for item in batch.results:
        if item.status != "ok" or item.pricing is None or item.risk is None:
            writer.writerow(
                {
                    "index": item.index,
                    "bond_id": item.bond_id,
                    "status": item.status,
                    "error": item.error or "",
                }
            )
            continue

        dirty = quantize_money(item.pricing.dirty_price) if rounded else item.pricing.dirty_price
        clean = quantize_money(item.pricing.clean_price) if rounded else item.pricing.clean_price
        accrued = (
            quantize_money(item.pricing.accrued_interest)
            if rounded
            else item.pricing.accrued_interest
        )
        el = item.risk.elasticity

        writer.writerow(
            {
                "index": item.index,
                "bond_id": item.bond_id,
                "status": item.status,
                "pricing_mode": item.pricing.pricing_mode,
                "yield_rate": str(item.pricing.yield_rate) if item.pricing.yield_rate is not None else "",
                "dirty_price": str(dirty),
                "clean_price": str(clean),
                "accrued_interest": str(accrued),
                "macaulay_duration": str(item.risk.macaulay_duration),
                "modified_duration": str(item.risk.modified_duration),
                "convexity": str(item.risk.convexity),
                "dv01": str(item.risk.dv01),
                "solved_yield_rate": str(item.ytm_solve.yield_rate) if item.ytm_solve is not None else "",
                "iso_elastic_demand": str(el.iso_elastic_demand) if el is not None else "",
                "yield_semi_elasticity_of_demand": (
                    str(el.yield_semi_elasticity_of_demand) if el is not None else ""
                ),
                "error": "",
            }
        )

    return buf.getvalue()


def format_table_output(
    batch: BatchRunResult,
    *,
    rounded: bool = True,
    max_rows: int = 25,
) -> str:
    """Format a human-readable summary table and performance report."""
    lines: list[str] = [
        "High-Precision Bond Pricing Engine — Batch Summary",
        f"  Total Bonds : {batch.total_bonds} (succeeded={batch.succeeded}, failed={batch.failed})",
        f"  Workers     : {batch.workers_used}",
        f"  Elapsed     : {_format_decimal(batch.elapsed_seconds, 6)} s",
        f"  Throughput  : {_format_decimal(batch.throughput_bonds_per_sec, 2)} bonds/s",
        f"  Total Dirty : {quantize_money(batch.total_dirty_value) if rounded else batch.total_dirty_value}",
        f"  Total Clean : {quantize_money(batch.total_clean_value) if rounded else batch.total_clean_value}",
        f"  Avg ModDur  : {_format_decimal(batch.average_modified_duration, 4)} yrs",
        "",
        f"{'ID':<16} {'Status':<7} {'Dirty':>12} {'Clean':>12} {'Accrued':>10} {'ModDur':>9} {'DV01':>9} {'Demand':>11}",
        "-" * 92,
    ]

    shown = batch.results[:max_rows]
    for item in shown:
        if item.status != "ok" or item.pricing is None or item.risk is None:
            lines.append(f"{item.bond_id:<16} {'ERROR':<7} {item.error or ''}")
            continue
        dirty = quantize_money(item.pricing.dirty_price) if rounded else _format_decimal(item.pricing.dirty_price, 4)
        clean = quantize_money(item.pricing.clean_price) if rounded else _format_decimal(item.pricing.clean_price, 4)
        accrued = quantize_money(item.pricing.accrued_interest) if rounded else _format_decimal(item.pricing.accrued_interest, 4)
        mod_dur = _format_decimal(item.risk.modified_duration, 4)
        dv01 = _format_decimal(item.risk.dv01, 4)
        demand = (
            _format_decimal(item.risk.elasticity.iso_elastic_demand, 2)
            if item.risk.elasticity is not None
            else "-"
        )
        lines.append(
            f"{item.bond_id:<16} {'OK':<7} {str(dirty):>12} {str(clean):>12} "
            f"{str(accrued):>10} {mod_dur:>9} {dv01:>9} {demand:>11}"
        )

    remaining = len(batch.results) - len(shown)
    if remaining > 0:
        lines.append(f"... ({remaining} additional rows omitted from table; use --format json or csv for full export)")

    return "\n".join(lines)


def _resolve_output_format(explicit_format: str | None, output_path: str | None) -> str:
    if explicit_format is not None:
        return explicit_format
    if output_path is not None:
        suffix = Path(output_path).suffix.lower()
        if suffix == ".json":
            return "json"
        if suffix == ".csv":
            return "csv"
    return "table"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bond_engine",
        description="Deterministic High-Precision Bond Pricing & Risk Engine CLI",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "-i",
        "--input",
        help="Path to input .json or .csv bond file",
    )
    source_group.add_argument(
        "--demo",
        action="store_true",
        help="Run the reference 3-year 10%% coupon / 8%% yield bond demo",
    )
    source_group.add_argument(
        "--benchmark",
        type=int,
        metavar="N",
        help="Generate and evaluate N synthetic bonds to measure batch throughput",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional output file path (.json or .csv)",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("table", "json", "csv"),
        default=None,
        help="Output format (defaults to table on stdout, or inferred from --output)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=None,
        help="Worker processes (1 for sequential, 0 or omitted for auto CPU count)",
    )
    parser.add_argument(
        "--parallel-threshold",
        type=int,
        default=200,
        help="Minimum batch size before spawning worker processes (default: 200)",
    )
    parser.add_argument(
        "--price-type",
        choices=("dirty", "clean"),
        default="dirty",
        help="Price basis when solving YTM from market_price (default: dirty)",
    )
    parser.add_argument(
        "--elasticity-basis",
        choices=("dirty", "clean"),
        default="dirty",
        help="Price basis for demand elasticity calculations (default: dirty)",
    )
    parser.add_argument(
        "--rounded",
        action="store_true",
        help="Round monetary outputs to 2 decimal places in JSON/CSV exports",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any bond fails evaluation",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.input and not args.demo and args.benchmark is None:
        parser.print_help()
        return 0

    try:
        if args.input:
            batch = run_batch_file(
                args.input,
                workers=args.workers,
                parallel_threshold=args.parallel_threshold,
                price_type=args.price_type,
                elasticity_price_basis=args.elasticity_basis,
            )
        elif args.demo:
            batch = run_batch(
                [build_demo_bond()],
                workers=1,
                price_type=args.price_type,
                elasticity_price_basis=args.elasticity_basis,
            )
        else:
            bonds = generate_benchmark_bonds(args.benchmark)
            batch = run_batch(
                bonds,
                workers=args.workers,
                parallel_threshold=args.parallel_threshold,
                price_type=args.price_type,
                elasticity_price_basis=args.elasticity_basis,
            )
    except (BondValidationError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_format = _resolve_output_format(args.format, args.output)
    if out_format == "json":
        rendered = format_json_output(batch, rounded=args.rounded)
    elif out_format == "csv":
        rendered = format_csv_output(batch, rounded=args.rounded)
    else:
        rendered = format_table_output(batch, rounded=True)

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)

    if args.strict and batch.failed > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
