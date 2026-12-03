"""Parallel and sequential batch bond evaluation runner with deterministic ordering."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import os
from pathlib import Path
import time
from typing import Any

from bond_engine.decimal_math import ZERO, dec_add, dec_div, quantize_money
from bond_engine.io.reader import read_bonds
from bond_engine.models.bond import Bond, BondValidationError
from bond_engine.pricing.pricer import PricingResult, price_bond
from bond_engine.pricing.yield_solver import YieldSolveResult, solve_ytm
from bond_engine.risk.sensitivity import RiskMetrics, compute_risk_metrics


@dataclass(frozen=True)
class BondEvaluationTask:
    """Picklable input unit for parallel batch evaluation."""

    index: int
    bond: Bond
    price_type: str = "dirty"
    elasticity_price_basis: str = "dirty"


@dataclass(frozen=True)
class BondEvaluationResult:
    """Aggregated valuation, YTM solve, and risk output for a single bond."""

    index: int
    bond_id: str
    status: str
    pricing: PricingResult | None = None
    risk: RiskMetrics | None = None
    ytm_solve: YieldSolveResult | None = None
    error: str | None = None

    def to_dict(self, *, rounded: bool = False) -> dict[str, Any]:
        """Serialize evaluation metrics using exact decimal strings (never floats)."""
        if self.status != "ok" or self.pricing is None or self.risk is None:
            return {
                "index": self.index,
                "bond_id": self.bond_id,
                "status": self.status,
                "error": self.error,
            }

        dirty = quantize_money(self.pricing.dirty_price) if rounded else self.pricing.dirty_price
        clean = quantize_money(self.pricing.clean_price) if rounded else self.pricing.clean_price
        accrued = (
            quantize_money(self.pricing.accrued_interest)
            if rounded
            else self.pricing.accrued_interest
        )

        payload: dict[str, Any] = {
            "index": self.index,
            "bond_id": self.bond_id,
            "status": self.status,
            "settlement_date": self.pricing.settlement_date.isoformat(),
            "pricing_mode": self.pricing.pricing_mode,
            "yield_rate": str(self.pricing.yield_rate) if self.pricing.yield_rate is not None else None,
            "dirty_price": str(dirty),
            "clean_price": str(clean),
            "accrued_interest": str(accrued),
            "macaulay_duration": str(self.risk.macaulay_duration),
            "modified_duration": str(self.risk.modified_duration),
            "convexity": str(self.risk.convexity),
            "dv01": str(self.risk.dv01),
            "cash_flow_count": len(self.pricing.schedule.cash_flows),
        }

        if self.ytm_solve is not None:
            payload["ytm_solve"] = {
                "target_price": str(self.ytm_solve.target_price),
                "price_type": self.ytm_solve.price_type,
                "solved_yield_rate": str(self.ytm_solve.yield_rate),
                "residual": str(self.ytm_solve.residual),
                "iterations": self.ytm_solve.iterations,
                "newton_steps": self.ytm_solve.newton_steps,
                "bisection_steps": self.ytm_solve.bisection_steps,
                "converged": self.ytm_solve.converged,
            }

        if self.risk.elasticity is not None:
            el = self.risk.elasticity
            payload["demand_elasticity"] = {
                "evaluated_price": str(el.evaluated_price),
                "price_basis": el.price_basis,
                "price_change_pct": str(el.price_change_pct),
                "iso_elastic_demand": str(el.iso_elastic_demand),
                "linear_demand": str(el.linear_demand),
                "yield_semi_elasticity_of_demand": str(el.yield_semi_elasticity_of_demand),
                "demand_change_per_1bp_yield": str(el.demand_change_per_1bp_yield),
                "projected_notional_volume": str(el.projected_notional_volume),
            }

        return payload


@dataclass(frozen=True)
class BatchRunResult:
    """Batch evaluation outputs and deterministic aggregate performance telemetry."""

    results: tuple[BondEvaluationResult, ...]
    total_bonds: int
    succeeded: int
    failed: int
    workers_used: int
    elapsed_seconds: Decimal
    throughput_bonds_per_sec: Decimal
    total_dirty_value: Decimal
    total_clean_value: Decimal
    average_modified_duration: Decimal

    def to_dict(self, *, rounded: bool = False) -> dict[str, Any]:
        """Serialize batch summary and per-bond records using exact decimal strings."""
        total_dirty = quantize_money(self.total_dirty_value) if rounded else self.total_dirty_value
        total_clean = quantize_money(self.total_clean_value) if rounded else self.total_clean_value
        return {
            "summary": {
                "total_bonds": self.total_bonds,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "workers_used": self.workers_used,
                "elapsed_seconds": str(self.elapsed_seconds),
                "throughput_bonds_per_sec": str(self.throughput_bonds_per_sec),
                "total_dirty_value": str(total_dirty),
                "total_clean_value": str(total_clean),
                "average_modified_duration": str(self.average_modified_duration),
            },
            "results": [item.to_dict(rounded=rounded) for item in self.results],
        }


def evaluate_bond(
    bond: Bond,
    *,
    index: int = 0,
    price_type: str = "dirty",
    elasticity_price_basis: str = "dirty",
) -> BondEvaluationResult:
    """Run full pricing, optional YTM solve, and risk/elasticity pipeline for one Bond."""
    try:
        ytm_solve: YieldSolveResult | None = None

        if bond.discount_curve is not None or bond.yield_rate is not None:
            pricing = price_bond(bond)
            if bond.market_price is not None:
                ytm_solve = solve_ytm(
                    bond,
                    target_price=bond.market_price,
                    price_type=price_type,
                )
        elif bond.market_price is not None:
            ytm_solve = solve_ytm(
                bond,
                target_price=bond.market_price,
                price_type=price_type,
            )
            pricing = price_bond(bond, yield_rate=ytm_solve.yield_rate)
        else:
            raise BondValidationError(
                f"Bond {bond.bond_id!r} requires yield_rate, discount_curve, or market_price"
            )

        risk = compute_risk_metrics(
            bond,
            pricing_result=pricing,
            elasticity_price_basis=elasticity_price_basis,
        )
        return BondEvaluationResult(
            index=index,
            bond_id=bond.bond_id,
            status="ok",
            pricing=pricing,
            risk=risk,
            ytm_solve=ytm_solve,
        )
    except Exception as exc:
        return BondEvaluationResult(
            index=index,
            bond_id=bond.bond_id,
            status="error",
            error=str(exc),
        )


def _evaluate_task(task: BondEvaluationTask) -> BondEvaluationResult:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    return evaluate_bond(
        task.bond,
        index=task.index,
        price_type=task.price_type,
        elasticity_price_basis=task.elasticity_price_basis,
    )


def run_batch(
    bonds: Iterable[Bond],
    *,
    workers: int | None = None,
    chunk_size: int = 64,
    parallel_threshold: int = 200,
    price_type: str = "dirty",
    elasticity_price_basis: str = "dirty",
    fail_fast: bool = False,
) -> BatchRunResult:
    """Evaluate a sequence of bonds deterministically, sequentially or in parallel."""
    bond_list = list(bonds)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if workers is not None and workers < 0:
        raise ValueError(f"workers must be >= 0, got {workers}")

    tasks = [
        BondEvaluationTask(
            index=idx,
            bond=bond,
            price_type=price_type,
            elasticity_price_basis=elasticity_price_basis,
        )
        for idx, bond in enumerate(bond_list)
    ]

    cpu_count = os.cpu_count() or 1
    requested_workers = cpu_count if (workers is None or workers == 0) else workers

    use_parallel = (
        len(tasks) >= parallel_threshold
        and requested_workers > 1
        and len(tasks) > 1
    )
    actual_workers = min(requested_workers, len(tasks)) if use_parallel else 1

    start_ns = time.perf_counter_ns()
    if use_parallel:
        effective_chunk = max(1, min(chunk_size, len(tasks) // actual_workers or 1))
        with ProcessPoolExecutor(max_workers=actual_workers) as pool:
            raw_results = list(pool.map(_evaluate_task, tasks, chunksize=effective_chunk))
    else:
        raw_results = [_evaluate_task(task) for task in tasks]
    elapsed_ns = max(time.perf_counter_ns() - start_ns, 1)

    ordered_results = tuple(sorted(raw_results, key=lambda r: r.index))

    if fail_fast:
        first_err = next((r for r in ordered_results if r.status != "ok"), None)
        if first_err is not None:
            raise ValueError(
                f"Batch failed on bond[{first_err.index}] ({first_err.bond_id}): {first_err.error}"
            )

    succeeded = 0
    failed = 0
    total_dirty = ZERO
    total_clean = ZERO
    sum_mod_dur = ZERO

    for item in ordered_results:
        if item.status == "ok" and item.pricing is not None and item.risk is not None:
            succeeded += 1
            total_dirty = dec_add(total_dirty, item.pricing.dirty_price)
            total_clean = dec_add(total_clean, item.pricing.clean_price)
            sum_mod_dur = dec_add(sum_mod_dur, item.risk.modified_duration)
        else:
            failed += 1

    elapsed_seconds = dec_div(Decimal(elapsed_ns), Decimal("1000000000"))
    throughput = (
        dec_div(Decimal(len(ordered_results)), elapsed_seconds)
        if ordered_results and elapsed_seconds > ZERO
        else ZERO
    )
    avg_mod_dur = dec_div(sum_mod_dur, Decimal(succeeded)) if succeeded > 0 else ZERO

    return BatchRunResult(
        results=ordered_results,
        total_bonds=len(ordered_results),
        succeeded=succeeded,
        failed=failed,
        workers_used=actual_workers,
        elapsed_seconds=elapsed_seconds,
        throughput_bonds_per_sec=throughput,
        total_dirty_value=total_dirty,
        total_clean_value=total_clean,
        average_modified_duration=avg_mod_dur,
    )


def run_batch_file(
    input_path: str | Path,
    *,
    workers: int | None = None,
    chunk_size: int = 64,
    parallel_threshold: int = 200,
    price_type: str = "dirty",
    elasticity_price_basis: str = "dirty",
    fail_fast: bool = False,
) -> BatchRunResult:
    """Read bonds from a JSON or CSV file and evaluate them as a deterministic batch."""
    bonds: Sequence[Bond] = read_bonds(input_path)
    return run_batch(
        bonds,
        workers=workers,
        chunk_size=chunk_size,
        parallel_threshold=parallel_threshold,
        price_type=price_type,
        elasticity_price_basis=elasticity_price_basis,
        fail_fast=fail_fast,
    )
