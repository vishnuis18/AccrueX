"""Unit tests for Part 6: Parallel batch runner and single-command CLI."""

from __future__ import annotations

import contextlib
import csv
from datetime import date
from decimal import Decimal
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bond_engine.batch.runner import run_batch, run_batch_file
from bond_engine.main import generate_benchmark_bonds, main
from bond_engine.models.bond import Bond, CurvePoint, DayCountConvention


class BatchRunnerTests(unittest.TestCase):
    """Verify sequential and parallel batch execution and deterministic results."""

    def test_mixed_batch_routes_yield_curve_market_price_and_errors(self) -> None:
        bonds = [
            Bond(
                bond_id="YIELD-1",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.10"),
                frequency=1,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2029, 1, 1),
                settlement_date=date(2026, 1, 1),
                day_count=DayCountConvention.THIRTY_360,
                yield_rate=Decimal("0.08"),
            ),
            Bond(
                bond_id="CURVE-1",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.08"),
                frequency=2,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2028, 1, 1),
                settlement_date=date(2026, 1, 1),
                day_count=DayCountConvention.THIRTY_360,
                discount_curve=(
                    CurvePoint(Decimal("0.5"), Decimal("0.08")),
                    CurvePoint(Decimal("2.0"), Decimal("0.08")),
                ),
            ),
            Bond(
                bond_id="MKT-PRICE-1",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.10"),
                frequency=1,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2029, 1, 1),
                settlement_date=date(2026, 1, 1),
                day_count=DayCountConvention.THIRTY_360,
                market_price=Decimal("1000"),
            ),
            Bond(
                bond_id="MISSING-RATE",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.05"),
                frequency=1,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2028, 1, 1),
                settlement_date=date(2026, 1, 1),
            ),
        ]

        batch = run_batch(bonds, workers=1)
        self.assertEqual(batch.total_bonds, 4)
        self.assertEqual(batch.succeeded, 3)
        self.assertEqual(batch.failed, 1)
        self.assertEqual(batch.results[0].pricing.dirty_price_money, Decimal("1051.54"))  # type: ignore[union-attr]
        self.assertEqual(batch.results[1].pricing.dirty_price_money, Decimal("1000.00"))  # type: ignore[union-attr]
        self.assertIsNotNone(batch.results[2].ytm_solve)
        self.assertEqual(batch.results[3].status, "error")

        with self.assertRaises(ValueError):
            run_batch(bonds, workers=1, fail_fast=True)

    def test_parallel_and_sequential_batches_are_bit_identical(self) -> None:
        bonds = generate_benchmark_bonds(32)
        seq = run_batch(bonds, workers=1)
        par = run_batch(bonds, workers=2, parallel_threshold=1, chunk_size=8)

        self.assertEqual(seq.workers_used, 1)
        self.assertEqual(par.workers_used, 2)
        self.assertEqual(seq.total_bonds, par.total_bonds)
        self.assertEqual(seq.total_dirty_value, par.total_dirty_value)
        self.assertEqual(seq.total_clean_value, par.total_clean_value)
        self.assertEqual(seq.average_modified_duration, par.average_modified_duration)

        for left, right in zip(seq.results, par.results):
            self.assertEqual(left.to_dict(), right.to_dict())


class CliTests(unittest.TestCase):
    """Verify CLI flags, JSON/CSV file exports, benchmark mode, and strict exit codes."""

    def test_cli_demo_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--demo", "--format", "json", "--rounded"])

        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["summary"]["succeeded"], 1)
        self.assertEqual(payload["results"][0]["dirty_price"], "1051.54")
        self.assertIn("demand_elasticity", payload["results"][0])

    def test_cli_file_input_to_csv_output_and_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_json = Path(tmpdir) / "input.json"
            out_csv = Path(tmpdir) / "output.csv"
            bad_csv = Path(tmpdir) / "bad.csv"

            in_json.write_text(
                json.dumps(
                    [
                        {
                            "bond_id": "CLI-1",
                            "face_value": "1000",
                            "coupon_rate": "0.10",
                            "frequency": 1,
                            "issue_date": "2026-01-01",
                            "maturity_date": "2029-01-01",
                            "day_count": "30/360",
                            "yield_rate": "0.08",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            bad_csv.write_text(
                "bond_id,face_value,coupon_rate,frequency,issue_date,maturity_date\n"
                "NO-YIELD,1000,0.05,1,2026-01-01,2028-01-01\n",
                encoding="utf-8",
            )

            exit_code = main(
                ["--input", str(in_json), "--output", str(out_csv), "--rounded", "--strict"]
            )
            self.assertEqual(exit_code, 0)
            rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8").splitlines()))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["bond_id"], "CLI-1")
            self.assertEqual(rows[0]["dirty_price"], "1051.54")

            # Verify run_batch_file helper
            file_batch = run_batch_file(in_json, workers=1)
            self.assertEqual(file_batch.succeeded, 1)

            # Strict mode returns 1 on bond evaluation failure
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                strict_code = main(["--input", str(bad_csv), "--strict"])
            self.assertEqual(strict_code, 1)

    def test_cli_benchmark_and_module_invocation(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--benchmark", "20", "--workers", "1"])
        self.assertEqual(code, 0)
        self.assertIn("Total Bonds : 20 (succeeded=20, failed=0)", buf.getvalue())

        proc = subprocess.run(
            [sys.executable, "-m", "bond_engine", "--demo", "--format", "json", "--rounded"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["results"][0]["dirty_price"], "1051.54")


if __name__ == "__main__":
    unittest.main()
