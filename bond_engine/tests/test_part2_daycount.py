"""Unit tests for Part 2: Day-count conventions and accrual fractions."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import unittest

from bond_engine.daycount.conventions import accrual_fraction, day_count, year_fraction
from bond_engine.decimal_math import ONE, ZERO, approx_equal, dec_add, dec_div
from bond_engine.models.bond import DayCountConvention


class DayCountTests(unittest.TestCase):
    """Verify exact Decimal day counts and year fractions across conventions."""

    def test_thirty_360_standard_and_month_end(self) -> None:
        self.assertEqual(day_count(date(2026, 1, 1), date(2027, 1, 1), "30/360"), 360)
        self.assertEqual(year_fraction(date(2026, 1, 1), date(2027, 1, 1), "30/360"), ONE)
        self.assertEqual(
            year_fraction(date(2026, 1, 1), date(2026, 7, 1), DayCountConvention.THIRTY_360),
            Decimal("0.5"),
        )

        # D1=31 clamps to 30, and D2=31 clamps to 30 when D1=30
        self.assertEqual(day_count(date(2026, 1, 31), date(2026, 3, 31), "30/360"), 60)
        self.assertEqual(day_count(date(2026, 1, 31), date(2026, 2, 28), "30/360"), 28)

        # D2=31 stays 31 when D1 < 30
        self.assertEqual(day_count(date(2026, 1, 15), date(2026, 1, 31), "30/360"), 16)

    def test_act_360_and_act_365(self) -> None:
        d1, d2 = date(2026, 1, 1), date(2026, 7, 1)  # 181 actual days
        self.assertEqual(day_count(d1, d2, "ACT/360"), 181)
        self.assertEqual(year_fraction(d1, d2, "ACT/360"), dec_div(181, 360))
        self.assertEqual(year_fraction(d1, d2, "ACT/365"), dec_div(181, 365))

        # Full non-leap year vs leap year
        self.assertEqual(year_fraction(date(2026, 1, 1), date(2027, 1, 1), "ACT/365"), ONE)
        self.assertEqual(
            year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365"),
            dec_div(366, 365),
        )

    def test_act_act_isda_leap_and_cross_year(self) -> None:
        # Full non-leap and full leap calendar years both equal exactly 1
        self.assertEqual(year_fraction(date(2026, 1, 1), date(2027, 1, 1), "ACT/ACT"), ONE)
        self.assertEqual(year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT"), ONE)

        # Cross-year boundary: 2024 (366-day) + 2025 (365-day)
        expected_cross = dec_add(dec_div(184, 366), dec_div(181, 365))
        actual_cross = year_fraction(date(2024, 7, 1), date(2025, 7, 1), "ACT/ACT")
        self.assertTrue(approx_equal(actual_cross, expected_cross, Decimal("1e-30")))

        # Multi-year span across 2023 -> 2026 (includes full leap year 2024 + full 2025)
        expected_multi = dec_add(
            dec_add(dec_div((date(2024, 1, 1) - date(2023, 6, 15)).days, 365), Decimal("2")),
            dec_div((date(2026, 3, 10) - date(2026, 1, 1)).days, 365),
        )
        actual_multi = year_fraction(date(2023, 6, 15), date(2026, 3, 10), "ACT/ACT")
        self.assertTrue(approx_equal(actual_multi, expected_multi, Decimal("1e-30")))

    def test_additivity_invariant_for_actual_conventions(self) -> None:
        d1, d2, d3 = date(2024, 2, 15), date(2024, 11, 20), date(2026, 4, 5)
        for conv in (
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365,
            DayCountConvention.ACT_ACT,
        ):
            lhs = dec_add(year_fraction(d1, d2, conv), year_fraction(d2, d3, conv))
            rhs = year_fraction(d1, d3, conv)
            self.assertTrue(
                approx_equal(lhs, rhs, Decimal("1e-30")),
                msg=f"Additivity failed for {conv.value}: {lhs} != {rhs}",
            )

    def test_same_date_returns_zero(self) -> None:
        dt = date(2026, 5, 1)
        for conv in DayCountConvention:
            self.assertEqual(day_count(dt, dt, conv), 0)
            self.assertEqual(year_fraction(dt, dt, conv), ZERO)

    def test_accrual_fraction(self) -> None:
        last_dt = date(2026, 1, 1)
        next_dt = date(2026, 7, 1)
        self.assertEqual(accrual_fraction(last_dt, last_dt, next_dt, "30/360"), ZERO)
        self.assertEqual(accrual_fraction(last_dt, next_dt, next_dt, "ACT/365"), ONE)

        # 30/360 mid-period: Jan 1 -> Apr 1 is 90 days out of 180 = 0.5
        self.assertEqual(
            accrual_fraction(last_dt, date(2026, 4, 1), next_dt, "30/360"),
            Decimal("0.5"),
        )
        # ACT/365 mid-period: 90 actual days out of 181 actual days
        self.assertEqual(
            accrual_fraction(last_dt, date(2026, 4, 1), next_dt, "ACT/365"),
            dec_div(90, 181),
        )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            year_fraction(date(2027, 1, 1), date(2026, 1, 1), "30/360")

        with self.assertRaises(TypeError):
            year_fraction(datetime(2026, 1, 1), date(2027, 1, 1), "ACT/365")  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            accrual_fraction(date(2026, 1, 1), date(2026, 8, 1), date(2026, 7, 1), "ACT/365")

        with self.assertRaises(ValueError):
            accrual_fraction(date(2026, 1, 30), date(2026, 1, 31), date(2026, 1, 31), "30/360")


if __name__ == "__main__":
    unittest.main()
