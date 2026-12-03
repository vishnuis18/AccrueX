"""Unit tests for Part 3: Coupon and cash-flow schedule builder."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import unittest

from bond_engine.decimal_math import ONE, ZERO, dec_div
from bond_engine.models.bond import Bond, DayCountConvention
from bond_engine.schedule.generator import build_schedule


class ScheduleBuilderTests(unittest.TestCase):
    """Verify payment date generation, cash flows, stubs, and accrual periods."""

    def test_annual_three_year_reference_schedule(self) -> None:
        bond = Bond(
            bond_id="REF-3Y",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        schedule = build_schedule(bond)

        self.assertEqual(
            schedule.coupon_dates,
            (date(2027, 1, 1), date(2028, 1, 1), date(2029, 1, 1)),
        )
        self.assertEqual(len(schedule.cash_flows), 3)
        self.assertEqual(
            [cf.total_amount for cf in schedule.cash_flows],
            [Decimal("100"), Decimal("100"), Decimal("1100")],
        )
        self.assertEqual(
            [cf.time_years for cf in schedule.cash_flows],
            [Decimal("1"), Decimal("2"), Decimal("3")],
        )
        self.assertEqual(schedule.accrual_ratio, ZERO)
        self.assertEqual(schedule.accrued_coupon_base, Decimal("100"))

    def test_mid_period_and_ex_coupon_settlement(self) -> None:
        mid_bond = Bond(
            bond_id="MID-1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2027, 7, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        mid_sched = build_schedule(mid_bond)

        self.assertEqual(len(mid_sched.cash_flows), 2)
        self.assertEqual(
            [cf.payment_date for cf in mid_sched.cash_flows],
            [date(2028, 1, 1), date(2029, 1, 1)],
        )
        self.assertEqual(
            [cf.time_years for cf in mid_sched.cash_flows],
            [Decimal("0.5"), Decimal("1.5")],
        )
        self.assertEqual(mid_sched.current_period_start, date(2027, 1, 1))
        self.assertEqual(mid_sched.current_period_end, date(2028, 1, 1))
        self.assertEqual(mid_sched.accrual_ratio, Decimal("0.5"))

        # Settlement exactly on a coupon date starts the next accrual period with 0 accrual
        on_coupon_bond = Bond(
            bond_id="ON-CPN",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2027, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        on_sched = build_schedule(on_coupon_bond)
        self.assertEqual(len(on_sched.cash_flows), 2)
        self.assertEqual(on_sched.current_period_start, date(2027, 1, 1))
        self.assertEqual(on_sched.current_period_end, date(2028, 1, 1))
        self.assertEqual(on_sched.accrual_ratio, ZERO)

    def test_quarterly_end_of_month_preserves_31st_anchor(self) -> None:
        bond = Bond(
            bond_id="EOM-Q",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.08"),
            frequency=4,
            issue_date=date(2026, 3, 31),
            maturity_date=date(2027, 3, 31),
            settlement_date=date(2026, 3, 31),
            day_count=DayCountConvention.THIRTY_360,
        )
        schedule = build_schedule(bond)
        self.assertEqual(
            schedule.coupon_dates,
            (
                date(2026, 6, 30),
                date(2026, 9, 30),
                date(2026, 12, 31),
                date(2027, 3, 31),
            ),
        )
        self.assertEqual(
            [cf.coupon_amount for cf in schedule.cash_flows],
            [Decimal("20"), Decimal("20"), Decimal("20"), Decimal("20")],
        )
        self.assertEqual(schedule.cash_flows[-1].principal_amount, Decimal("1000"))

    def test_leap_day_maturity_anchor(self) -> None:
        bond = Bond(
            bond_id="LEAP-1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=1,
            issue_date=date(2026, 2, 28),
            maturity_date=date(2028, 2, 29),
            settlement_date=date(2026, 2, 28),
            day_count=DayCountConvention.ACT_ACT,
        )
        schedule = build_schedule(bond)
        self.assertEqual(
            schedule.coupon_dates,
            (date(2027, 2, 28), date(2028, 2, 29)),
        )

    def test_irregular_first_stub_proration(self) -> None:
        bond = Bond(
            bond_id="STUB-1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 7, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 10, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        schedule = build_schedule(bond)
        self.assertEqual(
            schedule.coupon_dates,
            (date(2027, 1, 1), date(2028, 1, 1), date(2029, 1, 1)),
        )
        # First period is 180/360 = 0.5 of an annual period => coupon = 50
        self.assertEqual(schedule.cash_flows[0].coupon_amount, Decimal("50"))
        self.assertEqual(schedule.cash_flows[1].coupon_amount, Decimal("100"))
        self.assertEqual(schedule.accrued_coupon_base, Decimal("50"))
        self.assertEqual(schedule.accrual_ratio, Decimal("0.5"))

    def test_zero_coupon_and_one_day_to_maturity(self) -> None:
        zero_bond = Bond(
            bond_id="ZERO-2Y",
            face_value=Decimal("1000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            settlement_date=date(2027, 1, 1),
            day_count=DayCountConvention.ACT_ACT,
        )
        zero_sched = build_schedule(zero_bond)
        self.assertEqual(zero_sched.coupon_dates, ())
        self.assertEqual(len(zero_sched.cash_flows), 1)
        self.assertEqual(zero_sched.cash_flows[0].coupon_amount, ZERO)
        self.assertEqual(zero_sched.cash_flows[0].total_amount, Decimal("1000"))
        self.assertEqual(zero_sched.cash_flows[0].time_years, ONE)
        self.assertEqual(zero_sched.accrual_ratio, ZERO)

        one_day_bond = Bond(
            bond_id="ONE-DAY",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2028, 12, 31),
            day_count=DayCountConvention.ACT_365,
        )
        one_day_sched = build_schedule(one_day_bond)
        self.assertEqual(len(one_day_sched.cash_flows), 1)
        self.assertEqual(one_day_sched.cash_flows[0].total_amount, Decimal("1100"))
        self.assertEqual(one_day_sched.cash_flows[0].time_years, dec_div(1, 365))
        self.assertEqual(one_day_sched.accrual_ratio, dec_div(365, 366))


if __name__ == "__main__":
    unittest.main()
