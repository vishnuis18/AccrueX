"""Unit tests for Part 4: Core pricing, curves, accrued interest, and clean/dirty prices."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import unittest

from bond_engine.decimal_math import ZERO, approx_equal, dec_add, quantize_money
from bond_engine.models.bond import Bond, BondValidationError, CurvePoint, DayCountConvention
from bond_engine.pricing.pricer import interpolate_zero_rate, price_bond


class PricingEngineTests(unittest.TestCase):
    """Verify present values, curve discounting, accrued interest, and price identities."""

    def test_reference_example_matches_1051_54(self) -> None:
        bond = Bond(
            bond_id="REF-1051",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
            yield_rate=Decimal("0.08"),
        )
        result = price_bond(bond)

        self.assertEqual(result.pricing_mode, "flat_yield")
        self.assertEqual(result.accrued_interest, ZERO)
        self.assertEqual(result.dirty_price, result.clean_price)
        self.assertEqual(result.dirty_price_money, Decimal("1051.54"))
        self.assertEqual(result.clean_price_money, Decimal("1051.54"))

        pvs_rounded = [quantize_money(v.present_value) for v in result.cash_flow_valuations]
        self.assertEqual(
            pvs_rounded,
            [Decimal("92.59"), Decimal("85.73"), Decimal("873.22")],
        )

    def test_semiannual_par_bond_equals_face_value(self) -> None:
        bond = Bond(
            bond_id="PAR-2Y",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
            yield_rate=Decimal("0.08"),
        )
        result = price_bond(bond)
        self.assertTrue(approx_equal(result.dirty_price, Decimal("1000"), Decimal("1e-25")))
        self.assertEqual(result.clean_price_money, Decimal("1000.00"))

    def test_mid_period_accrued_interest_and_clean_dirty_identity(self) -> None:
        bond = Bond(
            bond_id="MID-PRICED",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2027, 7, 1),
            day_count=DayCountConvention.THIRTY_360,
            yield_rate=Decimal("0.08"),
        )
        result = price_bond(bond)

        # Halfway through the 100 annual coupon period -> exactly 50.00 accrued
        self.assertEqual(result.accrued_interest, Decimal("50"))
        self.assertEqual(result.accrued_interest_money, Decimal("50.00"))
        self.assertTrue(
            approx_equal(
                dec_add(result.clean_price, result.accrued_interest),
                result.dirty_price,
                Decimal("1e-30"),
            )
        )

    def test_discount_curve_interpolation_and_flat_curve_parity(self) -> None:
        curve = (
            CurvePoint(Decimal("1.0"), Decimal("0.06")),
            CurvePoint(Decimal("3.0"), Decimal("0.08")),
        )
        self.assertEqual(interpolate_zero_rate(curve, Decimal("0.5")), Decimal("0.06"))
        self.assertEqual(interpolate_zero_rate(curve, Decimal("2.0")), Decimal("0.07"))
        self.assertEqual(interpolate_zero_rate(curve, Decimal("5.0")), Decimal("0.08"))

        bond = Bond(
            bond_id="CURVE-BOND",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        curve_result = price_bond(bond, discount_curve=curve)
        self.assertEqual(curve_result.pricing_mode, "discount_curve")
        self.assertIsNone(curve_result.yield_rate)

        # Flat curve at 8% must match flat yield at 8% identically
        flat_curve = (
            CurvePoint(Decimal("0.5"), Decimal("0.08")),
            CurvePoint(Decimal("3.0"), Decimal("0.08")),
        )
        flat_curve_res = price_bond(bond, discount_curve=flat_curve)
        flat_yield_res = price_bond(bond, yield_rate=Decimal("0.08"))
        self.assertTrue(
            approx_equal(flat_curve_res.dirty_price, flat_yield_res.dirty_price, Decimal("1e-28"))
        )

    def test_zero_coupon_zero_yield_and_negative_yield_regimes(self) -> None:
        zero_bond = Bond(
            bond_id="ZERO-3Y",
            face_value=Decimal("1000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        zero_res = price_bond(zero_bond, yield_rate="0.08")
        self.assertEqual(zero_res.accrued_interest, ZERO)
        self.assertEqual(zero_res.dirty_price_money, Decimal("793.83"))

        coupon_bond = Bond(
            bond_id="REGIME-BOND",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        # At 0% yield, dirty price equals exact undiscounted sum of cash flows (1300)
        zero_y_res = price_bond(coupon_bond, yield_rate=ZERO)
        self.assertEqual(zero_y_res.dirty_price, Decimal("1300"))

        # At negative yield (-2%), price exceeds undiscounted cash flows
        neg_y_res = price_bond(coupon_bond, yield_rate="-0.02")
        self.assertGreater(neg_y_res.dirty_price, Decimal("1300"))

    def test_missing_or_conflicting_rate_inputs_rejected(self) -> None:
        bond = Bond(
            bond_id="NO-YIELD",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
        )
        with self.assertRaises(BondValidationError):
            price_bond(bond)

        with self.assertRaises(ValueError):
            price_bond(
                bond,
                yield_rate="0.08",
                discount_curve=(CurvePoint(Decimal("1"), Decimal("0.08")),),
            )


if __name__ == "__main__":
    unittest.main()
