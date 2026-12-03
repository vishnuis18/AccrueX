"""Unit tests for Part 5: Safeguarded YTM solver, risk sensitivities, and demand elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import unittest

from bond_engine.decimal_math import (
    BPS_DIVISOR,
    TWO,
    ZERO,
    approx_equal,
    dec_add,
    dec_div,
    dec_mul,
    dec_pow,
    dec_sub,
)
from bond_engine.models.bond import (
    Bond,
    BondValidationError,
    CurvePoint,
    DayCountConvention,
    DemandElasticity,
)
from bond_engine.pricing.pricer import price_bond
from bond_engine.pricing.yield_solver import solve_ytm
from bond_engine.risk.sensitivity import compute_risk_metrics


class YtmSolverTests(unittest.TestCase):
    """Verify safeguarded Newton-Bisection YTM convergence across edge cases."""

    def test_reference_and_par_ytm_recovery(self) -> None:
        bond = Bond(
            bond_id="REF-YTM",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        priced = price_bond(bond, yield_rate="0.08")
        solved = solve_ytm(bond, target_price=priced.dirty_price)

        self.assertTrue(solved.converged)
        self.assertTrue(approx_equal(solved.yield_rate, Decimal("0.08"), Decimal("1e-13")))
        self.assertTrue(approx_equal(solved.residual, ZERO, Decimal("1e-11")))

        # Par bond must recover exact coupon rate
        par_solved = solve_ytm(bond, target_price=Decimal("1000"))
        self.assertTrue(par_solved.converged)
        self.assertTrue(approx_equal(par_solved.yield_rate, Decimal("0.10"), Decimal("1e-13")))

    def test_clean_price_mid_period_round_trip(self) -> None:
        bond = Bond(
            bond_id="CLEAN-YTM",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2030, 1, 1),
            settlement_date=date(2027, 4, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        true_yield = Decimal("0.0645")
        priced = price_bond(bond, yield_rate=true_yield)
        solved = solve_ytm(bond, target_price=priced.clean_price, price_type="clean")

        self.assertTrue(solved.converged)
        self.assertEqual(solved.price_type, "clean")
        self.assertTrue(approx_equal(solved.yield_rate, true_yield, Decimal("1e-13")))
        self.assertTrue(
            approx_equal(solved.implied_clean_price, priced.clean_price, Decimal("1e-11"))
        )

    def test_extreme_regimes_and_adversarial_initial_guesses(self) -> None:
        zero_bond = Bond(
            bond_id="ZERO-EDGE",
            face_value=Decimal("1000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2031, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        for target_y, bad_guess in (
            (Decimal("-0.25"), Decimal("4.5")),
            (Decimal("0.00"), Decimal("-0.90")),
            (Decimal("0.85"), Decimal("-0.80")),
        ):
            priced = price_bond(zero_bond, yield_rate=target_y)
            solved = solve_ytm(
                zero_bond,
                target_price=priced.dirty_price,
                initial_guess=bad_guess,
            )
            self.assertTrue(solved.converged, msg=f"Failed for yield={target_y}")
            self.assertTrue(
                approx_equal(solved.yield_rate, target_y, Decimal("1e-12")),
                msg=f"Mismatch for yield={target_y}: got {solved.yield_rate}",
            )

        # 1-day-to-maturity bond
        one_day = Bond(
            bond_id="1D-EDGE",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2028, 12, 31),
            day_count=DayCountConvention.ACT_365,
        )
        p_1d = price_bond(one_day, yield_rate="0.075")
        s_1d = solve_ytm(one_day, target_price=p_1d.dirty_price)
        self.assertTrue(s_1d.converged)
        self.assertTrue(approx_equal(s_1d.yield_rate, Decimal("0.075"), Decimal("1e-10")))

    def test_invalid_ytm_inputs_rejected(self) -> None:
        bond = Bond(
            bond_id="BAD-YTM",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            settlement_date=date(2026, 1, 1),
        )
        with self.assertRaises(BondValidationError):
            solve_ytm(bond)
        with self.assertRaises(BondValidationError):
            solve_ytm(bond, target_price="0")


class RiskAndElasticityTests(unittest.TestCase):
    """Verify Duration, Convexity, DV01, and Price Elasticity of Demand."""

    def test_analytic_duration_convexity_dv01_match_finite_differences(self) -> None:
        bond = Bond(
            bond_id="RISK-1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2031, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
            yield_rate=Decimal("0.08"),
        )
        metrics = compute_risk_metrics(bond)
        self.assertIsNone(metrics.elasticity)

        h = Decimal("0.0001")  # 1 bp
        p0 = metrics.dirty_price
        p_up = price_bond(bond, yield_rate=dec_add("0.08", h)).dirty_price
        p_dn = price_bond(bond, yield_rate=dec_sub("0.08", h)).dirty_price

        fd_mod_dur = dec_div(dec_sub(p_dn, p_up), dec_mul(TWO, dec_mul(p0, h)))
        fd_convexity = dec_div(
            dec_sub(dec_add(p_up, p_dn), dec_mul(TWO, p0)),
            dec_mul(p0, dec_pow(h, 2)),
        )
        fd_dv01 = dec_div(dec_sub(p_dn, p_up), TWO)

        self.assertTrue(approx_equal(metrics.modified_duration, fd_mod_dur, Decimal("1e-6")))
        self.assertTrue(approx_equal(metrics.convexity, fd_convexity, Decimal("1e-4")))
        self.assertTrue(approx_equal(metrics.dv01, fd_dv01, Decimal("1e-4")))
        self.assertGreater(metrics.macaulay_duration, metrics.modified_duration)

    def test_zero_coupon_macaulay_duration_equals_maturity(self) -> None:
        zero_bond = Bond(
            bond_id="ZERO-DUR",
            face_value=Decimal("1000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2031, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
            yield_rate=Decimal("0.07"),
        )
        metrics = compute_risk_metrics(zero_bond)
        self.assertTrue(
            approx_equal(metrics.macaulay_duration, Decimal("5"), Decimal("1e-30"))
        )
        self.assertTrue(
            approx_equal(
                metrics.modified_duration,
                dec_div(Decimal("5"), Decimal("1.07")),
                Decimal("1e-25"),
            )
        )

    def test_flat_curve_risk_matches_flat_yield_risk(self) -> None:
        base_kwargs = dict(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.09"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        )
        flat_bond = Bond(bond_id="FLAT", yield_rate=Decimal("0.07"), **base_kwargs)
        curve_bond = Bond(
            bond_id="CURVE",
            discount_curve=(
                CurvePoint(Decimal("0.5"), Decimal("0.07")),
                CurvePoint(Decimal("3.0"), Decimal("0.07")),
            ),
            **base_kwargs,
        )
        flat_m = compute_risk_metrics(flat_bond)
        curve_m = compute_risk_metrics(curve_bond)

        self.assertEqual(curve_m.pricing_mode, "discount_curve")
        self.assertTrue(approx_equal(flat_m.macaulay_duration, curve_m.macaulay_duration, Decimal("1e-25")))
        self.assertTrue(approx_equal(flat_m.modified_duration, curve_m.modified_duration, Decimal("1e-6")))
        self.assertTrue(approx_equal(flat_m.convexity, curve_m.convexity, Decimal("1e-4")))
        self.assertTrue(approx_equal(flat_m.dv01, curve_m.dv01, Decimal("1e-4")))

    def test_demand_elasticity_and_unit_elastic_expenditure_invariant(self) -> None:
        bond = Bond(
            bond_id="ELAST-1",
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
                elasticity_coefficient=Decimal("-2.0"),
            ),
        )
        metrics = compute_risk_metrics(bond)
        el = metrics.elasticity
        assert el is not None

        # Price is ~1051.54 (> 1000), so negative elasticity decreases demand
        self.assertGreater(el.price_change_pct, ZERO)
        self.assertLess(el.iso_elastic_demand, Decimal("1000"))
        self.assertLess(el.linear_demand, Decimal("1000"))
        # Higher yields lower price and therefore raise demand => positive semi-elasticity
        self.assertGreater(el.yield_semi_elasticity_of_demand, ZERO)
        self.assertTrue(
            approx_equal(
                el.demand_change_per_1bp_yield,
                dec_div(
                    dec_mul(el.iso_elastic_demand, el.yield_semi_elasticity_of_demand),
                    BPS_DIVISOR,
                ),
                Decimal("1e-25"),
            )
        )

        # Unit-elastic demand (Ed = -1) preserves total notional P * Q(P) == P0 * Q0
        unit_el = DemandElasticity(
            base_demand=Decimal("500"),
            reference_price=Decimal("1000"),
            elasticity_coefficient=Decimal("-1"),
        )
        unit_metrics = compute_risk_metrics(bond, elasticity=unit_el)
        assert unit_metrics.elasticity is not None
        self.assertTrue(
            approx_equal(
                unit_metrics.elasticity.projected_notional_volume,
                Decimal("500000"),
                Decimal("1e-20"),
            )
        )


if __name__ == "__main__":
    unittest.main()
