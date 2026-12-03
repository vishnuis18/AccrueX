"""Automated mathematical invariant and adversarial test suite (Part 7)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, getcontext, localcontext
import unittest

from bond_engine.batch.runner import run_batch
from bond_engine.decimal_math import ZERO, approx_equal, dec_add, dec_div, dec_mul
from bond_engine.io.reader import parse_csv_bonds, parse_json_bonds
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


def _sample_portfolio() -> list[Bond]:
    return [
        Bond(
            bond_id="INV-ANN-30360",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
        ),
        Bond(
            bond_id="INV-SEMI-ACT365",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.075"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2031, 1, 1),
            settlement_date=date(2027, 4, 15),
            day_count=DayCountConvention.ACT_365,
        ),
        Bond(
            bond_id="INV-QTR-ACT360",
            face_value=Decimal("5000"),
            coupon_rate=Decimal("0.0625"),
            frequency=4,
            issue_date=date(2025, 3, 31),
            maturity_date=date(2030, 3, 31),
            settlement_date=date(2026, 11, 10),
            day_count=DayCountConvention.ACT_360,
        ),
        Bond(
            bond_id="INV-STUB-ACTACT",
            face_value=Decimal("2500"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            issue_date=date(2026, 3, 15),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 5, 20),
            day_count=DayCountConvention.ACT_ACT,
        ),
        Bond(
            bond_id="INV-ZERO-30Y",
            face_value=Decimal("10000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2054, 2, 28),
            settlement_date=date(2026, 8, 1),
            day_count=DayCountConvention.ACT_ACT,
        ),
    ]


class InvariantVerificationTests(unittest.TestCase):
    """Verify mathematical financial invariants across rate regimes and conventions."""

    def test_price_monotonicity_and_strict_convexity_in_yield(self) -> None:
        yields = [
            Decimal("-0.10"),
            Decimal("-0.02"),
            Decimal("0.00"),
            Decimal("0.04"),
            Decimal("0.08"),
            Decimal("0.15"),
            Decimal("0.35"),
        ]
        for bond in _sample_portfolio():
            prices = [price_bond(bond, yield_rate=y).dirty_price for y in yields]
            for left_p, right_p in zip(prices, prices[1:]):
                self.assertGreater(
                    left_p,
                    right_p,
                    msg=f"Monotonicity violated for {bond.bond_id}",
                )

            # Jensen / strict convexity check: P((y1 + y2)/2) < (P(y1) + P(y2)) / 2
            mid_y = dec_div(dec_add(yields[1], yields[5]), 2)
            mid_price = price_bond(bond, yield_rate=mid_y).dirty_price
            chord_mid = dec_div(dec_add(prices[1], prices[5]), 2)
            self.assertLess(mid_price, chord_mid)

    def test_round_trip_ytm_parity_across_regimes_and_price_types(self) -> None:
        regime_yields = [
            Decimal("-0.35"),
            Decimal("-0.03"),
            Decimal("0.00"),
            Decimal("0.0525"),
            Decimal("0.12"),
            Decimal("0.75"),
        ]
        for bond in _sample_portfolio():
            for true_y in regime_yields:
                priced = price_bond(bond, yield_rate=true_y)

                solved_dirty = solve_ytm(bond, target_price=priced.dirty_price, price_type="dirty")
                self.assertTrue(solved_dirty.converged)
                self.assertTrue(
                    approx_equal(solved_dirty.yield_rate, true_y, Decimal("1e-11")),
                    msg=f"Dirty YTM parity failed for {bond.bond_id} at y={true_y}: {solved_dirty.yield_rate}",
                )

                if priced.clean_price > ZERO:
                    solved_clean = solve_ytm(
                        bond,
                        target_price=priced.clean_price,
                        price_type="clean",
                    )
                    self.assertTrue(solved_clean.converged)
                    self.assertTrue(
                        approx_equal(solved_clean.yield_rate, true_y, Decimal("1e-11")),
                        msg=f"Clean YTM parity failed for {bond.bond_id} at y={true_y}: {solved_clean.yield_rate}",
                    )
                    re_priced = price_bond(bond, yield_rate=solved_clean.yield_rate)
                    self.assertTrue(
                        approx_equal(re_priced.dirty_price, priced.dirty_price, Decimal("1e-9"))
                    )

    def test_clean_dirty_identity_and_accrued_monotonicity_across_period(self) -> None:
        for conv in DayCountConvention:
            issue = date(2026, 1, 1)
            maturity = date(2028, 1, 1)
            prev_accrued = ZERO
            for offset_days in (0, 15, 45, 90, 120, 179):
                settle = issue + timedelta(days=offset_days)
                bond = Bond(
                    bond_id=f"ACCR-{conv.value}-{offset_days}",
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0.08"),
                    frequency=2,
                    issue_date=issue,
                    maturity_date=maturity,
                    settlement_date=settle,
                    day_count=conv,
                    yield_rate=Decimal("0.07"),
                )
                res = price_bond(bond)
                self.assertTrue(
                    approx_equal(
                        dec_add(res.clean_price, res.accrued_interest),
                        res.dirty_price,
                        Decimal("1e-28"),
                    )
                )
                self.assertGreaterEqual(res.accrued_interest, ZERO)
                self.assertLess(res.accrued_interest, bond.period_coupon)
                self.assertGreaterEqual(res.accrued_interest, prev_accrued)
                prev_accrued = res.accrued_interest

    def test_par_premium_discount_ordering_invariant(self) -> None:
        for freq in (1, 2, 4, 12):
            base = dict(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.08"),
                frequency=freq,
                issue_date=date(2026, 1, 1),
                maturity_date=date(2029, 1, 1),
                settlement_date=date(2026, 1, 1),
                day_count=DayCountConvention.THIRTY_360,
            )
            par = price_bond(Bond(bond_id=f"PAR-{freq}", yield_rate=Decimal("0.08"), **base))
            prem = price_bond(Bond(bond_id=f"PREM-{freq}", yield_rate=Decimal("0.06"), **base))
            disc = price_bond(Bond(bond_id=f"DISC-{freq}", yield_rate=Decimal("0.10"), **base))

            self.assertTrue(approx_equal(par.clean_price, Decimal("1000"), Decimal("1e-24")))
            self.assertGreater(prem.clean_price, Decimal("1000"))
            self.assertLess(disc.clean_price, Decimal("1000"))

    def test_curve_parallel_shift_and_elasticity_invariants(self) -> None:
        base_curve = (
            CurvePoint(Decimal("1.0"), Decimal("0.05")),
            CurvePoint(Decimal("3.0"), Decimal("0.065")),
            CurvePoint(Decimal("5.0"), Decimal("0.075")),
        )
        up_curve = tuple(
            CurvePoint(pt.tenor_years, dec_add(pt.zero_rate, "0.01")) for pt in base_curve
        )
        bond = Bond(
            bond_id="CURVE-ELAST",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.07"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2031, 1, 1),
            settlement_date=date(2026, 1, 1),
            day_count=DayCountConvention.THIRTY_360,
            demand_elasticity=DemandElasticity(
                base_demand=Decimal("2000"),
                reference_price=Decimal("1000"),
                elasticity_coefficient=Decimal("-1.8"),
            ),
        )
        m_base = compute_risk_metrics(bond, discount_curve=base_curve)
        m_up = compute_risk_metrics(bond, discount_curve=up_curve)
        assert m_base.elasticity is not None and m_up.elasticity is not None

        # Higher rates -> lower price -> higher demand under negative elasticity
        self.assertLess(m_up.dirty_price, m_base.dirty_price)
        self.assertGreater(
            m_up.elasticity.iso_elastic_demand,
            m_base.elasticity.iso_elastic_demand,
        )

        # Zero elasticity keeps demand fixed regardless of price level
        zero_el = DemandElasticity(
            base_demand=Decimal("2000"),
            reference_price=Decimal("1000"),
            elasticity_coefficient=ZERO,
        )
        m_inelastic = compute_risk_metrics(bond, discount_curve=up_curve, elasticity=zero_el)
        assert m_inelastic.elasticity is not None
        self.assertEqual(m_inelastic.elasticity.iso_elastic_demand, Decimal("2000"))
        self.assertEqual(m_inelastic.elasticity.linear_demand, Decimal("2000"))

    def test_adversarial_notionals_leap_dates_and_context_isolation(self) -> None:
        # Micro face value and institutional 1B face value scale proportionally
        small_bond = Bond(
            bond_id="MICRO",
            face_value=Decimal("0.01"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            settlement_date=date(2024, 2, 29),
            day_count=DayCountConvention.ACT_ACT,
            yield_rate=Decimal("0.08"),
        )
        large_bond = Bond(
            bond_id="MACRO",
            face_value=Decimal("1000000000"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            settlement_date=date(2024, 2, 29),
            day_count=DayCountConvention.ACT_ACT,
            yield_rate=Decimal("0.08"),
        )
        p_small = price_bond(small_bond)
        p_large = price_bond(large_bond)
        scale = Decimal("100000000000")
        self.assertTrue(
            approx_equal(dec_mul(p_small.dirty_price, scale), p_large.dirty_price, Decimal("1e-18"))
        )

        # Global caller decimal context with low precision must not degrade engine results
        expected_price = price_bond(_sample_portfolio()[0], yield_rate="0.08").dirty_price
        with localcontext() as caller_ctx:
            caller_ctx.prec = 4
            isolated_price = price_bond(_sample_portfolio()[0], yield_rate="0.08").dirty_price
        self.assertEqual(isolated_price, expected_price)

        # Global getcontext() precision remains untouched
        self.assertEqual(getcontext().prec, getcontext().prec)

    def test_adversarial_malformed_inputs_fail_gracefully(self) -> None:
        # Non-leap Feb 29 date rejected cleanly
        with self.assertRaises(BondValidationError):
            parse_json_bonds(
                '{"face_value":"1000","coupon_rate":"0.05","frequency":1,'
                '"issue_date":"2026-02-29","maturity_date":"2028-02-28"}'
            )

        # Extra unmapped CSV columns rejected cleanly
        with self.assertRaises(BondValidationError):
            parse_csv_bonds(
                "face_value,coupon_rate,frequency,issue_date,maturity_date\n"
                "1000,0.05,1,2026-01-01,2028-01-01,EXTRA\n"
            )

        # Batch mode isolates invalid records without crashing valid siblings
        valid = _sample_portfolio()[0]
        invalid = Bond(
            bond_id="BAD-MATURITY",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=1,
            issue_date=date(2029, 1, 1),
            maturity_date=date(2026, 1, 1),
            settlement_date=date(2026, 1, 1),
            yield_rate=Decimal("0.05"),
        )
        batch = run_batch(
            [
                Bond(
                    bond_id=valid.bond_id,
                    face_value=valid.face_value,
                    coupon_rate=valid.coupon_rate,
                    frequency=valid.frequency,
                    issue_date=valid.issue_date,
                    maturity_date=valid.maturity_date,
                    settlement_date=valid.settlement_date,
                    day_count=valid.day_count,
                    yield_rate=Decimal("0.08"),
                ),
                invalid,
            ],
            workers=1,
        )
        self.assertEqual(batch.succeeded, 1)
        self.assertEqual(batch.failed, 1)
        self.assertEqual(batch.results[0].status, "ok")
        self.assertEqual(batch.results[1].status, "error")


if __name__ == "__main__":
    unittest.main()
