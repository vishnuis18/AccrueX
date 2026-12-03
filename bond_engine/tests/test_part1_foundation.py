"""Unit tests for Part 1: Decimal math layer, domain models, reader, and validator."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from bond_engine.decimal_math import (
    ENGINE_CONTEXT,
    ZERO,
    approx_equal,
    dec_add,
    dec_div,
    dec_mul,
    dec_pow,
    dec_sub,
    quantize_money,
    to_decimal,
)
from bond_engine.io.reader import (
    parse_csv_bonds,
    parse_json_bond,
    parse_json_bonds,
    read_bonds,
)
from bond_engine.io.validator import validate_bond
from bond_engine.models.bond import (
    Bond,
    BondValidationError,
    CurvePoint,
    DayCountConvention,
    DemandElasticity,
)


class DecimalMathTests(unittest.TestCase):
    """Verify exact decimal semantics and float-drift protection."""

    def test_exact_addition_avoids_float_drift(self) -> None:
        self.assertEqual(dec_add("0.1", "0.2"), Decimal("0.3"))
        self.assertEqual(dec_sub("1.0", "0.9"), Decimal("0.1"))
        self.assertEqual(ENGINE_CONTEXT.prec, 34)

    def test_rejects_float_bool_and_non_finite_inputs(self) -> None:
        with self.assertRaises(TypeError):
            to_decimal(0.1)
        with self.assertRaises(ValueError):
            to_decimal(True)
        with self.assertRaises(ValueError):
            to_decimal("NaN")
        with self.assertRaises(ValueError):
            to_decimal("Infinity")
        self.assertEqual(to_decimal(0.25, allow_float=True), Decimal("0.25"))

    def test_pow_and_division_guards(self) -> None:
        self.assertEqual(dec_div("100", "4"), Decimal("25"))
        with self.assertRaises(ZeroDivisionError):
            dec_div("100", "0")

        self.assertEqual(dec_pow("2", 3), Decimal("8"))
        self.assertTrue(approx_equal(dec_pow("4", "0.5"), Decimal("2"), Decimal("1e-25")))
        with self.assertRaises(ValueError):
            dec_pow("-4", "0.5")

    def test_money_quantization_half_even(self) -> None:
        self.assertEqual(quantize_money("1051.545"), Decimal("1051.54"))
        self.assertEqual(quantize_money("1051.555"), Decimal("1051.56"))
        self.assertEqual(dec_mul("1000", "0.10"), Decimal("100.00"))


class BondModelTests(unittest.TestCase):
    """Verify Bond model helpers and DayCountConvention parsing."""

    def test_day_count_aliases(self) -> None:
        self.assertEqual(DayCountConvention.from_str("30/360"), DayCountConvention.THIRTY_360)
        self.assertEqual(DayCountConvention.from_str("actual_365"), DayCountConvention.ACT_365)
        self.assertEqual(DayCountConvention.from_str("act-360"), DayCountConvention.ACT_360)
        self.assertEqual(DayCountConvention.from_str("Actual/Actual"), DayCountConvention.ACT_ACT)
        with self.assertRaises(ValueError):
            DayCountConvention.from_str("30/365")

    def test_coupon_properties(self) -> None:
        coupon_bond = Bond(
            bond_id="B1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.10"),
            frequency=2,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
        )
        self.assertFalse(coupon_bond.is_zero_coupon)
        self.assertEqual(coupon_bond.period_coupon, Decimal("50"))

        zero_bond = Bond(
            bond_id="Z1",
            face_value=Decimal("1000"),
            coupon_rate=ZERO,
            frequency=0,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2029, 1, 1),
            settlement_date=date(2026, 1, 1),
        )
        self.assertTrue(zero_bond.is_zero_coupon)
        self.assertEqual(zero_bond.period_coupon, ZERO)


class ReaderAndValidatorTests(unittest.TestCase):
    """Verify JSON/CSV parsing and strict domain validation."""

    def test_parse_single_json_preserves_exact_decimals(self) -> None:
        payload = """
        {
          "bond_id": "IN-GSEC-01",
          "face_value": 1000,
          "coupon_rate": 0.10,
          "frequency": 1,
          "issue_date": "2026-01-01",
          "maturity_date": "2029-01-01",
          "day_count": "30/360",
          "yield_rate": 0.08,
          "discount_curve": [
            {"tenor_years": "1.0", "zero_rate": "0.075"},
            {"tenor_years": "3.0", "zero_rate": "0.082"}
          ],
          "demand_elasticity": {
            "base_demand": "5000",
            "reference_price": "1000",
            "elasticity_coefficient": "-1.25"
          }
        }
        """
        bond = parse_json_bond(payload)
        self.assertEqual(bond.bond_id, "IN-GSEC-01")
        self.assertEqual(bond.coupon_rate, Decimal("0.10"))
        self.assertEqual(bond.yield_rate, Decimal("0.08"))
        self.assertEqual(bond.settlement_date, date(2026, 1, 1))
        self.assertEqual(bond.day_count, DayCountConvention.THIRTY_360)
        self.assertEqual(
            bond.discount_curve,
            (
                CurvePoint(Decimal("1.0"), Decimal("0.075")),
                CurvePoint(Decimal("3.0"), Decimal("0.082")),
            ),
        )
        self.assertEqual(
            bond.demand_elasticity,
            DemandElasticity(Decimal("5000"), Decimal("1000"), Decimal("-1.25")),
        )

    def test_parse_json_wrapper_and_array(self) -> None:
        payload = """
        {
          "bonds": [
            {
              "face_value": "1000",
              "coupon_rate": "0.10",
              "frequency": 1,
              "issue_date": "2026-01-01",
              "maturity_date": "2029-01-01"
            },
            {
              "bond_id": "ZERO-1",
              "face_value": "1000",
              "coupon_rate": "0",
              "frequency": 0,
              "issue_date": "2026-01-01",
              "maturity_date": "2028-01-01",
              "settlement_date": "2026-07-01"
            }
          ]
        }
        """
        bonds = parse_json_bonds(payload)
        self.assertEqual(len(bonds), 2)
        self.assertEqual(bonds[0].bond_id, "BOND-1")
        self.assertEqual(bonds[1].bond_id, "ZERO-1")
        self.assertTrue(bonds[1].is_zero_coupon)

    def test_parse_csv_with_flat_elasticity_and_curve(self) -> None:
        csv_text = (
            "bond_id,face_value,coupon_rate,frequency,issue_date,maturity_date,"
            "settlement_date,day_count,yield_rate,base_demand,reference_price,"
            "elasticity_coefficient,discount_curve\n"
            "C1,1000,0.08,2,2026-01-01,2030-01-01,2026-06-01,ACT/365,0.075,"
            "2500,1000,-1.4,1.0:0.07;2.0:0.075;4.0:0.08\n"
            "C2,5000,0,0,2026-01-01,2027-01-01,,ACT/360,-0.01,,,,\n"
        )
        bonds = parse_csv_bonds(csv_text)
        self.assertEqual(len(bonds), 2)
        self.assertEqual(bonds[0].day_count, DayCountConvention.ACT_365)
        self.assertEqual(len(bonds[0].discount_curve or ()), 3)
        self.assertEqual(bonds[0].demand_elasticity.base_demand, Decimal("2500"))  # type: ignore[union-attr]
        self.assertEqual(bonds[1].settlement_date, date(2026, 1, 1))
        self.assertEqual(bonds[1].yield_rate, Decimal("-0.01"))

    def test_rejects_bad_dates_and_adversarial_inputs(self) -> None:
        # Maturity before issue date
        with self.assertRaises(BondValidationError) as ctx:
            parse_json_bond(
                """
                {
                  "face_value": "1000",
                  "coupon_rate": "0.05",
                  "frequency": 1,
                  "issue_date": "2028-01-01",
                  "maturity_date": "2026-01-01"
                }
                """
            )
        self.assertIn("maturity_date", str(ctx.exception))

        # Settlement on maturity date
        with self.assertRaises(BondValidationError):
            validate_bond(
                Bond(
                    bond_id="BAD-SETTLE",
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0.05"),
                    frequency=1,
                    issue_date=date(2026, 1, 1),
                    maturity_date=date(2028, 1, 1),
                    settlement_date=date(2028, 1, 1),
                )
            )

        # Frequency=0 with non-zero coupon
        with self.assertRaises(BondValidationError):
            parse_json_bond(
                """
                {
                  "face_value": "1000",
                  "coupon_rate": "0.05",
                  "frequency": 0,
                  "issue_date": "2026-01-01",
                  "maturity_date": "2028-01-01"
                }
                """
            )

        # JSON NaN constant rejected
        with self.assertRaises(BondValidationError):
            parse_json_bond(
                """
                {
                  "face_value": NaN,
                  "coupon_rate": "0.05",
                  "frequency": 1,
                  "issue_date": "2026-01-01",
                  "maturity_date": "2028-01-01"
                }
                """
            )

        # Non-increasing curve tenors rejected
        with self.assertRaises(BondValidationError):
            parse_json_bond(
                """
                {
                  "face_value": "1000",
                  "coupon_rate": "0.05",
                  "frequency": 1,
                  "issue_date": "2026-01-01",
                  "maturity_date": "2028-01-01",
                  "discount_curve": [
                    {"tenor": "2.0", "rate": "0.07"},
                    {"tenor": "1.0", "rate": "0.06"}
                  ]
                }
                """
            )

        # Yield at or below -frequency rejected
        with self.assertRaises(BondValidationError):
            parse_json_bond(
                """
                {
                  "face_value": "1000",
                  "coupon_rate": "0.05",
                  "frequency": 1,
                  "issue_date": "2026-01-01",
                  "maturity_date": "2028-01-01",
                  "yield_rate": "-1.0"
                }
                """
            )

    def test_csv_missing_columns_and_file_dispatch(self) -> None:
        with self.assertRaises(BondValidationError):
            parse_csv_bonds("bond_id,face_value\nB1,1000\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "bonds.json"
            csv_path = Path(tmpdir) / "bonds.csv"
            bad_path = Path(tmpdir) / "bonds.txt"

            json_path.write_text(
                '{"face_value":"1000","coupon_rate":"0.10","frequency":1,'
                '"issue_date":"2026-01-01","maturity_date":"2029-01-01"}',
                encoding="utf-8",
            )
            csv_path.write_text(
                "face_value,coupon_rate,frequency,issue_date,maturity_date\n"
                "1000,0.10,1,2026-01-01,2029-01-01\n",
                encoding="utf-8",
            )
            bad_path.write_text("dummy", encoding="utf-8")

            self.assertEqual(len(read_bonds(json_path)), 1)
            self.assertEqual(len(read_bonds(csv_path)), 1)
            with self.assertRaises(BondValidationError):
                read_bonds(bad_path)


if __name__ == "__main__":
    unittest.main()
