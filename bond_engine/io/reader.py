"""JSON and CSV input readers for bond term sheets."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
from typing import Any

from bond_engine.io.validator import REQUIRED_FIELDS, build_and_validate_bond
from bond_engine.models.bond import Bond, BondValidationError, ValidationIssue


def _reject_json_constant(constant: str) -> Any:
    raise BondValidationError(
        [ValidationIssue(field="json", message=f"non-finite JSON constant is not allowed: {constant}")]
    )


def _extract_json_records(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        if not payload:
            raise BondValidationError("JSON input array must contain at least one bond record")
        return payload

    if isinstance(payload, Mapping):
        if "bonds" in payload:
            bonds_field = payload["bonds"]
            if not isinstance(bonds_field, list) or not bonds_field:
                raise BondValidationError("'bonds' field must be a non-empty JSON array")
            return bonds_field
        return [payload]

    raise BondValidationError(
        f"Expected JSON object or array of bond objects, got {type(payload).__name__}"
    )


def _validate_batch_records(records: list[Any]) -> list[Bond]:
    bonds: list[Bond] = []
    all_issues: list[ValidationIssue] = []

    for idx, record in enumerate(records):
        try:
            bonds.append(build_and_validate_bond(record, record_index=idx))
        except BondValidationError as exc:
            all_issues.extend(exc.issues)

    if all_issues:
        raise BondValidationError(all_issues)
    return bonds


def parse_json_bonds(text: str) -> list[Bond]:
    """Parse a JSON string (single bond object, array, or {'bonds': [...]}) into Bonds."""
    if not isinstance(text, str) or not text.strip():
        raise BondValidationError("JSON input is empty")

    try:
        payload = json.loads(
            text,
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise BondValidationError(f"Invalid JSON input: {exc}") from exc

    records = _extract_json_records(payload)
    return _validate_batch_records(records)


def parse_json_bond(text: str) -> Bond:
    """Parse a JSON string representing a single bond object."""
    bonds = parse_json_bonds(text)
    if len(bonds) != 1:
        raise BondValidationError(
            f"Expected exactly 1 bond record, got {len(bonds)}"
        )
    return bonds[0]


def parse_csv_bonds(text: str) -> list[Bond]:
    """Parse a CSV string into validated Bond objects."""
    if not isinstance(text, str) or not text.strip():
        raise BondValidationError("CSV input is empty")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise BondValidationError("CSV input is missing header row")

    clean_headers = [h.strip() if h is not None else "" for h in reader.fieldnames]
    reader.fieldnames = clean_headers

    missing_cols = [col for col in REQUIRED_FIELDS if col not in clean_headers]
    if missing_cols:
        raise BondValidationError(
            f"CSV input is missing required columns: {', '.join(missing_cols)}"
        )

    records: list[dict[str, str]] = []
    for row in reader:
        # DictReader sets key None when a row has extra trailing columns
        if None in row:
            raise BondValidationError(
                f"CSV row {len(records) + 1} has extra unmapped columns: {row[None]!r}"
            )
        normalized = {
            k: (v.strip() if isinstance(v, str) else "")
            for k, v in row.items()
            if k is not None
        }
        if not any(normalized.values()):
            continue
        records.append(normalized)

    if not records:
        raise BondValidationError("CSV input contains no data rows")

    return _validate_batch_records(records)


def read_json_file(path: str | Path) -> list[Bond]:
    """Read and validate one or more bonds from a JSON file."""
    file_path = Path(path)
    return parse_json_bonds(file_path.read_text(encoding="utf-8"))


def read_csv_file(path: str | Path) -> list[Bond]:
    """Read and validate one or more bonds from a CSV file."""
    file_path = Path(path)
    return parse_csv_bonds(file_path.read_text(encoding="utf-8"))


def read_bonds(path: str | Path) -> list[Bond]:
    """Read bonds from a .json or .csv file based on file extension."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return read_json_file(file_path)
    if suffix == ".csv":
        return read_csv_file(file_path)
    raise BondValidationError(
        f"Unsupported input file extension {file_path.suffix!r}; expected .json or .csv"
    )
