"""Data quality checker for sessions and feature vector Parquet outputs.

Run from the project root inside the app container:
    docker-compose exec app python /app/scripts/processing/data_quality.py \
        --sessions /app/data/sessions \
        --features /app/data/raw/normal
"""

import argparse
import json
import logging
import math
import os
import sys

import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# Expected feature count per timestep (fixed by architecture)
EXPECTED_FEATURE_DIM = 5
VALID_EVENT_TYPES = frozenset([
    "login_success", "login_fail", "file_read", "file_write",
    "file_delete", "net_connect", "net_upload", "process_exec",
])

# Required top-level fields for each schema
SESSION_REQUIRED_FIELDS = {
    "session_id", "user_id", "session_start", "session_end",
    "session_duration_s", "total_events", "unique_event_types", "date", "events_json",
}
FEATURE_REQUIRED_FIELDS = {"session_id", "user_id", "sequence", "seq_len"}


class DataQualityChecker:
    """Validates Parquet outputs from the UBA processing pipeline.

    Checks sessions Parquet (output of sessionizer) and feature vector
    Parquet (output of FeatureEngineer) for schema compliance, value
    ranges, and internal consistency.
    """

    def check_sessions(self, parquet_path: str) -> dict[str, int | list[str]]:
        """Validate sessions Parquet against the Sessionized Event schema.

        Args:
            parquet_path: Root path of the sessions Parquet dataset.

        Returns:
            Dict with keys 'total', 'errors', 'warnings':
                total    — number of session rows read
                errors   — list of error description strings
                warnings — list of warning description strings
        """
        errors: list[str] = []
        warnings: list[str] = []
        total = 0

        try:
            dataset = pq.read_table(parquet_path)
        except Exception as exc:
            errors.append(f"Cannot read Parquet at {parquet_path}: {exc}")
            return {"total": 0, "errors": errors, "warnings": warnings}

        columns = set(dataset.schema.names)
        missing = SESSION_REQUIRED_FIELDS - columns
        if missing:
            errors.append(f"Missing columns: {sorted(missing)}")

        rows = dataset.to_pylist()
        total = len(rows)

        for i, row in enumerate(rows):
            prefix = f"Row {i} (session_id={row.get('session_id', '?')})"

            if not row.get("session_id"):
                errors.append(f"{prefix}: session_id is null or empty")

            if not row.get("user_id"):
                errors.append(f"{prefix}: user_id is null or empty")

            start = row.get("session_start", 0)
            end = row.get("session_end", 0)
            if start > end:
                errors.append(f"{prefix}: session_start ({start}) > session_end ({end})")

            duration = row.get("session_duration_s", -1)
            if duration < 0:
                errors.append(f"{prefix}: session_duration_s is negative ({duration})")

            total_events = row.get("total_events", 0)
            if total_events <= 0:
                errors.append(f"{prefix}: total_events is zero or negative")

            date_str = row.get("date", "")
            if not _is_valid_date(date_str):
                errors.append(f"{prefix}: date '{date_str}' is not YYYY-MM-DD format")

            events_json = row.get("events_json", "")
            try:
                events = json.loads(events_json) if events_json else []
                if len(events) != total_events:
                    warnings.append(
                        f"{prefix}: events_json length ({len(events)}) "
                        f"!= total_events ({total_events})"
                    )
                for event in events:
                    et = event.get("event_type", "")
                    if et not in VALID_EVENT_TYPES:
                        warnings.append(
                            f"{prefix}: unknown event_type '{et}' in events_json"
                        )
            except json.JSONDecodeError as exc:
                errors.append(f"{prefix}: events_json is not valid JSON — {exc}")

        logger.info(
            "Sessions check: %d rows, %d errors, %d warnings",
            total, len(errors), len(warnings)
        )
        return {"total": total, "errors": errors, "warnings": warnings}

    def check_features(self, parquet_path: str) -> dict[str, int | list[str]]:
        """Validate feature vector Parquet against the Feature Vector schema.

        Checks sequence shape [seq_len, 5], value ranges, NaN presence,
        and seq_len consistency.

        Args:
            parquet_path: Root path of the feature vector Parquet dataset.

        Returns:
            Dict with keys 'total', 'errors', 'warnings'.
        """
        errors: list[str] = []
        warnings: list[str] = []
        total = 0

        try:
            dataset = pq.read_table(parquet_path)
        except Exception as exc:
            errors.append(f"Cannot read Parquet at {parquet_path}: {exc}")
            return {"total": 0, "errors": errors, "warnings": warnings}

        columns = set(dataset.schema.names)
        missing = FEATURE_REQUIRED_FIELDS - columns
        if missing:
            errors.append(f"Missing columns: {sorted(missing)}")

        rows = dataset.to_pylist()
        total = len(rows)

        for i, row in enumerate(rows):
            prefix = f"Row {i} (session_id={row.get('session_id', '?')})"

            sequence = row.get("sequence") or []
            seq_len = row.get("seq_len", 0)

            if len(sequence) != seq_len:
                errors.append(
                    f"{prefix}: seq_len field ({seq_len}) != actual sequence "
                    f"length ({len(sequence)})"
                )

            if seq_len == 0:
                warnings.append(f"{prefix}: seq_len is 0 — empty sequence")
                continue

            for t, timestep in enumerate(sequence):
                if len(timestep) != EXPECTED_FEATURE_DIM:
                    errors.append(
                        f"{prefix} t={t}: expected {EXPECTED_FEATURE_DIM} features, "
                        f"got {len(timestep)}"
                    )
                    continue

                for f_idx, val in enumerate(timestep):
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        errors.append(
                            f"{prefix} t={t} feature[{f_idx}]: NaN or null value"
                        )

                # Feature range checks
                event_type_enc = timestep[0]
                if not (0 <= event_type_enc <= 7):
                    errors.append(
                        f"{prefix} t={t}: event_type_encoded={event_type_enc} "
                        f"out of range [0, 7]"
                    )

                time_delta = timestep[1]
                if time_delta < 0:
                    errors.append(
                        f"{prefix} t={t}: time_delta_s={time_delta} is negative"
                    )

                hour = timestep[2]
                if not (0 <= hour <= 23):
                    errors.append(
                        f"{prefix} t={t}: hour_of_day={hour} out of range [0, 23]"
                    )

                for f_idx in (3, 4):
                    val = timestep[f_idx]
                    fname = "resource_sensitivity" if f_idx == 3 else "bytes_normalized"
                    if not (0.0 <= val <= 1.0):
                        errors.append(
                            f"{prefix} t={t}: {fname}={val} out of range [0.0, 1.0]"
                        )

        logger.info(
            "Features check: %d rows, %d errors, %d warnings",
            total, len(errors), len(warnings)
        )
        return {"total": total, "errors": errors, "warnings": warnings}


def _is_valid_date(value: str) -> bool:
    """Return True if value is a YYYY-MM-DD formatted date string."""
    if not value or len(value) != 10:
        return False
    parts = value.split("-")
    if len(parts) != 3:
        return False
    try:
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        return 1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31
    except ValueError:
        return False


def _print_report(label: str, result: dict) -> bool:
    """Print a quality report and return True if there are no errors."""
    total = result["total"]
    errors: list[str] = result["errors"]
    warnings: list[str] = result["warnings"]

    print(f"\n── {label} ──────────────────────────")
    print(f"Rows checked : {total}")
    print(f"Errors       : {len(errors)}")
    print(f"Warnings     : {len(warnings)}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  ✗ {e}")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  ⚠ {w}")

    return len(errors) == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="UBA pipeline data quality checker")
    parser.add_argument("--sessions", help="Path to sessions Parquet dataset")
    parser.add_argument("--features", help="Path to feature vector Parquet dataset")
    args = parser.parse_args()

    if not args.sessions and not args.features:
        parser.error("Provide at least one of --sessions or --features")

    checker = DataQualityChecker()
    all_ok = True

    if args.sessions:
        result = checker.check_sessions(args.sessions)
        ok = _print_report("Sessions Parquet", result)
        all_ok = all_ok and ok

    if args.features:
        result = checker.check_features(args.features)
        ok = _print_report("Feature Vectors Parquet", result)
        all_ok = all_ok and ok

    sys.exit(0 if all_ok else 1)
