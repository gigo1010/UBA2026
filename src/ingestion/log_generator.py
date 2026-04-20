"""Synthetic log generator and CERT r4.2 adapter for the UBA ingestion layer.

Two public classes:

* :class:`LogGenerator` — generates realistic synthetic UBA events and
  publishes them to Kafka, also writing NDJSON files to data/raw/.
* :class:`CertAdapter` — reads CERT r4.2 CSV files and emits events in
  the same Kafka Event schema, so downstream layers are source-agnostic.
"""

import csv
import hashlib
import json
import logging
import os
import pathlib
import random
import time
from datetime import datetime, timezone
from typing import Generator

from src.ingestion.kafka_producer import UBAProducer, get_topic

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

EVENT_TYPES: list[str] = [
    "login_success",
    "login_fail",
    "file_read",
    "file_write",
    "file_delete",
    "net_connect",
    "net_upload",
    "process_exec",
]

# Sampling weights for normal sessions (must sum to 1.0).
# Calibrated against CERT r4.2 Stage 1 statistics:
#   net_upload=53% of all events, process_exec≈0% (no process monitoring in CERT).
_NORMAL_WEIGHTS: list[float] = [
    0.10,  # login_success
    0.03,  # login_fail
    0.14,  # file_read
    0.10,  # file_write
    0.02,  # file_delete
    0.07,  # net_connect
    0.53,  # net_upload   — dominant in CERT r4.2 (email + HTTP uploads)
    0.01,  # process_exec — CERT has no process monitoring logs
]

# CERT timing ratio (after-hours events / business-hours events) = 1.37
# → ~58% of events fall outside 09:00–17:00 UTC.
# Business hours weight = 1.0; after-hours weight = 1.37.
_BUSINESS_HOURS: tuple[int, int] = (9, 17)  # UTC hours [start, end)
_AFTER_HOURS_WEIGHT: float = 1.37

# Resource pools
_WORKSTATIONS: list[str] = [f"WS-{i:03d}" for i in range(1, 51)]

_FILE_PATHS_LOW: list[str] = [
    "/shared/docs/report.docx",
    "/shared/docs/meeting_notes.txt",
    "/public/templates/form.pdf",
    "/shared/presentations/deck.pptx",
    "/shared/docs/project_plan.xlsx",
]

_FILE_PATHS_HIGH: list[str] = [
    "/hr/payroll/salaries.xlsx",
    "/finance/q4_projections.xlsx",
    "/exec/strategic_plan.docx",
    "/legal/contracts/vendor_agreement.pdf",
    "/it/credentials/service_accounts.txt",
    "/hr/personnel/staff_records.csv",
]

_INTERNAL_HOSTS: list[str] = [
    "10.0.0.10",
    "10.0.0.20",
    "10.0.0.100",
    "fileserver.internal",
    "sharepoint.internal",
]

_EXTERNAL_HOSTS: list[str] = [
    "dropbox.com",
    "pastebin.com",
    "drive.google.com",
    "mega.nz",
    "transfer.sh",
]

_PROCESSES_BENIGN: list[str] = [
    "chrome.exe",
    "outlook.exe",
    "excel.exe",
    "word.exe",
    "explorer.exe",
    "teams.exe",
]

_PROCESSES_SUSPICIOUS: list[str] = [
    "cmd.exe",
    "powershell.exe",
    "7z.exe",
    "winscp.exe",
    "putty.exe",
    "psexec.exe",
]


# ── Pseudonymization ─────────────────────────────────────────────────────────

def pseudonymize(username: str, salt: str = "") -> str:
    """Return a stable pseudonymized user ID derived from a real username.

    The original username is never stored, logged, or transmitted.

    Args:
        username: Real username — used only as hash input, never persisted.
        salt: Optional namespace salt to prevent cross-system correlation.

    Returns:
        Pseudonymized ID of the form ``u_<6-hex-chars>``.
    """
    digest = hashlib.sha256(f"{salt}{username}".encode()).hexdigest()[:6]
    return f"u_{digest}"


# ── LogGenerator ─────────────────────────────────────────────────────────────

class LogGenerator:
    """Generates synthetic UBA events and publishes them to Kafka.

    Simulates a pool of pseudonymized users producing realistic event
    sequences over a configurable duration. A configurable fraction of
    sessions are anomalous (insider-threat patterns) and are written
    to ``data/raw/anomalous/`` only — never used for LSTM training.

    Normal sessions are also written to ``data/raw/normal/`` as NDJSON
    (one event per line) for offline use.

    Example::

        gen = LogGenerator(
            num_users=50,
            duration_seconds=300,
            anomaly_rate=0.05,
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL"),
            data_raw_path=os.getenv("DATA_RAW_PATH"),
        )
        gen.run()
    """

    def __init__(
        self,
        num_users: int,
        duration_seconds: int,
        anomaly_rate: float,
        kafka_bootstrap_servers: str,
        data_raw_path: str,
        rng_seed: int | None = None,
    ) -> None:
        """Initialise the generator.

        Args:
            num_users: Number of synthetic users to simulate.
            duration_seconds: Wall-clock seconds to run for.
            anomaly_rate: Fraction of sessions that are anomalous (0.0–1.0).
            kafka_bootstrap_servers: Kafka bootstrap address (host:port).
            data_raw_path: Container-absolute path to the raw data root
                           (e.g. ``/app/data/raw``).
            rng_seed: Optional seed for reproducibility in tests.

        Raises:
            ValueError: If ``anomaly_rate`` is outside [0.0, 1.0].
        """
        if not 0.0 <= anomaly_rate <= 1.0:
            raise ValueError(
                f"anomaly_rate must be in [0.0, 1.0]; got {anomaly_rate}"
            )

        self._num_users = num_users
        self._duration_seconds = duration_seconds
        self._anomaly_rate = anomaly_rate
        self._bootstrap_servers = kafka_bootstrap_servers
        self._data_raw_path = pathlib.Path(data_raw_path)
        self._rng = random.Random(rng_seed)

        # Synthetic user IDs — no real usernames ever created or stored
        self._user_ids: list[str] = [
            pseudonymize(f"synthetic_user_{i}", salt="uba2026")
            for i in range(num_users)
        ]

        logger.info(
            "LogGenerator initialised: users=%d duration=%ds anomaly_rate=%.2f",
            num_users,
            duration_seconds,
            anomaly_rate,
        )

    # ── Public ───────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Generate and publish events for the configured duration.

        Creates output directories, connects to Kafka, then loops until
        the wall-clock deadline is reached, generating one user session
        per iteration and publishing each event to the correct topic.
        """
        self._data_raw_path.joinpath("normal").mkdir(parents=True, exist_ok=True)
        self._data_raw_path.joinpath("anomalous").mkdir(parents=True, exist_ok=True)

        with UBAProducer(self._bootstrap_servers) as producer:
            deadline = time.monotonic() + self._duration_seconds
            session_count = 0

            while time.monotonic() < deadline:
                user_id = self._rng.choice(self._user_ids)
                is_anomalous = self._rng.random() < self._anomaly_rate

                if is_anomalous:
                    events = self._generate_anomalous_session(user_id, _now_ms())
                else:
                    events = self._generate_normal_session(user_id, _now_ms())

                for event in events:
                    producer.send_event(event)

                self._write_events(events, anomalous=is_anomalous)
                session_count += 1

                # Pace the generator — avoid tight-loop flooding
                time.sleep(self._rng.uniform(0.05, 0.2))

        logger.info("LogGenerator finished: %d sessions produced", session_count)

    # ── Session builders ─────────────────────────────────────────────────────

    def _biased_start_time_ms(self, base_ms: int) -> int:
        """Return a session start timestamp biased toward after-hours.

        Samples a random hour weighted by _AFTER_HOURS_WEIGHT so that
        ~58% of sessions start outside 09:00–17:00 UTC, matching the
        CERT r4.2 timing ratio of 1.37.

        Args:
            base_ms: Reference timestamp (epoch ms) — date is preserved.

        Returns:
            Epoch milliseconds with a CERT-aligned hour-of-day.
        """
        hours = list(range(24))
        start_h, end_h = _BUSINESS_HOURS
        weights = [
            1.0 if start_h <= h < end_h else _AFTER_HOURS_WEIGHT
            for h in hours
        ]
        hour = self._rng.choices(hours, weights=weights)[0]
        minute = self._rng.randint(0, 59)
        second = self._rng.randint(0, 59)
        base_s = base_ms // 1000
        dt = datetime.fromtimestamp(base_s, tz=timezone.utc).replace(
            hour=hour, minute=minute, second=second, microsecond=0
        )
        return int(dt.timestamp() * 1000)

    def _generate_normal_session(
        self, user_id: str, start_time_ms: int
    ) -> list[dict]:
        """Generate a plausible normal user session.

        Sessions start with a login_success event, followed by 5–20
        work events sampled from the CERT-calibrated weight distribution,
        with 30-second to 10-minute gaps between events. Start time is
        biased toward after-hours to match CERT r4.2 timing ratio = 1.37.

        Args:
            user_id: Pseudonymized user identifier.
            start_time_ms: Session start timestamp in epoch milliseconds.

        Returns:
            Ordered list of event dicts conforming to the Kafka Event schema.
        """
        events: list[dict] = []
        ts = self._biased_start_time_ms(start_time_ms)

        events.append(self._make_event(user_id, "login_success", ts))
        ts += self._rng.randint(1_000, 5_000)

        for _ in range(self._rng.randint(5, 20)):
            event_type = self._rng.choices(EVENT_TYPES, weights=_NORMAL_WEIGHTS)[0]
            events.append(self._make_event(user_id, event_type, ts))
            ts += self._rng.randint(30_000, 600_000)

        return events

    def _generate_anomalous_session(
        self, user_id: str, start_time_ms: int
    ) -> list[dict]:
        """Generate an anomalous session representing an insider threat pattern.

        Rotates among four attack patterns, each designed to produce
        feature sequences that are OUT OF DISTRIBUTION relative to normal
        training data so the LSTM reconstruction error is detectably high:

        * **exfiltration** — rapid file_delete → net_upload cycles on
          sensitive resources (50-300ms between events). file_delete is
          rare in normal sessions (weight=0.02), net_upload to external
          is essentially absent from normal training.
        * **brute_force** — ultra-fast login_fail bursts (50-200ms apart)
          followed by immediate file_delete + net_upload to external.
        * **bulk_access** — rapid alternating file_delete / file_write /
          net_upload triplets (50-200ms apart) — all three are rare in
          normal sessions (weights 0.02, 0.20, 0.05).
        * **suspicious_exec** — repeating process_exec (suspicious) →
          file_delete → net_upload chains (100-300ms apart) — none of
          these transitions appear in the normal session distribution.

        All patterns use inter-event gaps of 50-500ms, versus the normal
        session gap of 30s-10min, making time_delta_s strongly
        out-of-distribution for the LSTM.

        Args:
            user_id: Pseudonymized user identifier.
            start_time_ms: Session start timestamp in epoch milliseconds.

        Returns:
            Ordered list of event dicts conforming to the Kafka Event schema.
        """
        pattern = self._rng.choice(
            ["exfiltration", "brute_force", "bulk_access", "suspicious_exec"]
        )
        events: list[dict] = []
        ts = start_time_ms

        match pattern:
            case "exfiltration":
                # Rapid file_delete → net_upload cycles on sensitive files.
                # Both event types are rare in normal training; the 50-300ms
                # inter-event gaps are ≈100-6000× faster than normal sessions.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._rng.randint(100, 500)
                for _ in range(self._rng.randint(8, 16)):
                    events.append(
                        self._make_event(user_id, "file_delete", ts, high_sensitivity=True)
                    )
                    ts += self._rng.randint(50, 300)
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._rng.randint(50, 300)
                events.append(
                    self._make_event(user_id, "process_exec", ts, suspicious=True)
                )

            case "brute_force":
                # Ultra-rapid login_fail bursts (50-200ms) — the extremely
                # short time_delta_s values are far outside normal training
                # distribution (normal min gap ≈ 30s).
                for _ in range(self._rng.randint(8, 15)):
                    events.append(self._make_event(user_id, "login_fail", ts))
                    ts += self._rng.randint(50, 200)
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._rng.randint(100, 500)
                # Immediately chain into file_delete + external upload — a
                # transition sequence absent from all normal sessions.
                for _ in range(self._rng.randint(4, 8)):
                    events.append(
                        self._make_event(user_id, "file_delete", ts, high_sensitivity=True)
                    )
                    ts += self._rng.randint(100, 400)
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._rng.randint(100, 400)

            case "bulk_access":
                # Rapid file_delete → file_write → net_upload triplets.
                # file_delete (0.02) and net_upload (0.05) are the rarest
                # normal event types; appearing in every triplet means the
                # event-type sequence is maximally unlike normal training data.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._rng.randint(100, 500)
                for _ in range(self._rng.randint(8, 15)):
                    events.append(
                        self._make_event(user_id, "file_delete", ts, high_sensitivity=True)
                    )
                    ts += self._rng.randint(50, 200)
                    events.append(
                        self._make_event(
                            user_id, "file_write", ts,
                            high_sensitivity=True, large_bytes=True,
                        )
                    )
                    ts += self._rng.randint(50, 200)
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._rng.randint(50, 200)

            case "suspicious_exec":
                # Repeating process_exec(suspicious) → file_delete → net_upload
                # chain. process_exec itself is only 0.06 of normal traffic;
                # suspicious process followed immediately by file_delete then
                # external upload is essentially zero-probability in training.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._rng.randint(100, 500)
                for _ in range(self._rng.randint(5, 10)):
                    events.append(
                        self._make_event(user_id, "process_exec", ts, suspicious=True)
                    )
                    ts += self._rng.randint(100, 300)
                    events.append(
                        self._make_event(user_id, "file_delete", ts, high_sensitivity=True)
                    )
                    ts += self._rng.randint(100, 300)
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._rng.randint(100, 300)

        logger.debug(
            "Anomalous session [%s]: %d events for user %s",
            pattern,
            len(events),
            user_id,
        )
        return events

    # ── Event construction ───────────────────────────────────────────────────

    def _make_event(
        self,
        user_id: str,
        event_type: str,
        timestamp_ms: int,
        high_sensitivity: bool = False,
        large_bytes: bool = False,
        external: bool = False,
        suspicious: bool = False,
    ) -> dict:
        """Construct a single event conforming to the Kafka Event schema.

        The returned dict contains exactly:
        ``timestamp``, ``user_id``, ``event_type``, ``resource``,
        ``source_ip``, ``metadata``. No ``label`` field.

        Args:
            user_id: Pseudonymized user identifier.
            event_type: One of the 8 valid UBA event types.
            timestamp_ms: Event timestamp in epoch milliseconds.
            high_sensitivity: Use sensitive file paths / resources.
            large_bytes: Use abnormally large byte counts.
            external: Use external hostnames for network events.
            suspicious: Use suspicious process names.

        Returns:
            Kafka Event schema-compliant dict.
        """
        resource, metadata = self._build_resource_and_metadata(
            event_type,
            high_sensitivity=high_sensitivity,
            large_bytes=large_bytes,
            external=external,
            suspicious=suspicious,
        )
        return {
            "timestamp": timestamp_ms,
            "user_id": user_id,
            "event_type": event_type,
            "resource": resource,
            "source_ip": self._random_source_ip(),
            "metadata": metadata,
        }

    def _build_resource_and_metadata(
        self,
        event_type: str,
        high_sensitivity: bool,
        large_bytes: bool,
        external: bool,
        suspicious: bool,
    ) -> tuple[str, dict]:
        """Return a (resource, metadata) pair appropriate for the event type.

        Args:
            event_type: UBA event type string.
            high_sensitivity: Prefer sensitive resources.
            large_bytes: Generate large byte counts.
            external: Use external hosts for network events.
            suspicious: Use suspicious process names.

        Returns:
            Tuple of (resource string, metadata dict).
        """
        match event_type:
            case "login_success" | "login_fail":
                pc = self._rng.choice(_WORKSTATIONS)
                return pc, {"pc": pc, "auth_method": "password"}

            case "file_read" | "file_write" | "file_delete":
                pool = _FILE_PATHS_HIGH if high_sensitivity else _FILE_PATHS_LOW
                path = self._rng.choice(pool)
                bytes_val = (
                    self._rng.randint(500_000, 5_000_000)
                    if large_bytes
                    else self._rng.randint(512, 102_400)
                )
                return path, {
                    "bytes": bytes_val,
                    "file_type": pathlib.Path(path).suffix,
                }

            case "net_connect":
                host = (
                    self._rng.choice(_EXTERNAL_HOSTS)
                    if external
                    else self._rng.choice(_INTERNAL_HOSTS)
                )
                return host, {
                    "bytes": self._rng.randint(128, 4_096),
                    "protocol": "HTTPS",
                    "port": 443,
                }

            case "net_upload":
                host = (
                    self._rng.choice(_EXTERNAL_HOSTS)
                    if external
                    else self._rng.choice(_INTERNAL_HOSTS)
                )
                bytes_val = (
                    self._rng.randint(10_000_000, 100_000_000)
                    if large_bytes
                    else self._rng.randint(1_024, 512_000)
                )
                return host, {
                    "bytes": bytes_val,
                    "protocol": "FTP" if external else "SMB",
                    "port": 21 if external else 445,
                }

            case "process_exec":
                proc = (
                    self._rng.choice(_PROCESSES_SUSPICIOUS)
                    if suspicious
                    else self._rng.choice(_PROCESSES_BENIGN)
                )
                return proc, {"process_name": proc, "args": ""}

            case _:
                return "unknown", {}

    def _random_source_ip(self) -> str:
        """Return a random internal RFC-1918 IPv4 address."""
        return f"10.0.{self._rng.randint(0, 10)}.{self._rng.randint(1, 254)}"

    # ── File output ──────────────────────────────────────────────────────────

    def _write_events(self, events: list[dict], anomalous: bool) -> None:
        """Append a session's events to the NDJSON file for today's date.

        Normal sessions go to ``data/raw/normal/``.
        Anomalous sessions go to ``data/raw/anomalous/``.
        Anomalous events are NEVER written to the normal directory.

        Args:
            events: Ordered list of event dicts for one session.
            anomalous: Route to anomalous directory when True.
        """
        subdir = "anomalous" if anomalous else "normal"
        date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        out_path = self._data_raw_path / subdir / f"events_{date_str}.ndjson"

        try:
            with out_path.open("a", encoding="utf-8") as fh:
                for event in events:
                    fh.write(json.dumps(event) + "\n")
        except OSError as exc:
            logger.error("Failed to write events to %s: %s", out_path, exc)
            raise


# ── CertAdapter ──────────────────────────────────────────────────────────────

class CertAdapter:
    """Reads CERT r4.2 CSV files and emits events in the Kafka Event schema.

    Produces output identical to :class:`LogGenerator` so that downstream
    Spark/sessionizer code cannot distinguish between synthetic and CERT
    sources.

    Supported CERT files: ``logon.csv``, ``file.csv``, ``device.csv``,
    ``http.csv``, ``email.csv``.  ``psychometric.csv`` is NOT ingested.

    Example::

        adapter = CertAdapter(
            cert_data_path=os.getenv("CERT_DATA_PATH"),
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL"),
            pseudonym_salt="cert-r42",
        )
        adapter.run()
    """

    _LOGON_DATE_FMT = "%m/%d/%Y %H:%M:%S"

    def __init__(
        self,
        cert_data_path: str,
        kafka_bootstrap_servers: str,
        pseudonym_salt: str = "cert-r42",
    ) -> None:
        """Initialise the CERT adapter.

        Args:
            cert_data_path: Container-absolute path to the CERT CSV directory
                            (e.g. ``/app/data/raw/cert``).
            kafka_bootstrap_servers: Kafka bootstrap address (host:port).
            pseudonym_salt: Salt used when pseudonymizing CERT usernames.
                            Must differ from the synthetic generator salt to
                            avoid ID collisions.
        """
        self._cert_path = pathlib.Path(cert_data_path)
        self._bootstrap_servers = kafka_bootstrap_servers
        self._salt = pseudonym_salt
        logger.info("CertAdapter initialised: cert_path=%s", self._cert_path)

    # ── Public ───────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Stream all available CERT CSV files to Kafka in schema order.

        Processes logon → file → device → http → email. Missing files are
        skipped with a warning.
        """
        with UBAProducer(self._bootstrap_servers) as producer:
            total = 0
            for event in self._all_events():
                producer.send_event(event)
                total += 1
            logger.info("CertAdapter finished: %d events published", total)

    def _all_events(self) -> Generator[dict, None, None]:
        """Yield all events from all supported CERT CSV files.

        Yields:
            Event dicts conforming to the Kafka Event schema.
        """
        yield from self._stream_logon_events()
        yield from self._stream_file_events()
        yield from self._stream_device_events()
        yield from self._stream_http_events()
        yield from self._stream_email_events()

    # ── Per-file streamers ───────────────────────────────────────────────────

    def _stream_logon_events(self) -> Generator[dict, None, None]:
        """Stream ``logon.csv`` → ``auth-events`` topic.

        Columns: id, date, time, user, pc, activity

        Yields:
            Kafka Event schema dicts with event_type login_success or login_fail.
        """
        path = self._cert_path / "logon.csv"
        if not path.exists():
            logger.warning("CERT logon.csv not found at %s — skipping", path)
            return

        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    ts = self._parse_cert_timestamp(row["date"], row.get("time", ""))
                    event_type = (
                        "login_success"
                        if row.get("activity", "").lower() == "logon"
                        else "login_fail"
                    )
                    yield {
                        "timestamp": ts,
                        "user_id": pseudonymize(row["user"], salt=self._salt),
                        "event_type": event_type,
                        "resource": row.get("pc", "unknown"),
                        "source_ip": "unknown",
                        "metadata": {
                            "pc": row.get("pc", "unknown"),
                            "cert_id": row.get("id", ""),
                        },
                    }
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed logon row: %s — %s", row, exc)

    def _stream_file_events(self) -> Generator[dict, None, None]:
        """Stream ``file.csv`` → ``file-events`` topic.

        Columns: id, date, time, user, pc, filename, activity

        Yields:
            Kafka Event schema dicts with file_read / file_write / file_delete.
        """
        path = self._cert_path / "file.csv"
        if not path.exists():
            logger.warning("CERT file.csv not found at %s — skipping", path)
            return

        activity_map = {
            "open":   "file_read",
            "write":  "file_write",
            "delete": "file_delete",
            "copy":   "file_read",
        }

        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    ts = self._parse_cert_timestamp(row["date"], row.get("time", ""))
                    activity = row.get("activity", "open").lower()
                    event_type = activity_map.get(activity, "file_read")
                    filename = row.get("filename", "unknown")
                    yield {
                        "timestamp": ts,
                        "user_id": pseudonymize(row["user"], salt=self._salt),
                        "event_type": event_type,
                        "resource": filename,
                        "source_ip": "unknown",
                        "metadata": {
                            "bytes": 0,
                            "file_type": pathlib.Path(filename).suffix,
                            "pc": row.get("pc", "unknown"),
                            "cert_id": row.get("id", ""),
                        },
                    }
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed file row: %s — %s", row, exc)

    def _stream_device_events(self) -> Generator[dict, None, None]:
        """Stream ``device.csv`` (USB) → ``file-events`` topic.

        Columns: id, date, time, user, pc, activity

        Yields:
            Kafka Event schema dicts with event_type file_write (USB connect).
        """
        path = self._cert_path / "device.csv"
        if not path.exists():
            logger.warning("CERT device.csv not found at %s — skipping", path)
            return

        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    ts = self._parse_cert_timestamp(row["date"], row.get("time", ""))
                    yield {
                        "timestamp": ts,
                        "user_id": pseudonymize(row["user"], salt=self._salt),
                        "event_type": "file_write",
                        "resource": "USB_DEVICE",
                        "source_ip": "unknown",
                        "metadata": {
                            "bytes": 0,
                            "file_type": "",
                            "pc": row.get("pc", "unknown"),
                            "device_activity": row.get("activity", ""),
                            "cert_id": row.get("id", ""),
                        },
                    }
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed device row: %s — %s", row, exc)

    def _stream_http_events(self) -> Generator[dict, None, None]:
        """Stream ``http.csv`` → ``network-events`` topic.

        Columns: id, date, time, user, pc, url, bytes

        Yields:
            Kafka Event schema dicts with event_type net_connect or net_upload.
        """
        path = self._cert_path / "http.csv"
        if not path.exists():
            logger.warning("CERT http.csv not found at %s — skipping", path)
            return

        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    ts = self._parse_cert_timestamp(row["date"], row.get("time", ""))
                    bytes_val = int(row.get("bytes", 0) or 0)
                    event_type = "net_upload" if bytes_val > 100_000 else "net_connect"
                    yield {
                        "timestamp": ts,
                        "user_id": pseudonymize(row["user"], salt=self._salt),
                        "event_type": event_type,
                        "resource": row.get("url", "unknown"),
                        "source_ip": "unknown",
                        "metadata": {
                            "bytes": bytes_val,
                            "protocol": "HTTP",
                            "port": 80,
                            "pc": row.get("pc", "unknown"),
                            "cert_id": row.get("id", ""),
                        },
                    }
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed http row: %s — %s", row, exc)

    def _stream_email_events(self) -> Generator[dict, None, None]:
        """Stream ``email.csv`` → ``network-events`` topic.

        Columns: id, date, time, user, pc, to, cc, bcc, size

        Yields:
            Kafka Event schema dicts with event_type net_upload.
        """
        path = self._cert_path / "email.csv"
        if not path.exists():
            logger.warning("CERT email.csv not found at %s — skipping", path)
            return

        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    ts = self._parse_cert_timestamp(row["date"], row.get("time", ""))
                    size = int(row.get("size", 0) or 0)
                    yield {
                        "timestamp": ts,
                        "user_id": pseudonymize(row["user"], salt=self._salt),
                        "event_type": "net_upload",
                        "resource": row.get("to", "unknown"),
                        "source_ip": "unknown",
                        "metadata": {
                            "bytes": size,
                            "protocol": "SMTP",
                            "port": 25,
                            "pc": row.get("pc", "unknown"),
                            "cert_id": row.get("id", ""),
                        },
                    }
                except (KeyError, ValueError) as exc:
                    logger.warning("Skipping malformed email row: %s — %s", row, exc)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _parse_cert_timestamp(self, date_str: str, time_str: str) -> int:
        """Parse a CERT date+time pair into epoch milliseconds.

        Handles two column layouts found in CERT releases:
        - Separate columns: date="01/02/2010", time="06:49:00"
        - Combined column:  date="01/02/2010 06:49:00", time="" (r4.2 layout)

        Args:
            date_str: Date string from CERT CSV — may include the time component.
            time_str: Time string from CERT CSV — empty when date includes the time.

        Returns:
            Unix epoch milliseconds as int.

        Raises:
            ValueError: If the date string cannot be parsed.
        """
        time_part = time_str.strip()
        # If time is already embedded in date_str, use it directly; otherwise combine.
        combined = date_str.strip() if not time_part else f"{date_str.strip()} {time_part}"
        dt = datetime.strptime(combined, self._LOGON_DATE_FMT)
        dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)


# ── Utilities ────────────────────────────────────────────────────────────────

def _now_ms() -> int:
    """Return the current Unix epoch time in milliseconds."""
    return int(time.time() * 1000)
