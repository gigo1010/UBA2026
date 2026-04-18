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

# Sampling weights for normal sessions — calibrated to CERT r4.2 statistics
# (Stage 4 redesign: CERT normal breakdown from analyze_cert_stats.py Stage 1)
# CERT: net_upload 55%, net_connect 11%, login_success 10%, file_write 9%,
#       file_read 9%, login_fail 8%, file_delete ~0%, process_exec ~0%
_NORMAL_WEIGHTS: list[float] = [
    0.09,  # login_success  (was 0.20 — CERT shows ~10%)
    0.07,  # login_fail     (was 0.02 — CERT shows ~8%)
    0.08,  # file_read      (was 0.30 — CERT shows ~9%)
    0.08,  # file_write     (was 0.20 — CERT shows ~9%)
    0.01,  # file_delete    (was 0.02 — near-zero in CERT)
    0.10,  # net_connect    (was 0.15 — CERT shows ~11%)
    0.55,  # net_upload     (was 0.05 — CERT shows ~55%)
    0.02,  # process_exec   (was 0.06 — near-zero in CERT)
]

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

    def _generate_normal_session(
        self, user_id: str, start_time_ms: int
    ) -> list[dict]:
        """Generate a plausible normal user session.

        Calibrated to CERT r4.2 statistics (Stage 4 redesign):
        - Session length: geometric-like distribution (median≈2 events, p95≈11)
          matching CERT's short-session profile (median=1, p95=11).
        - Inter-event timing: lognormal with median≈164s, σ≈1.26, capped at 1800s,
          matching CERT normal timing (p50=164s, p95=1304s).
        - Event weights: dominated by net_upload (~55%) matching CERT normal.

        Args:
            user_id: Pseudonymized user identifier.
            start_time_ms: Session start timestamp in epoch milliseconds.

        Returns:
            Ordered list of event dicts conforming to the Kafka Event schema.
        """
        events: list[dict] = []
        ts = start_time_ms

        # Sessions often start with a login (but not always, matching CERT)
        if self._rng.random() < 0.70:
            events.append(self._make_event(user_id, "login_success", ts))
            ts += self._cert_gap_ms()

        # CERT session lengths: min=1, median≈2, p75≈4, p95≈11
        # Geometric-like: most sessions are short, long tail
        n_events = min(int(self._rng.expovariate(1 / 4.0)) + 1, 20)

        for _ in range(n_events):
            event_type = self._rng.choices(EVENT_TYPES, weights=_NORMAL_WEIGHTS)[0]
            events.append(self._make_event(user_id, event_type, ts))
            ts += self._cert_gap_ms()

        if not events:
            # Edge case: at least one event per session
            events.append(self._make_event(user_id, "net_upload", ts))

        return events

    def _cert_gap_ms(self) -> int:
        """Sample an inter-event gap matching CERT r4.2 timing distribution.

        Uses lognormal(μ=5.10, σ=1.26) which gives median≈164s and p95≈1304s,
        matching the Stage 1 statistical profile. Caps at 1800s (idle timeout).

        Returns:
            Gap in milliseconds.
        """
        raw_s = self._rng.lognormvariate(5.10, 1.26)
        capped_s = min(raw_s, 1800.0)
        return max(1000, int(capped_s * 1000))

    def _generate_anomalous_session(
        self, user_id: str, start_time_ms: int
    ) -> list[dict]:
        """Generate an anomalous session representing a CERT r4.2-style insider threat.

        Stage 4 redesign: patterns now use human-speed timing (minutes, not
        milliseconds) and are calibrated to the trigram over-representations
        found in CERT r4.2 Stage 1 analysis.  The discriminative signal is the
        event_type SEQUENCE, not the inter-event timing gap.

        Four patterns, each targeting specific insider trigrams from CERT:

        * **credential_abuse** — multiple login_fail bursts → login_success →
          sensitive file access.  Targets trigrams:
          login_fail→login_fail→login_success (6.8×),
          login_fail→login_success→file_read (7.7×).

        * **login_chain_exfil** — repeated re-login then immediate file
          access + net_upload.  Targets trigrams:
          login_success→login_success→file_read (25.6×),
          login_success→login_success→file_write (5.4×).

        * **file_staging** — alternating file_write / file_read / file_write
          then bulk upload.  Targets trigrams:
          file_write→file_read→file_write (4.9×),
          file_read→file_write→net_upload,
          net_upload→file_write→net_upload (3.5×).

        * **write_then_exfil** — interleaved net_upload and file_write bursts.
          Targets trigrams:
          net_upload→file_write→net_upload (3.5×),
          net_upload→net_upload→file_write (3.2×),
          file_write→net_upload→net_upload (3.2×).

        All patterns use human-speed gaps (_cert_gap_ms) so that timing is NOT
        the discriminative signal — the LSTM must learn from event sequences.

        Args:
            user_id: Pseudonymized user identifier.
            start_time_ms: Session start timestamp in epoch milliseconds.

        Returns:
            Ordered list of event dicts conforming to the Kafka Event schema.
        """
        pattern = self._rng.choice(
            ["credential_abuse", "login_chain_exfil", "file_staging", "write_then_exfil"]
        )
        events: list[dict] = []
        ts = start_time_ms

        match pattern:
            case "credential_abuse":
                # Multiple login_fail bursts → login_success → file access.
                # CERT trigrams: login_fail→login_fail→login_success (6.8×),
                #                login_fail→login_success→file_read/write (7.7×).
                # The repeated fail→success→read sequence is rare in normal
                # sessions because normal sessions rarely have login_fail inside
                # the session body.
                for _ in range(self._rng.randint(2, 3)):
                    # Burst of login failures
                    n_fails = self._rng.randint(3, 6)
                    for _ in range(n_fails):
                        events.append(self._make_event(user_id, "login_fail", ts))
                        ts += self._cert_gap_ms()
                    # Eventually succeeds
                    events.append(self._make_event(user_id, "login_success", ts))
                    ts += self._cert_gap_ms()
                    # Then accesses sensitive files — the suspicious part
                    for _ in range(self._rng.randint(2, 4)):
                        etype = self._rng.choice(["file_read", "file_write"])
                        events.append(
                            self._make_event(user_id, etype, ts, high_sensitivity=True)
                        )
                        ts += self._cert_gap_ms()
                # Optional exfiltration at end
                if self._rng.random() < 0.6:
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )

            case "login_chain_exfil":
                # Repeated re-login then immediate sensitive file access.
                # CERT trigrams: login_success→login_success→file_read (25.6×),
                #                login_success→login_success→file_write (5.4×).
                # Normal sessions only login once at the start; re-logging in
                # the middle of a session is a strong insider signal.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._cert_gap_ms()
                for _ in range(self._rng.randint(3, 5)):
                    # Re-login (unusual — normal users don't re-authenticate mid-session)
                    events.append(self._make_event(user_id, "login_success", ts))
                    ts += self._cert_gap_ms()
                    # Immediately access sensitive resource
                    etype = self._rng.choice(["file_read", "file_write"])
                    events.append(
                        self._make_event(user_id, etype, ts, high_sensitivity=True)
                    )
                    ts += self._cert_gap_ms()
                    # Sometimes upload
                    if self._rng.random() < 0.5:
                        events.append(
                            self._make_event(
                                user_id, "net_upload", ts, large_bytes=True, external=True
                            )
                        )
                        ts += self._cert_gap_ms()

            case "file_staging":
                # Alternating file_write / file_read / file_write then bulk upload.
                # CERT trigrams: file_write→file_read→file_write (4.9×),
                #                file_read→file_write→net_upload,
                #                net_upload→file_write→net_upload (3.5×).
                # Represents an insider collecting and staging data before exfil.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._cert_gap_ms()
                for _ in range(self._rng.randint(4, 7)):
                    # file_write → file_read → file_write alternation
                    events.append(
                        self._make_event(user_id, "file_write", ts, high_sensitivity=True)
                    )
                    ts += self._cert_gap_ms()
                    events.append(
                        self._make_event(user_id, "file_read", ts, high_sensitivity=True)
                    )
                    ts += self._cert_gap_ms()
                    events.append(
                        self._make_event(
                            user_id, "file_write", ts,
                            high_sensitivity=True, large_bytes=True,
                        )
                    )
                    ts += self._cert_gap_ms()
                # Bulk upload at the end
                for _ in range(self._rng.randint(2, 4)):
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._cert_gap_ms()

            case "write_then_exfil":
                # Interleaved net_upload and file_write — bulk staged exfiltration.
                # CERT trigrams: net_upload→file_write→net_upload (3.5×),
                #                net_upload→net_upload→file_write (3.2×),
                #                file_write→net_upload→net_upload (3.2×).
                # Differs from normal (which is mostly pure net_upload runs)
                # by the file_write events interspersed with uploads.
                events.append(self._make_event(user_id, "login_success", ts))
                ts += self._cert_gap_ms()
                for _ in range(self._rng.randint(5, 9)):
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._cert_gap_ms()
                    # Occasional file_write breaks the pure upload stream
                    if self._rng.random() < 0.6:
                        events.append(
                            self._make_event(
                                user_id, "file_write", ts, high_sensitivity=True
                            )
                        )
                        ts += self._cert_gap_ms()
                    events.append(
                        self._make_event(
                            user_id, "net_upload", ts, large_bytes=True, external=True
                        )
                    )
                    ts += self._cert_gap_ms()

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
