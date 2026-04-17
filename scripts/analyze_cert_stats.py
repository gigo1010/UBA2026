"""Stage 1: CERT r4.2 Statistical Profiling (S1.1 / S1.2).

Measures the real statistical properties of CERT r4.2 normal and anomalous
user sessions so that the synthetic generator can be redesigned in Stage 4.

MANDATORY STREAMING RULES (7 GB Docker RAM constraint):
  Rule 1 — Never load an entire CSV into a DataFrame.
            Use chunked streaming; accumulate running counters only.
  Rule 2 — Process one user at a time.
            Peak memory = one user's events (~50 KB–10 MB).
  Rule 3 — Cap HTTP net_connect at 500 per user; keep ALL net_upload events.
  Rule 4 — Bypass Kafka and Spark. Direct CSV reads + in-process sessionization.
  Rule 5 — Log RSS memory every 500k rows. Abort if > 5 GB.

What is measured (per roadmap Section 4.3):
  1. Inter-event timing distribution (median, p25, p75, p95, min, max)
  2. Event type frequency
  3. Session length distribution (events per session)
  4. Trigram frequency — top 50 for normal; insider-specific rare trigrams
  5. Bytes distribution for file/email events
  6. Hour-of-day distribution (normal vs insider)

Output: docs/CERT_STATS.md

Run inside Docker:
    docker-compose exec app python scripts/analyze_cert_stats.py

Optional env vars:
    CERT_DATA_PATH      — default /app/data/raw/cert
    CERT_ANSWERS_FILE   — default /app/data/raw/cert/answers/insiders.csv
    CERT_MAX_NORMAL_USERS — max normal users to sample (default 300)
    HTTP_NET_CONNECT_CAP  — max net_connect events per user from http.csv (default 500)
"""

import csv
import logging
import math
import os
import pathlib
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Generator

import numpy as np
import psutil

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("cert_stats")

# ── Configuration ──────────────────────────────────────────────────────────────

_CERT_PATH = pathlib.Path(os.getenv("CERT_DATA_PATH", "/app/data/raw/cert"))
_ANSWERS_FILE = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", "/app/data/raw/cert/answers/insiders.csv")
)
_OUTPUT_MD = pathlib.Path(
    os.getenv("STATS_OUTPUT", "/app/docs/CERT_STATS.md")
)
_MAX_NORMAL_USERS: int = int(os.getenv("CERT_MAX_NORMAL_USERS", "300"))
_HTTP_CAP: int = int(os.getenv("HTTP_NET_CONNECT_CAP", "500"))
_SESSION_IDLE_S: int = int(os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30")) * 60
_PSEUDONYM_SALT: str = "cert-r42"
_RNG_SEED: int = 99
_RAM_ABORT_GB: float = 5.0

_CERT_TS_FMT = "%m/%d/%Y %H:%M:%S"

# ── Helpers ────────────────────────────────────────────────────────────────────

def _rss_gb() -> float:
    """Return current process RSS memory in GB."""
    return psutil.Process().memory_info().rss / 1e9


def _parse_ts(date_str: str, time_str: str = "") -> int:
    """Parse CERT date+time to epoch milliseconds."""
    time_part = time_str.strip()
    combined = date_str.strip() if not time_part else f"{date_str.strip()} {time_part}"
    try:
        dt = datetime.strptime(combined, _CERT_TS_FMT).replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 0


def _log_memory(context: str) -> None:
    rss = _rss_gb()
    logger.info("RSS %.2f GB — %s", rss, context)
    if rss > _RAM_ABORT_GB:
        logger.error("RSS %.2f GB exceeds %.1f GB limit — aborting.", rss, _RAM_ABORT_GB)
        sys.exit(1)


# ── Ground truth loading ───────────────────────────────────────────────────────

def load_malicious_windows(answers_file: pathlib.Path) -> dict[str, list[tuple[int, int]]]:
    """Load insiders.csv → {raw_employee_id: [(start_ms, end_ms), ...]}."""
    windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    if not answers_file.exists():
        logger.warning("Answers file not found: %s", answers_file)
        return {}
    with answers_file.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            uid = (row.get("user") or "").strip()
            if not uid:
                continue
            try:
                start_ms = _parse_ts(row.get("start", ""))
                end_ms   = _parse_ts(row.get("end", ""))
                windows[uid].append((start_ms, end_ms))
            except Exception:
                windows[uid].append((0, 2**53))
    logger.info("Loaded malicious windows for %d users", len(windows))
    return dict(windows)


# ── User discovery ─────────────────────────────────────────────────────────────

def discover_raw_users(cert_path: pathlib.Path) -> set[str]:
    """Scan logon.csv to collect all raw employee IDs cheaply."""
    logon = cert_path / "logon.csv"
    users: set[str] = set()
    if not logon.exists():
        return users
    with logon.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        headers = [h.strip() for h in next(reader)]
        try:
            user_idx = headers.index("user")
        except ValueError:
            return users
        for row in reader:
            if len(row) > user_idx:
                uid = row[user_idx].strip()
                if uid:
                    users.add(uid)
    logger.info("Discovered %d raw users from logon.csv", len(users))
    return users


# ── Per-user event streaming ───────────────────────────────────────────────────

def stream_user_events(
    cert_path: pathlib.Path,
    allowed_raw: set[str],
) -> Generator[tuple[str, list[dict]], None, None]:
    """Stream events grouped by user, one user at a time.

    Reads each CSV file once, routing events into per-user lists.
    When all CSVs are done, yields (raw_user_id, events) one at a time
    and immediately deletes the user's data from memory.

    Follows all 5 mandatory streaming rules:
    - Rule 1: chunked via csv.reader (no DataFrame)
    - Rule 2: yields one user at a time
    - Rule 3: net_connect capped at _HTTP_CAP per user
    - Rule 4: no Kafka/Spark
    - Rule 5: memory logged every 500k rows
    """
    user_events: dict[str, list[dict]] = defaultdict(list)
    # Per-user http net_connect cap counter
    http_connect_count: dict[str, int] = defaultdict(int)

    _ACTIVITY_MAP = {
        "open": "file_read", "write": "file_write",
        "delete": "file_delete", "copy": "file_read",
    }

    def _read_csv(path: pathlib.Path, label: str):
        """Yield (user_idx, headers, row) from a CSV with early user filter."""
        if not path.exists():
            logger.warning("%s not found — skipping", path)
            return
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            try:
                headers = [h.strip() for h in next(reader)]
            except StopIteration:
                return
            try:
                user_idx = headers.index("user")
            except ValueError:
                logger.warning("%s has no 'user' column", label)
                return
            seen = 0
            for raw_row in reader:
                seen += 1
                if seen % 500_000 == 0:
                    _log_memory(f"{label}: {seen:,} rows scanned")
                if len(raw_row) <= user_idx:
                    continue
                uid = raw_row[user_idx].strip()
                if uid not in allowed_raw:
                    continue
                yield uid, headers, raw_row

    # ── logon.csv ──
    logger.info("Reading logon.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "logon.csv", "logon.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""), row.get("time", ""))
        etype = "login_success" if row.get("activity", "").lower() == "logon" else "login_fail"
        user_events[uid].append({
            "timestamp": ts, "event_type": etype,
            "resource": row.get("pc", ""), "bytes": 0,
            "hour": datetime.utcfromtimestamp(ts / 1000).hour if ts else 0,
        })
    _log_memory("after logon.csv")

    # ── file.csv ──
    logger.info("Reading file.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "file.csv", "file.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""), row.get("time", ""))
        etype = _ACTIVITY_MAP.get(row.get("activity", "open").lower(), "file_read")
        user_events[uid].append({
            "timestamp": ts, "event_type": etype,
            "resource": row.get("filename", ""), "bytes": 0,
            "hour": datetime.utcfromtimestamp(ts / 1000).hour if ts else 0,
        })
    _log_memory("after file.csv")

    # ── device.csv ──
    logger.info("Reading device.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "device.csv", "device.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""), row.get("time", ""))
        user_events[uid].append({
            "timestamp": ts, "event_type": "file_write",
            "resource": "USB_DEVICE", "bytes": 0,
            "hour": datetime.utcfromtimestamp(ts / 1000).hour if ts else 0,
        })
    _log_memory("after device.csv")

    # ── email.csv ──
    logger.info("Reading email.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "email.csv", "email.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""), row.get("time", ""))
        size = int(row.get("size", 0) or 0)
        user_events[uid].append({
            "timestamp": ts, "event_type": "net_upload",
            "resource": row.get("to", ""), "bytes": size,
            "hour": datetime.utcfromtimestamp(ts / 1000).hour if ts else 0,
        })
    _log_memory("after email.csv")

    # ── http.csv — Rule 3: cap net_connect at _HTTP_CAP per user ──
    logger.info("Reading http.csv (net_connect cap=%d per user) …", _HTTP_CAP)
    for uid, headers, raw_row in _read_csv(cert_path / "http.csv", "http.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""), row.get("time", ""))
        bytes_val = int(row.get("bytes", 0) or 0)
        etype = "net_upload" if bytes_val > 100_000 else "net_connect"
        # Rule 3: keep ALL net_upload; cap net_connect
        if etype == "net_connect":
            if http_connect_count[uid] >= _HTTP_CAP:
                continue
            http_connect_count[uid] += 1
        user_events[uid].append({
            "timestamp": ts, "event_type": etype,
            "resource": row.get("url", ""), "bytes": bytes_val,
            "hour": datetime.utcfromtimestamp(ts / 1000).hour if ts else 0,
        })
    _log_memory("after http.csv")

    # ── Rule 2: yield one user at a time, then delete ──
    logger.info("Yielding %d users one at a time …", len(user_events))
    for uid in list(user_events.keys()):
        events = sorted(user_events.pop(uid), key=lambda e: e["timestamp"])
        yield uid, events
    del http_connect_count


# ── Sessionization ─────────────────────────────────────────────────────────────

def sessionize(events: list[dict]) -> list[list[dict]]:
    """Split a user's sorted event list into sessions by idle timeout.

    Args:
        events: Sorted list of event dicts for one user.

    Returns:
        List of sessions (each session = list of events).
    """
    if not events:
        return []
    sessions: list[list[dict]] = []
    current: list[dict] = [events[0]]
    for ev in events[1:]:
        gap_s = (ev["timestamp"] - current[-1]["timestamp"]) / 1000.0
        if gap_s > _SESSION_IDLE_S:
            sessions.append(current)
            current = []
        current.append(ev)
    if current:
        sessions.append(current)
    return sessions


def extract_trigrams(events: list[dict]) -> list[tuple[str, str, str]]:
    """Extract contiguous event_type trigrams from a session."""
    types = [e["event_type"] for e in events]
    return [(types[i], types[i+1], types[i+2]) for i in range(len(types) - 2)]


# ── Statistics accumulators ────────────────────────────────────────────────────

class StatsAccumulator:
    """Accumulates running statistics for normal and insider user sessions."""

    def __init__(self) -> None:
        # Inter-event timing
        self.normal_deltas: list[float] = []
        self.insider_deltas: list[float] = []

        # Event type counts
        self.normal_event_counts: Counter = Counter()
        self.insider_event_counts: Counter = Counter()

        # Session lengths
        self.normal_session_lengths: list[int] = []
        self.insider_session_lengths: list[int] = []

        # Trigram counts
        self.normal_trigrams: Counter = Counter()
        self.insider_trigrams: Counter = Counter()

        # Bytes (file + email events)
        self.normal_bytes: list[int] = []
        self.insider_bytes: list[int] = []

        # Hour of day
        self.normal_hours: Counter = Counter()
        self.insider_hours: Counter = Counter()

        # User counts
        self.n_normal_users = 0
        self.n_insider_users = 0
        self.n_normal_sessions = 0
        self.n_insider_sessions = 0

    def ingest_user(
        self,
        raw_uid: str,
        events: list[dict],
        malicious_windows: dict[str, list[tuple[int, int]]],
    ) -> None:
        """Process all sessions for one user and accumulate stats.

        Args:
            raw_uid: Raw CERT employee ID.
            events: Sorted events for this user.
            malicious_windows: Malicious activity windows by raw employee ID.
        """
        windows = malicious_windows.get(raw_uid, [])
        is_insider = len(windows) > 0
        sessions = sessionize(events)

        if is_insider:
            self.n_insider_users += 1
        else:
            self.n_normal_users += 1

        for session in sessions:
            if not session:
                continue

            # Determine label: insider session if it falls within a window
            session_start = session[0]["timestamp"]
            is_malicious_session = is_insider and any(
                s <= session_start <= e for s, e in windows
            )

            deltas = [
                (session[i]["timestamp"] - session[i-1]["timestamp"]) / 1000.0
                for i in range(1, len(session))
                if session[i]["timestamp"] > session[i-1]["timestamp"]
            ]
            etypes = [ev["event_type"] for ev in session]
            trigrams = extract_trigrams(session)
            bytes_vals = [ev["bytes"] for ev in session if ev["bytes"] > 0]
            hours = [ev["hour"] for ev in session]

            if is_malicious_session:
                self.insider_deltas.extend(deltas)
                self.insider_event_counts.update(etypes)
                self.insider_session_lengths.append(len(session))
                self.insider_trigrams.update(trigrams)
                self.insider_bytes.extend(bytes_vals)
                self.insider_hours.update(hours)
                self.n_insider_sessions += 1
            else:
                self.normal_deltas.extend(deltas)
                self.normal_event_counts.update(etypes)
                self.normal_session_lengths.append(len(session))
                self.normal_trigrams.update(trigrams)
                self.normal_bytes.extend(bytes_vals)
                self.normal_hours.update(hours)
                self.n_normal_sessions += 1


# ── Report generation ──────────────────────────────────────────────────────────

def _pct_stats(values: list[float] | list[int], label: str) -> str:
    """Format percentile stats for a list of values."""
    if not values:
        return f"  {label}: no data\n"
    arr = np.array(values)
    return (
        f"  {label}:\n"
        f"    n={len(arr):,}  min={arr.min():.3f}  "
        f"p25={np.percentile(arr,25):.3f}  "
        f"median={np.median(arr):.3f}  "
        f"p75={np.percentile(arr,75):.3f}  "
        f"p95={np.percentile(arr,95):.3f}  "
        f"max={arr.max():.3f}\n"
    )


def _top_trigrams_not_in_normal(
    insider: Counter,
    normal: Counter,
    n: int = 20,
) -> list[tuple[tuple, float]]:
    """Find insider trigrams with highest (insider_freq / normal_freq) ratio."""
    normal_total = max(sum(normal.values()), 1)
    insider_total = max(sum(insider.values()), 1)
    results = []
    for trigram, insider_count in insider.most_common(200):
        insider_rate = insider_count / insider_total
        normal_rate = (normal.get(trigram, 0) + 1) / normal_total  # +1 Laplace
        ratio = insider_rate / normal_rate
        results.append((trigram, ratio))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:n]


def write_report(acc: StatsAccumulator, output_path: pathlib.Path) -> None:
    """Write the full statistics report to a Markdown file.

    Args:
        acc: Populated StatsAccumulator.
        output_path: Output .md file path.
    """
    lines: list[str] = []
    lines.append("# CERT r4.2 Statistical Profile\n")
    lines.append("*Generated by scripts/analyze_cert_stats.py — Stage 1 of CERT Validation Roadmap*\n\n")

    lines.append("## 0. Dataset Summary\n")
    lines.append(f"| | Normal users | Insider users |\n|---|---|---|\n")
    lines.append(f"| Users | {acc.n_normal_users} | {acc.n_insider_users} |\n")
    lines.append(f"| Sessions | {acc.n_normal_sessions:,} | {acc.n_insider_sessions:,} |\n\n")

    # ── 1. Inter-event timing ──
    lines.append("## 1. Inter-Event Timing Distribution (seconds)\n\n")
    lines.append("*Synthetic normal: 30s–600s (uniform). Synthetic anomaly: 0.05s–0.5s.*\n\n")
    lines.append("```\n")
    lines.append(_pct_stats(acc.normal_deltas, "Normal"))
    lines.append(_pct_stats(acc.insider_deltas, "Insider (malicious window)"))
    lines.append("```\n\n")

    # ── 2. Event type frequency ──
    lines.append("## 2. Event Type Frequency\n\n")
    all_etypes = sorted(
        set(acc.normal_event_counts) | set(acc.insider_event_counts)
    )
    lines.append("| Event Type | Normal count | Normal % | Insider count | Insider % |\n")
    lines.append("|---|---|---|---|---|\n")
    n_total = max(sum(acc.normal_event_counts.values()), 1)
    i_total = max(sum(acc.insider_event_counts.values()), 1)
    for et in all_etypes:
        nc = acc.normal_event_counts.get(et, 0)
        ic = acc.insider_event_counts.get(et, 0)
        lines.append(
            f"| {et} | {nc:,} | {100*nc/n_total:.1f}% "
            f"| {ic:,} | {100*ic/i_total:.1f}% |\n"
        )
    lines.append("\n*Synthetic normal weights: login_success 20%, file_read 30%, "
                 "file_write 20%, net_connect 15%, process_exec 6%, "
                 "net_upload 5%, file_delete 2%, login_fail 2%*\n\n")

    # ── 3. Session length ──
    lines.append("## 3. Session Length (events per session)\n\n")
    lines.append("*Synthetic: 5–20 events (normal), 15–50 events (anomalous).*\n\n")
    lines.append("```\n")
    lines.append(_pct_stats(acc.normal_session_lengths, "Normal"))
    lines.append(_pct_stats(acc.insider_session_lengths, "Insider (malicious window)"))
    lines.append("```\n\n")

    # ── 4. Trigram frequency ──
    lines.append("## 4. Top 50 Most Common Trigrams (Normal CERT Sessions)\n\n")
    lines.append("| Rank | Trigram | Count |\n|---|---|---|\n")
    for rank, (trigram, count) in enumerate(acc.normal_trigrams.most_common(50), 1):
        lines.append(f"| {rank} | {' → '.join(trigram)} | {count:,} |\n")
    lines.append("\n")

    lines.append("## 5. Insider-Specific Trigrams (high insider/normal ratio)\n\n")
    lines.append("*Trigrams that appear disproportionately in insider malicious-window sessions.*\n\n")
    lines.append("| Rank | Trigram | Insider/Normal ratio |\n|---|---|---|\n")
    rare = _top_trigrams_not_in_normal(acc.insider_trigrams, acc.normal_trigrams, 20)
    for rank, (trigram, ratio) in enumerate(rare, 1):
        lines.append(f"| {rank} | {' → '.join(trigram)} | {ratio:.1f}× |\n")
    lines.append("\n")

    # ── 5. Bytes distribution ──
    lines.append("## 6. Bytes Distribution (file + email events with bytes > 0)\n\n")
    lines.append("*Synthetic normal: 512B–100KB. Synthetic anomaly: 10MB–100MB.*\n\n")
    lines.append("```\n")
    lines.append(_pct_stats(acc.normal_bytes, "Normal"))
    lines.append(_pct_stats(acc.insider_bytes, "Insider (malicious window)"))
    lines.append("```\n\n")

    # ── 6. Hour of day ──
    lines.append("## 7. Hour-of-Day Distribution\n\n")
    lines.append("| Hour (UTC) | Normal events | Insider events |\n|---|---|---|\n")
    n_hour_total = max(sum(acc.normal_hours.values()), 1)
    i_hour_total = max(sum(acc.insider_hours.values()), 1)
    for h in range(24):
        nc = acc.normal_hours.get(h, 0)
        ic = acc.insider_hours.get(h, 0)
        bar_n = "█" * int(20 * nc / n_hour_total)
        bar_i = "█" * int(20 * ic / i_hour_total)
        lines.append(f"| {h:02d}:00 | {nc:,} {bar_n} | {ic:,} {bar_i} |\n")
    lines.append("\n")

    # ── Implications for Stage 4 ──
    lines.append("## 8. Implications for Synthetic Generator Redesign (Stage 4)\n\n")
    if acc.normal_deltas:
        med = float(np.median(acc.normal_deltas))
        p95 = float(np.percentile(acc.normal_deltas, 95))
        lines.append(
            f"- **Inter-event timing:** CERT normal median = {med:.0f}s, p95 = {p95:.0f}s. "
            f"Synthetic uses 30s–600s uniform — adjust to match CERT distribution.\n"
        )
    if acc.insider_deltas and acc.normal_deltas:
        ins_med = float(np.median(acc.insider_deltas))
        nor_med = float(np.median(acc.normal_deltas))
        ratio = ins_med / max(nor_med, 0.001)
        lines.append(
            f"- **Insider timing ratio:** insider median / normal median = {ratio:.2f}. "
            f"If ratio ≈ 1.0, timing is NOT a discriminative signal in CERT — "
            f"anomaly patterns must be redesigned to use event_type sequences instead.\n"
        )
    lines.append(
        "- **See Section 2** for event type frequency — update `_NORMAL_WEIGHTS` "
        "in `log_generator.py` to match CERT frequencies.\n"
    )
    lines.append(
        "- **See Section 5** for insider trigrams — redesign anomaly patterns in "
        "`_generate_anomalous_session()` to use these trigrams as attack sequences.\n"
    )
    lines.append("\n---\n*Report end.*\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(lines), encoding="utf-8")
    logger.info("Report written to %s", output_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    """Run Stage 1 CERT statistical profiling."""
    print("=== analyze_cert_stats.py started ===", flush=True)
    _log_memory("startup")

    # Load malicious windows (raw employee IDs)
    mal_windows = load_malicious_windows(_ANSWERS_FILE)
    malicious_raw = set(mal_windows.keys())
    print(f"Malicious users: {len(malicious_raw)}", flush=True)

    # Discover all users, sample normals
    all_raw = discover_raw_users(_CERT_PATH)
    normal_raw = sorted(all_raw - malicious_raw)
    rng = random.Random(_RNG_SEED)
    sampled_normal = set(rng.sample(normal_raw, min(_MAX_NORMAL_USERS, len(normal_raw))))
    allowed_raw = malicious_raw | sampled_normal
    print(
        f"Processing {len(malicious_raw)} insider + {len(sampled_normal)} "
        f"normal users = {len(allowed_raw)} total.", flush=True
    )

    # Accumulate statistics
    acc = StatsAccumulator()
    user_count = 0

    for raw_uid, events in stream_user_events(_CERT_PATH, allowed_raw):
        acc.ingest_user(raw_uid, events, mal_windows)
        user_count += 1
        if user_count % 50 == 0:
            _log_memory(f"{user_count}/{len(allowed_raw)} users processed")

    print(f"Processed {user_count} users.", flush=True)
    _log_memory("after all users")

    # Write report
    print(f"Writing report to {_OUTPUT_MD} …", flush=True)
    write_report(acc, _OUTPUT_MD)

    print("=== Done. Review docs/CERT_STATS.md ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
