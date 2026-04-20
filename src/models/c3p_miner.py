"""C3P — Contiguous Contextual Pattern miner.

Mines contiguous trigrams (ABC: Antecedent → Behaviour → Consequence)
from ordered event_type sequences.  Computes Laplace-smoothed surprisal
scores per trigram, aggregates to a session-level raw score, and
normalises to [0, 1] via a percentile curve stored in Redis.

Redis key schema (namespace controlled by `prefix` constructor arg):
    {prefix}:freq:{A}:{B}:{C}  →  int  (occurrence count)
    {prefix}:total_count        →  int  (sum of all trigram counts)
    {prefix}:percentiles        →  JSON string (sorted list of raw_c3p training values)

Default prefix is "c3p".  Use prefix="c3p_cert" for the CERT-domain model.

Scoring formula (per trigram):
    P(A,B,C) = (count(A,B,C) + α) / (total_count + α × V)
    surprisal(A,B,C) = -log₂(P(A,B,C))

Session aggregation:
    raw_c3p = mean_weight × mean(surprisals) + max_weight × max(surprisals)

Normalisation:
    c3p_score = percentile_rank(raw_c3p, stored_distribution) ∈ [0, 1]

In-memory cache:
    Call load_to_memory() (or set auto_load_cache=True) to load all trigram
    frequencies from Redis into a Python dict.  score_session() uses the
    cache when available, eliminating per-trigram Redis round-trips (~10 000×
    faster than live Redis lookups for large evaluation runs).

Edge case:
    Sessions with < 3 events produce no trigrams → c3p_score = 0.0.
"""

import json
import logging
import math
import os
from typing import Optional

import numpy as np
import redis

logger = logging.getLogger(__name__)

# ── Environment-driven parameters ─────────────────────────────────────────────
_REDIS_HOST: str = os.getenv("REDIS_HOST_INTERNAL", os.getenv("REDIS_HOST_EXTERNAL", "localhost"))
_REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
_ALPHA: float = float(os.getenv("C3P_SMOOTHING_ALPHA", "1.0"))
_VOCAB_SIZE: int = int(os.getenv("C3P_VOCAB_SIZE", "512"))   # 8^3 possible trigrams
_MEAN_WEIGHT: float = float(os.getenv("C3P_MEAN_WEIGHT", "0.7"))
_MAX_WEIGHT: float = float(os.getenv("C3P_MAX_WEIGHT", "0.3"))


class C3PMiner:
    """Contiguous trigram pattern miner for insider-threat detection.

    Trains on normal session event sequences; rare patterns at inference
    indicate potential anomalies.

    Args:
        redis_client: Optional pre-built Redis client.  If None, one is
            created from REDIS_HOST / REDIS_PORT env vars.
        alpha: Laplace smoothing coefficient (default 1.0).
        vocab_size: Total possible trigrams = 8^3 = 512 (fixed).
        mean_weight: Weight for mean surprisal in session aggregation.
        max_weight: Weight for max surprisal in session aggregation.
        prefix: Redis namespace prefix (default "c3p").
        auto_load_cache: If True and Redis has data, load trigram
            frequencies into memory at init (default True).
    """

    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        alpha: float = _ALPHA,
        vocab_size: int = _VOCAB_SIZE,
        mean_weight: float = _MEAN_WEIGHT,
        max_weight: float = _MAX_WEIGHT,
        prefix: str = "c3p",
        auto_load_cache: bool = True,
    ) -> None:
        self._redis = redis_client or redis.Redis(
            host=_REDIS_HOST, port=_REDIS_PORT, decode_responses=True
        )
        self._alpha = alpha
        self._vocab_size = vocab_size
        self._mean_weight = mean_weight
        self._max_weight = max_weight
        self._prefix = prefix
        self._key_freq_prefix: str = f"{prefix}:freq"
        self._key_total: str = f"{prefix}:total_count"
        self._key_percentiles: str = f"{prefix}:percentiles"

        self._freq_cache: dict[tuple[str, str, str], int] = {}
        self._total_count: int = 0
        self._percentiles: Optional[list[float]] = None
        self._cache_loaded: bool = False
        self._cache_warn_logged: bool = False

        if auto_load_cache:
            try:
                total = self._redis.get(self._key_total)
                if total is not None and int(total) > 0:
                    self.load_to_memory()
            except Exception as exc:
                logger.debug("C3P auto-load at init skipped: %s", exc)

    # ── Public interface ──────────────────────────────────────────────────────

    def load_to_memory(self) -> None:
        """Load all trigram frequencies from Redis into an in-memory dict.

        After loading, score_session() uses dict lookups instead of Redis
        network calls — approximately 10 000× faster per trigram lookup.
        All 512 possible trigram keys fit in ~4 KB; memory cost is negligible.

        Uses a single Redis pipeline round-trip to batch all GET calls.
        """
        freq_keys: list[str] = self._redis.keys(f"{self._key_freq_prefix}:*")

        pipe = self._redis.pipeline(transaction=False)
        for k in freq_keys:
            pipe.get(k)
        values = pipe.execute()

        prefix_len = len(self._key_freq_prefix) + 1  # skip "prefix:freq:"
        self._freq_cache = {}
        for key, val in zip(freq_keys, values):
            remainder = key[prefix_len:]          # "A:B:C"
            parts = remainder.split(":", 2)
            if len(parts) == 3:
                a, b, c = parts
                self._freq_cache[(a, b, c)] = int(val) if val is not None else 0

        total_val = self._redis.get(self._key_total)
        self._total_count = int(total_val) if total_val is not None else 0

        perc_val = self._redis.get(self._key_percentiles)
        self._percentiles = json.loads(perc_val) if perc_val else None

        self._cache_loaded = True
        logger.info("C3P cache loaded: %d trigrams (total_count=%d)", len(self._freq_cache), self._total_count)

    def fit(self, sessions: list[list[str]]) -> None:
        """Build the trigram frequency model from normal training sessions.

        Writes counts to Redis and stores the percentile curve of raw_c3p
        values so that score_session() can normalise at inference time.
        Automatically calls load_to_memory() on completion.

        Args:
            sessions: List of event_type sequences (normal sessions only).
        """
        # ── Count trigrams ────────────────────────────────────────────────────
        pipe = self._redis.pipeline(transaction=False)
        total_increment = 0

        for seq in sessions:
            trigrams = self.extract_trigrams(seq)
            for a, b, c in trigrams:
                key = f"{self._key_freq_prefix}:{a}:{b}:{c}"
                pipe.incr(key)
                total_increment += 1

        pipe.incrby(self._key_total, total_increment)
        pipe.execute()

        logger.info(
            "C3PMiner.fit() — %d sessions, %d trigram occurrences stored",
            len(sessions), total_increment,
        )

        # ── Build percentile curve from fresh Redis data ───────────────────────
        self._cache_loaded = False  # force Redis reads during curve computation
        raw_scores: list[float] = []
        for seq in sessions:
            raw = self._raw_score(seq)
            if raw is not None:
                raw_scores.append(raw)

        if raw_scores:
            curve = sorted(raw_scores)
            self._redis.set(self._key_percentiles, json.dumps(curve))
            logger.info(
                "C3P percentile curve stored (%d points) — "
                "min=%.4f p50=%.4f p95=%.4f max=%.4f",
                len(curve),
                curve[0],
                float(np.percentile(curve, 50)),
                float(np.percentile(curve, 95)),
                curve[-1],
            )
        else:
            logger.warning("No sessions with ≥3 events — percentile curve not stored")

        # ── Reload cache with updated data ────────────────────────────────────
        try:
            self.load_to_memory()
        except Exception as exc:
            logger.debug("C3P cache load after fit skipped: %s", exc)

    def score_session(self, event_sequence: list[str]) -> float:
        """Score a single session; returns c3p_score in [0.0, 1.0].

        Sessions with fewer than 3 events return 0.0 (no trigrams possible).
        Uses in-memory cache when available; falls back to Redis with a warning.

        Args:
            event_sequence: Ordered list of event_type strings.

        Returns:
            Normalised anomaly score in [0.0, 1.0].
        """
        if not self._cache_loaded and not self._cache_warn_logged:
            logger.warning("C3P cache not loaded, using Redis (slow)")
            self._cache_warn_logged = True
        raw = self._raw_score(event_sequence)
        if raw is None:
            return 0.0
        return self._percentile_rank(raw)

    def extract_trigrams(
        self, event_sequence: list[str]
    ) -> list[tuple[str, str, str]]:
        """Extract contiguous ABC trigrams from an event sequence.

        Args:
            event_sequence: Ordered list of event_type strings.

        Returns:
            List of (A, B, C) tuples in sequence order.
        """
        if len(event_sequence) < 3:
            return []
        return [
            (event_sequence[i], event_sequence[i + 1], event_sequence[i + 2])
            for i in range(len(event_sequence) - 2)
        ]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_count(self, a: str, b: str, c: str) -> int:
        """Retrieve trigram count from cache or Redis."""
        if self._cache_loaded:
            return self._freq_cache.get((a, b, c), 0)
        key = f"{self._key_freq_prefix}:{a}:{b}:{c}"
        val = self._redis.get(key)
        return int(val) if val is not None else 0

    def _get_total(self) -> int:
        """Retrieve total trigram count from cache or Redis."""
        if self._cache_loaded:
            return self._total_count
        val = self._redis.get(self._key_total)
        return int(val) if val is not None else 0

    def _surprisal(self, a: str, b: str, c: str) -> float:
        """Compute Laplace-smoothed surprisal for one trigram."""
        count = self._get_count(a, b, c)
        total = self._get_total()
        prob = (count + self._alpha) / (total + self._alpha * self._vocab_size)
        return -math.log2(prob)

    def _raw_score(self, event_sequence: list[str]) -> Optional[float]:
        """Compute raw_c3p for a session, or None if < 3 events."""
        trigrams = self.extract_trigrams(event_sequence)
        if not trigrams:
            return None

        surprisals = [self._surprisal(a, b, c) for a, b, c in trigrams]
        mean_s = float(np.mean(surprisals))
        max_s = float(np.max(surprisals))
        return self._mean_weight * mean_s + self._max_weight * max_s

    def _percentile_rank(self, raw: float) -> float:
        """Normalise raw_c3p against the stored percentile curve."""
        if self._cache_loaded and self._percentiles is not None:
            curve: list[float] = self._percentiles
        else:
            serialised = self._redis.get(self._key_percentiles)
            if not serialised:
                logger.warning(
                    "C3P percentile curve not found in Redis — returning raw score clamped to [0,1]"
                )
                return float(np.clip(raw / 20.0, 0.0, 1.0))
            curve = json.loads(serialised)

        if not curve:
            return 0.0
        if raw >= curve[-1]:
            return 1.0
        rank = float(np.searchsorted(curve, raw, side="right")) / len(curve)
        return float(np.clip(rank, 0.0, 1.0))
