"""C3P — Contiguous Contextual Pattern miner.

Mines contiguous trigrams (ABC: Antecedent → Behaviour → Consequence)
from ordered event_type sequences.  Computes Laplace-smoothed surprisal
scores per trigram, aggregates to a session-level raw score, and
normalises to [0, 1] via a percentile curve stored in Redis.

Redis key schema:
    c3p:freq:{A}:{B}:{C}  →  int  (occurrence count)
    c3p:total_count        →  int  (sum of all trigram counts)
    c3p:percentiles        →  JSON string (sorted list of raw_c3p training values)

Scoring formula (per trigram):
    P(A,B,C) = (count(A,B,C) + α) / (total_count + α × V)
    surprisal(A,B,C) = -log₂(P(A,B,C))

Session aggregation:
    raw_c3p = 0.7 × mean(surprisals) + 0.3 × max(surprisals)

Normalisation:
    c3p_score = percentile_rank(raw_c3p, stored_distribution) ∈ [0, 1]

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

_KEY_FREQ_PREFIX = "c3p:freq"
_KEY_TOTAL = "c3p:total_count"
_KEY_PERCENTILES = "c3p:percentiles"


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
    """

    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        alpha: float = _ALPHA,
        vocab_size: int = _VOCAB_SIZE,
        mean_weight: float = _MEAN_WEIGHT,
        max_weight: float = _MAX_WEIGHT,
    ) -> None:
        self._redis = redis_client or redis.Redis(
            host=_REDIS_HOST, port=_REDIS_PORT, decode_responses=True
        )
        self._alpha = alpha
        self._vocab_size = vocab_size
        self._mean_weight = mean_weight
        self._max_weight = max_weight

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(self, sessions: list[list[str]]) -> None:
        """Build the trigram frequency model from normal training sessions.

        Writes counts to Redis and stores the percentile curve of raw_c3p
        values so that score_session() can normalise at inference time.

        Args:
            sessions: List of event_type sequences (normal sessions only).
        """
        # ── Count trigrams ────────────────────────────────────────────────────
        pipe = self._redis.pipeline(transaction=False)
        total_increment = 0

        for seq in sessions:
            trigrams = self.extract_trigrams(seq)
            for a, b, c in trigrams:
                key = f"{_KEY_FREQ_PREFIX}:{a}:{b}:{c}"
                pipe.incr(key)
                total_increment += 1

        pipe.incrby(_KEY_TOTAL, total_increment)
        pipe.execute()

        logger.info(
            "C3PMiner.fit() — %d sessions, %d trigram occurrences stored",
            len(sessions), total_increment,
        )

        # ── Build percentile curve ────────────────────────────────────────────
        raw_scores: list[float] = []
        for seq in sessions:
            raw = self._raw_score(seq)
            if raw is not None:
                raw_scores.append(raw)

        if raw_scores:
            curve = sorted(raw_scores)
            self._redis.set(_KEY_PERCENTILES, json.dumps(curve))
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

    def score_session(self, event_sequence: list[str]) -> float:
        """Score a single session; returns c3p_score in [0.0, 1.0].

        Sessions with fewer than 3 events return 0.0 (no trigrams possible).

        Args:
            event_sequence: Ordered list of event_type strings.

        Returns:
            Normalised anomaly score in [0.0, 1.0].
        """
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
        """Retrieve trigram count from Redis (0 if absent)."""
        key = f"{_KEY_FREQ_PREFIX}:{a}:{b}:{c}"
        val = self._redis.get(key)
        return int(val) if val is not None else 0

    def _get_total(self) -> int:
        """Retrieve total trigram count from Redis (0 if absent)."""
        val = self._redis.get(_KEY_TOTAL)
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
        serialised = self._redis.get(_KEY_PERCENTILES)
        if not serialised:
            logger.warning("C3P percentile curve not found in Redis — returning raw score clamped to [0,1]")
            return float(np.clip(raw / 20.0, 0.0, 1.0))   # rough fallback

        curve = json.loads(serialised)
        if not curve:
            return 0.0

        if raw >= curve[-1]:
            return 1.0

        rank = float(np.searchsorted(curve, raw, side="right")) / len(curve)
        return float(np.clip(rank, 0.0, 1.0))
