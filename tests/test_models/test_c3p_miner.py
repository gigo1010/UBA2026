"""Tests for src/models/c3p_miner.py — TEST 4.8

Covers:
- extract_trigrams: correct count, order, contiguity, edge cases
- fit(): stores trigram counts and percentile curve in Redis
- score_session(): <3 events → 0.0, known patterns score low,
  unseen patterns score high, Laplace smoothing prevents zero probability
- _percentile_rank(): fallback when no curve stored

No running Docker services required — Redis is replaced with an in-memory stub.
"""

import json
import math

import pytest

from src.models.c3p_miner import C3PMiner


# ── In-memory Redis stub ──────────────────────────────────────────────────────

class _FakePipeline:
    """Buffered pipeline stub that executes against a _FakeRedis."""

    def __init__(self, store: dict) -> None:
        self._store = store
        self._ops: list = []

    def incr(self, key: str) -> "_FakePipeline":
        self._ops.append(("incr", key, 1))
        return self

    def incrby(self, key: str, amount: int) -> "_FakePipeline":
        self._ops.append(("incr", key, amount))
        return self

    def get(self, key: str) -> "_FakePipeline":
        self._ops.append(("get", key, None))
        return self

    def execute(self) -> list:
        results = []
        for op, key, amount in self._ops:
            if op == "incr":
                val = int(self._store.get(key, 0)) + amount
                self._store[key] = str(val)
                results.append(val)
            elif op == "get":
                results.append(self._store.get(key))
        self._ops.clear()
        return results


class _FakeRedis:
    """In-memory Redis stub compatible with the C3PMiner interface."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._store.get(key)

    def set(self, key: str, value: str) -> None:
        self._store[key] = str(value)

    def keys(self, pattern: str) -> list[str]:
        import fnmatch
        return [k for k in self._store if fnmatch.fnmatch(k, pattern)]

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self._store)


def _make_miner(**kwargs) -> C3PMiner:
    return C3PMiner(redis_client=_FakeRedis(), **kwargs)


# ── extract_trigrams ──────────────────────────────────────────────────────────

class TestExtractTrigrams:
    """Tests for C3PMiner.extract_trigrams()."""

    def test_empty_sequence_returns_empty(self) -> None:
        assert _make_miner().extract_trigrams([]) == []

    def test_one_event_returns_empty(self) -> None:
        assert _make_miner().extract_trigrams(["login_success"]) == []

    def test_two_events_returns_empty(self) -> None:
        assert _make_miner().extract_trigrams(["login_success", "file_read"]) == []

    def test_three_events_returns_one_trigram(self) -> None:
        seq = ["login_success", "file_read", "net_upload"]
        result = _make_miner().extract_trigrams(seq)
        assert len(result) == 1
        assert result[0] == ("login_success", "file_read", "net_upload")

    def test_five_events_returns_three_trigrams(self) -> None:
        seq = ["a", "b", "c", "d", "e"]
        result = _make_miner().extract_trigrams(seq)
        assert len(result) == 3

    def test_trigram_count_is_n_minus_2(self) -> None:
        for n in range(3, 12):
            seq = [str(i) for i in range(n)]
            result = _make_miner().extract_trigrams(seq)
            assert len(result) == n - 2

    def test_trigrams_are_contiguous(self) -> None:
        seq = ["login_success", "file_read", "file_write", "net_upload"]
        result = _make_miner().extract_trigrams(seq)
        assert result[0] == ("login_success", "file_read", "file_write")
        assert result[1] == ("file_read", "file_write", "net_upload")

    def test_trigram_order_preserved(self) -> None:
        seq = ["a", "b", "c", "d"]
        result = _make_miner().extract_trigrams(seq)
        assert result[0][0] == "a"
        assert result[1][0] == "b"


# ── fit() ─────────────────────────────────────────────────────────────────────

class TestC3PMinerFit:
    """Tests for C3PMiner.fit()."""

    def test_fit_stores_trigram_count(self) -> None:
        miner = _make_miner()
        sessions = [["a", "b", "c"]]
        miner.fit(sessions)
        count = miner._get_count("a", "b", "c")
        assert count == 1

    def test_fit_increments_existing_counts(self) -> None:
        miner = _make_miner()
        sessions = [["a", "b", "c"], ["a", "b", "c"]]
        miner.fit(sessions)
        assert miner._get_count("a", "b", "c") == 2

    def test_fit_stores_total_count(self) -> None:
        miner = _make_miner()
        # 2 sessions × 1 trigram each = 2 total
        sessions = [["a", "b", "c"], ["x", "y", "z"]]
        miner.fit(sessions)
        assert miner._get_total() == 2

    def test_fit_stores_percentile_curve_in_redis(self) -> None:
        miner = _make_miner()
        sessions = [["a", "b", "c", "d"] for _ in range(5)]
        miner.fit(sessions)
        raw = miner._redis.get("c3p:percentiles")
        assert raw is not None
        curve = json.loads(raw)
        assert len(curve) > 0

    def test_fit_with_short_sessions_stores_no_curve(self) -> None:
        """Sessions with < 3 events produce no trigrams — curve should not be written."""
        miner = _make_miner()
        sessions = [["a"], ["b", "c"]]
        miner.fit(sessions)
        raw = miner._redis.get("c3p:percentiles")
        assert raw is None

    def test_fit_handles_empty_sessions_list(self) -> None:
        miner = _make_miner()
        miner.fit([])  # must not raise
        assert miner._get_total() == 0


# ── score_session() ───────────────────────────────────────────────────────────

class TestC3PMinerScoreSession:
    """Tests for C3PMiner.score_session()."""

    def test_fewer_than_3_events_returns_zero(self) -> None:
        miner = _make_miner()
        miner.fit([["a", "b", "c", "d"]])
        assert miner.score_session([]) == pytest.approx(0.0)
        assert miner.score_session(["a"]) == pytest.approx(0.0)
        assert miner.score_session(["a", "b"]) == pytest.approx(0.0)

    def test_score_in_0_1_range(self) -> None:
        miner = _make_miner()
        normal_sessions = [["a", "b", "c", "d"] for _ in range(20)]
        miner.fit(normal_sessions)
        score = miner.score_session(["a", "b", "c"])
        assert 0.0 <= score <= 1.0

    def test_known_pattern_scores_lower_than_unseen_pattern(self) -> None:
        """A trigram seen many times during training should score lower than a never-seen one.

        Requires diverse training sessions so the percentile curve spans a range and
        the common pattern does not sit at the maximum of the distribution.
        """
        miner = _make_miner()
        # 80 sessions with the very common pattern → low surprisal → low raw_c3p
        # 20 sessions with a rarer pattern → higher surprisal → higher raw_c3p
        # This creates a distribution range so "a","b","c" scores below 1.0
        common_sessions = [["a", "b", "c"] for _ in range(80)]
        rare_sessions = [["d", "e", "f"] for _ in range(20)]
        miner.fit(common_sessions + rare_sessions)

        known_score = miner.score_session(["a", "b", "c"])
        unseen_score = miner.score_session(["x", "y", "z"])
        assert unseen_score > known_score

    def test_laplace_smoothing_prevents_zero_probability(self) -> None:
        """Unseen trigrams must produce finite surprisal (no log(0))."""
        miner = _make_miner()
        miner.fit([["a", "b", "c"]])
        # "x", "y", "z" never seen — Laplace smoothing keeps prob > 0
        surprisal = miner._surprisal("x", "y", "z")
        assert math.isfinite(surprisal)
        assert surprisal > 0

    def test_score_after_fit_is_deterministic(self) -> None:
        miner = _make_miner()
        miner.fit([["a", "b", "c", "d"] for _ in range(10)])
        s1 = miner.score_session(["a", "b", "c"])
        s2 = miner.score_session(["a", "b", "c"])
        assert s1 == pytest.approx(s2)


# ── _surprisal internals ──────────────────────────────────────────────────────

class TestC3PMinerSurprisal:
    """Tests for the internal _surprisal() computation."""

    def test_higher_frequency_gives_lower_surprisal(self) -> None:
        miner = _make_miner()
        # Train with "a","b","c" occurring many times and "x","y","z" once
        sessions = [["a", "b", "c"] for _ in range(100)] + [["x", "y", "z"]]
        miner.fit(sessions)
        s_common = miner._surprisal("a", "b", "c")
        s_rare = miner._surprisal("x", "y", "z")
        assert s_common < s_rare

    def test_surprisal_is_positive(self) -> None:
        miner = _make_miner()
        miner.fit([["a", "b", "c"]])
        assert miner._surprisal("a", "b", "c") > 0


# ── In-memory cache (Task 2) ──────────────────────────────────────────────────

class TestC3PMinerCache:
    """Tests for load_to_memory() and in-memory cache behaviour."""

    def test_cache_loaded_after_fit(self) -> None:
        miner = _make_miner()
        miner.fit([["a", "b", "c", "d"] for _ in range(5)])
        assert miner._cache_loaded is True

    def test_cache_loaded_matches_redis_score(self) -> None:
        """score_session() via cache must equal score via Redis."""
        fake = _FakeRedis()
        # Build miner without auto-load so we can compare before/after
        miner = C3PMiner(redis_client=fake, auto_load_cache=False)
        sessions = [["a", "b", "c", "d"] for _ in range(10)]
        miner.fit(sessions)

        # Score without cache (reads Redis directly)
        miner._cache_loaded = False
        score_redis = miner.score_session(["a", "b", "c"])

        # Load cache, score again
        miner.load_to_memory()
        score_cache = miner.score_session(["a", "b", "c"])

        assert score_cache == pytest.approx(score_redis)

    def test_cache_empty_redis_logs_warning(self, caplog) -> None:
        """score_session() on a miner with empty Redis logs exactly one warning."""
        import logging
        miner = _make_miner(auto_load_cache=False)
        # No fit — Redis is empty, cache not loaded
        with caplog.at_level(logging.WARNING, logger="src.models.c3p_miner"):
            miner.score_session(["a", "b", "c"])
            miner.score_session(["a", "b", "c"])
        warnings = [r for r in caplog.records if "cache not loaded" in r.message.lower()]
        assert len(warnings) == 1  # logged only once (_cache_warn_logged flag)


# ── Colab v4 alignment — 8 required tests ────────────────────────────────────

class TestC3PColabeV4Alignment:
    """8 tests required to confirm alignment with Colab v4 spec (AUC=0.8925)."""

    def test_c3p_surprisal_formula(self) -> None:
        """Known trigram surprisal must be strictly less than unseen trigram surprisal."""
        miner = _make_miner()
        sessions = [["login_success", "file_read", "net_upload"] for _ in range(5)]
        miner.fit(sessions)
        known = miner._surprisal("login_success", "file_read", "net_upload")
        unseen = miner._surprisal("file_delete", "login_fail", "net_upload")
        assert known < unseen

    def test_c3p_aggregation_weights(self) -> None:
        """raw_score == 0.7 × mean_surprisal + 0.3 × max_surprisal — not pure mean or max.

        Requires two trigrams with different frequencies so mean_s != max_s.
        """
        miner = _make_miner(mean_weight=0.7, max_weight=0.3)
        # (a,b,c) seen 100× → low surprisal; (b,c,d) seen 1× → high surprisal
        miner.fit([["a", "b", "c"]] * 100 + [["b", "c", "d"]])
        seq = ["a", "b", "c", "d"]   # contains both trigrams with different counts
        trigrams = miner.extract_trigrams(seq)
        surprisals = [miner._surprisal(a, b, c) for a, b, c in trigrams]
        assert surprisals[0] != pytest.approx(surprisals[1]), (
            "trigrams must have different surprisals — check training data"
        )
        mean_s = sum(surprisals) / len(surprisals)
        max_s = max(surprisals)
        expected = 0.7 * mean_s + 0.3 * max_s
        raw = miner._raw_score(seq)
        assert raw == pytest.approx(expected, rel=1e-6)
        assert raw != pytest.approx(mean_s)
        assert raw != pytest.approx(max_s)

    def test_c3p_laplace_smoothing(self) -> None:
        """Unseen trigram probability must be finite and positive (no log(0) crash)."""
        miner = _make_miner()
        miner.fit([["a", "b", "c"]])
        surprisal = miner._surprisal("x", "y", "z")
        assert math.isfinite(surprisal)
        assert not math.isnan(surprisal)
        assert surprisal > 0

    def test_c3p_short_session(self) -> None:
        """Sessions with fewer than 3 events must return exactly 0.0."""
        miner = _make_miner()
        miner.fit([["login_success", "file_read", "net_upload"]])
        assert miner.score_session(["login_success", "file_read"]) == pytest.approx(0.0)
        assert miner.score_session(["login_success"]) == pytest.approx(0.0)
        assert miner.score_session([]) == pytest.approx(0.0)

    def test_c3p_normalization_range(self) -> None:
        """All scores from score_session() must lie in [0.0, 1.0]."""
        miner = _make_miner()
        training = [
            ["login_success", "file_read", "net_upload", "file_write"],
            ["net_upload", "net_upload", "file_delete", "login_fail"],
        ] * 10
        miner.fit(training)
        test_seqs = [
            ["login_success", "file_read", "net_upload"],
            ["file_delete", "login_fail", "login_fail"],
            ["net_upload", "net_upload", "net_upload"],
        ]
        for seq in test_seqs:
            score = miner.score_session(seq)
            assert 0.0 <= score <= 1.0, f"score {score} out of [0,1] for {seq}"

    def test_c3p_vocab_512(self) -> None:
        """C3PMiner must use vocab_size=512 (8^3 event types) by default."""
        miner = _make_miner()
        assert miner._vocab_size == 512

    def test_c3p_alpha_1(self) -> None:
        """C3PMiner must use Laplace smoothing alpha=1.0 by default."""
        miner = _make_miner()
        assert miner._alpha == pytest.approx(1.0)

    def test_c3p_anomalous_scores_higher(self) -> None:
        """After fitting on normal sessions, all-net_upload sessions must score higher
        than sessions matching the most common training pattern.

        Uses a two-tier training set (80 common + 5 rare) so the percentile curve
        has a real range: common sessions score ~0.94, unseen anomalous score 1.0.
        """
        miner = _make_miner()
        common_session = ["login_success", "file_read", "net_upload"]
        rare_session = ["file_delete", "login_fail", "net_upload"]
        # 80 common + 5 rare → curve has two distinct raw_c3p values
        miner.fit([common_session] * 80 + [rare_session] * 5)

        # Normal: the dominant training pattern — scores at ~80/85 percentile
        normal_scores = [miner.score_session(common_session) for _ in range(10)]
        # Anomalous: never-seen trigram → raw > curve max → 1.0
        anomalous_scores = [
            miner.score_session(["net_upload", "net_upload", "net_upload"])
            for _ in range(10)
        ]
        assert sum(anomalous_scores) / len(anomalous_scores) > sum(normal_scores) / len(normal_scores)
