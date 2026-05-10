"""XAI validation script — Task 7.4.

Generates 20 anomalous sessions (5 per attack pattern × 4 patterns),
runs SHAP feature attribution and LLM explanation on each, then checks
the two acceptance criteria:

    1. All 20 LLM explanations are non-empty strings.
    2. Mean LLM generation time ≤ LLM_TIMEOUT_SECONDS.

Also reports (informational, not a hard gate):
    - SHAP top-feature per session vs. the feature a human analyst would
      expect to dominate for each attack pattern.

Prerequisite — LSTM model loaded from MLflow:
    MLFLOW_RUN_ID  — run ID from trainer.py
    MLFLOW_TRACKING_URI_EXTERNAL — default: http://localhost:5000

If MLFLOW_RUN_ID is unset the script still runs using an untrained
LSTMAutoencoder so the XAI *plumbing* (SHAP, LLM fallback, timing) is
validated.  SHAP top-feature results will not be meaningful in that case.

Run:
    docker-compose exec app python scripts/xai_validation.py
"""

import logging
import os
import random
import sys
import tempfile
import time
from typing import Any

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("xai_validation")

# ── Constants ─────────────────────────────────────────────────────────────────

_MLFLOW_RUN_ID: str = os.getenv("MLFLOW_RUN_ID", "")
_MLFLOW_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_LLM_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "10"))

_NUM_SESSIONS: int = 20          # 5 per pattern × 4 patterns
_SESSIONS_PER_PATTERN: int = 5
_BG_NORMAL_SESSIONS: int = 10   # background for SHAP GradientExplainer
_RNG_SEED: int = 42

# Attack pattern → feature(s) a human analyst would expect to top the SHAP
# ranking.  Two features listed = acceptable if either is #1.
_EXPECTED_TOP_FEATURES: dict[str, list[str]] = {
    "exfiltration":    ["resource_sensitivity", "bytes_normalized"],
    "brute_force":     ["event_type_encoded"],
    "bulk_access":     ["resource_sensitivity"],
    "suspicious_exec": ["event_type_encoded"],
}

_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_PAD_VALUE: float = float(os.getenv("TRAIN_PADDING_VALUE", "0.0"))

_ATTACK_PATTERNS: list[str] = list(_EXPECTED_TOP_FEATURES.keys())


# ── Session generation helpers ────────────────────────────────────────────────


def _make_sessions(
    patterns: list[str], n_per_pattern: int, n_normal: int
) -> tuple[list[dict], list[dict]]:
    """Generate anomalous and normal sessions via LogGenerator internals.

    Returns:
        (anomalous_sessions, normal_sessions) — each is a list of raw event
        dicts (Kafka Event schema) grouped by session (list of events per session).
    """
    from src.ingestion.log_generator import LogGenerator

    gen = LogGenerator(
        num_users=5,
        duration_seconds=0,        # we never call run()
        anomaly_rate=0.0,
        kafka_bootstrap_servers="localhost:9092",  # unused — never calling run()
        data_raw_path="/tmp/xai_val_unused",
        rng_seed=_RNG_SEED,
    )

    now_ms = int(time.time() * 1000)
    anomalous: list[dict] = []
    for i, pattern in enumerate(patterns):
        for j in range(n_per_pattern):
            user_id = f"u_xai_{pattern[:4]}_{j:02d}"
            # Force a specific pattern by temporarily overriding _rng.choice
            # for pattern selection inside _generate_anomalous_session.
            # Simpler: patch the RNG choice to always pick this pattern.
            original_choice = gen._rng.choice
            gen._rng.choice = lambda seq, *a, **kw: (  # type: ignore[method-assign]
                pattern if seq == ["exfiltration", "brute_force", "bulk_access", "suspicious_exec"]
                else original_choice(seq, *a, **kw)
            )
            session_events = gen._generate_anomalous_session(
                user_id, now_ms + (i * n_per_pattern + j) * 3_600_000
            )
            gen._rng.choice = original_choice
            anomalous.append({
                "user_id": user_id,
                "pattern": pattern,
                "events": session_events,
            })

    normal: list[dict] = []
    for k in range(n_normal):
        user_id = f"u_xai_normal_{k:02d}"
        session_events = gen._generate_normal_session(
            user_id, now_ms + k * 7_200_000
        )
        normal.append({"user_id": user_id, "events": session_events})

    return anomalous, normal


# ── Feature extraction helpers ────────────────────────────────────────────────


def _extract(raw_sessions: list[dict]) -> list[dict]:
    """Sessionise + feature-extract a list of raw event groups.

    Each item in raw_sessions must have "user_id", "events" (list of event
    dicts), and optionally "pattern".
    """
    from src.processing.sessionizer import UserSessionizer
    from src.processing.features import FeatureEngineer

    sessionizer = UserSessionizer(idle_timeout_minutes=30)
    engineer = FeatureEngineer()
    records: list[dict] = []

    for item in raw_sessions:
        sessions = sessionizer.create_sessions(item["events"])
        feats = engineer.extract_features(sessions)
        for feat in feats:
            feat["pattern"] = item.get("pattern", "normal")
        records.extend(feats)

    return records


def _pad(sequence: list[list[float]]) -> torch.Tensor:
    """Pad / truncate a feature sequence and return a [1, 50, 5] tensor."""
    seq = sequence[:_SEQ_LEN]
    if len(seq) < _SEQ_LEN:
        pad = [[_PAD_VALUE] * _FEATURE_DIM] * (_SEQ_LEN - len(seq))
        seq = seq + pad
    return torch.tensor(seq, dtype=torch.float32).unsqueeze(0)


# ── Model loading ─────────────────────────────────────────────────────────────


def _load_model() -> tuple[Any, bool]:
    """Load LSTMAutoencoder from MLflow or return an untrained one.

    Returns:
        (model, is_trained)
    """
    from src.models.lstm_autoencoder import LSTMAutoencoder

    if _MLFLOW_RUN_ID:
        try:
            import mlflow
            import mlflow.pytorch

            mlflow.set_tracking_uri(_MLFLOW_URI)
            logger.info("Loading model from MLflow run %s …", _MLFLOW_RUN_ID)
            model = mlflow.pytorch.load_model(f"runs:/{_MLFLOW_RUN_ID}/model")
            model.eval()
            logger.info("Trained model loaded from MLflow.")
            return model, True
        except Exception as exc:
            logger.warning("MLflow load failed (%s) — using untrained model.", exc)

    logger.warning(
        "MLFLOW_RUN_ID not set or unavailable — using untrained LSTMAutoencoder. "
        "SHAP top-feature results will not reflect real learned behaviour."
    )
    model = LSTMAutoencoder()
    model.eval()
    return model, False


# ── Main validation ───────────────────────────────────────────────────────────


def run_validation() -> int:
    """Execute the XAI validation.

    Returns:
        0 — both acceptance criteria met.
        1 — one or more acceptance criteria missed.
    """
    from src.models.shap_explainer import SHAPExplainer
    from src.models.llm_explainer import LLMExplainer

    # ── Generate sessions ─────────────────────────────────────────────────
    logger.info(
        "Generating %d anomalous + %d normal sessions …",
        _NUM_SESSIONS, _BG_NORMAL_SESSIONS,
    )
    anomalous_raw, normal_raw = _make_sessions(
        _ATTACK_PATTERNS, _SESSIONS_PER_PATTERN, _BG_NORMAL_SESSIONS
    )

    # ── Feature extraction ────────────────────────────────────────────────
    anomalous_records = _extract(anomalous_raw)
    normal_records = _extract(normal_raw)

    logger.info(
        "Feature records: %d anomalous, %d normal",
        len(anomalous_records), len(normal_records),
    )

    if len(anomalous_records) < _NUM_SESSIONS:
        logger.warning(
            "Only %d anomalous feature records produced (expected %d). "
            "Short sessions may have been merged or discarded.",
            len(anomalous_records), _NUM_SESSIONS,
        )

    # ── Load model ────────────────────────────────────────────────────────
    model, is_trained = _load_model()

    # ── Build SHAP background from normal sessions ────────────────────────
    bg_tensors = [
        _pad(r["sequence"]) for r in normal_records[:_BG_NORMAL_SESSIONS]
    ]
    if not bg_tensors:
        # Fallback: random normal-like background
        logger.warning("No normal records for SHAP background — using random tensors.")
        bg_tensors = [torch.zeros(1, _SEQ_LEN, _FEATURE_DIM) for _ in range(5)]

    background = torch.cat(bg_tensors, dim=0)  # [n_bg, 50, 5]
    shap_explainer = SHAPExplainer(model=model, background=background)
    llm_explainer = LLMExplainer()

    # ── Validate each anomalous session ───────────────────────────────────
    results: list[dict] = []
    llm_times: list[float] = []

    logger.info("Running SHAP + LLM on %d sessions …", len(anomalous_records))

    for idx, record in enumerate(anomalous_records, 1):
        pattern: str = record.get("pattern", "unknown")
        tensor = _pad(record["sequence"])

        logger.info("Session %d/%d — pattern=%s  (SHAP …)", idx, len(anomalous_records), pattern)

        # SHAP
        try:
            shap_top = shap_explainer.explain(tensor)
            top_feature = next(iter(shap_top))  # first key = highest importance
        except Exception as exc:
            logger.warning("SHAP failed for session %s: %s", record["session_id"], exc)
            shap_top = {}
            top_feature = "shap_error"

        # LLM — measure wall-clock time
        event_types: list[str] = [
            e.get("event_type", "login_success")
            for e in next(
                (s for s in anomalous_raw if s["user_id"] == record["user_id"]),
                {"events": []},
            )["events"]
        ]
        ensemble_score: float = 0.75  # representative anomalous score for prompt

        logger.info("Session %d/%d — LLM explain …", idx, len(anomalous_records))
        t0 = time.monotonic()
        explanation = llm_explainer.explain(
            event_sequence=event_types or ["login_success"],
            ensemble_score=ensemble_score,
            shap_attribution=shap_top or {"event_type_encoded": 0.5},
        )
        elapsed = time.monotonic() - t0
        llm_times.append(elapsed)

        expected = _EXPECTED_TOP_FEATURES.get(pattern, [])
        shap_match = top_feature in expected

        results.append({
            "session_id": record["session_id"],
            "pattern":    pattern,
            "top_feature": top_feature,
            "shap_match":  shap_match,
            "explanation_len": len(explanation),
            "explanation_empty": len(explanation.strip()) == 0,
            "llm_time_s": elapsed,
        })

    # ── Acceptance criteria ───────────────────────────────────────────────
    empty_count = sum(1 for r in results if r["explanation_empty"])
    mean_llm_time = sum(llm_times) / len(llm_times) if llm_times else 0.0
    shap_match_count = sum(1 for r in results if r["shap_match"])

    criteria_1_pass = empty_count == 0
    criteria_2_pass = mean_llm_time <= _LLM_TIMEOUT

    # ── Report ────────────────────────────────────────────────────────────
    print()
    print("=" * 68)
    print("  XAI Validation Report — Task 7.4")
    print("=" * 68)
    print(f"  Model source      : {'MLflow (trained)' if is_trained else 'untrained (structural check only)'}")
    print(f"  Sessions validated: {len(results)}")
    print()
    print(f"  ── Acceptance Criteria ─────────────────────────────────────────")
    print(f"  1. All explanations non-empty : {'PASS' if criteria_1_pass else 'FAIL'}  "
          f"({empty_count} empty / {len(results)} total)")
    print(f"  2. Mean LLM time ≤ {_LLM_TIMEOUT:2d}s         : {'PASS' if criteria_2_pass else 'FAIL'}  "
          f"(mean={mean_llm_time:.3f}s  max={max(llm_times, default=0):.3f}s)")
    print()
    print(f"  ── SHAP Top-Feature Analysis (informational) ───────────────────")
    print(f"  Matched human expectation : {shap_match_count} / {len(results)}"
          + ("  ✓ model trained" if is_trained else "  (untrained — not meaningful)"))
    print()

    # Per-pattern breakdown
    for pattern in _ATTACK_PATTERNS:
        pattern_results = [r for r in results if r["pattern"] == pattern]
        matches = sum(1 for r in pattern_results if r["shap_match"])
        top_features = [r["top_feature"] for r in pattern_results]
        expected_str = " | ".join(_EXPECTED_TOP_FEATURES.get(pattern, []))
        print(f"  {pattern:<18} top features: {top_features}")
        print(f"  {'':18} expected    : [{expected_str}]   matches: {matches}/{len(pattern_results)}")
        print()

    print(f"  ── Per-session LLM timing ──────────────────────────────────────")
    for r in results:
        status = "OK " if not r["explanation_empty"] else "EMPTY"
        print(f"  [{status}] {r['pattern']:<18} time={r['llm_time_s']:.3f}s  "
              f"len={r['explanation_len']:4d}  top={r['top_feature']}")
    print()
    print("=" * 68)
    print()

    overall = criteria_1_pass and criteria_2_pass
    if overall:
        logger.info("XAI validation PASSED — all acceptance criteria met.")
    else:
        logger.warning("XAI validation FAILED — one or more acceptance criteria not met.")
        if not criteria_1_pass:
            logger.warning("  → %d explanation(s) were empty strings.", empty_count)
        if not criteria_2_pass:
            logger.warning(
                "  → Mean LLM time %.3fs exceeds LLM_TIMEOUT_SECONDS=%d.",
                mean_llm_time, _LLM_TIMEOUT,
            )

    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(run_validation())
