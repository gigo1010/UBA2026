"""LLM explainer — generates natural-language alert narratives via Ollama.

Sends a structured prompt to a local Ollama instance (Mistral 7B by default)
and returns a human-readable explanation for SOC analysts.

CRITICAL (see CLAUDE.md):
    - Called ONLY after is_anomaly has been set (post-scoring path).
    - Never influences ensemble_score, is_anomaly, or any threshold.
    - Always returns LLM_FALLBACK_EXPLANATION rather than raising an exception.
    - Always passes LLM_TIMEOUT_SECONDS to the HTTP request.

Prompt inputs:
    - event_sequence: ordered list of event_type strings from the session
    - ensemble_score: float
    - shap_attribution: top-3 feature importance dict from shap_explainer.py
"""

import logging
import os
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── Environment-driven configuration ──────────────────────────────────────────
_OLLAMA_URL: str = os.getenv(
    "OLLAMA_URL_INTERNAL",
    os.getenv("OLLAMA_URL_EXTERNAL", "http://localhost:11434"),
)
_LLM_MODEL: str = os.getenv("LLM_MODEL", "mistral")
_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
_FALLBACK: str = os.getenv(
    "LLM_FALLBACK_EXPLANATION",
    "Anomalous behavioral pattern detected.",
)

_GENERATE_ENDPOINT = "/api/generate"

_PROMPT_TEMPLATE = """\
You are a security analyst assistant reviewing an insider threat alert. Write 2-3 concise sentences for a SOC analyst. Be specific — name the exact event types observed and explain why they are suspicious.

User session details:
- Event sequence ({event_count} events): {event_sequence}
- Dominant event type: {dominant_event} ({dominant_pct:.0f}% of session)
- C3P anomaly score: {c3p_score:.3f} (pattern unusualness, 0=normal 1=highly anomalous)
- Ensemble score: {ensemble_score:.3f}
- Detector that fired: {trigger_source}
- Top SHAP features driving the score: {shap_attribution}

Focus on the specific event pattern. Do not use generic phrases like "anomalous behaviour detected". Name the events.\
"""


class LLMExplainer:
    """Ollama-backed natural language explainer for anomaly alerts.

    Args:
        ollama_url: Base URL of the Ollama service.
        model: Ollama model name (default: mistral).
        timeout_seconds: HTTP request timeout in seconds.
        fallback_explanation: String returned when Ollama is unreachable.
    """

    def __init__(
        self,
        ollama_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        fallback_explanation: Optional[str] = None,
    ) -> None:
        self._url = (ollama_url or _OLLAMA_URL).rstrip("/") + _GENERATE_ENDPOINT
        self._model = model or _LLM_MODEL
        self._timeout = timeout_seconds if timeout_seconds is not None else _TIMEOUT
        self._fallback = fallback_explanation or _FALLBACK

        logger.info(
            "LLMExplainer initialised — url=%s model=%s timeout=%ds",
            self._url, self._model, self._timeout,
        )

    def explain(
        self,
        event_sequence: list[str],
        ensemble_score: float,
        shap_attribution: dict[str, float],
        c3p_score: float = 0.0,
        trigger_source: Optional[str] = None,
    ) -> str:
        """Generate a natural language explanation for an anomaly alert.

        Args:
            event_sequence: Ordered event_type strings from the session.
            ensemble_score: Ensemble anomaly score in [0, 1].
            shap_attribution: Top-3 feature importance dict from SHAPExplainer.
            c3p_score: C3P pattern anomaly score in [0, 1].
            trigger_source: Which detector fired — 'lstm', 'c3p', or 'both'.

        Returns:
            Natural language explanation string.  Falls back to
            LLM_FALLBACK_EXPLANATION if Ollama is unreachable or returns
            an error — never raises an exception.
        """
        from collections import Counter
        event_count = len(event_sequence)
        dominant_event = "unknown"
        dominant_pct = 0.0
        if event_sequence:
            counts = Counter(event_sequence)
            dominant_event, dominant_cnt = counts.most_common(1)[0]
            dominant_pct = 100.0 * dominant_cnt / event_count

        prompt = _PROMPT_TEMPLATE.format(
            event_count=event_count,
            event_sequence=", ".join(event_sequence[-20:]),  # last 20 to avoid token overflow
            dominant_event=dominant_event,
            dominant_pct=dominant_pct,
            c3p_score=c3p_score,
            ensemble_score=ensemble_score,
            trigger_source=trigger_source or "c3p",
            shap_attribution=", ".join(
                f"{k}: {v:.3f}" for k, v in shap_attribution.items()
            ) or "not available",
        )

        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(
                self._url,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
            explanation = data.get("response", "").strip()

            if not explanation:
                logger.warning("Ollama returned an empty response — using fallback")
                return self._fallback

            logger.debug("LLM explanation generated (%d chars)", len(explanation))
            return explanation

        except requests.exceptions.Timeout:
            logger.warning(
                "Ollama request timed out after %ds — using fallback", self._timeout
            )
            return self._fallback

        except requests.exceptions.ConnectionError:
            logger.warning("Ollama unreachable at %s — using fallback", self._url)
            return self._fallback

        except requests.exceptions.RequestException as exc:
            logger.warning("Ollama request failed (%s) — using fallback", exc)
            return self._fallback

        except Exception as exc:  # noqa: BLE001
            logger.warning("Unexpected error in LLMExplainer (%s) — using fallback", exc)
            return self._fallback
