"""Tests for src/models/llm_explainer.py — TEST 4.6

Covers:
- explain(): returns non-empty string on success
- explain(): falls back to LLM_FALLBACK_EXPLANATION on Timeout
- explain(): falls back on ConnectionError (Ollama unreachable)
- explain(): falls back on non-2xx HTTP response
- explain(): falls back on empty response body
- explain(): NEVER raises an exception under any failure mode
- Fallback string sourced from env var LLM_FALLBACK_EXPLANATION

No running Docker services required — requests.post is mocked throughout.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.models.llm_explainer import LLMExplainer

_FALLBACK = "Anomalous behavioral pattern detected."
_SAMPLE_EVENTS = ["login_success", "file_read", "net_upload"]
_SAMPLE_SCORE = 0.87
_SAMPLE_SHAP = {"time_delta_s": 0.42, "event_type_encoded": 0.31, "bytes_normalized": 0.18}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_explainer(fallback: str = _FALLBACK) -> LLMExplainer:
    return LLMExplainer(
        ollama_url="http://fake-ollama:11434",
        model="mistral",
        timeout_seconds=5,
        fallback_explanation=fallback,
    )


def _mock_response(text: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {"response": text}
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=resp
        )
    return resp


# ── Successful response ───────────────────────────────────────────────────────

class TestLLMExplainerSuccess:
    """Tests for successful Ollama responses."""

    def test_returns_explanation_string(self) -> None:
        explainer = _make_explainer()
        expected = "User uploaded large files after hours."
        with patch("src.models.llm_explainer.requests.post", return_value=_mock_response(expected)):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == expected

    def test_returns_non_empty_string(self) -> None:
        explainer = _make_explainer()
        with patch("src.models.llm_explainer.requests.post", return_value=_mock_response("Some explanation.")):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_strips_whitespace_from_response(self) -> None:
        explainer = _make_explainer()
        with patch("src.models.llm_explainer.requests.post", return_value=_mock_response("  Alert text.  ")):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == "Alert text."


# ── Fallback behaviour ────────────────────────────────────────────────────────

class TestLLMExplainerFallback:
    """LLMExplainer must return the fallback string — never raise — on any error."""

    def test_fallback_on_timeout(self) -> None:
        explainer = _make_explainer()
        with patch(
            "src.models.llm_explainer.requests.post",
            side_effect=requests.exceptions.Timeout,
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == _FALLBACK

    def test_fallback_on_connection_error(self) -> None:
        explainer = _make_explainer()
        with patch(
            "src.models.llm_explainer.requests.post",
            side_effect=requests.exceptions.ConnectionError,
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == _FALLBACK

    def test_fallback_on_http_error(self) -> None:
        explainer = _make_explainer()
        with patch(
            "src.models.llm_explainer.requests.post",
            return_value=_mock_response("", status_code=503),
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == _FALLBACK

    def test_fallback_on_empty_response_body(self) -> None:
        explainer = _make_explainer()
        with patch(
            "src.models.llm_explainer.requests.post",
            return_value=_mock_response(""),
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == _FALLBACK

    def test_fallback_on_unexpected_exception(self) -> None:
        explainer = _make_explainer()
        with patch(
            "src.models.llm_explainer.requests.post",
            side_effect=RuntimeError("unexpected"),
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == _FALLBACK

    def test_custom_fallback_returned(self) -> None:
        custom = "Custom fallback message."
        explainer = _make_explainer(fallback=custom)
        with patch(
            "src.models.llm_explainer.requests.post",
            side_effect=requests.exceptions.ConnectionError,
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
        assert result == custom


# ── Never raises ─────────────────────────────────────────────────────────────

class TestLLMExplainerNeverRaises:
    """explain() must never propagate any exception to the caller."""

    @pytest.mark.parametrize("exc", [
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.RequestException,
        ValueError,
        RuntimeError,
        Exception,
    ])
    def test_does_not_raise_for_exception_type(self, exc) -> None:
        explainer = _make_explainer()
        with patch("src.models.llm_explainer.requests.post", side_effect=exc):
            try:
                explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)
            except Exception as e:
                pytest.fail(f"explain() raised {type(e).__name__}: {e}")


# ── Env-var fallback ──────────────────────────────────────────────────────────

class TestLLMExplainerEnvFallback:
    """Fallback string must be read from LLM_FALLBACK_EXPLANATION env var."""

    def test_fallback_from_env_var(self) -> None:
        import os
        from unittest.mock import patch as env_patch

        custom_fallback = "Env-driven fallback."
        with env_patch.dict(os.environ, {"LLM_FALLBACK_EXPLANATION": custom_fallback}):
            # Import a fresh instance using module-level env var
            from src.models import llm_explainer as llm_mod
            import importlib
            importlib.reload(llm_mod)
            explainer = llm_mod.LLMExplainer(ollama_url="http://fake:11434")

        with patch(
            "src.models.llm_explainer.requests.post",
            side_effect=requests.exceptions.ConnectionError,
        ):
            result = explainer.explain(_SAMPLE_EVENTS, _SAMPLE_SCORE, _SAMPLE_SHAP)

        assert result == custom_fallback
