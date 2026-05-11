"""FastAPI application — UBA insider threat detection system.

Endpoints:
    POST /predict            Score a session; write alert to Elasticsearch.
    GET  /health             Service health check.
    GET  /sessions/{id}      Read a session record from the Parquet store.
    GET  /alerts             Recent alerts from Elasticsearch (JSON, feeds dashboard).
    GET  /                   Lightweight HTML alert dashboard (dev/demo view).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

import mlflow
import mlflow.artifacts
import mlflow.pytorch
import numpy as np
import pyarrow.dataset as pads
import torch
from elasticsearch import Elasticsearch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from src.models.anomaly_scorer import AnomalyScorer
from src.models.c3p_miner import C3PMiner
from src.models.ensemble import EnsembleScorer
from src.models.llm_explainer import LLMExplainer
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.models.shap_explainer import SHAPExplainer

logger = logging.getLogger(__name__)

# ── Environment ────────────────────────────────────────────────────────────────
_ES_HOST: str = os.getenv("ES_HOST_INTERNAL", os.getenv("ES_HOST_EXTERNAL", "localhost"))
_ES_PORT: int = int(os.getenv("ES_PORT", "9200"))
_ES_INDEX: str = os.getenv("ES_INDEX_ALERTS", "uba-alerts")
_MLFLOW_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_MLFLOW_RUN_ID: str = os.getenv("MLFLOW_RUN_ID", "")
_SESSIONS_PATH: str = os.getenv("DATA_SESSIONS_PATH", "/app/data/sessions")
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")

# ── Application state ──────────────────────────────────────────────────────────
_state: dict[str, Any] = {
    "model": None,         # LSTMAutoencoder
    "scorer": None,        # AnomalyScorer
    "c3p": None,           # C3PMiner
    "ensemble": None,      # EnsembleScorer
    "shap": None,          # SHAPExplainer
    "llm": None,           # LLMExplainer
    "es": None,            # Elasticsearch
    "model_loaded": False,
}


# ── Pydantic schemas ───────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Input payload for POST /predict."""

    session_id: str
    user_id: str
    sequence: list[list[float]]  # [seq_len, 5] feature vectors
    event_sequence: list[str]    # ordered event_type strings (C3P + LLM)
    seq_len: int = Field(ge=1)


class PredictResponse(BaseModel):
    """Output of POST /predict — mirrors the uba-alerts Elasticsearch schema."""

    alert_id: str
    timestamp: str
    user_id: str
    session_id: str
    lstm_score: float
    c3p_score: float
    ensemble_score: float
    threshold: float
    is_anomaly: bool
    trigger_source: Optional[str]
    top_events: list[str]
    explanation: str
    shap_attribution: dict[str, float]


class HealthResponse(BaseModel):
    status: str          # "ok" | "degraded"
    elasticsearch: bool
    redis: bool
    model_loaded: bool


class SessionResponse(BaseModel):
    """Full session record returned by GET /sessions/{id}."""

    session_id: str
    user_id: str
    session_start: int
    session_end: int
    session_duration_s: float
    total_events: int
    unique_event_types: int
    date: str
    events: list[dict]   # deserialized from events_json Parquet column


# ── Model loading ──────────────────────────────────────────────────────────────

def _load_models() -> None:
    """Initialise all services and load the trained model into _state."""
    # ── Elasticsearch ──────────────────────────────────────────────────────────
    try:
        _state["es"] = Elasticsearch(f"http://{_ES_HOST}:{_ES_PORT}")
        logger.info("Elasticsearch client initialised — %s:%s", _ES_HOST, _ES_PORT)
    except Exception as exc:
        logger.warning("Elasticsearch client init failed: %s", exc)

    # ── LLM explainer — no external dependency needed to instantiate ──────────
    _state["llm"] = LLMExplainer()

    # ── C3P miner — lazy Redis connection ─────────────────────────────────────
    try:
        _state["c3p"] = C3PMiner()
        logger.info("C3PMiner initialised")
    except Exception as exc:
        logger.warning("C3PMiner init failed — C3P scoring will be skipped: %s", exc)

    # ── Ensemble scorer ────────────────────────────────────────────────────────
    _state["ensemble"] = EnsembleScorer()

    # ── LSTM model + percentile curve from MLflow ──────────────────────────────
    if not _MLFLOW_RUN_ID:
        logger.warning(
            "MLFLOW_RUN_ID is not set — model not loaded. "
            "Set MLFLOW_RUN_ID to a completed training run and restart."
        )
        return

    try:
        mlflow.set_tracking_uri(_MLFLOW_URI)

        logger.info("Loading LSTM model from MLflow run %s ...", _MLFLOW_RUN_ID)
        model: LSTMAutoencoder = mlflow.pytorch.load_model(
            f"runs:/{_MLFLOW_RUN_ID}/model",
            map_location=_DEVICE,
        )
        model.eval()
        _state["model"] = model
        logger.info("LSTM model loaded")

        logger.info("Loading percentile curve from MLflow run %s ...", _MLFLOW_RUN_ID)
        curve_local: str = mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{_MLFLOW_RUN_ID}/scorer/percentile_curve.npy"
        )
        scorer = AnomalyScorer()
        scorer.load_curve(curve_local)
        _state["scorer"] = scorer
        logger.info(
            "Percentile curve loaded — %d points",
            len(scorer.percentile_curve),  # type: ignore[arg-type]
        )

        _state["model_loaded"] = True

        # ── SHAP explainer — zero-tensor background (dev default) ──────────────
        try:
            background = torch.zeros(10, _SEQ_LEN, _FEATURE_DIM)
            _state["shap"] = SHAPExplainer(model, background)
            logger.info("SHAPExplainer initialised")
        except Exception as exc:
            logger.warning("SHAPExplainer init failed — SHAP will be skipped: %s", exc)

    except Exception as exc:
        logger.error("Failed to load model from MLflow run %s: %s", _MLFLOW_RUN_ID, exc)


# ── FastAPI app ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    from src.api.user_store import init_db
    init_db()
    _load_models()
    yield


app = FastAPI(
    title="UBA Insider Threat Detection API",
    description=(
        "Real-time user behaviour anomaly scoring using LSTM-Autoencoder "
        "+ C3P ensemble with SHAP and LLM explanations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

from fastapi.staticfiles import StaticFiles
from src.api.routers import auth as auth_router
from src.api.routers import alerts as alerts_router
from src.api.routers import dashboard as dashboard_router
from src.api.routers import admin as admin_router

app.mount("/static", StaticFiles(directory="src/static"), name="static")
app.include_router(auth_router.router)
app.include_router(alerts_router.router)
app.include_router(dashboard_router.router)
app.include_router(admin_router.router)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _pad_sequence(sequence: list[list[float]]) -> torch.Tensor:
    """Pad or truncate a feature sequence to [1, SEQ_LEN, FEATURE_DIM].

    Shorter sequences are zero-padded at the end.
    Longer sequences are truncated from the end.

    Args:
        sequence: Raw feature rows, each of length FEATURE_DIM.

    Returns:
        Float tensor of shape [1, SEQ_LEN, FEATURE_DIM].
    """
    arr = np.array(sequence, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, _FEATURE_DIM)

    if arr.shape[0] < _SEQ_LEN:
        pad = np.zeros((_SEQ_LEN - arr.shape[0], _FEATURE_DIM), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    else:
        arr = arr[:_SEQ_LEN]

    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)  # [1, SEQ_LEN, FEATURE_DIM]


def _write_alert(alert: dict[str, Any]) -> None:
    """Persist an alert document to Elasticsearch. Logs a warning on failure."""
    if _state["es"] is None:
        logger.warning(
            "Elasticsearch unavailable — alert %s not persisted", alert["alert_id"]
        )
        return
    try:
        _state["es"].index(
            index=_ES_INDEX,
            id=alert["alert_id"],
            document=alert,
        )
    except Exception as exc:
        logger.warning(
            "Failed to write alert %s to Elasticsearch: %s", alert["alert_id"], exc
        )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Score a session and return an alert record.

    Scoring path:
        1. Pad/truncate feature sequence → LSTM reconstruction error → lstm_score
        2. C3P trigram surprisal → c3p_score
        3. Weighted ensemble → ensemble_score, is_anomaly
        4. If is_anomaly: SHAP attribution → LLM explanation (post-hoc only)
        5. Persist alert to Elasticsearch
    """
    if not _state["model_loaded"]:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Set MLFLOW_RUN_ID to a completed training run and restart.",
        )

    model: LSTMAutoencoder = _state["model"]
    scorer: AnomalyScorer = _state["scorer"]
    c3p: Optional[C3PMiner] = _state["c3p"]
    ensemble: EnsembleScorer = _state["ensemble"]

    device = torch.device(_DEVICE)

    # ── Step 1: LSTM reconstruction error → lstm_score ─────────────────────────
    tensor = _pad_sequence(request.sequence).to(device)
    model.eval()
    with torch.no_grad():
        recon_error = float(model.reconstruction_error(tensor).cpu().item())
    lstm_score: float = scorer.score(recon_error)

    # ── Step 2: C3P pattern score ──────────────────────────────────────────────
    c3p_score: float = 0.0
    if c3p is not None:
        try:
            c3p_score = c3p.score_session(request.event_sequence)
        except Exception as exc:
            logger.warning("C3P scoring failed — defaulting to 0.0: %s", exc)

    # ── Step 3: Ensemble ───────────────────────────────────────────────────────
    ensemble_result = ensemble.score(lstm_score, c3p_score)
    ensemble_score: float = ensemble_result["ensemble_score"]
    is_anomaly: bool = ensemble_result["is_anomaly"]
    threshold: float = ensemble_result["threshold"]

    # ── Step 4: XAI — strictly post-scoring, only when is_anomaly ─────────────
    shap_attribution: dict[str, float] = {}
    explanation: str = ""

    if is_anomaly:
        shap_explainer: Optional[SHAPExplainer] = _state["shap"]
        if shap_explainer is not None:
            try:
                shap_attribution = shap_explainer.explain(tensor)
            except Exception as exc:
                logger.warning("SHAP explanation failed — skipping: %s", exc)

        llm: LLMExplainer = _state["llm"]
        explanation = llm.explain(
            event_sequence=request.event_sequence,
            ensemble_score=ensemble_score,
            shap_attribution=shap_attribution,
            c3p_score=c3p_score,
            trigger_source=ensemble_result.get("trigger_source"),
        )

    # ── Step 5: Build alert and persist ───────────────────────────────────────
    top_events: list[str] = request.event_sequence[-5:] if request.event_sequence else []
    alert_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    alert_doc: dict[str, Any] = {
        "alert_id": alert_id,
        "timestamp": timestamp,
        "user_id": request.user_id,
        "session_id": request.session_id,
        "lstm_score": lstm_score,
        "c3p_score": c3p_score,
        "ensemble_score": ensemble_score,
        "threshold": threshold,
        "is_anomaly": is_anomaly,
        "trigger_source": ensemble_result.get("trigger_source"),
        "top_events": top_events,
        "explanation": explanation,
        "shap_attribution": shap_attribution,
    }
    _write_alert(alert_doc)

    logger.info(
        "Session %s scored — lstm=%.4f c3p=%.4f ensemble=%.4f is_anomaly=%s",
        request.session_id, lstm_score, c3p_score, ensemble_score, is_anomaly,
    )

    return PredictResponse(**alert_doc)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health status."""
    es_ok = False
    if _state["es"] is not None:
        try:
            es_ok = bool(_state["es"].ping())
        except Exception:
            pass

    redis_ok = False
    if _state["c3p"] is not None:
        try:
            _state["c3p"]._redis.ping()
            redis_ok = True
        except Exception:
            pass

    overall = "ok" if (es_ok and redis_ok and _state["model_loaded"]) else "degraded"

    return HealthResponse(
        status=overall,
        elasticsearch=es_ok,
        redis=redis_ok,
        model_loaded=_state["model_loaded"],
    )


@app.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(session_id: str) -> SessionResponse:
    """Return full session details from the Parquet store by session_id."""
    try:
        dataset = pads.dataset(_SESSIONS_PATH, format="parquet", partitioning="hive")
        table = dataset.to_table(
            filter=pads.field("session_id") == session_id,
            columns=[
                "session_id", "user_id", "session_start", "session_end",
                "session_duration_s", "total_events", "unique_event_types",
                "date", "events_json",
            ],
        )
    except Exception as exc:
        logger.warning("Parquet read error for session %s: %s", session_id, exc)
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    if table.num_rows == 0:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    row = table.to_pydict()
    events: list[dict] = json.loads(row["events_json"][0])

    return SessionResponse(
        session_id=row["session_id"][0],
        user_id=row["user_id"][0],
        session_start=row["session_start"][0],
        session_end=row["session_end"][0],
        session_duration_s=row["session_duration_s"][0],
        total_events=row["total_events"][0],
        unique_event_types=row["unique_event_types"][0],
        date=row["date"][0],
        events=events,
    )


@app.get("/alerts")
def get_alerts(size: int = 100) -> JSONResponse:
    """Return recent alert documents from Elasticsearch, newest first.

    Used by the HTML dashboard at GET /.
    """
    if _state["es"] is None:
        return JSONResponse(content=[])

    try:
        resp = _state["es"].search(
            index=_ES_INDEX,
            query={"match_all": {}},
            sort=[{"timestamp": {"order": "desc"}}],
            size=min(size, 500),
        )
        hits = [hit["_source"] for hit in resp["hits"]["hits"]]
        return JSONResponse(content=hits)
    except Exception as exc:
        logger.warning("Elasticsearch alerts query failed: %s", exc)
        return JSONResponse(content=[])


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Lightweight HTML alert dashboard for dev/demo use."""
    return HTMLResponse(content=_DASHBOARD_HTML)


# ── HTML dashboard (5.2) ───────────────────────────────────────────────────────

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>UBA Alert Dashboard</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', system-ui, monospace;
      background: #0d1117;
      color: #c9d1d9;
      min-height: 100vh;
      padding: 24px;
    }

    header {
      border-bottom: 1px solid #30363d;
      padding-bottom: 16px;
      margin-bottom: 20px;
      display: flex;
      align-items: baseline;
      gap: 16px;
      flex-wrap: wrap;
    }

    header h1 { font-size: 1.4rem; color: #58a6ff; font-weight: 600; }
    header .subtitle { font-size: 0.8rem; color: #8b949e; }

    .toolbar {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 16px;
      flex-wrap: wrap;
    }

    .filter-group { display: flex; gap: 4px; }

    button {
      background: #21262d;
      color: #c9d1d9;
      border: 1px solid #30363d;
      padding: 5px 14px;
      cursor: pointer;
      border-radius: 6px;
      font-size: 0.8rem;
      transition: background 0.15s;
    }
    button:hover { background: #30363d; }
    button.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
    button.refresh-btn { margin-left: auto; }

    .status-line {
      font-size: 0.75rem;
      color: #8b949e;
      margin-bottom: 12px;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .dot {
      width: 8px; height: 8px;
      border-radius: 50%;
      background: #3fb950;
      display: inline-block;
      animation: pulse 2s infinite;
    }
    .dot.stale { background: #8b949e; animation: none; }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.4; }
    }

    .stats {
      display: flex;
      gap: 16px;
      margin-bottom: 20px;
      flex-wrap: wrap;
    }
    .stat-card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 12px 20px;
      min-width: 120px;
    }
    .stat-card .label { font-size: 0.7rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.05em; }
    .stat-card .value { font-size: 1.5rem; font-weight: 700; margin-top: 2px; }
    .stat-card.alerts .value { color: #f85149; }
    .stat-card.normal .value { color: #3fb950; }
    .stat-card.total .value { color: #58a6ff; }

    .table-wrap { overflow-x: auto; }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }
    th {
      background: #161b22;
      color: #8b949e;
      text-align: left;
      padding: 10px 14px;
      border-bottom: 2px solid #30363d;
      white-space: nowrap;
      font-weight: 500;
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    td {
      padding: 10px 14px;
      border-bottom: 1px solid #21262d;
      vertical-align: top;
    }
    tr:hover td { background: #161b22; }

    .badge {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 12px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.03em;
    }
    .badge-alert  { background: #3d1a1a; color: #f85149; border: 1px solid #f8514966; }
    .badge-normal { background: #0d2a17; color: #3fb950; border: 1px solid #3fb95066; }

    .score { font-weight: 600; font-variant-numeric: tabular-nums; }
    .score-high { color: #f85149; }
    .score-med  { color: #d29922; }
    .score-low  { color: #3fb950; }

    .session-id { font-family: monospace; font-size: 0.75rem; color: #8b949e; }
    .user-id    { font-weight: 500; }
    .explanation { max-width: 380px; font-size: 0.78rem; color: #8b949e; line-height: 1.5; }
    .events     { font-family: monospace; font-size: 0.75rem; color: #79c0ff; }

    .empty-state {
      text-align: center;
      padding: 60px 20px;
      color: #8b949e;
    }
    .empty-state p { font-size: 0.9rem; margin-top: 8px; }
  </style>
</head>
<body>

<header>
  <h1>&#x26A0; UBA Alert Dashboard</h1>
  <span class="subtitle">Hybrid Insider Threat Detection &mdash; Dev/Demo View</span>
</header>

<div class="toolbar">
  <div class="filter-group">
    <button id="btn-all"     class="active" onclick="setFilter('all')">All</button>
    <button id="btn-anomaly"              onclick="setFilter('anomaly')">Anomalies</button>
    <button id="btn-normal"               onclick="setFilter('normal')">Normal</button>
  </div>
  <button class="refresh-btn" onclick="fetchAlerts()">&#x21bb; Refresh</button>
</div>

<div class="status-line">
  <span class="dot" id="dot"></span>
  <span id="status-text">Connecting&hellip;</span>
</div>

<div class="stats">
  <div class="stat-card total">
    <div class="label">Total</div>
    <div class="value" id="stat-total">—</div>
  </div>
  <div class="stat-card alerts">
    <div class="label">Anomalies</div>
    <div class="value" id="stat-anomalies">—</div>
  </div>
  <div class="stat-card normal">
    <div class="label">Normal</div>
    <div class="value" id="stat-normal">—</div>
  </div>
</div>

<div class="table-wrap" id="table-wrap">
  <div class="empty-state">
    <strong>Loading alerts&hellip;</strong>
    <p>Fetching data from Elasticsearch.</p>
  </div>
</div>

<script>
  let allAlerts = [];
  let currentFilter = 'all';
  let lastFetch = null;

  function setFilter(f) {
    currentFilter = f;
    ['all', 'anomaly', 'normal'].forEach(id => {
      document.getElementById('btn-' + id).classList.toggle('active', id === f);
    });
    renderTable();
  }

  function scoreClass(s) {
    if (s >= 0.65) return 'score-high';
    if (s >= 0.40) return 'score-med';
    return 'score-low';
  }

  function fmtScore(s) {
    return (typeof s === 'number') ? s.toFixed(3) : '—';
  }

  function fmtTime(iso) {
    try { return new Date(iso).toLocaleString(); } catch { return iso; }
  }

  function renderTable() {
    const filtered = allAlerts.filter(a => {
      if (currentFilter === 'anomaly') return a.is_anomaly;
      if (currentFilter === 'normal')  return !a.is_anomaly;
      return true;
    });

    document.getElementById('stat-total').textContent     = allAlerts.length;
    document.getElementById('stat-anomalies').textContent = allAlerts.filter(a => a.is_anomaly).length;
    document.getElementById('stat-normal').textContent    = allAlerts.filter(a => !a.is_anomaly).length;

    if (filtered.length === 0) {
      document.getElementById('table-wrap').innerHTML =
        '<div class="empty-state"><strong>No alerts to display.</strong>' +
        '<p>No records match the current filter.</p></div>';
      return;
    }

    const rows = filtered.map(a => {
      const badge    = a.is_anomaly
        ? '<span class="badge badge-alert">ALERT</span>'
        : '<span class="badge badge-normal">NORMAL</span>';
      const topEvts  = Array.isArray(a.top_events) ? a.top_events.join(' &rarr; ') : '—';
      const expl     = a.explanation
        ? `<span class="explanation">${escHtml(a.explanation)}</span>`
        : '<span style="color:#484f58">—</span>';
      const sid      = a.session_id
        ? `<a href="/sessions/${a.session_id}" style="color:#58a6ff;text-decoration:none"
              class="session-id">${a.session_id.slice(0,8)}&hellip;</a>`
        : '—';

      return `<tr>
        <td>${fmtTime(a.timestamp)}</td>
        <td class="user-id">${escHtml(a.user_id || '—')}</td>
        <td>${sid}</td>
        <td class="score ${scoreClass(a.ensemble_score)}">${fmtScore(a.ensemble_score)}</td>
        <td class="score" style="color:#8b949e">${fmtScore(a.lstm_score)}</td>
        <td class="score" style="color:#8b949e">${fmtScore(a.c3p_score)}</td>
        <td>${badge}</td>
        <td class="events">${topEvts}</td>
        <td>${expl}</td>
      </tr>`;
    }).join('');

    document.getElementById('table-wrap').innerHTML = `
      <table>
        <thead><tr>
          <th>Timestamp</th>
          <th>User</th>
          <th>Session</th>
          <th>Ensemble</th>
          <th>LSTM</th>
          <th>C3P</th>
          <th>Status</th>
          <th>Top Events</th>
          <th>Explanation</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  function escHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function fetchAlerts() {
    const dot  = document.getElementById('dot');
    const text = document.getElementById('status-text');
    try {
      const resp = await fetch('/alerts?size=200');
      allAlerts  = await resp.json();
      lastFetch  = new Date();
      dot.classList.remove('stale');
      text.textContent = `Last updated: ${lastFetch.toLocaleTimeString()} — ${allAlerts.length} record(s)`;
      renderTable();
    } catch (e) {
      dot.classList.add('stale');
      text.textContent = 'Error fetching alerts: ' + e.message;
    }
  }

  fetchAlerts();
  setInterval(fetchAlerts, 30000);
</script>

</body>
</html>"""
