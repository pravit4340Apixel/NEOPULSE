"""
routers/mindcast.py
-------------------
MindCast endpoints — mental health risk forecasting.

GET  /mindcast/forecast       — generate forecast from user's DuckDB history
POST /mindcast/forecast/manual — forecast from manually provided signals
GET  /mindcast/status         — model + data status
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import auth
from database import safe_execute
from mindcast import MindCastEngine, MindCastForecast, SIGNAL_NAMES, encode_journal_stress
import dataclasses

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mindcast", tags=["mindcast"])

_engine: Optional[MindCastEngine] = None

def get_engine() -> MindCastEngine:
    global _engine
    if _engine is None:
        _engine = MindCastEngine()
    return _engine


# ── Schemas ────────────────────────────────────────────────────────────────────
class ManualSignals(BaseModel):
    days: list[dict]  # list of signal dicts, 1-7 days, most recent last


# ── DuckDB signal aggregation ──────────────────────────────────────────────────
async def _fetch_user_signals(user_id: int, n_days: int = 7) -> list[dict]:
    """
    Pull the last n_days of signals from DuckDB for a user.
    All queries use ? parameter style (DuckDB standard — not $1).
    user_id is cast to str to match the TEXT columns in DuckDB.
    """
    uid = str(user_id)
    signals = []

    for day_offset in range(n_days - 1, -1, -1):
        target_date = datetime.now(timezone.utc).date() - timedelta(days=day_offset)
        date_str = target_date.strftime("%Y-%m-%d")

        # Journal sentiment for this day
        # Primary: StressRoBERTa on latest journal text (richer semantic signal)
        # Fallback: plain AVG(sentiment) from DuckDB word-count analysis
        try:
            row = (await safe_execute("""
                SELECT AVG(sentiment), COUNT(*), MAX(content)
                FROM journals
                WHERE user_id = ?
                  AND CAST(date AS DATE) = ?
            """, [uid, date_str])).fetchone()
            avg_sentiment = float(row[0]) if row and row[0] is not None else 0.0
            journal_count = int(row[1]) if row and row[1] else 0
            latest_content = str(row[2]) if row and row[2] else ""
        except Exception:
            avg_sentiment  = 0.0
            journal_count  = 0
            latest_content = ""

        # Try StressRoBERTa enrichment (returns stress prob 0-1, else None)
        stress_prob = encode_journal_stress(latest_content) if latest_content else None
        # Convert: stress_prob 0→1 maps to neutral→high-risk (0→1 range for TFT)
        # Raw sentiment is -1→1; we normalise: sentiment = 1 - 2*stress_prob
        if stress_prob is not None:
            avg_sentiment = round(1.0 - 2.0 * stress_prob, 4)  # stressed=−1, calm=+1
            logger.debug(f"StressRoBERTa [{date_str}]: stress_prob={stress_prob:.3f} → sentiment={avg_sentiment:.3f}")

        # Stress score from emotion sessions (if table exists)
        try:
            stress_row = (await safe_execute("""
                SELECT AVG(stress_score)
                FROM emotion_sessions
                WHERE user_id = ?
                  AND CAST(session_date AS DATE) = ?
            """, [uid, date_str])).fetchone()
            avg_stress = float(stress_row[0]) if stress_row and stress_row[0] is not None else 0.4
        except Exception:
            avg_stress = 0.4  # neutral default

        # Medication adherence — uses log_date column (the real column)
        try:
            med_row = (await safe_execute("""
                SELECT AVG(CASE WHEN taken = true THEN 1.0 ELSE 0.0 END)
                FROM medication_logs
                WHERE user_id = ?
                  AND log_date = ?
            """, [uid, date_str])).fetchone()
            med_adherence = float(med_row[0]) if med_row and med_row[0] is not None else 1.0
        except Exception:
            med_adherence = 1.0

        # Activity level: proxy based on journal count
        activity = min(1.0, journal_count / 3.0)

        signals.append({
            "journal_sentiment":    avg_sentiment,
            "stress_score":         avg_stress,
            "medication_adherence": med_adherence,
            "sleep_hours":          7.0,       # TODO: add sleep tracking
            "activity_level":       activity,
            "voice_pitch_variance": 0.3,       # TODO: extract from Whisper features
        })

    return signals


def _forecast_to_dict(f: MindCastForecast) -> dict:
    return {
        "risk_score":     f.risk_score,
        "forecast_3d":    f.forecast_3d,
        "trend":          f.trend,
        "top_factors":    f.top_factors,
        "recommendation": f.recommendation,
        "attention_days": f.attention_days,
        "confidence":     f.confidence,
        "risk_label":     "high" if f.risk_score > 70 else "moderate" if f.risk_score > 40 else "low",
        "risk_color":     "#f87171" if f.risk_score > 70 else "#facc15" if f.risk_score > 40 else "#4ade80",
        "trend_arrow":    "↑" if f.trend == "worsening" else "↓" if f.trend == "improving" else "→",
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────
@router.get("/forecast")
async def get_forecast(
    current_user=Depends(auth.get_current_user),
    engine: MindCastEngine = Depends(get_engine),
):
    """
    Auto-generate forecast from user's DuckDB history.
    Pulls last 7 days of journals, emotion sessions, medication logs.
    """
    try:
        signals = await _fetch_user_signals(current_user.id, n_days=7)
        forecast = engine.forecast(signals)
        return _forecast_to_dict(forecast)
    except Exception as e:
        logger.error(f"MindCast forecast error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/forecast/manual")
async def manual_forecast(
    req: ManualSignals,
    current_user=Depends(auth.get_current_user),
    engine: MindCastEngine = Depends(get_engine),
):
    """Forecast from manually provided signals (for testing / onboarding)."""
    if not req.days:
        raise HTTPException(status_code=400, detail="Provide at least 1 day of signals")
    forecast = engine.forecast(req.days)
    return _forecast_to_dict(forecast)


@router.get("/status")
async def mindcast_status(engine: MindCastEngine = Depends(get_engine)):
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass
    from mindcast import _stress_encoder_model, _stress_encoder_error
    return {
        "model":                   "Temporal Fusion Transformer",
        "signals":                 SIGNAL_NAMES,
        "seq_len":                 7,
        "forecast_horizon":        3,
        "cuda_available":          cuda_available,
        "weights_loaded":          engine.MODEL_PATH.exists(),
        "device":                  str(engine.model.device if hasattr(engine.model, "device") else "cpu"),
        "text_encoder":            _stress_encoder_model,
        "text_encoder_available":  not _stress_encoder_error,
        "hf_models": {
            "journal_encoder": _stress_encoder_model,
            "note": "StressRoBERTa enriches journal_sentiment before TFT forecasting"
        },
    }
