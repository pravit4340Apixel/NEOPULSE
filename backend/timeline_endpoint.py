"""
Add this to your FastAPI main.py / dashboard router:

GET /dashboard/timeline?days=30
→ Returns per-day health signals for HealthTimeline.jsx
"""

# ── Add to main.py ─────────────────────────────────────────────────────────────
from fastapi import FastAPI, Depends, Query as QueryParam
from database import analytics
import auth
from datetime import datetime, timedelta, timezone

# Add this route to your existing main.py:

# @app.get("/dashboard/timeline")
# def get_timeline(
#     days: int = QueryParam(30, ge=7, le=180),
#     current_user=Depends(auth.get_current_user),
# ):
#     return _build_timeline(current_user.id, days)

def _build_timeline(user_id: int, n_days: int) -> dict:
    """Pull per-day aggregated signals from DuckDB."""
    result_days = []

    for offset in range(n_days - 1, -1, -1):
        date = (datetime.now(timezone.utc) - timedelta(days=offset)).date()
        date_str = date.strftime("%Y-%m-%d")

        # ── Journal sentiment ──────────────────────────────────────────────────
        try:
            j = analytics.execute("""
                SELECT AVG(sentiment), COUNT(*), MAX(content)
                FROM journals
                WHERE user_id = ? AND CAST(date AS DATE) = ?
            """, [str(user_id), date_str]).fetchone()
            sentiment     = float(j[0]) if j and j[0] is not None else None
            journal_count = int(j[1]) if j and j[1] else 0
            snippet       = j[2][:80] + "..." if j and j[2] and len(j[2]) > 80 else (j[2] if j else None)
        except Exception:
            sentiment = None; journal_count = 0; snippet = None

        # ── Emotion / stress ──────────────────────────────────────────────────
        try:
            e = analytics.execute("""
                SELECT AVG(stress_score), MAX(emotion)
                FROM emotion_sessions
                WHERE user_id = ? AND CAST(session_date AS DATE) = ?
            """, [str(user_id), date_str]).fetchone()
            stress_score = float(e[0]) if e and e[0] is not None else None
            emotion      = e[1] if e else None
        except Exception:
            stress_score = None; emotion = None

        # ── Medication adherence ───────────────────────────────────────────────
        # Uses log_date column (DuckDB medication_logs schema — NOT scheduled_date)
        try:
            m = analytics.execute("""
                SELECT AVG(CASE WHEN taken THEN 1.0 ELSE 0.0 END)
                FROM medication_logs
                WHERE user_id = ? AND log_date = ?
            """, [str(user_id), date_str]).fetchone()
            med_adherence = float(m[0]) if m and m[0] is not None else None
        except Exception:
            med_adherence = None

        # ── Composite risk score ──────────────────────────────────────────────
        risk_score = None
        if sentiment is not None and stress_score is not None:
            risk_score = int(
                ((1 - (sentiment + 1) / 2) * 40 +
                 stress_score * 40 +
                 (1 - (med_adherence or 1)) * 20)
            )

        result_days.append({
            "date":            date_str,
            "sentiment":       sentiment,
            "stress_score":    stress_score,
            "risk_score":      risk_score,
            "journal_snippet": snippet,
            "has_journal":     journal_count > 0,
            "has_session":     stress_score is not None,
            "med_adherence":   med_adherence,
            "emotion":         emotion,
        })

    return {"days": result_days, "user_id": user_id}
