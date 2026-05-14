"""
routers/reports.py — NeoPulse AI Wellness Report Endpoints
═══════════════════════════════════════════════════════════
Two authenticated PDF report endpoints:

  GET /reports/weekly
    → 7-day personalised Wellness Report (warm, friendly, AI narrative)
    → Download filename: neopulse_weekly_{date}.pdf

  GET /reports/doctor
    → 30-day clinical Doctor/Therapist Share Report (formal, structured)
    → Download filename: neopulse_clinical_{date}.pdf

Both endpoints:
  · Require JWT auth (Bearer token)
  · Aggregate data from DuckDB (journal, stress, meds, mindcast)
  · Generate AI narrative via Ollama (auto-fallback if offline)
  · Return StreamingResponse with application/pdf Content-Type

Query params:
  ?lang=english  (default) — pass-through for future multilingual PDF support
"""

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

import auth as core_auth

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/reports", tags=["Reports"])


def _user_display_name(user) -> str:
    """Extract best display name from user object (handles multiple schemas)."""
    return (
        getattr(user, "display_name", None)
        or getattr(user, "name", None)
        or getattr(user, "email", "User").split("@")[0]
    ).strip() or "User"


# ── Weekly Wellness Report ─────────────────────────────────────────────────────

@router.get(
    "/weekly",
    summary="Generate 7-Day AI Wellness Report (PDF)",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"application/pdf": {}},
            "description": "PDF wellness report for the past 7 days",
        },
        503: {"description": "ReportLab not installed"},
    },
)
async def weekly_report(
    lang: str = Query("english", description="Report language (future multilingual support)"),
    current_user=Depends(core_auth.get_current_user),
):
    """
    Generate a personalised 7-day wellness PDF report.

    The report includes:
    - Key health metrics (mood, stress, medication adherence, risk score)
    - Daily risk sparkline (last 14 days colour-coded)
    - AI-generated narrative section (via Ollama LLM)
    - MindCast 3-day forecast
    - Wellness recommendations

    Download triggers in the browser as: neopulse_weekly_YYYY-MM-DD.pdf
    """
    try:
        from report_generator import build_weekly_report, REPORTLAB_OK
    except ImportError:
        raise HTTPException(status_code=503, detail="Report generator module not found")

    if not REPORTLAB_OK:
        raise HTTPException(
            status_code=503,
            detail="reportlab is not installed. Run: pip install reportlab>=4.1.0",
        )

    user_id   = int(current_user.id)
    user_name = _user_display_name(current_user)

    logger.info(f"[reports] Generating weekly report for user={user_id} ({user_name})")

    try:
        pdf_bytes = await build_weekly_report(user_id=user_id, user_name=user_name)
    except Exception as e:
        logger.error(f"[reports] weekly report failed for user={user_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

    date_str  = datetime.now().strftime("%Y-%m-%d")
    filename  = f"neopulse_weekly_{date_str}.pdf"

    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(pdf_bytes)),
            "X-Report-Type": "weekly",
            "X-AI-Assisted": "true",
        },
    )


# ── Doctor / Therapist Clinical Report ────────────────────────────────────────

@router.get(
    "/doctor",
    summary="Generate 30-Day AI Clinical Report (PDF)",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"application/pdf": {}},
            "description": "Clinical PDF report for the past 30 days",
        },
        503: {"description": "ReportLab not installed"},
    },
)
async def doctor_report(
    lang: str = Query("english", description="Report language (future multilingual support)"),
    current_user=Depends(core_auth.get_current_user),
):
    """
    Generate a 30-day clinical summary PDF for sharing with a doctor or therapist.

    The report includes:
    - Clinical overview with formal structured sections
    - 30-day metrics: mood trajectory, stress index, medication adherence
    - AI-generated clinical narrative (Ollama LLM, clinical tone)
    - MindCast risk trend and 3-day forecast
    - Clinical disclaimer and crisis line information

    Download triggers in the browser as: neopulse_clinical_YYYY-MM-DD.pdf
    """
    try:
        from report_generator import build_doctor_report, REPORTLAB_OK
    except ImportError:
        raise HTTPException(status_code=503, detail="Report generator module not found")

    if not REPORTLAB_OK:
        raise HTTPException(
            status_code=503,
            detail="reportlab is not installed. Run: pip install reportlab>=4.1.0",
        )

    user_id   = int(current_user.id)
    user_name = _user_display_name(current_user)

    logger.info(f"[reports] Generating doctor report for user={user_id} ({user_name})")

    try:
        pdf_bytes = await build_doctor_report(user_id=user_id, user_name=user_name)
    except Exception as e:
        logger.error(f"[reports] doctor report failed for user={user_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

    date_str  = datetime.now().strftime("%Y-%m-%d")
    filename  = f"neopulse_clinical_{date_str}.pdf"

    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(pdf_bytes)),
            "X-Report-Type": "doctor",
            "X-AI-Assisted": "true",
        },
    )


# ── Report Status / Info ───────────────────────────────────────────────────────

@router.get("/status", summary="Check report generation capability")
async def report_status(current_user=Depends(core_auth.get_current_user)):
    """Returns availability status of the PDF generation and AI narrative engine."""
    from ollama_client import is_ollama_running

    try:
        from report_generator import REPORTLAB_OK
    except ImportError:
        REPORTLAB_OK = False

    ollama_ok = False
    try:
        ollama_ok = await is_ollama_running()
    except Exception:
        pass

    return {
        "pdf_engine":      "reportlab" if REPORTLAB_OK else "unavailable",
        "reportlab_ready": REPORTLAB_OK,
        "ai_narrative":    "ollama" if ollama_ok else "fallback",
        "ollama_online":   ollama_ok,
        "endpoints": {
            "weekly": "/reports/weekly  — 7-day wellness report",
            "doctor": "/reports/doctor  — 30-day clinical summary",
        },
    }
