"""
report_generator.py — NeoPulse AI-Assisted PDF Report Generator
═══════════════════════════════════════════════════════════════
Generates two AI-assisted wellness reports as PDF bytes:

  1. Weekly Wellness Report  — 7-day personal snapshot (friendly tone)
  2. Doctor/Therapist Report — 30-day clinical summary (formal tone)

Pipeline:
  1. Aggregate DuckDB data from journals, emotion_sessions, medication_logs
  2. Fetch MindCast forecast (risk trend + contributing factors)
  3. Build structured context dict
  4. Ollama LLM → AI narrative paragraph (auto-fallback if offline)
  5. ReportLab → PDF bytes
  6. Caller streams as application/pdf

Compatibility:
  reportlab==4.1.0  (already in requirements.txt and venv)
  Python 3.10+, no external fonts required (uses built-in Helvetica)
  No ROUNDEDCORNERS / canvas tricks — pure standard ReportLab only.
"""

import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ── ReportLab ─────────────────────────────────────────────────────────────────
try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable,
    )
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False
    logger.error("reportlab not installed — pip install reportlab>=4.1.0")


# ── Palette (professional light theme — no canvas hacks required) ─────────────
C_ACCENT   = colors.HexColor("#4f46e5")   # indigo-600 — headers, accents
C_ACCENT2  = colors.HexColor("#6366f1")   # indigo-500 — AI badge
C_SUCCESS  = colors.HexColor("#16a34a")   # green-600
C_WARN     = colors.HexColor("#d97706")   # amber-600
C_DANGER   = colors.HexColor("#dc2626")   # red-600
C_MUTED    = colors.HexColor("#64748b")   # slate-500
C_LIGHT    = colors.HexColor("#f1f5f9")   # slate-100
C_HEADER   = colors.HexColor("#1e1b4b")   # deep indigo (header band)
C_TEXT     = colors.HexColor("#0f172a")   # slate-900 (body)
C_SURFACE  = colors.HexColor("#f8fafc")   # slate-50  (alt row)
C_BORDER   = colors.HexColor("#e2e8f0")   # slate-200
WHITE      = colors.white
BLACK      = colors.black


# ══════════════════════════════════════════════════════════════════════════════
# 1. Data helpers
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_daily_aggregates(user_id: int, n_days: int) -> list:
    """Pull per-day signals from DuckDB with full graceful fallback."""
    try:
        from database import analytics
    except ImportError:
        logger.warning("database not importable — using empty aggregates")
        return []

    result = []
    uid = str(user_id)

    for offset in range(n_days - 1, -1, -1):
        dt   = (datetime.now(timezone.utc) - timedelta(days=offset)).date()
        dstr = dt.strftime("%Y-%m-%d")

        # Journal
        try:
            j = analytics.execute(
                "SELECT AVG(sentiment), COUNT(*), MAX(content) "
                "FROM journals WHERE user_id=? AND CAST(date AS DATE)=?",
                [uid, dstr],
            ).fetchone()
            sentiment     = float(j[0]) if j and j[0] is not None else None
            journal_count = int(j[1])   if j and j[1] else 0
            raw_snippet   = str(j[2]) if j and j[2] else None
            snippet       = (raw_snippet[:90] + "...") if raw_snippet and len(raw_snippet) > 90 else raw_snippet
        except Exception:
            sentiment = None; journal_count = 0; snippet = None

        # Stress / emotion
        try:
            e = analytics.execute(
                "SELECT AVG(stress_score), MAX(emotion) "
                "FROM emotion_sessions WHERE user_id=? AND CAST(session_date AS DATE)=?",
                [uid, dstr],
            ).fetchone()
            stress  = float(e[0]) if e and e[0] is not None else None
            emotion = str(e[1])   if e and e[1] else None
        except Exception:
            stress = None; emotion = None

        # Medication adherence
        try:
            m = analytics.execute(
                "SELECT AVG(CASE WHEN taken THEN 1.0 ELSE 0.0 END) "
                "FROM medication_logs WHERE user_id=? AND log_date=?",
                [uid, dstr],
            ).fetchone()
            adherence = float(m[0]) if m and m[0] is not None else None
        except Exception:
            adherence = None

        # Composite risk (0-100)
        risk = None
        if sentiment is not None and stress is not None:
            raw = (
                (1 - (sentiment + 1) / 2) * 40 +
                stress * 40 +
                (1 - (adherence or 1.0)) * 20
            )
            risk = max(0, min(100, int(raw)))

        result.append({
            "date":          dstr,
            "sentiment":     sentiment,
            "stress":        stress,
            "adherence":     adherence,
            "risk":          risk,
            "emotion":       emotion,
            "journal_count": journal_count,
            "snippet":       snippet,
        })

    return result


async def _get_mindcast(user_id: int) -> dict:
    """Fetch live MindCast forecast. Returns {} on any failure."""
    try:
        from routers.mindcast import _fetch_user_signals, get_engine, _forecast_to_dict
        signals  = await _fetch_user_signals(user_id, n_days=7)
        engine   = get_engine()
        forecast = engine.forecast(signals)
        return _forecast_to_dict(forecast)
    except Exception as exc:
        logger.warning(f"MindCast skipped for report (user={user_id}): {exc}")
        return {}


def _summarise(days: list) -> dict:
    sents  = [d["sentiment"] for d in days if d["sentiment"] is not None]
    stress = [d["stress"]    for d in days if d["stress"]    is not None]
    adhs   = [d["adherence"] for d in days if d["adherence"] is not None]
    risks  = [d["risk"]      for d in days if d["risk"]      is not None]
    emots  = [d["emotion"]   for d in days if d["emotion"]]

    def avg(lst):
        return round(sum(lst) / len(lst), 3) if lst else None

    return {
        "avg_sentiment":  avg(sents),
        "avg_stress":     avg(stress),
        "avg_adherence":  avg(adhs),
        "avg_risk":       avg(risks),
        "peak_stress":    round(max(stress), 2) if stress else None,
        "best_sentiment": round(max(sents),  2) if sents  else None,
        "top_emotion":    max(set(emots), key=emots.count) if emots else "Unknown",
        "journal_days":   sum(1 for d in days if d["journal_count"] > 0),
        "total_days":     len(days),
    }


def _pct(v: Optional[float], fallback: str = "--") -> str:
    return f"{round(v * 100)}%" if v is not None else fallback


def _fmt_sentiment(s: Optional[float]) -> str:
    if s is None:  return "--"
    if s >  0.4:   return f"{s:+.2f}  (Positive)"
    if s >  0.1:   return f"{s:+.2f}  (Slightly positive)"
    if s > -0.1:   return f"{s:+.2f}  (Neutral)"
    if s > -0.4:   return f"{s:+.2f}  (Slightly low)"
    return          f"{s:+.2f}  (Low)"


def _risk_color(r: Optional[float]) -> colors.Color:
    if r is None: return C_MUTED
    if r > 65:    return C_DANGER
    if r > 40:    return C_WARN
    return C_SUCCESS


# ══════════════════════════════════════════════════════════════════════════════
# 2. AI narrative (Ollama with graceful offline fallback)
# ══════════════════════════════════════════════════════════════════════════════

_WEEKLY_PROMPT = (
    "You are NeoPulse, a compassionate AI wellness companion. "
    "Write a warm, personalised wellness summary for {name} based on the health data below. "
    "Use 4 short paragraphs:\n"
    "1. Overall mood & emotional wellbeing this week\n"
    "2. Stress & resilience patterns -- what is working, what needs attention\n"
    "3. Medication & self-care consistency -- celebrate wins, gently flag gaps\n"
    "4. 2-3 personalised actionable recommendations for next week\n\n"
    "Data ({n} days):\n"
    "- Average mood score: {avg_sentiment} (scale -1 to +1)\n"
    "- Average stress index: {avg_stress_pct}\n"
    "- Medication adherence: {avg_adherence_pct}\n"
    "- Average risk score: {avg_risk}/100\n"
    "- Dominant emotion: {top_emotion}\n"
    "- Journal entries: {journal_days}/{total_days} days\n"
    "- MindCast trend: {trend}\n"
    "- Key risk signals: {top_factors}\n\n"
    "Tone: warm, encouraging, non-clinical. Max 250 words. Do NOT add disclaimers."
)

_DOCTOR_PROMPT = (
    "You are a clinical decision support system. "
    "Write a structured 30-day mental health clinical summary for patient {name}'s healthcare provider. "
    "Use exactly these four section headers on separate lines:\n\n"
    "CLINICAL OVERVIEW\n"
    "RISK ASSESSMENT\n"
    "TREATMENT ADHERENCE\n"
    "RECOMMENDATIONS\n\n"
    "Clinical data ({n} days):\n"
    "- Mean journal sentiment: {avg_sentiment}\n"
    "- Mean stress index: {avg_stress_pct}\n"
    "- Pharmacotherapy adherence: {avg_adherence_pct}\n"
    "- Composite risk score: {avg_risk}/100\n"
    "- Peak stress: {peak_stress_pct}\n"
    "- Best recorded mood: {best_sentiment}\n"
    "- Predominant affect: {top_emotion}\n"
    "- Self-monitoring: {journal_days}/{total_days} days\n"
    "- Algorithmic trend: {trend}\n"
    "- Primary signals: {top_factors}\n\n"
    "Use formal clinical language. Max 300 words. State clearly this is AI support data."
)

_FALLBACK_WEEKLY = (
    "Your NeoPulse data this week shows a meaningful pattern of self-monitoring and "
    "engagement, which is itself a strong indicator of positive mental health awareness.\n\n"
    "Stress management is an ongoing process, and the small consistent actions you have "
    "taken -- journaling, mindful breathing, medication adherence -- compound into "
    "significant change over time. The patterns captured this week provide a solid "
    "baseline to build on.\n\n"
    "Keep focusing on the habits that are working. Even on difficult days, opening the "
    "app and tracking your state is a meaningful act of self-care.\n\n"
    "For the coming week: aim for daily journaling (even just 2-3 sentences), schedule "
    "one breathing session when stress feels elevated, and use the NeoPulse medication "
    "reminder to maintain your adherence streak."
)

_FALLBACK_DOCTOR = (
    "CLINICAL OVERVIEW\n"
    "This report presents AI-aggregated health indicators from patient self-monitoring "
    "over the specified period. Data sources: computer-vision emotion sessions, NLP "
    "journal sentiment analysis, and medication adherence logs.\n\n"
    "RISK ASSESSMENT\n"
    "The composite risk trajectory was computed by the MindCast Temporal Fusion "
    "Transformer incorporating journal sentiment, stress index, medication adherence, "
    "and activity data. Review the metrics table for period-specific values.\n\n"
    "TREATMENT ADHERENCE\n"
    "Medication adherence data is derived from patient-logged events. Gaps in logging "
    "may not represent missed doses -- clinical verification is recommended.\n\n"
    "RECOMMENDATIONS\n"
    "1. Review stress index peaks against clinical events or life stressors.\n"
    "2. Compare algorithmic adherence data with patient-reported compliance.\n"
    "3. Consider journal sentiment trend as supplementary evidence of therapeutic progress.\n"
    "4. All values should be interpreted alongside clinical assessment and patient history."
)


async def _ai_narrative(prompt_tpl: str, ctx: dict, fallback: str) -> str:
    """Run prompt through Ollama. Returns fallback string if Ollama is offline."""
    try:
        from ollama_client import chat, resolve_model, is_ollama_running
        if not await is_ollama_running():
            logger.info("Ollama offline -- report uses rule-based fallback narrative")
            return fallback

        model  = await resolve_model(force_fast=True)
        prompt = prompt_tpl.format(**ctx)
        system = (
            "You are NeoPulse AI, a health analytics assistant. "
            "Generate clear, accurate, empathetic health report content. "
            "Never diagnose. Recommend professional consultation where appropriate."
        )
        result = await chat(
            messages=[{"role": "user", "content": prompt}],
            system=system,
            model=model,
            temperature=0.65,
            max_tokens=650,
        )
        text = (result.get("content") or "").strip()
        return text if len(text) > 80 else fallback
    except Exception as exc:
        logger.warning(f"AI narrative error: {exc} -- using fallback")
        return fallback


# ══════════════════════════════════════════════════════════════════════════════
# 3. PDF Rendering — standard ReportLab only, no unsupported commands
# ══════════════════════════════════════════════════════════════════════════════

_STYLES_CACHE: dict = {}

def _make_styles() -> dict:
    """All ParagraphStyles using built-in Helvetica (no external font downloads).
    Cached at module level to avoid ReportLab's duplicate-style-name error
    when the endpoint is called more than once per process.
    """
    global _STYLES_CACHE
    if _STYLES_CACHE:
        return _STYLES_CACHE
    _STYLES_CACHE = {
        "title": ParagraphStyle(
            "NP_Title",
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=WHITE,
            spaceAfter=2,
            leading=22,
        ),
        "tagline": ParagraphStyle(
            "NP_Tagline",
            fontName="Helvetica",
            fontSize=9,
            textColor=colors.HexColor("#c7d2fe"),
            spaceAfter=0,
        ),
        "section": ParagraphStyle(
            "NP_Section",
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=C_ACCENT,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "NP_Body",
            fontName="Helvetica",
            fontSize=9.5,
            textColor=C_TEXT,
            leading=14,
            spaceAfter=4,
            alignment=TA_JUSTIFY,
        ),
        "clinical": ParagraphStyle(
            "NP_Clinical",
            fontName="Helvetica",
            fontSize=9,
            textColor=C_TEXT,
            leading=13,
            spaceAfter=4,
        ),
        "meta": ParagraphStyle(
            "NP_Meta",
            fontName="Helvetica",
            fontSize=8,
            textColor=C_MUTED,
            spaceAfter=2,
        ),
        "footer": ParagraphStyle(
            "NP_Footer",
            fontName="Helvetica-Oblique",
            fontSize=7.5,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "ai_tag": ParagraphStyle(
            "NP_AITag",
            fontName="Helvetica-Bold",
            fontSize=8,
            textColor=C_ACCENT2,
            spaceAfter=2,
        ),
        "tbl_hdr": ParagraphStyle(
            "NP_TblHdr",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            textColor=WHITE,
        ),
        "tbl_val": ParagraphStyle(
            "NP_TblVal",
            fontName="Helvetica-Bold",
            fontSize=9.5,
            textColor=C_TEXT,
        ),
        "tbl_lbl": ParagraphStyle(
            "NP_TblLbl",
            fontName="Helvetica",
            fontSize=8,
            textColor=C_MUTED,
        ),
        "fc_ok":   ParagraphStyle("NP_FcOK",   fontName="Helvetica-Bold", fontSize=9, textColor=C_SUCCESS),
        "fc_warn": ParagraphStyle("NP_FcWarn", fontName="Helvetica-Bold", fontSize=9, textColor=C_WARN),
        "fc_high": ParagraphStyle("NP_FcHigh", fontName="Helvetica-Bold", fontSize=9, textColor=C_DANGER),
    }
    return _STYLES_CACHE


def _header_band(title: str, tagline: str, s: dict) -> Table:
    """Dark indigo header band with centred title."""
    t = Table(
        [[Paragraph(title, s["title"]), Paragraph(tagline, s["tagline"])]],
        colWidths=[116 * mm, 54 * mm],
        rowHeights=[18 * mm],
    )
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_HEADER),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("ALIGN",         (1, 0), (1, 0),   "RIGHT"),
    ]))
    return t


def _info_strip(user_name: str, period: str, generated: str, s: dict) -> Table:
    """One-row meta strip with patient / period / generated-at info."""
    data = [[
        Paragraph(f"<b>Patient:</b>  {user_name}", s["meta"]),
        Paragraph(f"<b>Period:</b>  {period}", s["meta"]),
        Paragraph(f"<b>Generated:</b>  {generated}", s["meta"]),
    ]]
    t = Table(data, colWidths=[57 * mm, 57 * mm, 56 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_LIGHT),
        ("BOX",           (0, 0), (-1, -1), 0.5, C_BORDER),
        ("INNERGRID",     (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    return t


def _metrics_table(summary: dict, mc: dict, s: dict) -> Table:
    """Key health metrics -- 2-col label/value grid, alternating row colours."""
    factors = ", ".join((mc.get("top_factors") or [])[:3]) or "--"

    rows = [
        ("MOOD SCORE",       _fmt_sentiment(summary["avg_sentiment"])),
        ("STRESS INDEX",     _pct(summary["avg_stress"])),
        ("MEDICATION ADH.",  _pct(summary["avg_adherence"])),
        ("AVG RISK SCORE",   f"{int(summary['avg_risk'])}/100" if summary["avg_risk"] else "--"),
        ("PEAK STRESS",      _pct(summary["peak_stress"])),
        ("TOP EMOTION",      (summary["top_emotion"] or "--").capitalize()),
        ("JOURNAL DAYS",     f"{summary['journal_days']} / {summary['total_days']}"),
        ("MINDCAST TREND",   (mc.get("trend") or "--").upper()),
        ("KEY SIGNALS",      factors),
    ]

    # Header row + data rows
    data = [
        [Paragraph("METRIC", s["tbl_hdr"]), Paragraph("VALUE", s["tbl_hdr"])]
    ] + [
        [Paragraph(lbl, s["tbl_lbl"]), Paragraph(str(val), s["tbl_val"])]
        for lbl, val in rows
    ]

    # Alternating row backgrounds (done the supported way -- not ROUNDEDCORNERS)
    row_bg_cmds = [("BACKGROUND", (0, 0), (-1, 0), C_ACCENT)]
    for i in range(1, len(data)):
        bg = C_SURFACE if i % 2 == 1 else C_LIGHT
        row_bg_cmds.append(("BACKGROUND", (0, i), (-1, i), bg))

    t = Table(data, colWidths=[52 * mm, 118 * mm])
    t.setStyle(TableStyle([
        ("BOX",           (0, 0), (-1, -1), 0.6, C_BORDER),
        ("INNERGRID",     (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ] + row_bg_cmds))
    return t


def _sparkline(days: list, s: dict) -> Table:
    """Colour-coded daily risk bars. Each column = one day, height = fixed block."""
    window = days[-14:]   # last 14 days
    if not window:
        return Paragraph("No daily data available for sparkline.", s["meta"])

    def bar_bg(r):
        if r is None: return C_BORDER
        if r > 65:    return C_DANGER
        if r > 40:    return C_WARN
        return C_SUCCESS

    col_w    = 170 / max(len(window), 1) * mm
    bar_row  = [" "] * len(window)
    date_row = []
    for d in window:
        date_row.append(Paragraph(
            d["date"][-5:],
            ParagraphStyle(
                "SP_Date",
                fontName="Helvetica",
                fontSize=6,
                textColor=C_MUTED,
                alignment=TA_CENTER,
            ),
        ))

    t = Table(
        [bar_row, date_row],
        colWidths=[col_w] * len(window),
        rowHeights=[10 * mm, 5 * mm],
    )
    bar_bg_cmds = [("BACKGROUND", (i, 0), (i, 0), bar_bg(d["risk"])) for i, d in enumerate(window)]
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 1), (-1, 1), C_LIGHT),
        ("BOX",           (0, 0), (-1, -1), 0.4, C_BORDER),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, C_BORDER),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ] + bar_bg_cmds))
    return t


def _forecast_table(mc: dict, s: dict) -> Optional[Table]:
    """3-day risk forecast mini-table. Returns None if no forecast data."""
    horizon = mc.get("forecast_3d") or mc.get("forecast_horizon") or []
    if not horizon:
        return None

    data = [[
        Paragraph("DAY",        s["tbl_hdr"]),
        Paragraph("RISK SCORE", s["tbl_hdr"]),
        Paragraph("LEVEL",      s["tbl_hdr"]),
    ]]

    for i, risk in enumerate(horizon[:3], 1):
        if risk > 65:
            lp = Paragraph("HIGH",     s["fc_high"])
        elif risk > 40:
            lp = Paragraph("MODERATE", s["fc_warn"])
        else:
            lp = Paragraph("LOW",      s["fc_ok"])
        data.append([
            Paragraph(f"Day +{i}", s["tbl_lbl"]),
            Paragraph(f"{risk}/100",   s["tbl_val"]),
            lp,
        ])

    t = Table(data, colWidths=[22 * mm, 45 * mm, 103 * mm])
    row_bg_cmds = [("BACKGROUND", (0, 0), (-1, 0), C_ACCENT)]
    for i in range(1, len(data)):
        bg = C_SURFACE if i % 2 == 1 else C_LIGHT
        row_bg_cmds.append(("BACKGROUND", (0, i), (-1, i), bg))

    t.setStyle(TableStyle([
        ("BOX",           (0, 0), (-1, -1), 0.6, C_BORDER),
        ("INNERGRID",     (0, 0), (-1, -1), 0.4, C_BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ] + row_bg_cmds))
    return t


def _render_pdf(
    *,
    user_name:   str,
    is_doctor:   bool,
    period_days: int,
    generated:   str,
    summary:     dict,
    mc:          dict,
    narrative:   str,
    days:        list,
) -> bytes:
    """Assemble and return the full PDF as bytes using standard ReportLab only."""
    if not REPORTLAB_OK:
        raise RuntimeError("reportlab not installed -- pip install reportlab>=4.1.0")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )

    s     = _make_styles()
    story = []

    if is_doctor:
        title   = "CLINICAL HEALTH SUMMARY"
        tagline = "Doctor / Therapist Edition"
        period  = f"Last {period_days} days"
    else:
        title   = "WEEKLY WELLNESS REPORT"
        tagline = "Powered by NeoPulse AI"
        period  = f"Last {period_days} days"

    # ── Header band ───────────────────────────────────────────────────────────
    story.append(_header_band(title, tagline, s))
    story.append(Spacer(1, 3 * mm))

    # ── Patient / period / generated info ─────────────────────────────────────
    story.append(_info_strip(user_name, period, generated, s))
    story.append(Spacer(1, 3 * mm))

    # ── AI badge ──────────────────────────────────────────────────────────────
    story.append(Paragraph(
        "  AI-ASSISTED ANALYSIS  --  Narrative generated by NeoPulse Ollama LLM  --  "
        "All data sourced from your NeoPulse self-monitoring sessions",
        s["ai_tag"],
    ))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_ACCENT, spaceAfter=4 * mm))

    # ── Key metrics ───────────────────────────────────────────────────────────
    story.append(Paragraph("KEY HEALTH METRICS", s["section"]))
    story.append(_metrics_table(summary, mc, s))
    story.append(Spacer(1, 4 * mm))

    # ── Risk sparkline ────────────────────────────────────────────────────────
    if days:
        story.append(Paragraph("DAILY RISK TREND -- LAST 14 DAYS", s["section"]))
        story.append(Paragraph(
            "Each bar = composite risk score.  Green <= 40  |  Yellow 41-65  |  Red > 65",
            s["meta"],
        ))
        story.append(Spacer(1, 2 * mm))
        story.append(_sparkline(days, s))
        story.append(Spacer(1, 5 * mm))

    # ── AI narrative ──────────────────────────────────────────────────────────
    section_label = "CLINICAL ASSESSMENT" if is_doctor else "YOUR WELLNESS STORY"
    story.append(Paragraph(section_label, s["section"]))
    story.append(HRFlowable(width="100%", thickness=0.3, color=C_BORDER, spaceAfter=3))

    para_style = s["clinical"] if is_doctor else s["body"]
    for para in (narrative or "").split("\n\n"):
        para = para.strip()
        if para:
            story.append(Paragraph(para.replace("\n", " "), para_style))
            story.append(Spacer(1, 2 * mm))

    story.append(Spacer(1, 3 * mm))

    # ── MindCast forecast ─────────────────────────────────────────────────────
    if mc:
        story.append(Paragraph("MINDCAST 3-DAY FORECAST", s["section"]))
        fc = _forecast_table(mc, s)
        if fc:
            story.append(fc)
            story.append(Spacer(1, 3 * mm))
        rec = mc.get("recommendation")
        if rec:
            story.append(Paragraph(f"<b>Recommendation:</b> {rec}", s["body"]))
        story.append(Spacer(1, 4 * mm))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=3))

    if is_doctor:
        story.append(Paragraph(
            "CLINICAL DISCLAIMER: This report is AI-generated decision support data only -- "
            "NOT a diagnosis. Metrics are derived from patient self-monitoring and ML analysis. "
            "Interpret alongside clinical assessment, patient history, and professional judgement.",
            s["footer"],
        ))
    else:
        story.append(Paragraph(
            "For personal wellness awareness only -- not a medical diagnosis. "
            "Consult a qualified professional for health concerns.  "
            "Crisis support: iCall 9152987821  |  Vandrevala 1860-2662-345  |  AASRA 9820466627  |  Emergency 112",
            s["footer"],
        ))

    story.append(Paragraph(
        f"NeoPulse v2.0.0  |  Quantum-Safe AI Health Platform  |  {generated}",
        s["footer"],
    ))

    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# 4. Public API
# ══════════════════════════════════════════════════════════════════════════════

async def build_weekly_report(user_id: int, user_name: str) -> bytes:
    """7-day Weekly Wellness PDF with AI narrative. Returns raw PDF bytes."""
    n     = 7
    days  = _fetch_daily_aggregates(user_id, n)
    smry  = _summarise(days)
    mc    = await _get_mindcast(user_id)

    ctx = {
        "name":              user_name,
        "n":                 n,
        "avg_sentiment":     _fmt_sentiment(smry["avg_sentiment"]),
        "avg_stress_pct":    _pct(smry["avg_stress"]),
        "avg_adherence_pct": _pct(smry["avg_adherence"]),
        "avg_risk":          int(smry["avg_risk"]) if smry["avg_risk"] else "--",
        "top_emotion":       smry["top_emotion"],
        "journal_days":      smry["journal_days"],
        "total_days":        smry["total_days"],
        "trend":             mc.get("trend", "unknown"),
        "top_factors":       ", ".join((mc.get("top_factors") or [])[:3]) or "insufficient data",
    }
    narrative = await _ai_narrative(_WEEKLY_PROMPT, ctx, _FALLBACK_WEEKLY)

    return _render_pdf(
        user_name=user_name,
        is_doctor=False,
        period_days=n,
        generated=datetime.now().strftime("%d %b %Y, %H:%M"),
        summary=smry,
        mc=mc,
        narrative=narrative,
        days=days,
    )


async def build_doctor_report(user_id: int, user_name: str) -> bytes:
    """30-day Doctor/Therapist clinical PDF with AI narrative. Returns raw PDF bytes."""
    n     = 30
    days  = _fetch_daily_aggregates(user_id, n)
    smry  = _summarise(days)
    mc    = await _get_mindcast(user_id)

    ctx = {
        "name":              user_name,
        "n":                 n,
        "avg_sentiment":     _fmt_sentiment(smry["avg_sentiment"]),
        "avg_stress_pct":    _pct(smry["avg_stress"]),
        "avg_adherence_pct": _pct(smry["avg_adherence"]),
        "avg_risk":          int(smry["avg_risk"]) if smry["avg_risk"] else "--",
        "peak_stress_pct":   _pct(smry["peak_stress"]),
        "best_sentiment":    f"{smry['best_sentiment']:+.2f}" if smry["best_sentiment"] else "--",
        "top_emotion":       smry["top_emotion"],
        "journal_days":      smry["journal_days"],
        "total_days":        smry["total_days"],
        "trend":             mc.get("trend", "unknown"),
        "top_factors":       ", ".join((mc.get("top_factors") or [])[:3]) or "insufficient data",
    }
    narrative = await _ai_narrative(_DOCTOR_PROMPT, ctx, _FALLBACK_DOCTOR)

    return _render_pdf(
        user_name=user_name,
        is_doctor=True,
        period_days=n,
        generated=datetime.now().strftime("%d %b %Y, %H:%M"),
        summary=smry,
        mc=mc,
        narrative=narrative,
        days=days,
    )
