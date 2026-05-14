"""
routers/mindguide.py
─────────────────────
MindGuide Ollama-powered health advisor endpoints.

Routes:
  POST /mindguide/chat/stream   → SSE streaming (main UI endpoint)
  POST /mindguide/chat          → Non-streaming (tool use, testing)
  GET  /mindguide/status        → Ollama health + model info
  POST /mindguide/quick         → Fast single-turn (qwen2.5:1.5b)

Wire up in main.py:
  from routers.mindguide import router as mindguide_router
  app.include_router(mindguide_router)
"""

import asyncio
from datetime import datetime, timedelta
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ollama_client import (
    build_system_prompt,
    chat,
    detect_crisis,
    is_ollama_running,
    quick_response,
    resolve_model,
    stream_response,
    CRISIS_RESPONSE,
)

# Import your existing auth + DuckDB analytics
try:
    import auth as auth_utils
    from database import safe_execute
    HAS_AUTH = True
except ImportError:
    HAS_AUTH = False

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mindguide", tags=["mindguide"])


# ── Request / Response models ──────────────────────────────────────

class ChatMessage(BaseModel):
    role:    str   # "user" | "assistant"
    content: str

class MindGuideRequest(BaseModel):
    messages:       List[ChatMessage]
    mode:           str = "general_health"   # mental_health | medication | general_health
    health_context: Optional[Dict[str, Any]] = None
    rag_context:    Optional[List[Dict]]     = None   # injected by pqvector_rag
    pq_verified:    bool                     = False
    model:          Optional[str]            = None   # override if needed
    language:       str                      = "english"

class QuickRequest(BaseModel):
    question: str
    mode:     str = "general_health"
    language: str = "english"


# ── Health context loader from DuckDB ─────────────────────────────

async def _load_health_context(user_id: str) -> Dict:
    """
    Pull recent health signals from DuckDB to give Ollama context.
    Uses the global safe_execute to protect DuckDB from concurrency issues.
    """
    if not HAS_AUTH:
        return {}

    ctx = {}
    uid = str(user_id)
    try:
        # 1. Recent dominant emotion (last 3 days)
        em = (await safe_execute("""
            SELECT emotion, AVG(confidence) as conf
            FROM emotion_sessions
            WHERE user_id=? AND session_date >= CURRENT_DATE - INTERVAL '3 days'
            GROUP BY emotion ORDER BY conf DESC LIMIT 1
        """, [uid])).fetchone()
        if em:
            ctx["recent_emotion"] = f"{em[0]} ({round(em[1]*100)}% confidence)"

        # 2. Average stress last 7 days
        st = (await safe_execute("""
            SELECT AVG(stress_score)
            FROM emotion_sessions
            WHERE user_id=? AND session_date >= CURRENT_DATE - INTERVAL '7 days'
        """, [uid])).fetchone()
        if st and st[0] is not None:
            ctx["stress_score"] = round(float(st[0]), 2)

        # 3. Sleep from journals (avg hours)
        sl = (await safe_execute("""
            SELECT AVG(sleep_hours)
            FROM journals
            WHERE user_id=? AND date >= CURRENT_DATE - INTERVAL '7 days'
              AND sleep_hours IS NOT NULL
        """, [uid])).fetchone()
        if sl and sl[0]:
            ctx["avg_sleep"] = round(float(sl[0]), 1)

        # 4. Medication adherence
        med = (await safe_execute("""
            SELECT AVG(CASE WHEN taken THEN 1.0 ELSE 0.0 END)
            FROM medication_logs
            WHERE user_id=? AND log_date >= CURRENT_DATE - INTERVAL '7 days'
        """, [uid])).fetchone()
        if med and med[0] is not None:
            ctx["medication_adherence"] = round(float(med[0]), 2)

        # 5. Last activity — use actual DuckDB activities schema columns
        act = (await safe_execute("""
            SELECT sport_type, duration_secs, CAST(start_time AS DATE)
            FROM activities
            WHERE user_id=? ORDER BY start_time DESC LIMIT 1
        """, [uid])).fetchone()
        if act:
            mins = round((act[1] or 0) / 60)
            ctx["last_activity"] = f"{act[0]}, {mins}min, {act[2]}"

        # 6. Mood trend (7-day sentiment slope)
        mood = (await safe_execute("""
            SELECT sentiment, date FROM journals
            WHERE user_id=? AND date >= CURRENT_DATE - INTERVAL '7 days'
              AND sentiment IS NOT NULL
            ORDER BY date ASC
        """, [uid])).fetchall()
        if len(mood) >= 3:
            scores = [float(r[0]) for r in mood]
            slope  = scores[-1] - scores[0]
            if slope < -0.2:
                ctx["mood_trend"] = f"declining over {len(scores)} days"
            elif slope > 0.2:
                ctx["mood_trend"] = f"improving over {len(scores)} days"
            else:
                ctx["mood_trend"] = "stable"

    except Exception as e:
        logger.warning(f"Health context load failed for {uid}: {e}")

    return ctx


def _build_rag_context_block(rag_docs: List[Dict], pq_verified: bool) -> str:
    """Format PQ-verified RAG chunks for system prompt injection."""
    if not rag_docs:
        return ""

    verified_label = (
        "✓ CRYPTOGRAPHICALLY VERIFIED (CRYSTALS-Dilithium PQ signature)"
        if pq_verified
        else "Retrieved from local knowledge base"
    )

    lines = [f"\n\n## RETRIEVED CONTEXT ({verified_label})\n"]
    for i, doc in enumerate(rag_docs[:5], 1):
        title   = doc.get("title",   doc.get("source", f"Source {i}"))
        content = doc.get("content", doc.get("text",   ""))
        score   = doc.get("score",   doc.get("similarity", ""))
        score_str = f" (relevance: {score:.2f})" if isinstance(score, float) else ""
        lines.append(f"[Source {i}] **{title}**{score_str}\n{content[:600]}\n")

    lines.append(
        "When using information from the above, cite as [Source N]. "
        "Do not fabricate sources not listed above."
    )
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# Whisper transcription helpers
# ═══════════════════════════════════════════════════════════════════

_whisper_model = None   # lazy-loaded on first use


def _ensure_ffmpeg_on_path() -> None:
    """
    Add the project-bundled ffmpeg binary to PATH if ffmpeg is not already
    findable.  Whisper shells out to ffmpeg to decode non-wav audio.
    """
    import shutil, os as _os
    if shutil.which("ffmpeg"):
        return
    # Project root is three levels above this file:
    #   backend/routers/mindguide.py  →  ../../..  →  project root
    _proj_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__)
    )))
    _ffmpeg_bin = _os.path.join(_proj_root, "ffmpeg-master-latest-win64-gpl", "bin")
    if _os.path.isdir(_ffmpeg_bin):
        _os.environ["PATH"] = _ffmpeg_bin + _os.pathsep + _os.environ.get("PATH", "")
        logger.info("Whisper: added bundled ffmpeg to PATH: %s", _ffmpeg_bin)
    else:
        logger.warning(
            "Whisper: ffmpeg not found on PATH and bundled binary not present at %s. "
            "Firefox voice input will not work.",
            _ffmpeg_bin,
        )


def _get_whisper_model():
    """Return a cached openai-whisper 'base' model, loading it on first call."""
    global _whisper_model
    if _whisper_model is None:
        try:
            import whisper as _whisper_lib
            _ensure_ffmpeg_on_path()
            logger.info("Loading Whisper 'base' model (first use)…")
            _whisper_model = _whisper_lib.load_model("base")
            logger.info("Whisper 'base' model ready.")
        except Exception as exc:
            logger.error("Failed to load Whisper model: %s", exc)
            raise
    return _whisper_model


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════

@router.post("/transcribe")
async def transcribe_audio(payload: dict):
    """
    Transcribe base64-encoded audio (webm / ogg / mp4) using local Whisper.

    Shared by:
      • HealthAdvisor chat (useVoiceInput.jsx)
      • Journal voice input (useJournalVoice.jsx)

    Body:   { audio_base64: str, language: str = "auto" }
    Returns: { text: str }

    Notes:
      - Chrome / Edge / Safari use the Web Speech API client-side and never
        hit this endpoint.  The Whisper path is the Firefox fallback only.
      - The Whisper 'base' model is loaded lazily on first request and cached
        for the lifetime of the server process.
      - The bearer token sent by the frontend is accepted but not verified here
        (the endpoint is intentionally lightweight / no-auth).
    """
    import asyncio, base64, os, tempfile

    audio_b64 = payload.get("audio_base64", "")
    language  = (payload.get("language") or "auto").strip()

    if not audio_b64:
        return {"text": ""}

    try:
        audio_bytes = base64.b64decode(audio_b64)
    except Exception:
        logger.warning("Transcribe: invalid base64 payload")
        return {"text": ""}

    tmp_path = None
    try:
        # Write to a temp file — Whisper reads from disk via ffmpeg
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        model = _get_whisper_model()

        # Run blocking Whisper in a thread pool so we don't block the event loop
        loop = asyncio.get_running_loop()
        whisper_kwargs: dict = {}
        if language not in ("auto", ""):
            whisper_kwargs["language"] = language

        result = await loop.run_in_executor(
            None,
            lambda: model.transcribe(tmp_path, **whisper_kwargs),
        )

        text = (result.get("text") or "").strip()
        logger.info("Whisper transcribed %d chars", len(text))
        return {"text": text}

    except Exception as exc:
        logger.error("Transcription error: %s", exc)
        return {"text": ""}

    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

from limiter import limiter

def _rate_limit(limit_str: str):
    """No-op decorator when slowapi/limiter is not available."""
    def decorator(func):
        if limiter:
            return limiter.limit(limit_str)(func)
        return func
    return decorator

@router.post("/chat/stream")
@_rate_limit("20/minute")
async def chat_stream(
    req: MindGuideRequest,
    request: Request,
):
    """
    Main streaming endpoint — SSE token-by-token.

    Frontend usage (React):
        const resp = await fetch('/mindguide/chat/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
            body: JSON.stringify({ messages, mode, health_context })
        });
        const reader = resp.body.getReader();
        // read chunks and append to UI
    """
    # ── Auth (optional — works without if HAS_AUTH=False) ──────────
    user_id = None
    if HAS_AUTH:
        try:
            token = request.headers.get("Authorization", "").replace("Bearer ", "")
            if token:
                user = await auth_utils.decode_token(token)
                if user:
                    user_id = str(user.get("sub", "")) or None
        except Exception:
            pass

    # ── Last message — crisis check ────────────────────────────────
    last_user_msg = next(
        (m.content for m in reversed(req.messages) if m.role == "user"), ""
    )
    if detect_crisis(last_user_msg):
        async def crisis_stream():
            # Must be SSE-formatted: "data: <payload>\n\n"
            # Plain text without this framing causes the browser's EventSource to hang.
            yield f"data: {CRISIS_RESPONSE}\n\n"
        return StreamingResponse(crisis_stream(), media_type="text/event-stream")

    # ── Auto-load health context if not provided ───────────────────
    health_ctx = req.health_context or {}
    if user_id and not health_ctx:
        health_ctx = await _load_health_context(user_id)

    # ── Build RAG context block ────────────────────────────────────
    rag_block = _build_rag_context_block(req.rag_context or [], req.pq_verified)

    # ── System prompt ──────────────────────────────────────────────
    system = build_system_prompt(
        mode=req.mode,
        health_context=health_ctx,
        pq_verified=req.pq_verified,
        language=req.language,
    )
    if rag_block:
        system += rag_block

    # ── Message list ───────────────────────────────────────────────
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # ── Stream ─────────────────────────────────────────────────────
    return StreamingResponse(
        stream_response(
            messages=messages,
            system=system,
            model=req.model,
            temperature=0.7 if req.mode == "mental_health" else 0.4,
            max_tokens=900,
        ),
        media_type="text/event-stream",
        headers={
            "X-Model":      req.model or "auto",
            "X-PQ-Verified": str(req.pq_verified),
            "Cache-Control": "no-cache",
        },
    )


@router.post("/chat")
async def chat_sync(req: MindGuideRequest):
    """Non-streaming chat. For testing, RAG pipelines, batch processing."""

    last_user_msg = next(
        (m.content for m in reversed(req.messages) if m.role == "user"), ""
    )
    if detect_crisis(last_user_msg):
        return {"content": CRISIS_RESPONSE, "crisis_detected": True}

    health_ctx = req.health_context or {}
    rag_block  = _build_rag_context_block(req.rag_context or [], req.pq_verified)

    system   = build_system_prompt(req.mode, health_ctx, req.pq_verified, req.language)
    if rag_block:
        system += rag_block

    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    result = await chat(
        messages=messages,
        system=system,
        model=req.model,
        temperature=0.7 if req.mode == "mental_health" else 0.4,
        max_tokens=900,
    )
    result["crisis_detected"] = False
    return result


@router.post("/quick")
async def quick_chat(req: QuickRequest):
    """Single-turn fast response using qwen2.5:1.5b. No history, no context."""
    if detect_crisis(req.question):
        return {"content": CRISIS_RESPONSE, "crisis_detected": True, "model": "safety"}

    content = await quick_response(req.question, req.mode)
    return {"content": content, "crisis_detected": False}


@router.get("/status")
async def mindguide_status(request: Request):
    """Health check — returns Ollama status + available models + health context."""
    running = await is_ollama_running()
    if not running:
        return {
            "online": False,
            "message": "Ollama not running. Start with: ollama serve",
            "models":  [],
        }

    try:
        model   = await resolve_model()
        fast_m  = await resolve_model(force_fast=True)

        # Load health context for the requesting user (if authenticated)
        health_ctx = {}
        if HAS_AUTH:
            try:
                token = request.headers.get("Authorization", "").replace("Bearer ", "")
                if token:
                    user = await auth_utils.decode_token(token)
                    if user:
                        uid = str(user.get("sub", ""))
                        if uid:
                            health_ctx = await _load_health_context(uid)
            except Exception:
                pass

        return {
            "online":         True,
            "primary_model":  model,
            "fast_model":     fast_m,
            "base_url":       "http://localhost:11434",
            "health_context": health_ctx,
        }
    except Exception as e:
        return {"online": False, "message": str(e)}
