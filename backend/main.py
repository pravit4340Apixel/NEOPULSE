"""
main.py — NeoPulse Backend (Fixed)

Key fixes vs previous version:
  1. database.py now creates ALL tables at import — no router-level schema init needed
  2. lifespan only runs seed data (not schema creation)
  3. TrustedHostMiddleware removed — it was blocking requests from any host
     other than exactly "localhost" or "127.0.0.1" (breaks Swagger UI, Vite proxy, etc.)
  4. limiter is optional — app doesn't crash if slowapi not installed
  5. scheduler start is wrapped in try/except — missing apscheduler won't crash startup
"""

from contextlib import asynccontextmanager
import logging
import inspect

from fastapi import FastAPI, Depends, Query
from fastapi.middleware.cors import CORSMiddleware

# database import runs _create_all_tables() immediately — tables exist before any router loads
from database import analytics, safe_execute

# Routers
from routers import (
    journal,
    auth as router_auth,
    medication,
    emotion,
    rag,
    drugs,
    mindcast,
    activity,
    circles,
)
from routers.mindguide import router as mindguide_router
from routers.reports import router as reports_router
import auth as core_auth
from timeline_endpoint import _build_timeline

# NeoPulse-Shield: 3-Layer Hybrid PQ Cryptography (Dilithium3 + HMAC-SHA3 + UOV)
from neopulse_pqc import pqc_router, get_shield

logger = logging.getLogger(__name__)


async def _run_init(module, name: str):
    """
    Safely call module._init_schema() whether it's sync or async.
    Errors are logged but never crash startup.
    """
    fn = getattr(module, "_init_schema", None)
    if fn is None:
        return
    try:
        if inspect.iscoroutinefunction(fn):
            await fn()
        else:
            fn()
        logger.info(f"[startup] {name}._init_schema() OK")
    except Exception as e:
        logger.error(f"[startup] {name}._init_schema() FAILED: {e}")


async def _run_seed(module, name: str, **kwargs):
    """Safely call module._seed_demo_data() whether sync or async."""
    fn = getattr(module, "_seed_demo_data", None)
    if fn is None:
        return
    try:
        if inspect.iscoroutinefunction(fn):
            await fn(**kwargs)
        else:
            fn(**kwargs)
        logger.info(f"[startup] {name}._seed_demo_data() OK")
    except Exception as e:
        logger.error(f"[startup] {name}._seed_demo_data() FAILED: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tables already created by database.py import.
    # _init_schema calls here are kept for any router-level extra work
    # (they're no-ops if the table already exists).
    # ── NeoPulse-Shield PQ key init ───────────────────────────────────────────
    try:
        shield = get_shield()   # loads or generates Dilithium3 + HMAC-SHA3 + UOV keys
        logger.info(f"[startup] NeoPulse-Shield PQ keys ready — {shield.keys.security_bits}-bit quantum security")
    except Exception as e:
        logger.error(f"[startup] NeoPulse-Shield init FAILED: {e}")

    await _run_init(journal,     "journal")
    await _run_init(medication,  "medication")
    await _run_init(circles,     "circles")

    # Seed demo data
    await _run_seed(medication, "medication")
    await _run_seed(circles,    "circles")

    # Seed activity data (has its own function name, not _seed_demo_data)
    try:
        from routers.activity import _seed_activities
        await _seed_activities()
        logger.info("[startup] activity._seed_activities() OK")
    except Exception as e:
        logger.error(f"[startup] activity._seed_activities() FAILED: {e}")

    # Start medication reminder scheduler
    try:
        import scheduler as sched
        sched.start_scheduler()
        logger.info("[startup] Scheduler started")
    except Exception as e:
        logger.warning(f"[startup] Scheduler not started: {e}")

    yield
    # Shutdown — nothing needed


app = FastAPI(
    title="NeoPulse Health Platform",
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────────────────────────────
# Allow all origins for hackathon/dev. Tighten in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request size limit ─────────────────────────────────────────────────────────
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi import Request
from fastapi.responses import JSONResponse


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_upload_size: int = 5_000_000):
        super().__init__(app)
        self.max_upload_size = max_upload_size

    async def dispatch(self, request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and int(cl) > self.max_upload_size:
            return JSONResponse(status_code=413, content={"detail": "Payload Too Large"})
        return await call_next(request)


app.add_middleware(RequestSizeLimitMiddleware, max_upload_size=5_000_000)

# ── Rate limiter (optional) ────────────────────────────────────────────────────
try:
    from limiter import limiter
    from slowapi import _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
except Exception:
    logger.warning("[startup] slowapi not available — rate limiting disabled")

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(router_auth.router)   # /auth
app.include_router(journal.router)       # /journal
app.include_router(medication.router)    # /medication
app.include_router(emotion.router)       # /emotion  (WebSocket)
app.include_router(rag.router)           # /rag
app.include_router(drugs.router)         # /drugs
app.include_router(mindcast.router)      # /mindcast
app.include_router(activity.router)      # /activity
app.include_router(mindguide_router)     # /mindguide
app.include_router(circles.router)       # /circles
app.include_router(pqc_router)           # /pqc  (NeoPulse-Shield)
app.include_router(reports_router)       # /reports  (AI PDF Reports)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return {"message": "NeoPulse Health Platform API", "version": "2.0.0", "status": "ok"}


@app.get("/health")
async def health_check():
    """Quick DB connectivity check."""
    try:
        count = (await safe_execute("SELECT COUNT(*) FROM journals")).fetchone()[0]
        return {"status": "ok", "journals": count}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.get("/dashboard")
async def get_dashboard(current_user=Depends(core_auth.get_current_user)):
    uid = str(current_user.id)

    try:
        avg_sentiment = (await safe_execute(
            "SELECT AVG(sentiment) FROM journals WHERE user_id = ?", [uid]
        )).fetchone()[0]
    except Exception:
        avg_sentiment = None

    streak = 0
    try:
        rows = (await safe_execute("""
            SELECT DISTINCT date FROM journals
            WHERE user_id = ?
            ORDER BY date DESC LIMIT 60
        """, [uid])).fetchall()
        from datetime import date, timedelta
        check = date.today()
        for (d,) in rows:
            from datetime import date as _date
            d_obj = _date.fromisoformat(str(d)[:10])
            if d_obj == check:
                streak += 1
                check -= timedelta(days=1)
            else:
                break
    except Exception:
        pass

    try:
        med_count = (await safe_execute(
            "SELECT COUNT(*) FROM medications WHERE user_id=? AND active=TRUE", [uid]
        )).fetchone()[0]
    except Exception:
        med_count = 0

    return {
        "avg_sentiment": round(avg_sentiment, 3) if avg_sentiment else None,
        "journal_streak": streak,
        "active_medications": med_count,
    }


@app.get("/dashboard/timeline")
async def get_dashboard_timeline(
    days: int = Query(30, ge=7, le=180),
    current_user=Depends(core_auth.get_current_user),
):
    """Timeline data used by HealthTimeline.jsx."""
    return _build_timeline(int(current_user.id), int(days))
