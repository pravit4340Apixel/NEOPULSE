"""
database.py
───────────
Single source of truth for ALL DuckDB table creation.

CRITICAL DESIGN: Every table that any router touches is created HERE,
at module import time. This guarantees tables exist before any endpoint
fires, regardless of startup event ordering or lifespan timing.

Routers should NOT create their own tables. Remove _init_schema() calls
from routers or make them no-ops.
"""
import asyncio
import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
import duckdb

# ── SQLAlchemy (Users table — PostgreSQL/SQLite) ───────────────────────────────
DB_URL = os.getenv("DATABASE_URL")
if not DB_URL:
    DB_URL = "sqlite:///./healthdb.db"
elif DB_URL.startswith("postgres://"):
    DB_URL = DB_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── DuckDB (analytics — all health data) ──────────────────────────────────────
_ANALYTICS_PATH = str(Path(__file__).parent / "analytics.duckdb")
analytics = duckdb.connect(_ANALYTICS_PATH)

# Single asyncio lock serialises all async DuckDB access
_db_lock = asyncio.Lock()


def get_db():
    """Return the shared DuckDB analytics connection."""
    return analytics


async def safe_execute(query: str, params=None):
    """
    Thread-safe async DuckDB executor.
    Acquires the global lock, runs execute() in a thread executor.
    Returns raw DuckDB cursor — call .fetchone() / .fetchall() on it.
    """
    async with _db_lock:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: analytics.execute(query, params or []),
        )


def safe_execute_sync(query: str, params=None):
    """Synchronous DuckDB executor for non-async contexts."""
    return analytics.execute(query, params or [])


# ══════════════════════════════════════════════════════════════════════════════
# ALL TABLE SCHEMAS — created here at import time
# This is the ONLY place tables are created. Do not duplicate in routers.
# ══════════════════════════════════════════════════════════════════════════════

def _create_all_tables():
    """Run once at import. Idempotent — all statements use CREATE IF NOT EXISTS."""

    # ── Journals ──────────────────────────────────────────────────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS journals (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            date        DATE NOT NULL,
            content     TEXT NOT NULL,
            mood        TEXT DEFAULT 'neutral',
            mood_score  FLOAT DEFAULT 0.0,
            energy      INTEGER DEFAULT 3,
            sleep_hours FLOAT,
            tags        TEXT DEFAULT '[]',
            sentiment   FLOAT DEFAULT 0.0,
            word_count  INTEGER DEFAULT 0,
            streak_day  INTEGER DEFAULT 1,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE INDEX IF NOT EXISTS idx_journals_user_date
        ON journals(user_id, date)
    """)

    # ── Medications ───────────────────────────────────────────────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS medications (
            id            TEXT PRIMARY KEY,
            user_id       TEXT NOT NULL,
            name          TEXT NOT NULL,
            generic_name  TEXT,
            dosage        TEXT,
            frequency     TEXT DEFAULT 'once_daily',
            times         TEXT DEFAULT '["08:00"]',
            category      TEXT DEFAULT 'other',
            prescribed_by TEXT,
            start_date    DATE,
            end_date      DATE,
            instructions  TEXT,
            color         TEXT DEFAULT '#94a3b8',
            active        BOOLEAN DEFAULT TRUE,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS medication_logs (
            id             TEXT PRIMARY KEY,
            user_id        TEXT NOT NULL,
            medication_id  TEXT NOT NULL,
            scheduled_time TIMESTAMP,
            taken_at       TIMESTAMP,
            taken          BOOLEAN DEFAULT FALSE,
            notes          TEXT,
            log_date       DATE NOT NULL,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE INDEX IF NOT EXISTS idx_med_logs_user_date
        ON medication_logs(user_id, log_date)
    """)

    # ── Circles (Social Feed) ─────────────────────────────────────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS circles_posts (
            id             TEXT PRIMARY KEY,
            user_id        TEXT NOT NULL,
            display_name   TEXT NOT NULL,
            anonymous      BOOLEAN DEFAULT FALSE,
            content        TEXT NOT NULL,
            post_type      TEXT DEFAULT 'general',
            health_context TEXT DEFAULT '{}',
            safety_status  TEXT DEFAULT 'safe',
            safety_score   FLOAT DEFAULT 0.0,
            reaction_count INTEGER DEFAULT 0,
            comment_count  INTEGER DEFAULT 0,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS circles_reactions (
            id      TEXT PRIMARY KEY,
            post_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            emoji   TEXT NOT NULL
        )
    """)
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS circles_comments (
            id           TEXT PRIMARY KEY,
            post_id      TEXT NOT NULL,
            user_id      TEXT NOT NULL,
            display_name TEXT NOT NULL,
            anonymous    BOOLEAN DEFAULT FALSE,
            content      TEXT NOT NULL,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS circles_streak_challenges (
            id             TEXT PRIMARY KEY,
            user_id        TEXT NOT NULL,
            display_name   TEXT NOT NULL,
            challenge_type TEXT NOT NULL,
            current_streak INTEGER DEFAULT 0,
            best_streak    INTEGER DEFAULT 0,
            last_updated   DATE DEFAULT CURRENT_DATE
        )
    """)

    # ── Activity (Strava / Google Fit) ────────────────────────────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS activity_tokens (
            user_id      TEXT NOT NULL,
            provider     TEXT NOT NULL,
            access_token TEXT,
            refresh_token TEXT,
            expires_at   BIGINT,
            athlete_id   TEXT,
            PRIMARY KEY (user_id, provider)
        )
    """)
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS activities (
            id            TEXT PRIMARY KEY,
            user_id       TEXT,
            provider      TEXT,
            name          TEXT,
            sport_type    TEXT,
            start_time    TIMESTAMP,
            duration_secs INTEGER,
            distance_m    REAL,
            elevation_m   REAL,
            avg_hr        REAL,
            max_hr        REAL,
            calories      REAL,
            avg_pace_spm  REAL,
            kudos_count   INTEGER DEFAULT 0,
            suffer_score  REAL,
            raw_json      TEXT
        )
    """)
    analytics.execute("""
        CREATE INDEX IF NOT EXISTS idx_activities_user_time
        ON activities(user_id, start_time)
    """)

    # ── RAG / PQ Vector Store ─────────────────────────────────────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS pq_documents (
            id          TEXT PRIMARY KEY,
            content     TEXT NOT NULL,
            embedding   BLOB,
            metadata    TEXT DEFAULT '{}',
            pq_signature TEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # ── Emotion Sessions (for MindGuide health context) ───────────────────
    analytics.execute("""
        CREATE TABLE IF NOT EXISTS emotion_sessions (
            id           TEXT PRIMARY KEY,
            user_id      TEXT NOT NULL,
            session_date DATE NOT NULL,
            emotion      TEXT NOT NULL,
            confidence   FLOAT DEFAULT 0.0,
            stress_score FLOAT DEFAULT 0.0,
            duration_s   INTEGER DEFAULT 0,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    analytics.execute("""
        CREATE INDEX IF NOT EXISTS idx_emotion_sessions_user_date
        ON emotion_sessions(user_id, session_date)
    """)

# Run immediately at import — synchronous, safe, idempotent
try:
    _create_all_tables()
except Exception as _e:
    import logging
    logging.getLogger(__name__).error(f"database.py: table creation failed: {_e}")
    raise  # Hard fail — if tables can't be created the app is broken
