"""
routers/journal.py — Fixed

Changes from broken version:
  1. _init_schema() is now a no-op — database.py already created the table
  2. USE_DUCKDB renamed consistently (was mixed with USE_DB in other routers)
  3. _get_user_id() now correctly reads user from JWT via auth module
  4. @router.on_event("startup") kept but is also a no-op (tables already exist)
  5. tags serialised as JSON string for DuckDB TEXT column (was correct, kept)
"""

import uuid
import json
import logging
from datetime import date, datetime, timedelta
from typing import List, Optional, Dict

from fastapi import APIRouter, HTTPException, Request

from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/journal", tags=["journal"])

# ── DB ─────────────────────────────────────────────────────────────
try:
    from database import safe_execute, get_db
    USE_DUCKDB = True
except ImportError:
    USE_DUCKDB = False
    _memory_store: Dict[str, dict] = {}

# ── Mood scores ────────────────────────────────────────────────────
MOOD_SCORES = {
    "happy":   0.8,
    "calm":    0.4,
    "neutral": 0.0,
    "anxious": -0.4,
    "sad":     -0.7,
    "angry":   -0.8,
}

POSITIVE_WORDS = {
    "good","great","happy","joy","love","wonderful","amazing","grateful",
    "thankful","excited","hope","calm","peace","proud","strong","better",
    "improve","progress","smile","laugh","enjoy","fun","success","win",
}
NEGATIVE_WORDS = {
    "bad","sad","anxious","stress","worried","fear","angry","frustrated",
    "tired","exhausted","lonely","hopeless","fail","struggle","pain",
    "hurt","cry","difficult","hard","worse","terrible","awful","hate",
}

def _simple_sentiment(text: str) -> float:
    words = text.lower().split()
    pos = sum(1 for w in words if w.strip(".,!?") in POSITIVE_WORDS)
    neg = sum(1 for w in words if w.strip(".,!?") in NEGATIVE_WORDS)
    total = pos + neg
    return round((pos - neg) / total, 3) if total else 0.0


# ── Schema init — NO-OP (table already created in database.py) ─────
def _init_schema():
    """No-op. Table created by database.py at import time."""
    pass


# ── Auth helper ────────────────────────────────────────────────────
def _get_user_id(request: Request) -> str:
    try:
        import auth as auth_utils
        token = request.headers.get("Authorization", "").replace("Bearer ", "")
        if token:
            payload = auth_utils.verify_token(token)
            if payload:
                return str(payload.get("sub", "demo_user"))
    except Exception:
        pass
    return "demo_user"


# ── Streak calculator ──────────────────────────────────────────────
async def _calc_streak(user_id: str, entry_date: date) -> int:
    if not USE_DUCKDB:
        return 1
    try:
        rows = (await safe_execute("""
            SELECT DISTINCT date FROM journals
            WHERE user_id = ?
              AND date < ?
            ORDER BY date DESC
            LIMIT 60
        """, [user_id, str(entry_date)])).fetchall()

        streak = 1
        check = entry_date - timedelta(days=1)
        for (d,) in rows:
            d_obj = date.fromisoformat(str(d)[:10])
            if d_obj == check:
                streak += 1
                check -= timedelta(days=1)
            else:
                break
        return streak
    except Exception:
        return 1


# ── Pydantic models ────────────────────────────────────────────────
class JournalCreate(BaseModel):
    content:     str
    mood:        str = "neutral"
    energy:      int = 3
    sleep_hours: Optional[float] = None
    tags:        List[str] = []
    date:        Optional[str] = None

class JournalUpdate(BaseModel):
    content:     Optional[str] = None
    mood:        Optional[str] = None
    energy:      Optional[int] = None
    sleep_hours: Optional[float] = None
    tags:        Optional[List[str]] = None


# ── Startup ────────────────────────────────────────────────────────
@router.on_event("startup")
async def startup():
    _init_schema()   # no-op


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════

@router.post("/entries", response_model=dict)
async def create_entry(body: JournalCreate, request: Request):
    user_id    = _get_user_id(request)
    entry_date = date.fromisoformat(body.date) if body.date else date.today()
    entry_id   = str(uuid.uuid4())

    sentiment  = _simple_sentiment(body.content)
    mood_score = MOOD_SCORES.get(body.mood, 0.0)
    word_count = len(body.content.split())
    streak     = await _calc_streak(user_id, entry_date)
    tags_json  = json.dumps(body.tags)
    now        = datetime.utcnow().isoformat()

    if not USE_DUCKDB:
        _memory_store[entry_id] = {
            "id": entry_id, "user_id": user_id,
            "date": str(entry_date), "content": body.content,
            "mood": body.mood, "mood_score": mood_score,
            "energy": body.energy, "sleep_hours": body.sleep_hours,
            "tags": body.tags, "sentiment": sentiment,
            "word_count": word_count, "streak_day": streak,
            "created_at": now, "updated_at": now,
        }
        return {"id": entry_id, "streak_day": streak, "sentiment": sentiment}

    try:
        existing = (await safe_execute(
            "SELECT id FROM journals WHERE user_id=? AND date=?",
            [user_id, str(entry_date)]
        )).fetchone()

        if existing:
            await safe_execute("""
                UPDATE journals SET
                    content=?, mood=?, mood_score=?, energy=?,
                    sleep_hours=?, tags=?, sentiment=?, word_count=?,
                    streak_day=?, updated_at=?
                WHERE id=?
            """, [body.content, body.mood, mood_score, body.energy,
                  body.sleep_hours, tags_json, sentiment, word_count,
                  streak, now, existing[0]])

            # Sync streak to circles leaderboard
            _safe_sync_streak(user_id, streak)
            return {"id": existing[0], "streak_day": streak,
                    "sentiment": sentiment, "updated": True}

        await safe_execute("""
            INSERT INTO journals
                (id, user_id, date, content, mood, mood_score, energy,
                 sleep_hours, tags, sentiment, word_count, streak_day,
                 created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [entry_id, user_id, str(entry_date), body.content,
              body.mood, mood_score, body.energy, body.sleep_hours,
              tags_json, sentiment, word_count, streak, now, now])

        _safe_sync_streak(user_id, streak)
        return {"id": entry_id, "streak_day": streak,
                "sentiment": sentiment, "word_count": word_count}

    except Exception as e:
        raise HTTPException(500, f"DB error: {e}")


def _safe_sync_streak(user_id: str, streak: int):
    """Fire-and-forget streak sync to circles — never crashes journal save."""
    try:
        import asyncio
        from routers.circles import _sync_streak_internal
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(
                _sync_streak_internal(user_id, "Member", "journaling", streak)
            )
    except Exception:
        pass


@router.get("/entries")
async def list_entries(
    request: Request,
    limit:  int = 20,
    offset: int = 0,
    mood:   Optional[str] = None,
    from_date: Optional[str] = None,
    to_date:   Optional[str] = None,
):
    user_id = _get_user_id(request)
    limit = min(max(1, limit), 100)

    if not USE_DUCKDB:
        entries = [e for e in _memory_store.values() if e["user_id"] == user_id]
        entries.sort(key=lambda e: e["date"], reverse=True)
        return {"entries": entries[offset:offset+limit], "total": len(entries)}

    filters = ["user_id = ?"]
    params  = [user_id]
    if mood:       filters.append("mood = ?");     params.append(mood)
    if from_date:  filters.append("date >= ?");    params.append(from_date)
    if to_date:    filters.append("date <= ?");    params.append(to_date)

    where = " AND ".join(filters)
    rows = (await safe_execute(f"""
        SELECT id, user_id, date, content, mood, mood_score, energy,
               sleep_hours, tags, sentiment, word_count, streak_day,
               created_at, updated_at
        FROM journals WHERE {where}
        ORDER BY date DESC
        LIMIT ? OFFSET ?
    """, params + [limit, offset])).fetchall()

    cols = ["id","user_id","date","content","mood","mood_score","energy",
            "sleep_hours","tags","sentiment","word_count","streak_day",
            "created_at","updated_at"]

    entries = []
    for row in rows:
        e = dict(zip(cols, row))
        try:
            e["tags"] = json.loads(e["tags"]) if e["tags"] else []
        except Exception:
            e["tags"] = []
        e["date"] = str(e["date"])[:10]
        entries.append(e)

    total = (await safe_execute(
        f"SELECT COUNT(*) FROM journals WHERE {where}", params
    )).fetchone()[0]

    return {"entries": entries, "total": total}


@router.get("/entries/{entry_id}")
async def get_entry(entry_id: str, request: Request):
    user_id = _get_user_id(request)
    if not USE_DUCKDB:
        e = _memory_store.get(entry_id)
        if not e or e["user_id"] != user_id:
            raise HTTPException(404, "Entry not found")
        return e

    row = (await safe_execute(
        "SELECT * FROM journals WHERE id=? AND user_id=?",
        [entry_id, user_id]
    )).fetchone()
    if not row:
        raise HTTPException(404, "Entry not found")

    cols = ["id","user_id","date","content","mood","mood_score","energy",
            "sleep_hours","tags","sentiment","word_count","streak_day",
            "created_at","updated_at"]
    e = dict(zip(cols, row))
    try:
        e["tags"] = json.loads(e["tags"]) if e["tags"] else []
    except Exception:
        e["tags"] = []
    e["date"] = str(e["date"])[:10]
    return e


@router.put("/entries/{entry_id}")
async def update_entry(entry_id: str, body: JournalUpdate, request: Request):
    user_id = _get_user_id(request)
    now = datetime.utcnow().isoformat()

    updates, params = [], []
    if body.content is not None:
        updates += ["content=?", "sentiment=?", "word_count=?"]
        params  += [body.content, _simple_sentiment(body.content),
                    len(body.content.split())]
    if body.mood is not None:
        updates += ["mood=?", "mood_score=?"]
        params  += [body.mood, MOOD_SCORES.get(body.mood, 0.0)]
    if body.energy      is not None: updates.append("energy=?");      params.append(body.energy)
    if body.sleep_hours is not None: updates.append("sleep_hours=?"); params.append(body.sleep_hours)
    if body.tags        is not None: updates.append("tags=?");        params.append(json.dumps(body.tags))

    if not updates:
        return {"updated": False}

    updates.append("updated_at=?")
    params.append(now)
    params += [entry_id, user_id]

    if USE_DUCKDB:
        await safe_execute(
            f"UPDATE journals SET {', '.join(updates)} WHERE id=? AND user_id=?",
            params
        )
    return {"updated": True}


@router.delete("/entries/{entry_id}")
async def delete_entry(entry_id: str, request: Request):
    user_id = _get_user_id(request)
    if USE_DUCKDB:
        await safe_execute(
            "DELETE FROM journals WHERE id=? AND user_id=?",
            [entry_id, user_id]
        )
    else:
        _memory_store.pop(entry_id, None)
    return {"deleted": True}


@router.get("/stats")
async def get_stats(request: Request):
    user_id = _get_user_id(request)
    if not USE_DUCKDB:
        return {"streak": 1, "total_entries": len(_memory_store),
                "total_words": 0, "mood_distribution": {}}

    row = (await safe_execute("""
        SELECT
            COUNT(*)           AS total_entries,
            SUM(word_count)    AS total_words,
            AVG(sentiment)     AS avg_sentiment,
            AVG(sleep_hours)   AS avg_sleep,
            MAX(streak_day)    AS max_streak,
            AVG(energy)        AS avg_energy
        FROM journals WHERE user_id=?
    """, [user_id])).fetchone()

    mood_rows = (await safe_execute("""
        SELECT mood, COUNT(*) as cnt
        FROM journals WHERE user_id=?
        GROUP BY mood ORDER BY cnt DESC
    """, [user_id])).fetchall()

    last = (await safe_execute("""
        SELECT streak_day FROM journals
        WHERE user_id=? ORDER BY date DESC LIMIT 1
    """, [user_id])).fetchone()

    return {
        "total_entries":     row[0] or 0,
        "total_words":       row[1] or 0,
        "avg_sentiment":     round(row[2] or 0, 3),
        "avg_sleep_hours":   round(row[3], 1) if row[3] else None,
        "max_streak":        row[4] or 0,
        "current_streak":    last[0] if last else 0,
        "avg_energy":        round(row[5] or 0, 1),
        "mood_distribution": {r[0]: r[1] for r in mood_rows},
    }


@router.get("/heatmap")
async def get_heatmap(request: Request, weeks: int = 52):
    user_id  = _get_user_id(request)
    end_date = date.today()
    start    = end_date - timedelta(weeks=weeks)

    if not USE_DUCKDB:
        return {"weeks": [], "start": str(start), "end": str(end_date)}

    rows = (await safe_execute("""
        SELECT date, sentiment, mood, word_count, energy
        FROM journals
        WHERE user_id=? AND date >= ? AND date <= ?
        ORDER BY date ASC
    """, [user_id, str(start), str(end_date)])).fetchall()

    data = {}
    for (d, sent, mood, wc, energy) in rows:
        data[str(d)[:10]] = {
            "sentiment": round(sent or 0, 3),
            "mood":      mood,
            "word_count": wc or 0,
            "energy":    energy or 3,
            "intensity": min(4, max(0, int((sent or 0) * 2 + 2))),
        }

    return {"data": data, "start": str(start), "end": str(end_date)}


@router.get("/insights")
async def get_insights(request: Request, days: int = 7):
    user_id = _get_user_id(request)
    since   = date.today() - timedelta(days=days)

    if not USE_DUCKDB:
        return {"summary": "No journal data available"}

    rows = (await safe_execute("""
        SELECT date, mood, sentiment, sleep_hours, energy, content, word_count
        FROM journals
        WHERE user_id=? AND date >= ?
        ORDER BY date DESC
    """, [user_id, str(since)])).fetchall()

    if not rows:
        return {"summary": f"No journal entries in the last {days} days",
                "entries_count": 0}

    sentiments = [r[2] or 0 for r in rows]
    sleep_vals = [r[3] for r in rows if r[3]]
    moods      = [r[1] for r in rows]
    dominant   = max(set(moods), key=moods.count)
    slope      = sentiments[0] - sentiments[-1] if len(sentiments) > 1 else 0
    trend      = "improving" if slope > 0.1 else "declining" if slope < -0.1 else "stable"
    avg_sleep  = round(sum(sleep_vals)/len(sleep_vals), 1) if sleep_vals else None

    return {
        "entries_count":         len(rows),
        "avg_sentiment":         round(sum(sentiments)/len(sentiments), 3),
        "dominant_mood":         dominant,
        "mood_trend":            trend,
        "avg_sleep_hours":       avg_sleep,
        "latest_entry_preview":  (rows[0][5][:120] + "…") if rows[0][5] else "",
        "summary": (
            f"{len(rows)} entries over {days} days. "
            f"Dominant mood: {dominant}. Sentiment {trend}."
            + (f" Avg sleep: {avg_sleep}h." if avg_sleep else "")
        )
    }
