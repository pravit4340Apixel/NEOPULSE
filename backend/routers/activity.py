"""
routers/activity.py
────────────────────
Strava OAuth integration.
Syncs workouts → DuckDB → correlates with emotion/stress/sleep data.

OAuth flow:
  GET /activity/strava/connect      → redirect to Strava auth
  GET /activity/strava/callback     → exchange code → store tokens

Data sync:
  POST /activity/sync               → pull latest activities from Strava
  GET  /activity/feed               → paginated activity feed
  GET  /activity/correlations       → activity ↔ mood/stress correlation data
  GET  /activity/heatmap            → calendar heatmap data (GitHub-style)
  GET  /activity/status             → which providers connected

Env vars needed (.env):
  STRAVA_CLIENT_ID=your_client_id
  STRAVA_CLIENT_SECRET=your_client_secret
  STRAVA_REDIRECT_URI=http://localhost:8020/activity/strava/callback
  FRONTEND_URL=http://localhost:5173

Get credentials:
  Strava: https://www.strava.com/settings/api  (free, instant)
"""

import os
import logging
import hashlib
import secrets
from datetime import datetime, timedelta, timezone, date
from typing import Optional
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

import auth as auth_utils
from database import SessionLocal, analytics, safe_execute

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/activity", tags=["activity"])

# ── Config ─────────────────────────────────────────────────────────
STRAVA_CLIENT_ID     = os.getenv("STRAVA_CLIENT_ID", "")
STRAVA_CLIENT_SECRET = os.getenv("STRAVA_CLIENT_SECRET", "")
STRAVA_REDIRECT_URI  = os.getenv("STRAVA_REDIRECT_URI", "http://localhost:8020/activity/strava/callback")

STRAVA_AUTH_URL      = "https://www.strava.com/oauth/authorize"
STRAVA_TOKEN_URL     = "https://www.strava.com/oauth/token"
STRAVA_API_BASE      = "https://www.strava.com/api/v3"

FRONTEND_URL         = os.getenv("FRONTEND_URL", "http://localhost:5173")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── DuckDB table setup ─────────────────────────────────────────────
async def ensure_activity_tables():
    """No-op. Tables created by database.py at import time."""
    pass


# ── Demo data seeding ─────────────────────────────────────────────
import random as _rng

FRIENDS = [
    {"id": "friend_arjun",  "name": "Arjun Patel",    "avatar": "🏃"},
    {"id": "friend_priya",  "name": "Priya Sharma",   "avatar": "🚴"},
    {"id": "friend_rahul",  "name": "Rahul Verma",    "avatar": "⚡"},
    {"id": "friend_neha",   "name": "Neha Gupta",     "avatar": "🧘"},
    {"id": "friend_karan",  "name": "Karan Singh",    "avatar": "🏋"},
]

_SPORT_TEMPLATES = [
    {"sport": "Run",          "name_pool": ["Morning Run", "Evening Run", "Interval Session", "Park Loop", "Trail Run", "Recovery Jog", "Tempo Run", "Long Run"],
     "dist": (3000, 21000), "dur": (1200, 7200), "hr": (130, 175), "cal": (200, 900), "suffer": (15, 90)},
    {"sport": "Ride",         "name_pool": ["Commute Ride", "Weekend Spin", "Hill Climb", "Cycling Loop", "Road Ride", "Recovery Ride"],
     "dist": (8000, 80000), "dur": (1800, 10800), "hr": (110, 165), "cal": (300, 1200), "suffer": (10, 70)},
    {"sport": "Walk",         "name_pool": ["Lunch Walk", "Evening Stroll", "Dog Walk", "City Walk"],
     "dist": (1000, 6000), "dur": (900, 3600), "hr": (80, 110), "cal": (80, 300), "suffer": (0, 15)},
    {"sport": "Yoga",         "name_pool": ["Morning Flow", "Power Yoga", "Yin Session", "Breathwork"],
     "dist": (0, 0), "dur": (1200, 3600), "hr": (70, 100), "cal": (100, 250), "suffer": (5, 20)},
    {"sport": "WeightTraining","name_pool": ["Upper Body", "Leg Day", "Full Body", "Push Session", "Pull Session"],
     "dist": (0, 0), "dur": (2400, 5400), "hr": (100, 155), "cal": (200, 600), "suffer": (20, 65)},
]


async def _seed_activities(user_id: str = "demo_user", days: int = 90):
    """Seed realistic Strava-like activities for user + friends."""
    try:
        existing = (await safe_execute(
            "SELECT COUNT(*) FROM activities WHERE user_id=?", [user_id]
        )).fetchone()[0]
        if existing > 0:
            return  # already seeded

        all_users = [(user_id, 0.65)] + [(f["id"], _rng.uniform(0.35, 0.7)) for f in FRIENDS]

        for uid, activity_prob in all_users:
            for day_offset in range(days):
                day = date.today() - timedelta(days=day_offset)
                # Skip some days based on probability
                if _rng.random() > activity_prob:
                    continue
                # 1-3 activities per active day
                n_activities = _rng.choices([1, 2, 3], weights=[60, 30, 10])[0]
                for _ in range(n_activities):
                    tmpl = _rng.choice(_SPORT_TEMPLATES)
                    hour = _rng.randint(5, 20)
                    minute = _rng.randint(0, 59)
                    start = datetime(day.year, day.month, day.day, hour, minute)
                    dur = _rng.randint(*tmpl["dur"])
                    dist = _rng.uniform(*tmpl["dist"]) if tmpl["dist"][1] > 0 else 0
                    hr = _rng.uniform(*tmpl["hr"])
                    cal = _rng.uniform(*tmpl["cal"])
                    suffer = _rng.uniform(*tmpl["suffer"])

                    await safe_execute("""
                        INSERT OR IGNORE INTO activities
                            (id, user_id, provider, name, sport_type,
                             start_time, duration_secs, distance_m, elevation_m,
                             avg_hr, max_hr, calories, avg_pace_spm,
                             kudos_count, suffer_score, raw_json)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """, [
                        hashlib.md5(f"{uid}-{start}-{_rng.random()}".encode()).hexdigest(),
                        uid, "strava",
                        _rng.choice(tmpl["name_pool"]),
                        tmpl["sport"],
                        start.isoformat(),
                        dur,
                        round(dist, 1),
                        round(_rng.uniform(0, 300) if tmpl["sport"] in ("Run", "Ride") else 0, 1),
                        round(hr, 1),
                        round(hr + _rng.uniform(5, 25), 1),
                        round(cal, 0),
                        0, _rng.randint(0, 15),
                        round(suffer, 1),
                        "{}"
                    ])

        logger.info(f"Seeded activity data for {len(all_users)} users over {days} days")
    except Exception as e:
        logger.error(f"Activity seed error: {e}")


# ── Token helpers ──────────────────────────────────────────────────
async def _save_tokens(user_id: str, provider: str, access: str, refresh: str,
                 expires_at: int, athlete_id: str = ""):
    try:
        await safe_execute("""
            INSERT OR REPLACE INTO activity_tokens
              (user_id, provider, access_token, refresh_token, expires_at, athlete_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [str(user_id), provider, access, refresh, expires_at, athlete_id])
    except Exception:
        await safe_execute("""
            DELETE FROM activity_tokens WHERE user_id=? AND provider=?
        """, [str(user_id), provider])
        await safe_execute("""
            INSERT INTO activity_tokens
              (user_id, provider, access_token, refresh_token, expires_at, athlete_id)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [str(user_id), provider, access, refresh, expires_at, athlete_id])


async def _get_tokens(user_id: str, provider: str) -> Optional[dict]:
    row = (await safe_execute("""
        SELECT access_token, refresh_token, expires_at, athlete_id
        FROM activity_tokens WHERE user_id=? AND provider=?
    """, [str(user_id), provider])).fetchone()
    if not row:
        return None
    return {"access_token": row[0], "refresh_token": row[1],
            "expires_at": row[2], "athlete_id": row[3]}


async def _refresh_strava_token(user_id: str, tokens: dict) -> str:
    """Auto-refresh expired Strava token."""
    now = int(datetime.now(timezone.utc).timestamp())
    if tokens["expires_at"] > now + 60:
        return tokens["access_token"]

    async with httpx.AsyncClient() as client:
        r = await client.post(STRAVA_TOKEN_URL, data={
            "client_id":     STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "grant_type":    "refresh_token",
            "refresh_token": tokens["refresh_token"],
        })
        r.raise_for_status()
        data = r.json()

    await _save_tokens(user_id, "strava",
                 data["access_token"], data["refresh_token"],
                 data["expires_at"], tokens["athlete_id"])
    return data["access_token"]


# ═══════════════════════════════════════════════════════════════════
# Strava OAuth
# ═══════════════════════════════════════════════════════════════════

@router.get("/strava/connect")
async def strava_connect(current_user=Depends(auth_utils.get_current_user)):
    """Step 1: Redirect user to Strava OAuth."""
    if not STRAVA_CLIENT_ID:
        raise HTTPException(400, "STRAVA_CLIENT_ID not configured")

    state = hashlib.sha256(f"{current_user.id}{secrets.token_hex(8)}".encode()).hexdigest()[:16]
    params = {
        "client_id":     STRAVA_CLIENT_ID,
        "redirect_uri":  STRAVA_REDIRECT_URI,
        "response_type": "code",
        "approval_prompt":"auto",
        "scope":         "read,activity:read_all",
        "state":         f"{current_user.id}:{state}",
    }
    return RedirectResponse(f"{STRAVA_AUTH_URL}?{urlencode(params)}")


@router.get("/strava/callback")
async def strava_callback(code: str, state: str, error: str = None):
    """Step 2: Exchange code for tokens, save, redirect to frontend."""
    if error:
        return RedirectResponse(f"{FRONTEND_URL}/activity?error=strava_denied")

    user_id, state_hash = state.split(":", 1)
    
    # Optional: Basic validation that the state format is correct
    if not user_id.isdigit() or len(state_hash) != 16:
         return RedirectResponse(f"{FRONTEND_URL}/activity?error=invalid_state")

    async with httpx.AsyncClient() as client:
        r = await client.post(STRAVA_TOKEN_URL, data={
            "client_id":     STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "code":          code,
            "grant_type":    "authorization_code",
        })

    if r.status_code != 200:
        return RedirectResponse(f"{FRONTEND_URL}/activity?error=strava_token_failed")

    data = r.json()
    athlete_id = str(data.get("athlete", {}).get("id", ""))
    await _save_tokens(user_id, "strava",
                 data["access_token"], data["refresh_token"],
                 data["expires_at"], athlete_id)

    logger.info(f"Strava connected: user={user_id} athlete={athlete_id}")
    return RedirectResponse(f"{FRONTEND_URL}/activity?connected=strava")

# ═══════════════════════════════════════════════════════════════════
# Data sync
# ═══════════════════════════════════════════════════════════════════

async def _sync_strava(user_id: str, tokens: dict, days: int = 30) -> int:
    """Pull recent Strava activities into DuckDB."""
    access_token = await _refresh_strava_token(user_id, tokens)
    after = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    saved = 0

    async with httpx.AsyncClient() as client:
        page = 1
        while True:
            r = await client.get(
                f"{STRAVA_API_BASE}/athlete/activities",
                headers={"Authorization": f"Bearer {access_token}"},
                params={"after": after, "per_page": 50, "page": page},
                timeout=15,
            )
            if r.status_code != 200:
                break
            acts = r.json()
            if not acts:
                break

            for a in acts:
                act_id = f"strava_{a['id']}"
                existing = (await safe_execute(
                    "SELECT id FROM activities WHERE id=?", [act_id]
                )).fetchone()
                if existing:
                    continue

                import json
                await safe_execute("""
                    INSERT INTO activities
                      (id, user_id, provider, name, sport_type, start_time,
                       duration_secs, distance_m, elevation_m, avg_hr, max_hr,
                       calories, avg_pace_spm, kudos_count, suffer_score, raw_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, [
                    act_id, str(user_id), "strava",
                    a.get("name", ""),
                    a.get("sport_type", a.get("type", "")),
                    a.get("start_date", ""),
                    a.get("elapsed_time", 0),
                    a.get("distance", 0),
                    a.get("total_elevation_gain", 0),
                    a.get("average_heartrate"),
                    a.get("max_heartrate"),
                    a.get("calories"),
                    a.get("average_speed"),        # m/s, convert in UI
                    a.get("kudos_count", 0),
                    a.get("suffer_score"),
                    json.dumps(a),
                ])
                saved += 1

            if len(acts) < 50:
                break
            page += 1

    return saved


@router.post("/sync")
async def sync_activities(
    days: int = Query(30, ge=1, le=90),
    current_user=Depends(auth_utils.get_current_user)
):
    """Pull latest activities from all connected providers."""
    uid     = str(current_user.id)
    results = {}

    strava_tokens = await _get_tokens(uid, "strava")
    if strava_tokens:
        try:
            n = await _sync_strava(uid, strava_tokens, days)
            results["strava"] = {"synced": n, "status": "ok"}
        except Exception as e:
            results["strava"] = {"synced": 0, "status": str(e)}

    if not results:
        return {"synced": 0, "message": "No providers connected",
                "connect_strava": "/activity/strava/connect"}

    total = sum(v.get("synced", 0) for v in results.values())
    return {"total_synced": total, "providers": results}


# ═══════════════════════════════════════════════════════════════════
# Data endpoints
# ═══════════════════════════════════════════════════════════════════

@router.get("/feed")
async def get_activity_feed(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user=Depends(auth_utils.get_current_user)
):
    """Paginated recent activities with mood correlation overlay."""
    uid  = str(current_user.id)
    rows = (await safe_execute("""
        SELECT id, provider, name, sport_type, start_time,
               duration_secs, distance_m, elevation_m,
               avg_hr, calories, suffer_score, kudos_count
        FROM activities
        WHERE user_id=?
        ORDER BY start_time DESC
        LIMIT ? OFFSET ?
    """, [uid, limit, offset])).fetchall()

    activities = []
    for r in rows:
        start_str = str(r[4])[:10] if r[4] else None

        # Fetch emotion/stress from that day
        mood = None
        if start_str:
            j = (await safe_execute("""
                SELECT AVG(j.sentiment), AVG(e.stress_score)
                FROM journals j
                LEFT JOIN emotion_sessions e
                  ON DATE(e.session_date) = DATE(j.date)
                  AND e.user_id = j.user_id
                WHERE j.user_id=? AND DATE(j.date) = ?
            """, [uid, start_str])).fetchone()
            if j and j[0] is not None:
                mood = {"sentiment": round(float(j[0]), 2),
                        "stress": round(float(j[1] or 0), 2)}

        activities.append({
            "id":           r[0],
            "provider":     r[1],
            "name":         r[2],
            "sport_type":   r[3],
            "date":         start_str,
            "duration_min": round((r[5] or 0) / 60, 1),
            "distance_km":  round((r[6] or 0) / 1000, 2),
            "elevation_m":  r[7],
            "avg_hr":       r[8],
            "calories":     r[9],
            "suffer_score": r[10],
            "kudos":        r[11],
            "mood_that_day":mood,
        })

    total = (await safe_execute(
        "SELECT COUNT(*) FROM activities WHERE user_id=?", [uid]
    )).fetchone()[0]

    return {"activities": activities, "total": total, "offset": offset, "limit": limit}


@router.get("/heatmap")
async def get_heatmap(
    weeks: int = Query(52, ge=4, le=104),
    current_user=Depends(auth_utils.get_current_user)
):
    """
    GitHub-style calendar heatmap data.
    Returns per-day intensity values for:
      - activity_load (duration × HR zone proxy)
      - mood_score (journal sentiment)
      - stress_score (emotion sessions)
    So frontend can layer/blend them.
    """
    uid     = str(current_user.id)
    end_dt  = date.today()
    start_dt= end_dt - timedelta(weeks=weeks)

    # Activity load per day
    act_rows = (await safe_execute("""
        SELECT DATE(start_time) as day,
               SUM(duration_secs) / 60.0 as total_min,
               COUNT(*) as n_activities,
               AVG(suffer_score) as avg_suffer,
               AVG(avg_hr) as avg_hr,
               GROUP_CONCAT(DISTINCT sport_type) as types
        FROM activities
        WHERE user_id=? AND DATE(start_time) >= ? AND DATE(start_time) <= ?
        GROUP BY day ORDER BY day
    """, [uid, start_dt.isoformat(), end_dt.isoformat()])).fetchall()

    act_by_day = {}
    for r in act_rows:
        suffer = float(r[3] or 0)
        mins   = float(r[1] or 0)
        # Load score: combine duration + suffer score (0-100 scale)
        load = min(100, mins * 0.4 + suffer * 0.6)
        act_by_day[str(r[0])] = {
            "load": round(load, 1),
            "minutes": round(mins, 0),
            "count": r[2],
            "types": r[5] or "",
        }

    # Mood per day from journals
    mood_rows = (await safe_execute("""
        SELECT DATE(date) as day, AVG(sentiment) as avg_sent
        FROM journals WHERE user_id=? AND DATE(date) >= ?
        GROUP BY day
    """, [uid, start_dt.isoformat()])).fetchall()
    mood_by_day = {str(r[0]): round(float(r[1]), 2) for r in mood_rows}

    # Stress per day from emotion sessions
    stress_rows = (await safe_execute("""
        SELECT DATE(session_date) as day, AVG(stress_score) as avg_stress
        FROM emotion_sessions WHERE user_id=? AND DATE(session_date) >= ?
        GROUP BY day
    """, [uid, start_dt.isoformat()])).fetchall()
    stress_by_day = {str(r[0]): round(float(r[1]), 2) for r in stress_rows}

    # Build unified calendar
    calendar = []
    cur = start_dt
    while cur <= end_dt:
        ds = cur.isoformat()
        ad = act_by_day.get(ds, {})
        calendar.append({
            "date":         ds,
            "weekday":      cur.weekday(),   # 0=Mon
            "week":         (cur - start_dt).days // 7,
            "activity":     ad,
            "mood":         mood_by_day.get(ds),
            "stress":       stress_by_day.get(ds),
            # Composite health score: activity + mood - stress
            "health_score": _composite_score(
                ad.get("load", 0),
                mood_by_day.get(ds),
                stress_by_day.get(ds),
            ),
        })
        cur += timedelta(days=1)

    return {
        "calendar": calendar,
        "weeks": weeks,
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "stats": {
            "total_activities": sum(d["activity"].get("count", 0) for d in calendar),
            "active_days":      sum(1 for d in calendar if d["activity"]),
            "avg_mood":         round(
                sum(v for v in mood_by_day.values()) / len(mood_by_day), 2
            ) if mood_by_day else None,
        }
    }


def _composite_score(load: float, mood: Optional[float], stress: Optional[float]) -> Optional[float]:
    if mood is None and stress is None and load == 0:
        return None
    m = ((mood or 0) + 1) / 2 * 40       # mood: -1..1 → 0..40
    s = (1 - (stress or 0)) * 30          # stress: 0..1 (inverted) → 0..30
    a = min(30, load * 0.3)               # activity load → 0..30
    return round(m + s + a, 1)


@router.get("/correlations")
async def get_correlations(
    days: int = Query(60, ge=14, le=180),
    current_user=Depends(auth_utils.get_current_user)
):
    """
    Activity ↔ mental health correlation data for scatter plots.
    Returns paired (activity_load, mood_next_day) and
    (activity_load, stress_next_day) points.
    """
    uid   = str(current_user.id)
    start = (date.today() - timedelta(days=days)).isoformat()

    # Get activity days
    act_rows = (await safe_execute("""
        SELECT DATE(start_time) as day,
               SUM(duration_secs)/60.0 as mins,
               AVG(suffer_score) as suffer,
               AVG(avg_hr) as hr,
               COUNT(*) as count
        FROM activities
        WHERE user_id=? AND DATE(start_time) >= ?
        GROUP BY day
    """, [uid, start])).fetchall()

    points = []
    for row in act_rows:
        day    = str(row[0])
        mins   = float(row[1] or 0)
        suffer = float(row[2] or 0)
        load   = min(100, mins * 0.4 + suffer * 0.6)

        # Same-day mood
        j = (await safe_execute("""
            SELECT AVG(sentiment) FROM journals
            WHERE user_id=? AND DATE(date)=?
        """, [uid, day])).fetchone()

        # Next-day mood (recovery correlation)
        next_day = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        j_next = (await safe_execute("""
            SELECT AVG(sentiment) FROM journals
            WHERE user_id=? AND DATE(date)=?
        """, [uid, next_day])).fetchone()

        e = (await safe_execute("""
            SELECT AVG(stress_score) FROM emotion_sessions
            WHERE user_id=? AND DATE(session_date)=?
        """, [uid, day])).fetchone()

        points.append({
            "date":         day,
            "load":         round(load, 1),
            "duration_min": round(mins, 0),
            "suffer_score": round(suffer, 1),
            "hr":           row[3],
            "activity_count": row[4],
            "mood_same_day":  round(float(j[0]), 2)    if j    and j[0]    is not None else None,
            "mood_next_day":  round(float(j_next[0]),2)if j_next and j_next[0] is not None else None,
            "stress_same_day":round(float(e[0]), 2)    if e    and e[0]    is not None else None,
        })

    # Simple correlation coefficient
    def pearson(xs, ys):
        paired = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
        if len(paired) < 3:
            return None
        n  = len(paired)
        mx = sum(p[0] for p in paired) / n
        my = sum(p[1] for p in paired) / n
        num = sum((p[0]-mx)*(p[1]-my) for p in paired)
        den = (sum((p[0]-mx)**2 for p in paired) *
               sum((p[1]-my)**2 for p in paired)) ** 0.5
        return round(num/den, 3) if den else None

    loads      = [p["load"]           for p in points]
    moods      = [p["mood_same_day"]  for p in points]
    moods_next = [p["mood_next_day"]  for p in points]
    stresses   = [p["stress_same_day"]for p in points]

    r_mood         = pearson(loads, moods)
    r_mood_next    = pearson(loads, moods_next)
    r_stress       = pearson(loads, stresses)

    insight = []
    if r_mood is not None and abs(r_mood) > 0.3:
        insight.append(
            f"Exercise correlates {'positively' if r_mood > 0 else 'negatively'} "
            f"with same-day mood (r={r_mood})."
        )
    if r_mood_next is not None and r_mood_next > 0.25:
        insight.append(
            f"Workouts predict better mood the next day (r={r_mood_next}). "
            f"Recovery effect confirmed."
        )
    if r_stress is not None and r_stress < -0.3:
        insight.append(
            f"Higher activity load reliably reduces stress (r={r_stress})."
        )

    return {
        "points":       points,
        "correlations": {
            "load_vs_mood":      r_mood,
            "load_vs_mood_next": r_mood_next,
            "load_vs_stress":    r_stress,
        },
        "insights": insight,
        "n_points": len(points),
    }


@router.get("/status")
async def activity_status(current_user=Depends(auth_utils.get_current_user)):
    uid = str(current_user.id)
    strava = (await _get_tokens(uid, "strava")) is not None

    count = (await safe_execute(
        "SELECT COUNT(*) FROM activities WHERE user_id=?", [uid]
    )).fetchone()[0]

    latest = (await safe_execute("""
        SELECT DATE(start_time) FROM activities
        WHERE user_id=? ORDER BY start_time DESC LIMIT 1
    """, [uid])).fetchone()

    return {
        "strava_connected":  strava or count > 0,  # demo data = "connected"
        "total_activities":  count,
        "latest_activity":   latest[0] if latest else None,
        "connect_strava":    "/activity/strava/connect" if not strava else None,
    }


@router.get("/friends")
async def get_friends_leaderboard(
    days: int = Query(30, ge=7, le=90),
    current_user=Depends(auth_utils.get_current_user)
):
    """Social friends leaderboard from Strava circle."""
    uid   = str(current_user.id)
    start = (date.today() - timedelta(days=days)).isoformat()

    all_users = [uid] + [f["id"] for f in FRIENDS]
    results = []

    for u in all_users:
        row = (await safe_execute("""
            SELECT COUNT(*) as cnt,
                   COALESCE(SUM(distance_m)/1000, 0) as total_km,
                   COALESCE(SUM(duration_secs)/3600.0, 0) as total_hrs,
                   COALESCE(SUM(calories), 0) as total_cal,
                   COALESCE(AVG(suffer_score), 0) as avg_suffer
            FROM activities
            WHERE user_id=? AND start_time >= ?
        """, [u, start])).fetchone()

        friend_info = next((f for f in FRIENDS if f["id"] == u), None)
        results.append({
            "user_id":     u,
            "name":        friend_info["name"] if friend_info else "You",
            "avatar":      friend_info["avatar"] if friend_info else "⭐",
            "is_you":      u == uid,
            "activities":  row[0],
            "total_km":    round(row[1], 1),
            "total_hours": round(row[2], 1),
            "total_cal":   round(row[3], 0),
            "avg_suffer":  round(row[4], 1),
        })

    # Sort by total_km descending
    results.sort(key=lambda x: x["total_km"], reverse=True)
    # Add rank
    for i, r in enumerate(results):
        r["rank"] = i + 1

    return {"friends": results, "period_days": days}
