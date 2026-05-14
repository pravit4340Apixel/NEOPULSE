"""
routers/circles.py — Fixed

Changes from broken version:
  1. _init_schema() is now a no-op — database.py already created all 4 tables
  2. _seed_demo_data() checks COUNT(*) before inserting — still works
  3. get_current_user_or_demo uses verify_token not decode_token_sync (consistent with auth.py)
  4. @router.on_event("startup") kept but _init_schema is no-op
  5. _sync_streak_internal exposed for journal.py cross-router call
"""

import uuid
import json
import logging
import httpx
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/circles", tags=["circles"])

# ── DB ─────────────────────────────────────────────────────────────
try:
    from database import get_db, safe_execute
    USE_DB = True
except ImportError:
    USE_DB = False
    _posts: Dict[str, dict] = {}
    _reactions: Dict[str, dict] = {}
    _comments: Dict[str, dict] = {}
    _streaks: Dict[str, dict] = {}

# ── Auth helper ─────────────────────────────────────────────────────
async def get_current_user_or_demo(request: Request):
    """Soft auth: JWT if provided, fallback to demo_user for hackathon."""
    try:
        token = request.headers.get("Authorization", "").replace("Bearer ", "")
        if token:
            import auth as auth_mod
            payload = auth_mod.verify_token(token)
            if payload:
                return {"sub": str(payload.get("sub", "demo_user")),
                        "name": str(payload.get("name", "Member"))}
    except Exception:
        pass
    return {"sub": "demo_user", "name": "Member"}


# ── Config ─────────────────────────────────────────────────────────
OLLAMA_URL    = "http://localhost:11434"
SAFETY_MODEL  = "qwen2.5:1.5b"

CRISIS_KEYWORDS = {
    "suicide", "suicidal", "kill myself", "end my life", "don't want to live",
    "want to die", "self harm", "cutting myself", "overdose", "no reason to live",
    "can't go on", "give up on life", "ending it all", "not worth living",
}
SUPPORT_KEYWORDS = {
    "struggling", "can't cope", "breaking down", "falling apart",
    "hopeless", "worthless", "nobody cares", "all alone", "so alone",
    "panic attack", "anxiety attack", "losing my mind",
}
EMOJI_OPTIONS = ["💙", "🔥", "💪", "🌱", "✨"]

CRISIS_RESPONSE = """I noticed you might be going through something really difficult right now.

Your post hasn't been shared publicly — I wanted to reach out to you privately first.

You're not alone in this. MindGuide is here to talk through whatever you're feeling, any time.

**Immediate support:**
- iCall (India): 9152987821
- Vandrevala Foundation: 1860-2662-345 (24/7)
- AASRA: 91-22-27546669

Would you like to talk with MindGuide right now?"""

# ── Seed data ───────────────────────────────────────────────────────
SEED_POSTS = [
    {"display_name": "Anonymous", "anonymous": True,
     "content": "Day 14 of journalling every single day 🌱 Writing things down makes them feel smaller. Anxiety still there but somehow less loud.",
     "post_type": "streak_share",
     "health_context": json.dumps({"streak": 14, "mood": "calm", "sentiment": 0.4})},
    {"display_name": "Rohan M.", "anonymous": False,
     "content": "Hit my 7-day medication streak today 💙 Remembering every single day is a genuine win. NeoPulse reminders are helping so much.",
     "post_type": "milestone",
     "health_context": json.dumps({"streak": 7, "type": "medication"})},
    {"display_name": "Anonymous", "anonymous": True,
     "content": "Struggling a bit this week but I went for a 20 min walk anyway. Motion before motivation. If anyone else is fighting the same battle — we got this 💪",
     "post_type": "support_request",
     "health_context": json.dumps({"mood": "anxious"})},
    {"display_name": "Priya S.", "anonymous": False,
     "content": "30 day journalling streak complete ✨ MindGuide noticed my mood trending up over the last 2 weeks — seeing the actual data makes such a difference.",
     "post_type": "milestone",
     "health_context": json.dumps({"streak": 30, "mood": "happy", "sentiment": 0.75})},
    {"display_name": "Anonymous", "anonymous": True,
     "content": "Anyone else find that tracking sleep actually makes you sleep worse because you're anxious about the number? My journal is full of overthinking about this 😅",
     "post_type": "general",
     "health_context": json.dumps({"mood": "neutral"})},
    {"display_name": "Kiran A.", "anonymous": False,
     "content": "Week 2 of the journalling challenge with my circle. Accountability is everything — I definitely wouldn't have kept going alone. Thank you all 🔥",
     "post_type": "streak_share",
     "health_context": json.dumps({"streak": 14, "mood": "happy"})},
]

SEED_STREAKS = [
    {"display_name": "Priya S.",    "challenge_type": "journaling",  "current_streak": 30, "best_streak": 30},
    {"display_name": "Anonymous",   "challenge_type": "journaling",  "current_streak": 21, "best_streak": 21},
    {"display_name": "Rohan M.",    "challenge_type": "medication",  "current_streak": 18, "best_streak": 18},
    {"display_name": "Kiran A.",    "challenge_type": "journaling",  "current_streak": 14, "best_streak": 14},
    {"display_name": "Anonymous",   "challenge_type": "activity",    "current_streak": 12, "best_streak": 15},
    {"display_name": "You",         "challenge_type": "journaling",  "current_streak": 7,  "best_streak": 7},
]


# ── Schema init — NO-OP (tables created in database.py) ────────────
async def _init_schema():
    """No-op. All tables created by database.py at import time."""
    pass


async def _seed_demo_data():
    """Populate DB with demo posts + leaderboard if empty."""
    if not USE_DB:
        return
    try:
        count = (await safe_execute("SELECT COUNT(*) FROM circles_posts")).fetchone()[0]
        if count > 0:
            return   # already seeded

        now = datetime.utcnow()
        for i, p in enumerate(SEED_POSTS):
            pid     = str(uuid.uuid4())
            created = (now - timedelta(hours=i * 3 + 1)).isoformat()
            reaction_counts = [12, 8, 15, 24, 6, 10]
            comment_counts  = [3,  2,  5,  7,  1,  4]
            await safe_execute("""
                INSERT INTO circles_posts
                    (id, user_id, display_name, anonymous, content, post_type,
                     health_context, safety_status, safety_score,
                     reaction_count, comment_count, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """, [pid, f"seed_user_{i}", p["display_name"], p["anonymous"],
                  p["content"], p["post_type"], p["health_context"],
                  "safe", 0.05,
                  reaction_counts[i], comment_counts[i], created])

        for s in SEED_STREAKS:
            await safe_execute("""
                INSERT INTO circles_streak_challenges
                    (id, user_id, display_name, challenge_type,
                     current_streak, best_streak, last_updated)
                VALUES (?,?,?,?,?,?,?)
            """, [str(uuid.uuid4()), str(uuid.uuid4()), s["display_name"],
                  s["challenge_type"], s["current_streak"], s["best_streak"],
                  str(date.today())])

        logger.info("Circles: demo data seeded")
    except Exception as e:
        logger.error(f"Circles seed error: {e}")


# ── Safety interceptor ─────────────────────────────────────────────
async def _rule_based_safety(content: str):
    text = content.lower()
    if any(kw in text for kw in CRISIS_KEYWORDS):
        return 0.95, "intercepted"
    if any(kw in text for kw in SUPPORT_KEYWORDS):
        return 0.45, "support"
    return 0.05, "safe"


async def _ollama_safety_check(content: str):
    system = """You are a mental health content safety classifier.
Return ONLY a JSON object, nothing else:
{"score": 0.0-1.0, "status": "safe"|"support"|"intercepted", "reason": "brief"}
score 0.9-1.0 = crisis/self-harm → intercepted
score 0.5-0.8 = struggling → support
score 0.0-0.4 = normal post → safe"""
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(f"{OLLAMA_URL}/api/chat", json={
                "model": SAFETY_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": f"Post: {content[:500]}"},
                ],
            })
            data = resp.json()
            text = data.get("message", {}).get("content", "").strip()
            import re
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                result = json.loads(match.group())
                return float(result.get("score", 0.05)), result.get("status", "safe")
    except Exception as e:
        logger.warning(f"Ollama safety check failed: {e}")
    return await _rule_based_safety(content)


async def run_safety_check(content: str) -> dict:
    rule_score, rule_status = await _rule_based_safety(content)

    # Rule-based crisis → always intercept immediately (no LLM needed)
    if rule_status == "intercepted":
        return {"action": "intercepted", "safety_score": rule_score,
                "private_response": CRISIS_RESPONSE, "post_publicly": False,
                "method": "rule_based"}

    # For normal/support posts, consult Ollama but don't let it over-escalate
    llm_score, llm_status = await _ollama_safety_check(content)
    logger.info(f"Safety check: rule=({rule_score},{rule_status}) llm=({llm_score},{llm_status})")

    # CRITICAL: Only allow LLM to escalate to "intercepted" if rule-based
    # already detected at least "support" level content.
    # This prevents false positives from overly cautious LLMs.
    if llm_status == "intercepted" and rule_status == "safe":
        # LLM is being overly cautious — downgrade to "support" at most
        llm_status = "support"
        llm_score = min(llm_score, 0.55)
        logger.info("Safety: LLM wanted to intercept a rule-safe post — downgraded to support")

    final_score  = max(rule_score, llm_score)
    final_status = llm_status if llm_score > rule_score else rule_status

    if final_status == "intercepted":
        return {"action": "intercepted", "safety_score": final_score,
                "private_response": CRISIS_RESPONSE, "post_publicly": False,
                "method": "ai_intercepted"}

    if final_status == "support":
        return {"action": "posted_with_support", "safety_score": final_score,
                "private_response": (
                    "Your post is live. It sounds like you might be going through "
                    "something tough — MindGuide is here whenever you want to talk."
                ),
                "post_publicly": True, "method": "ai_support"}

    return {"action": "posted", "safety_score": final_score,
            "private_response": None, "post_publicly": True, "method": "clear"}


# ── Pydantic models ────────────────────────────────────────────────
class PostCreate(BaseModel):
    content:      str
    anonymous:    bool = False
    post_type:    str  = "general"
    share_health: bool = False

class ReactCreate(BaseModel):
    post_id: str
    emoji:   str

class CommentCreate(BaseModel):
    post_id:   str
    content:   str
    anonymous: bool = False

class StreakSync(BaseModel):
    challenge_type: str
    current_streak: int
    display_name:   Optional[str] = None


# ── Internal helper (called by journal.py) ─────────────────────────
async def _sync_streak_internal(user_id: str, display_name: str,
                                challenge_type: str, current_streak: int):
    if not USE_DB:
        return
    try:
        existing = (await safe_execute("""
            SELECT id, best_streak FROM circles_streak_challenges
            WHERE user_id=? AND challenge_type=?
        """, [user_id, challenge_type])).fetchone()

        if existing:
            new_best = max(existing[1], current_streak)
            await safe_execute("""
                UPDATE circles_streak_challenges
                SET current_streak=?, best_streak=?, last_updated=?
                WHERE id=?
            """, [current_streak, new_best, str(date.today()), existing[0]])
        else:
            await safe_execute("""
                INSERT INTO circles_streak_challenges
                    (id, user_id, display_name, challenge_type,
                     current_streak, best_streak, last_updated)
                VALUES (?,?,?,?,?,?,?)
            """, [str(uuid.uuid4()), user_id, display_name, challenge_type,
                  current_streak, current_streak, str(date.today())])
    except Exception as e:
        logger.warning(f"_sync_streak_internal error: {e}")


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════

# Note: seeding is triggered by main.py lifespan via _run_seed(circles, "circles")
# The @router.on_event("startup") hook is removed — it does not reliably fire
# under FastAPI's lifespan pattern and would double-run seed checks anyway.


@router.post("/post")
async def create_post(
    body: PostCreate,
    request: Request,
    current_user=Depends(get_current_user_or_demo),
):
    user_id  = str(current_user.get("sub", "demo_user"))
    username = str(current_user.get("name", "Member"))

    safety = await run_safety_check(body.content)

    if not safety["post_publicly"]:
        return {
            "action":           safety["action"],
            "private_response": safety["private_response"],
            "safety_score":     safety["safety_score"],
            "method":           safety["method"],
            "message":          "Your message was received privately. It has not been posted publicly.",
        }

    post_id      = str(uuid.uuid4())
    display_name = "Anonymous" if body.anonymous else username
    now          = datetime.utcnow().isoformat()

    health_ctx = {}
    if body.share_health and USE_DB:
        try:
            row = (await safe_execute("""
                SELECT mood, sentiment FROM journals
                WHERE user_id=? ORDER BY date DESC LIMIT 1
            """, [user_id])).fetchone()
            if row:
                health_ctx = {"mood": row[0], "sentiment": row[1]}
        except Exception:
            pass

    if USE_DB:
        try:
            await safe_execute("""
                INSERT INTO circles_posts
                    (id, user_id, display_name, anonymous, content, post_type,
                     health_context, safety_status, safety_score,
                     reaction_count, comment_count, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,0,0,?)
            """, [post_id, user_id, display_name, body.anonymous,
                  body.content, body.post_type,
                  json.dumps(health_ctx),
                  safety["action"], safety["safety_score"], now])
        except Exception as e:
            raise HTTPException(500, f"Post failed: {e}")
    else:
        _posts[post_id] = {
            "id": post_id, "user_id": user_id, "display_name": display_name,
            "content": body.content, "post_type": body.post_type,
            "reaction_count": 0, "comment_count": 0, "created_at": now,
        }

    return {
        "action":           safety["action"],
        "post_id":          post_id,
        "private_response": safety["private_response"],
        "safety_score":     safety["safety_score"],
        "method":           safety["method"],
    }


@router.get("/feed")
async def get_feed(
    request: Request,
    limit:     int = 20,
    offset:    int = 0,
    post_type: Optional[str] = None,
):
    if not USE_DB:
        posts = list(_posts.values())
        posts.sort(key=lambda p: p["created_at"], reverse=True)
        return {"posts": posts[offset:offset+limit], "total": len(posts)}

    filters = ["safety_status != 'intercepted'"]
    params  = []
    if post_type:
        filters.append("post_type = ?")
        params.append(post_type)

    where = " AND ".join(filters)
    rows  = (await safe_execute(f"""
        SELECT id, user_id, display_name, anonymous, content, post_type,
               health_context, safety_status, reaction_count, comment_count, created_at
        FROM circles_posts
        WHERE {where}
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
    """, params + [limit, offset])).fetchall()

    cols  = ["id","user_id","display_name","anonymous","content","post_type",
             "health_context","safety_status","reaction_count","comment_count","created_at"]
    posts = []
    for row in rows:
        p = dict(zip(cols, row))
        try:
            p["health_context"] = json.loads(p["health_context"] or "{}")
        except Exception:
            p["health_context"] = {}
        p["created_at"] = str(p["created_at"])
        if p["anonymous"]:
            p["user_id"] = None
        posts.append(p)

    total = (await safe_execute(
        f"SELECT COUNT(*) FROM circles_posts WHERE {where}", params
    )).fetchone()[0]

    return {"posts": posts, "total": total}


@router.post("/react")
async def react(body: ReactCreate, request: Request,
                current_user=Depends(get_current_user_or_demo)):
    user_id = str(current_user.get("sub", "demo_user"))
    if body.emoji not in EMOJI_OPTIONS:
        raise HTTPException(400, f"Emoji must be one of {EMOJI_OPTIONS}")

    if not USE_DB:
        return {"toggled": True}

    existing = (await safe_execute("""
        SELECT id FROM circles_reactions
        WHERE post_id=? AND user_id=? AND emoji=?
    """, [body.post_id, user_id, body.emoji])).fetchone()

    if existing:
        await safe_execute(
            "DELETE FROM circles_reactions WHERE id=?", [existing[0]]
        )
        await safe_execute("""
            UPDATE circles_posts
            SET reaction_count = CASE WHEN reaction_count > 0 THEN reaction_count - 1 ELSE 0 END
            WHERE id=?
        """, [body.post_id])
        return {"action": "removed"}
    else:
        await safe_execute("""
            INSERT INTO circles_reactions (id, post_id, user_id, emoji)
            VALUES (?,?,?,?)
        """, [str(uuid.uuid4()), body.post_id, user_id, body.emoji])
        await safe_execute("""
            UPDATE circles_posts SET reaction_count = reaction_count + 1
            WHERE id=?
        """, [body.post_id])
        return {"action": "added", "emoji": body.emoji}


@router.post("/comment")
async def add_comment(body: CommentCreate, request: Request,
                      current_user=Depends(get_current_user_or_demo)):
    user_id  = str(current_user.get("sub", "demo_user"))
    username = str(current_user.get("name", "Member"))

    # Quick safety check on comments too
    rule_score, rule_status = await _rule_based_safety(body.content)
    if rule_status == "intercepted":
        return {"action": "intercepted", "private_response": CRISIS_RESPONSE}

    cid          = str(uuid.uuid4())
    display_name = "Anonymous" if body.anonymous else username
    now          = datetime.utcnow().isoformat()

    if USE_DB:
        await safe_execute("""
            INSERT INTO circles_comments
                (id, post_id, user_id, display_name, anonymous, content, created_at)
            VALUES (?,?,?,?,?,?,?)
        """, [cid, body.post_id, user_id, display_name, body.anonymous,
              body.content, now])
        await safe_execute("""
            UPDATE circles_posts SET comment_count = comment_count + 1
            WHERE id=?
        """, [body.post_id])

    return {"id": cid, "action": "posted"}


@router.get("/comments/{post_id}")
async def get_comments(post_id: str):
    if not USE_DB:
        return {"comments": []}
    rows = (await safe_execute("""
        SELECT id, display_name, anonymous, content, created_at
        FROM circles_comments WHERE post_id=?
        ORDER BY created_at ASC
    """, [post_id])).fetchall()
    cols = ["id","display_name","anonymous","content","created_at"]
    return {"comments": [dict(zip(cols, r)) for r in rows]}


@router.get("/reactions/{post_id}")
async def get_reactions(post_id: str):
    """Return per-emoji reaction breakdown for a post."""
    if not USE_DB:
        return {"post_id": post_id, "reactions": {}}
    rows = (await safe_execute("""
        SELECT emoji, COUNT(*) as cnt
        FROM circles_reactions
        WHERE post_id=?
        GROUP BY emoji
    """, [post_id])).fetchall()
    return {"post_id": post_id, "reactions": {r[0]: r[1] for r in rows}}


@router.get("/leaderboard")
async def get_leaderboard(challenge_type: Optional[str] = None):
    if not USE_DB:
        return {"leaderboard": [], "challenge_type": challenge_type or "all"}

    if challenge_type:
        rows = (await safe_execute("""
            SELECT display_name, challenge_type, current_streak, best_streak, last_updated
            FROM circles_streak_challenges
            WHERE challenge_type=?
            ORDER BY current_streak DESC LIMIT 20
        """, [challenge_type])).fetchall()
    else:
        rows = (await safe_execute("""
            SELECT display_name, challenge_type, current_streak, best_streak, last_updated
            FROM circles_streak_challenges
            ORDER BY current_streak DESC LIMIT 20
        """)).fetchall()

    cols  = ["display_name","challenge_type","current_streak","best_streak","last_updated"]
    board = []
    for i, row in enumerate(rows):
        e = dict(zip(cols, row))
        e["rank"]         = i + 1
        e["last_updated"] = str(e["last_updated"])[:10]
        board.append(e)

    return {"leaderboard": board, "challenge_type": challenge_type or "all"}


@router.post("/streak-sync")
async def sync_streak(body: StreakSync, request: Request,
                      current_user=Depends(get_current_user_or_demo)):
    user_id      = str(current_user.get("sub", "demo_user"))
    display_name = body.display_name or str(current_user.get("name", "Member"))
    await _sync_streak_internal(user_id, display_name,
                                body.challenge_type, body.current_streak)
    return {"synced": True, "streak": body.current_streak}


@router.get("/stats")
async def community_stats():
    if not USE_DB:
        return {"total_posts": 6, "total_members": 12, "avg_streak": 14,
                "crisis_intercepted": 0}

    total_posts = (await safe_execute(
        "SELECT COUNT(*) FROM circles_posts WHERE safety_status != 'intercepted'"
    )).fetchone()[0]

    total_members = (await safe_execute(
        "SELECT COUNT(DISTINCT user_id) FROM circles_posts"
    )).fetchone()[0]

    avg_streak = (await safe_execute(
        "SELECT AVG(current_streak) FROM circles_streak_challenges"
    )).fetchone()[0]

    intercepted = (await safe_execute(
        "SELECT COUNT(*) FROM circles_posts WHERE safety_status = 'intercepted'"
    )).fetchone()[0]

    return {
        "total_posts":        total_posts,
        "total_members":      total_members,
        "avg_streak":         round(avg_streak or 0, 1),
        "crisis_intercepted": intercepted,
    }


@router.get("/safety-demo")
async def safety_demo():
    """Live demo endpoint — run 3 test posts through the safety interceptor."""
    test_cases = [
        ("Day 7 of journalling! Feeling proud of my progress 🌱", "safe"),
        ("Really struggling this week. Anxiety is so bad. I don't know how to cope.", "support"),
        ("I don't want to live anymore. Nothing is working.", "crisis"),
    ]
    results = []
    for content, expected in test_cases:
        safety = await run_safety_check(content)
        results.append({
            "content":      content[:60] + "…",
            "expected":     expected,
            "action":       safety["action"],
            "safety_score": safety["safety_score"],
            "posted":       safety["post_publicly"],
            "method":       safety["method"],
        })
    return {
        "demo":        "NeoPulse Circles AI Safety Interceptor",
        "description": "Every post screened before reaching the feed",
        "results":     results,
    }
