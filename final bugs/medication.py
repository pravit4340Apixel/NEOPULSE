"""
routers/medication.py — Fixed

Changes:
  1. _init_schema() is now a no-op — database.py already created tables
  2. Import pattern consistent: from database import analytics, safe_execute
  3. _get_user() uses verify_token (consistent with auth.py pattern)
  4. GREATEST() replaced with MAX(0, x) for DuckDB compatibility
"""

import uuid
import json
import logging
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/medication", tags=["medication"])

# ── DB ─────────────────────────────────────────────────────────────
try:
    from database import analytics, safe_execute
    def get_db():
        return analytics
    USE_DB = True
except ImportError:
    USE_DB = False
    _meds: Dict[str, dict] = {}
    _logs: Dict[str, dict] = {}

# ── Interaction rules ───────────────────────────────────────────────
KNOWN_INTERACTIONS = {
    frozenset({"sertraline", "tramadol"}):       (3, "Serotonin syndrome risk — contact prescriber immediately"),
    frozenset({"sertraline", "lithium"}):        (2, "Increased serotonin effect — monitor closely"),
    frozenset({"fluoxetine", "maoi"}):           (3, "Dangerous serotonin syndrome risk — do not combine"),
    frozenset({"warfarin", "aspirin"}):          (2, "Increased bleeding risk — prescriber review needed"),
    frozenset({"warfarin", "ibuprofen"}):        (2, "Increased bleeding risk"),
    frozenset({"metformin", "alcohol"}):         (2, "Lactic acidosis risk — avoid alcohol"),
    frozenset({"alprazolam", "alcohol"}):        (3, "Severe CNS depression — do not combine"),
    frozenset({"clonazepam", "alcohol"}):        (3, "Severe CNS depression — do not combine"),
    frozenset({"lithium", "ibuprofen"}):         (2, "NSAIDs raise lithium levels — monitor"),
    frozenset({"quetiapine", "alcohol"}):        (2, "Enhanced sedation — avoid alcohol"),
    frozenset({"escitalopram", "omeprazole"}):   (1, "Omeprazole may slightly increase escitalopram levels"),
}

SSRI_LIST = {"sertraline", "fluoxetine", "escitalopram", "citalopram",
             "paroxetine", "fluvoxamine"}

CATEGORY_COLORS = {
    "antidepressant":  "#7ecec4",
    "anxiolytic":      "#a78bfa",
    "mood_stabilizer": "#f59e6b",
    "sleep":           "#60a5fa",
    "pain":            "#f87171",
    "other":           "#94a3b8",
}


def _check_interactions(med_names: List[str]) -> List[Dict]:
    alerts = []
    normalized = [n.lower().strip() for n in med_names]
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            a, b = normalized[i], normalized[j]
            pair = frozenset({a, b})
            if pair in KNOWN_INTERACTIONS:
                sev, desc = KNOWN_INTERACTIONS[pair]
                alerts.append({
                    "drug_a": med_names[i], "drug_b": med_names[j],
                    "severity": sev,
                    "severity_label": ["", "minor", "moderate", "major"][sev],
                    "description": desc,
                })
            elif a in SSRI_LIST and b in SSRI_LIST:
                alerts.append({
                    "drug_a": med_names[i], "drug_b": med_names[j],
                    "severity": 3, "severity_label": "major",
                    "description": "Two SSRIs — serotonin syndrome risk, consult prescriber",
                })
    return sorted(alerts, key=lambda x: -x["severity"])


# ── Schema init — NO-OP ─────────────────────────────────────────────
async def _init_schema():
    """No-op. Tables created by database.py at import time."""
    pass


# ── Seed (optional demo data) ───────────────────────────────────────
async def _seed_demo_data(user_id: str = "demo_user"):
    if not USE_DB:
        return
    try:
        count = (await safe_execute(
            "SELECT COUNT(*) FROM medications WHERE user_id=?", [user_id]
        )).fetchone()[0]
        if count > 0:
            return
        # seed one demo medication so UI isn't empty
        await safe_execute("""
            INSERT INTO medications
                (id, user_id, name, generic_name, dosage, frequency, times,
                 category, instructions, color, active, start_date, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,TRUE,?,?)
        """, [str(uuid.uuid4()), user_id, "Sertraline", "sertraline HCl",
              "50mg", "once_daily", '["08:00"]',
              "antidepressant", "Take with food",
              CATEGORY_COLORS["antidepressant"],
              str(date.today()), datetime.utcnow().isoformat()])
        logger.info("Medication: demo data seeded")
    except Exception as e:
        logger.error(f"Medication seed error: {e}")


# ── Auth helper ─────────────────────────────────────────────────────
def _get_user(request: Request) -> str:
    try:
        import auth as auth_utils
        token = request.headers.get("Authorization", "").replace("Bearer ", "")
        if token:
            user = auth_utils.verify_token(token)
            if user:
                return str(user.get("sub", "demo_user"))
    except Exception:
        pass
    return "demo_user"


# ── Pydantic models ─────────────────────────────────────────────────
class MedicationCreate(BaseModel):
    name:          str
    generic_name:  Optional[str] = None
    dosage:        Optional[str] = None
    frequency:     str           = "once_daily"
    times:         List[str]     = ["08:00"]
    category:      str           = "other"
    prescribed_by: Optional[str] = None
    start_date:    Optional[str] = None
    end_date:      Optional[str] = None
    instructions:  Optional[str] = None

class MedicationUpdate(BaseModel):
    name:          Optional[str]       = None
    dosage:        Optional[str]       = None
    frequency:     Optional[str]       = None
    times:         Optional[List[str]] = None
    instructions:  Optional[str]       = None
    active:        Optional[bool]      = None
    end_date:      Optional[str]       = None

class LogCreate(BaseModel):
    medication_id:  str
    taken:          bool
    scheduled_time: Optional[str] = None
    notes:          Optional[str] = None
    log_date:       Optional[str] = None


# ── Startup ─────────────────────────────────────────────────────────
@router.on_event("startup")
async def startup():
    await _init_schema()   # no-op


# ═══════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════

@router.post("/medications")
async def add_medication(body: MedicationCreate, request: Request):
    user_id = _get_user(request)
    mid     = str(uuid.uuid4())
    color   = CATEGORY_COLORS.get(body.category, "#94a3b8")
    now     = datetime.utcnow().isoformat()
    times_j = json.dumps(body.times)

    if USE_DB:
        await safe_execute("""
            INSERT INTO medications
                (id, user_id, name, generic_name, dosage, frequency, times,
                 category, prescribed_by, start_date, end_date, instructions,
                 color, active, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,TRUE,?)
        """, [mid, user_id, body.name, body.generic_name, body.dosage,
              body.frequency, times_j, body.category, body.prescribed_by,
              body.start_date or str(date.today()), body.end_date,
              body.instructions, color, now])
    else:
        _meds[mid] = {"id": mid, "user_id": user_id, "name": body.name,
                      "dosage": body.dosage, "frequency": body.frequency,
                      "times": body.times, "category": body.category,
                      "color": color, "active": True, "created_at": now}
    return {"id": mid, "color": color}


@router.get("/medications")
async def list_medications(request: Request, include_inactive: bool = False):
    user_id = _get_user(request)
    if not USE_DB:
        meds = [m for m in _meds.values()
                if m["user_id"] == user_id and (include_inactive or m.get("active"))]
        return {"medications": meds}

    if include_inactive:
        rows = (await safe_execute(
            "SELECT * FROM medications WHERE user_id=? ORDER BY created_at DESC",
            [user_id]
        )).fetchall()
    else:
        rows = (await safe_execute(
            "SELECT * FROM medications WHERE user_id=? AND active=TRUE ORDER BY created_at DESC",
            [user_id]
        )).fetchall()

    cols = ["id","user_id","name","generic_name","dosage","frequency","times",
            "category","prescribed_by","start_date","end_date","instructions",
            "color","active","created_at"]
    meds = []
    for row in rows:
        m = dict(zip(cols, row))
        try:
            m["times"] = json.loads(m["times"] or "[]")
        except Exception:
            m["times"] = ["08:00"]
        m["start_date"] = str(m["start_date"])[:10] if m["start_date"] else None
        meds.append(m)
    return {"medications": meds}


@router.put("/medications/{med_id}")
async def update_medication(med_id: str, body: MedicationUpdate, request: Request):
    user_id = _get_user(request)
    updates, params = [], []
    if body.name         is not None: updates.append("name=?");         params.append(body.name)
    if body.dosage       is not None: updates.append("dosage=?");       params.append(body.dosage)
    if body.frequency    is not None: updates.append("frequency=?");    params.append(body.frequency)
    if body.times        is not None: updates.append("times=?");        params.append(json.dumps(body.times))
    if body.instructions is not None: updates.append("instructions=?"); params.append(body.instructions)
    if body.active       is not None: updates.append("active=?");       params.append(body.active)
    if body.end_date     is not None: updates.append("end_date=?");     params.append(body.end_date)

    if not updates:
        return {"updated": False}

    params += [med_id, user_id]
    if USE_DB:
        await safe_execute(
            f"UPDATE medications SET {', '.join(updates)} WHERE id=? AND user_id=?",
            params
        )
    return {"updated": True}


@router.delete("/medications/{med_id}")
async def deactivate_medication(med_id: str, request: Request):
    user_id = _get_user(request)
    if USE_DB:
        await safe_execute(
            "UPDATE medications SET active=FALSE WHERE id=? AND user_id=?",
            [med_id, user_id]
        )
    return {"deactivated": True}


@router.post("/log")
async def log_dose(body: LogCreate, request: Request):
    user_id  = _get_user(request)
    log_id   = str(uuid.uuid4())
    log_date = body.log_date or str(date.today())
    now      = datetime.utcnow().isoformat()
    taken_at = now if body.taken else None

    if USE_DB:
        existing = (await safe_execute("""
            SELECT id FROM medication_logs
            WHERE user_id=? AND medication_id=? AND log_date=?
        """, [user_id, body.medication_id, log_date])).fetchone()

        if existing:
            await safe_execute("""
                UPDATE medication_logs SET taken=?, taken_at=?, notes=?
                WHERE id=?
            """, [body.taken, taken_at, body.notes, existing[0]])
            return {"id": existing[0], "updated": True}

        await safe_execute("""
            INSERT INTO medication_logs
                (id, user_id, medication_id, scheduled_time, taken_at,
                 taken, notes, log_date, created_at)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, [log_id, user_id, body.medication_id,
              body.scheduled_time, taken_at,
              body.taken, body.notes, log_date, now])
    else:
        _logs[log_id] = {"id": log_id, "user_id": user_id,
                         "medication_id": body.medication_id,
                         "taken": body.taken, "log_date": log_date}
    return {"id": log_id, "logged": True}


@router.get("/today")
async def todays_schedule(request: Request):
    user_id = _get_user(request)
    today   = str(date.today())

    if not USE_DB:
        return {"schedule": [], "adherence_today": 0}

    meds = (await safe_execute("""
        SELECT id, name, dosage, frequency, times, category, color, instructions
        FROM medications WHERE user_id=? AND active=TRUE
    """, [user_id])).fetchall()

    logs_today = (await safe_execute("""
        SELECT medication_id, taken, taken_at
        FROM medication_logs
        WHERE user_id=? AND log_date=?
    """, [user_id, today])).fetchall()

    log_map = {r[0]: {"taken": r[1], "taken_at": r[2]} for r in logs_today}

    schedule = []
    for row in meds:
        mid, name, dosage, freq, times_j, cat, color, instr = row
        try:
            times = json.loads(times_j or "[]")
        except Exception:
            times = ["08:00"]

        log    = log_map.get(mid)
        status = ("taken"   if log and log["taken"]
                  else "missed"  if log and not log["taken"]
                  else "pending")

        schedule.append({
            "medication_id": mid, "name": name, "dosage": dosage,
            "times": times, "category": cat, "color": color,
            "instructions": instr, "status": status,
            "taken_at": log["taken_at"] if log else None,
        })

    taken = sum(1 for s in schedule if s["status"] == "taken")
    total = len(schedule)
    return {
        "schedule":        schedule,
        "date":            today,
        "taken":           taken,
        "total":           total,
        "adherence_today": round(taken / total * 100) if total else 0,
    }


@router.get("/logs")
async def get_logs(request: Request, days: int = 30):
    user_id = _get_user(request)
    since   = str(date.today() - timedelta(days=days))

    if not USE_DB:
        return {"logs": []}

    rows = (await safe_execute("""
        SELECT ml.id, ml.medication_id, m.name, m.color,
               ml.taken, ml.taken_at, ml.log_date, ml.notes
        FROM medication_logs ml
        JOIN medications m ON ml.medication_id = m.id
        WHERE ml.user_id=? AND ml.log_date >= ?
        ORDER BY ml.log_date DESC
    """, [user_id, since])).fetchall()

    cols = ["id","medication_id","name","color","taken","taken_at","log_date","notes"]
    return {"logs": [dict(zip(cols, r)) for r in rows]}


@router.get("/adherence")
async def get_adherence(request: Request, days: int = 30):
    user_id = _get_user(request)
    since   = str(date.today() - timedelta(days=days))

    if not USE_DB:
        return {"adherence": [], "overall_pct": 0}

    rows = (await safe_execute("""
        SELECT m.id, m.name, m.color, m.category,
               COUNT(ml.id)                              AS total_logs,
               SUM(CASE WHEN ml.taken THEN 1 ELSE 0 END) AS taken_count
        FROM medications m
        LEFT JOIN medication_logs ml
            ON m.id = ml.medication_id AND ml.log_date >= ?
        WHERE m.user_id=? AND m.active=TRUE
        GROUP BY m.id, m.name, m.color, m.category
    """, [since, user_id])).fetchall()

    result = []
    for (mid, name, color, cat, total, taken) in rows:
        pct = round((taken or 0) / total * 100) if total else 0
        result.append({
            "medication_id": mid, "name": name, "color": color,
            "category": cat, "total_logs": total or 0,
            "taken": taken or 0, "adherence_pct": pct,
        })

    overall = round(
        sum(r["adherence_pct"] for r in result) / len(result)
    ) if result else 0

    return {"adherence": result, "overall_pct": overall, "days": days}


@router.get("/interactions")
async def check_interactions(request: Request):
    user_id = _get_user(request)
    if not USE_DB:
        return {"interactions": [], "safe": True}

    rows = (await safe_execute("""
        SELECT name, generic_name FROM medications
        WHERE user_id=? AND active=TRUE
    """, [user_id])).fetchall()

    names  = [r[1] if r[1] else r[0] for r in rows]
    alerts = _check_interactions(names)

    return {
        "interactions":        alerts,
        "safe":                len(alerts) == 0,
        "has_major":           any(a["severity"] == 3 for a in alerts),
        "medications_checked": names,
    }


@router.get("/stats")
async def get_stats(request: Request):
    user_id = _get_user(request)
    if not USE_DB:
        return {"total_active": 0, "adherence_7d": None}

    total = (await safe_execute(
        "SELECT COUNT(*) FROM medications WHERE user_id=? AND active=TRUE",
        [user_id]
    )).fetchone()[0]

    since7 = str(date.today() - timedelta(days=7))
    adh = (await safe_execute("""
        SELECT COUNT(*), SUM(CASE WHEN taken THEN 1 ELSE 0 END)
        FROM medication_logs
        WHERE user_id=? AND log_date >= ?
    """, [user_id, since7])).fetchone()

    adh_pct = round((adh[1] or 0) / adh[0] * 100) if adh[0] else None

    rows = (await safe_execute(
        "SELECT name FROM medications WHERE user_id=? AND active=TRUE",
        [user_id]
    )).fetchall()
    names  = [r[0] for r in rows]
    alerts = _check_interactions(names)

    return {
        "total_active":           total,
        "adherence_7d":           adh_pct,
        "interaction_alerts":     len(alerts),
        "has_major_interaction":  any(a["severity"] == 3 for a in alerts),
    }
