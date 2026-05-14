"""
scheduler.py
─────────────
Medication reminder scheduler — reads from DuckDB (analytics.duckdb).

Uses APScheduler BackgroundScheduler, started via main.py lifespan hook.
Each individual reminder is wrapped in try/except so one bad row never
kills the entire scheduled job (fix #15).
"""
import json
import logging
from datetime import datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from database import safe_execute   # DuckDB — single source of truth for medications

logger = logging.getLogger(__name__)


async def check_medications():
    """
    Every minute: check DuckDB medications table for doses scheduled ±1 min
    of the current time and emit reminder logs (extend to push notifications).
    """
    current_time_str = datetime.now().strftime("%H:%M")
    logger.info(f"[Scheduler] Checking medication reminders at {current_time_str}")

    try:
        rows = (await safe_execute("""
            SELECT id, user_id, name, dosage, times
            FROM medications
            WHERE active = TRUE
        """)).fetchall()
    except Exception as e:
        logger.error(f"[Scheduler] Failed to query medications: {e}")
        return

    for row in rows:
        med_id, user_id, name, dosage, times_json = row
        try:
            times = json.loads(times_json or "[]")
            for t in times:
                if t == current_time_str:
                    logger.info(
                        f"[Reminder] user={user_id} | {dosage} of {name} | time={t}"
                    )
                    # TODO: extend — send push notification / SMS via Twilio here
        except Exception as e:
            # Per-medication safety: one bad entry must not cancel others
            logger.error(f"[Scheduler] Error processing med={med_id}: {e}")
            continue


scheduler = AsyncIOScheduler()
scheduler.add_job(check_medications, CronTrigger(minute="*"))


def start_scheduler():
    if not scheduler.running:
        scheduler.start()
        logger.info("[Scheduler] Started — medication reminders active (every minute)")
