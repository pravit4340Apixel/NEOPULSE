"""Quick script to verify database schema after fixes."""
from database import analytics

print("=== Tables ===")
for r in analytics.execute("SHOW TABLES").fetchall():
    print(f"  {r[0]}")

print("\n=== activities columns ===")
for c in analytics.execute("PRAGMA table_info('activities')").fetchall():
    print(f"  {c[1]} ({c[2]})")

print("\n=== activity_tokens columns ===")
for c in analytics.execute("PRAGMA table_info('activity_tokens')").fetchall():
    print(f"  {c[1]} ({c[2]})")
