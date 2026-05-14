"""
models.py
─────────
SQLAlchemy ORM — User authentication only.

Journal and Medication data live in DuckDB (analytics.duckdb) managed by
routers/journal.py and routers/medication.py respectively.
Keeping two separate stores for the same entity caused silent data loss and
scheduler blind-spots; the duplicate Journal and Medication models have been
removed.
"""
from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from database import Base, engine
from datetime import datetime, timezone


class User(Base):
    __tablename__ = "users"
    id              = Column(Integer, primary_key=True, index=True)
    email           = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    # Extended profile fields
    display_name    = Column(String, nullable=True)
    phone           = Column(String, nullable=True, unique=True, index=True)
    state           = Column(String, nullable=True)
    district        = Column(String, nullable=True)
    language        = Column(String, default="en")
    role            = Column(String, default="user")   # "user" | "admin"
    created_at      = Column(DateTime, default=lambda: datetime.now(timezone.utc))


Base.metadata.create_all(bind=engine)
