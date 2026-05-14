"""
CRUD operations for the HealthDB
"""
from sqlalchemy.orm import Session
import models


def get_user_by_email(db: Session, email: str):
    return db.query(models.User).filter(models.User.email == email).first()


def get_user_by_id(db: Session, user_id: int):
    return db.query(models.User).filter(models.User.id == user_id).first()


def get_user_by_phone(db: Session, phone: str):
    return db.query(models.User).filter(models.User.phone == phone).first()


def create_user(
    db: Session,
    email: str,
    hashed_password: str,
    display_name: str = None,
    phone: str = None,
    state: str = None,
    district: str = None,
    language: str = "en",
    role: str = "user",
):
    user = models.User(
        email=email,
        hashed_password=hashed_password,
        display_name=display_name,
        phone=phone,
        state=state,
        district=district,
        language=language,
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def update_user_profile(db: Session, user_id: int, **kwargs):
    user = get_user_by_id(db, user_id)
    if not user:
        return None
    for key, value in kwargs.items():
        if value is not None and hasattr(user, key):
            setattr(user, key, value)
    db.commit()
    db.refresh(user)
    return user


def get_journals(db: Session, user_id: int, skip: int = 0, limit: int = 100):
    return db.query(models.Journal).filter(models.Journal.user_id == user_id).offset(skip).limit(limit).all()
