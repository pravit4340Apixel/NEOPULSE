"""
routers/auth.py — Enhanced Auth with rich user profiles
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from pydantic import BaseModel, EmailStr
from typing import Optional

import crud, models, auth
from database import SessionLocal

router = APIRouter(prefix="/auth", tags=["auth"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Pydantic Schemas ─────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: str
    password: str
    display_name: Optional[str] = None
    phone:        Optional[str] = None
    state:        Optional[str] = None
    district:     Optional[str] = None
    language:     Optional[str] = "en"


class LoginRequest(BaseModel):
    username: str   # accepts email or phone
    password: str


class UserOut(BaseModel):
    id:           int
    email:        str
    display_name: Optional[str]
    phone:        Optional[str]
    state:        Optional[str]
    district:     Optional[str]
    language:     str
    role:         str

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int = 1800
    user:         UserOut


# ── Helpers ──────────────────────────────────────────────────────────

def _user_out(user: models.User) -> dict:
    return {
        "id":           user.id,
        "email":        user.email,
        "display_name": user.display_name,
        "phone":        user.phone,
        "state":        user.state,
        "district":     user.district,
        "language":     user.language or "en",
        "role":         user.role or "user",
    }


# ── Register ─────────────────────────────────────────────────────────

@router.post("/register", response_model=TokenResponse, status_code=201)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    """Register a new user with optional profile data."""
    if crud.get_user_by_email(db, req.email):
        raise HTTPException(400, "Email already registered")
    if req.phone and crud.get_user_by_phone(db, req.phone):
        raise HTTPException(400, "Phone number already registered")

    user = crud.create_user(
        db,
        email=req.email,
        hashed_password=auth.get_password_hash(req.password),
        display_name=req.display_name,
        phone=req.phone,
        state=req.state,
        district=req.district,
        language=req.language,
    )

    token = auth.create_access_token({"sub": user.email})
    return TokenResponse(access_token=token, user=UserOut(**_user_out(user)))


# ── Login (form-compatible + JSON) ───────────────────────────────────

@router.post("/login", response_model=TokenResponse)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """OAuth2 form-based login — accepts email or phone as username."""
    identifier = form_data.username.strip().lower()
    user = crud.get_user_by_email(db, identifier) or crud.get_user_by_phone(db, identifier)

    if not user or not auth.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = auth.create_access_token({"sub": user.email})
    return TokenResponse(access_token=token, user=UserOut(**_user_out(user)))


# ── /me ──────────────────────────────────────────────────────────────

@router.get("/me", response_model=UserOut)
def get_me(current_user: models.User = Depends(auth.get_current_user)):
    """Return full profile of the currently authenticated user."""
    return UserOut(**_user_out(current_user))


# ── Update profile ───────────────────────────────────────────────────

@router.patch("/me", response_model=UserOut)
def update_profile(
    updates: dict,
    current_user: models.User = Depends(auth.get_current_user),
    db: Session = Depends(get_db),
):
    """Update editable profile fields."""
    allowed = {"display_name", "phone", "state", "district", "language"}
    safe = {k: v for k, v in updates.items() if k in allowed}
    user = crud.update_user_profile(db, current_user.id, **safe)
    return UserOut(**_user_out(user))
