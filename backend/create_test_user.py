from sqlalchemy.orm import Session
from database import SessionLocal, engine
import models, auth, crud

# Ensure tables exist
models.Base.metadata.create_all(bind=engine)

def create_user(email, password):
    db = SessionLocal()
    try:
        db_user = crud.get_user_by_email(db, email=email)
        if db_user:
            print(f"User {email} already exists.")
            return
        
        hashed_password = auth.get_password_hash(password)
        db_user = models.User(email=email, hashed_password=hashed_password)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        print(f"User {email} created successfully.")
    finally:
        db.close()

if __name__ == "__main__":
    create_user("test@example.com", "password123")
