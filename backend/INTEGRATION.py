# ════════════════════════════════════════════════════════════════
# EMOTION DETECTION — INTEGRATION GUIDE
# ════════════════════════════════════════════════════════════════

# ── 1. File placement ────────────────────────────────────────────
#
# backend/
# ├── emotion_engine.py        ← core PyTorch model + feature extraction
# ├── routers/
# │   ├── auth.py
# │   ├── journal.py
# │   ├── medications.py
# │   └── emotion.py          ← NEW WebSocket router
# └── main.py                 ← add router below


# ── 2. Update main.py ────────────────────────────────────────────

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from routers import journal, auth, medications, emotion   # ← add emotion
from database import analytics
import scheduler

@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler.start_scheduler()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(journal.router)
app.include_router(medications.router)
app.include_router(emotion.router)       # ← add this line


# ── 3. Install new dependencies ──────────────────────────────────
#
# pip install mediapipe==0.10.9 opencv-python-headless==4.9.0.80
# (torch, torchvision already in requirements.txt)


# ── 4. React usage ───────────────────────────────────────────────
#
# import EmotionDetector from "./EmotionDetector";
#
# <EmotionDetector
#   token={localStorage.getItem("token")}
#   userId={currentUser.id}
#   onEmotionUpdate={(data) => {
#     // Hook this into journal sessions:
#     // - Overlay emotion color bar on journal UI
#     // - Pass stress_score to breathing exercise trigger
#     // - Log to session for MindCast TFT training data
#     console.log("Emotion update:", data.emotion, data.stress_score);
#   }}
# />


# ── 5. Journal integration (journal.py addition) ─────────────────
#
# Add to your /journals/voice endpoint response:
# If the user has an active emotion WebSocket session,
# the emotion at time of recording auto-tags the journal entry.
#
# In models.py, add to Journal:
#   emotion_at_record = Column(String, nullable=True)   # e.g. "stressed"
#   stress_at_record  = Column(Float,  nullable=True)   # e.g. 0.72
#
# Then in journal.py voice endpoint, accept optional emotion param:
#   @router.post("/voice")
#   async def voice_journal(
#       file: UploadFile,
#       emotion_tag: str | None = None,     # passed from frontend
#       stress_tag: float | None = None,
#       ...
#   )


# ── 6. Pretrained weights (optional) ─────────────────────────────
#
# The model runs in "demo mode" with random weights by default.
# For real accuracy, fine-tune on AFFECTNET or RAF-DB datasets:
#
# from emotion_engine import EmotionNet, DEVICE
# import torch
#
# model = EmotionNet()
# # ... training loop on your dataset ...
# torch.save(model.state_dict(), "emotion_model.pt")
# # Place emotion_model.pt in backend root — engine auto-loads it.
#
# Public datasets:
#   - AffectNet: http://mohammadmahoor.com/affectnet/
#   - RAF-DB:    http://www.whdeng.cn/RAF/model1.html
#   - AVEC 2019: https://sites.google.com/view/avec2019


# ── 7. WebSocket test (without frontend) ─────────────────────────
#
# pip install websocket-client
#
# import websocket, json, base64, cv2
#
# token = "your_jwt_token_here"
# ws = websocket.WebSocket()
# ws.connect(f"ws://localhost:8000/emotion/ws/1?token={token}")
#
# cap = cv2.VideoCapture(0)
# while True:
#     ret, frame = cap.read()
#     _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
#     b64 = base64.b64encode(buf).decode()
#     ws.send(json.dumps({"frame": b64}))
#     result = json.loads(ws.recv())
#     print(result.get("emotion"), result.get("stress_score"))
