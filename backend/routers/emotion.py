"""
routers/emotion.py
------------------
WebSocket endpoint for real-time webcam emotion detection.

Flow:
  Client sends base64-encoded JPEG frames over WebSocket
  Server decodes → MediaPipe face mesh → EmotionEngine → JSON result back

Usage:
  ws://localhost:8020/emotion/ws/{user_id}

Message format (client → server):
  { "frame": "<base64 JPEG>" }

Message format (server → client):
  {
    "emotion": "calm",
    "confidence": 0.87,
    "stress_score": 0.12,
    "color": "#4ade80",
    "all_emotions": { "calm": 0.87, "stressed": 0.05, ... },
    "face_detected": true,
    "fps": 28.3,
    "timestamp": 1234567890.123
  }
"""

import asyncio
import base64
import time
import logging
from typing import Dict

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, Query
from fastapi.responses import JSONResponse

# MediaPipe import with graceful fallback
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    mp_face_mesh = mp.solutions.face_mesh
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp_face_mesh = None
    logging.warning("MediaPipe not installed — emotion detection will use mock mode")

from emotion_engine import EmotionEngine, EMOTIONS, EMOTION_COLORS, classify_frame_vit
import auth

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/emotion",
    tags=["emotion"],
)

# ── Per-connection state ────────────────────────────────────────────────────────
# Each WebSocket connection gets its own MediaPipe instance + EmotionEngine
# to avoid state pollution between users

class ConnectionState:
    def __init__(self, user_id: str):
        self.user_id    = user_id
        self.engine     = EmotionEngine()
        self.frame_count = 0
        self.start_time  = time.time()
        self.face_mesh   = (
            mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,   # enables iris landmarks for pupil tracking
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) if MEDIAPIPE_AVAILABLE else None
        )
        self.emotion_timeline: list = []  # stores (timestamp, emotion, stress_score)

    def fps(self) -> float:
        elapsed = time.time() - self.start_time
        return self.frame_count / elapsed if elapsed > 0 else 0.0

    def cleanup(self):
        if self.face_mesh:
            self.face_mesh.close()


# Active connections store
_connections: Dict[str, ConnectionState] = {}


# ── WebSocket Endpoint ──────────────────────────────────────────────────────────
@router.websocket("/ws/{user_id}")
async def emotion_websocket(
    websocket: WebSocket,
    user_id: str,
    token: str = Query(...),   # Pass JWT token as query param: ?token=xxx
):
    """
    Real-time emotion detection WebSocket.
    Expects base64 JPEG frames, returns emotion JSON.
    """
    # Authenticate — JWT "sub" is user email, but frontend sends numeric DB id
    # as the path param.  We validate the token is legit; the path param is used
    # only for connection keying, not for authorisation matching.
    try:
        payload = auth.verify_token(token)
    except Exception:
        payload = None
    if not payload or not payload.get("sub"):
        await websocket.close(code=4001, reason="Invalid token or unauthorized")
        return

    # Reject obviously invalid user_id values (e.g. frontend sent 'undefined'/'null')
    if not user_id or user_id in ("undefined", "null", "0"):
        await websocket.close(code=4001, reason="Invalid user_id")
        return

    # WebSocket rate limit (max 3 concurrent connections per user)
    active = sum(1 for s in _connections.values() if str(s.user_id) == str(user_id))
    if active >= 3:
        await websocket.close(code=4029, reason="Too many active connections")
        return

    await websocket.accept()
    conn_key = f"{user_id}_{id(websocket)}"
    state = ConnectionState(user_id=user_id)
    _connections[conn_key] = state

    logger.info(f"Emotion WS connected: user={user_id}")

    try:
        while True:
            # Receive frame
            try:
                data = await asyncio.wait_for(websocket.receive_json(), timeout=10.0)
            except asyncio.TimeoutError:
                # Send keepalive
                await websocket.send_json({"type": "keepalive"})
                continue

            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if data.get("type") == "reset":
                state.engine.reset()
                state.emotion_timeline.clear()
                await websocket.send_json({"type": "reset_ok"})
                continue

            frame_b64 = data.get("frame")
            if not frame_b64:
                continue

            # Decode base64 → numpy image
            try:
                frame_bytes = base64.b64decode(frame_b64)
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue
            except Exception as e:
                logger.warning(f"Frame decode error: {e}")
                continue

            state.frame_count += 1

            # Process in thread pool to avoid blocking event loop
            # Per-frame try/except so a single bad frame never kills the connection
            try:
                result = await asyncio.get_running_loop().run_in_executor(
                    None, _process_frame, state, frame_bgr
                )
            except Exception as frame_err:
                logger.warning(f"[user={user_id}] Frame {state.frame_count} processing error: {frame_err}")
                await websocket.send_json({
                    "face_detected": False,
                    "error":         "frame_error",
                    "fps":           round(state.fps(), 1),
                    "frame":         state.frame_count,
                    "timestamp":     time.time(),
                })
                continue

            result["fps"]   = round(state.fps(), 1)
            result["frame"] = state.frame_count

            # Log face detection status periodically for debugging
            if state.frame_count % 30 == 0:
                logger.info(
                    f"[user={user_id}] frame={state.frame_count} "
                    f"face={result.get('face_detected')} "
                    f"emotion={result.get('emotion')} "
                    f"warmup={result.get('warmup') or result.get('warming_up')}"
                )

            # Append to timeline only when we have real (non-warmup) emotion data
            is_warmup = result.get("warmup") or result.get("warming_up")
            has_emotion = result.get("face_detected") and result.get("emotion") is not None
            if has_emotion and not is_warmup:
                state.emotion_timeline.append({
                    "t":      result["timestamp"],
                    "e":      result["emotion"],
                    "stress": result["stress_score"] or 0.0,
                })
                # Keep last 300 entries (~10s at 30fps)
                if len(state.emotion_timeline) > 300:
                    state.emotion_timeline.pop(0)

            await websocket.send_json(result)

    except WebSocketDisconnect:
        logger.info(f"Emotion WS disconnected: user={user_id}")
    except Exception as e:
        logger.error(f"Emotion WS error: {e}")
        # Cleanly close the WS so the browser gets onclose (not onerror)
        try:
            await websocket.close(code=1011, reason="Internal server error")
        except Exception:
            pass
    finally:
        # Persist timeline snapshot to DuckDB before cleanup
        if state.emotion_timeline:
            try:
                import uuid as _uuid
                import json as _json
                from datetime import date as _date
                from database import safe_execute as _safe_exec

                # 1. Save full timeline to pq_documents (for history replay)
                snapshot = {
                    "user_id":    user_id,
                    "recorded_at": state.emotion_timeline[-1]["t"],
                    "timeline":   state.emotion_timeline[-100:],
                }
                await _safe_exec("""
                    INSERT INTO pq_documents (id, content, metadata, created_at)
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                """, [
                    str(_uuid.uuid4()),
                    f"emotion_timeline:user={user_id}",
                    _json.dumps(snapshot),
                ])

                # 2. Aggregate dominant emotion → emotion_sessions for MindGuide context
                from collections import Counter
                counts = Counter(e["e"] for e in state.emotion_timeline if e.get("e"))
                if counts:
                    dominant, dominant_count = counts.most_common(1)[0]
                    avg_stress = sum(e.get("stress", 0) for e in state.emotion_timeline) / len(state.emotion_timeline)
                    confidence = dominant_count / len(state.emotion_timeline)
                    await _safe_exec("""
                        INSERT INTO emotion_sessions
                            (id, user_id, session_date, emotion, confidence, stress_score, duration_s)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, [
                        str(_uuid.uuid4()), user_id, str(_date.today()),
                        dominant, round(confidence, 3), round(avg_stress, 3),
                        int(time.time() - state.start_time),
                    ])

                logger.info(f"Emotion timeline persisted for user={user_id} ({len(state.emotion_timeline)} entries)")
            except Exception as _pe:
                logger.warning(f"Timeline persist failed: {_pe}")
        state.cleanup()
        _connections.pop(conn_key, None)


def _process_frame(state: ConnectionState, frame_bgr: np.ndarray) -> dict:
    """
    Runs in thread pool. MediaPipe face detection + ViT-FER / heuristic inference.

    Pipeline priority:
      1. MediaPipe face mesh → confirms face present
      2. ViT-FER (mo-thecreator/vit-Facial-Expression-Recognition) — if loaded
      3. MediaPipe landmark heuristic (EmotionEngine) — graceful fallback
    """
    try:
        return _process_frame_inner(state, frame_bgr)
    except Exception as e:
        logger.warning(f"_process_frame unhandled exception: {e}")
        return {
            "face_detected": False,
            "emotion":       None,
            "stress_score":  0,
            "color":         None,
            "all_emotions":  None,
            "confidence":    0,
            "timestamp":     time.time(),
        }


def _process_frame_inner(state: ConnectionState, frame_bgr: np.ndarray) -> dict:
    """Inner implementation — wrapped by _process_frame for safety."""
    if not MEDIAPIPE_AVAILABLE or state.face_mesh is None:
        return _mock_emotion(state)

    # Convert BGR → RGB for MediaPipe
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results   = state.face_mesh.process(frame_rgb)

    if not results.multi_face_landmarks:
        logger.debug("MediaPipe: no face landmarks detected in frame")
        return {
            "face_detected": False,
            "emotion":       None,
            "stress_score":  0,
            "color":         None,
            "all_emotions":  None,
            "confidence":    0,
            "timestamp":     time.time(),
        }

    # Face detected — try ViT-FER first (richer prediction)
    vit_result = classify_frame_vit(frame_bgr)
    if vit_result is not None:
        return {
            "face_detected": True,
            "model":         "vit-fer",
            **vit_result,
        }

    # Fall back to MediaPipe landmark heuristic
    landmarks    = results.multi_face_landmarks[0].landmark
    heuristic    = state.engine.process_frame(landmarks)

    if heuristic is None:
        return {
            "face_detected": True,
            "warming_up":    True,
            "emotion":       None,
            "stress_score":  0,
            "all_emotions":  None,
            "confidence":    0,
            "timestamp":     time.time(),
        }

    return {
        "face_detected": True,
        "model":         "mediapipe-heuristic",
        **heuristic,
    }


def _mock_emotion(state: ConnectionState) -> dict:
    """
    Mock emotion data for when MediaPipe is not installed (dev/testing).
    Cycles through emotions to simulate real behavior.
    """
    import math
    t = time.time()
    idx = int(t / 3) % len(EMOTIONS)
    emotion = EMOTIONS[idx]
    stress = abs(math.sin(t / 5)) * 0.6

    return {
        "face_detected": True,
        "emotion":       emotion,
        "confidence":    0.75 + abs(math.sin(t)) * 0.2,
        "stress_score":  round(stress, 3),
        "color":         EMOTION_COLORS[emotion],
        "all_emotions":  {e: 1/len(EMOTIONS) for e in EMOTIONS},
        "attention":     [],
        "device":        "mock",
        "timestamp":     t,
        "mock":          True,
    }


# ── REST Endpoints ──────────────────────────────────────────────────────────────
@router.get("/timeline/{user_id}")
async def get_emotion_timeline(
    user_id: str,
    current_user=Depends(auth.get_current_user),
):
    """Returns the emotion timeline for the current live session."""
    for key, state in _connections.items():
        if str(state.user_id) == str(user_id) and str(user_id) == str(current_user.id):
            return {
                "user_id":  user_id,
                "timeline": state.emotion_timeline,
                "count":    len(state.emotion_timeline),
                "source":   "live",
            }
    return {"user_id": user_id, "timeline": [], "count": 0, "source": "live"}


@router.get("/history/{user_id}")
async def get_emotion_history(
    user_id: str,
    limit: int = 5,
    current_user=Depends(auth.get_current_user),
):
    """Returns persisted emotion timeline snapshots from past sessions."""
    import json as _json
    try:
        from database import safe_execute as _safe_exec
        rows = (await _safe_exec("""
            SELECT metadata, created_at FROM pq_documents
            WHERE content LIKE ?
            ORDER BY created_at DESC
            LIMIT ?
        """, [f"emotion_timeline:user={user_id}%", limit])).fetchall()
        sessions = []
        for row in rows:
            try:
                data = _json.loads(row[0])
                sessions.append({
                    "recorded_at": str(row[1]),
                    "timeline":    data.get("timeline", []),
                    "count":       len(data.get("timeline", [])),
                })
            except Exception:
                pass
        return {"user_id": user_id, "sessions": sessions, "source": "history"}
    except Exception as e:
        logger.warning(f"Emotion history fetch failed: {e}")
        return {"user_id": user_id, "sessions": [], "source": "history"}


@router.get("/status")
async def emotion_status():
    """Health check for emotion detection service."""
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass
    from emotion_engine import _VIT_MODEL_ID, _vit_error
    return {
        "mediapipe_available": MEDIAPIPE_AVAILABLE,
        "cuda_available":      cuda_available,
        "active_connections":  len(_connections),
        "emotions":            EMOTIONS,
        "emotion_colors":      EMOTION_COLORS,
        "hf_models": {
            "facial_emotion": {
                "model":     _VIT_MODEL_ID,
                "available": not _vit_error,
                "note":      "ViT-FER trained on FER2013 + MMI + AffectNet (7 emotions)",
                "priority":  "primary — MediaPipe heuristic is fallback",
            }
        },
    }
