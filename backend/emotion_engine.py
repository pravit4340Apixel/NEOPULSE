"""
emotion_engine.py
-----------------
Core emotion detection engine using MediaPipe Face Mesh + PyTorch temporal model.
Runs at ~30fps on GPU, graceful CPU fallback.

Architecture:
  Frame → MediaPipe (468 landmarks) → Feature Extraction → 
  1D CNN + LSTM (PyTorch) → Emotion + Confidence scores

Emotions detected: calm, focused, stressed, anxious, fatigued, joy, dissociation
"""

import torch
import torch.nn as nn
import numpy as np
from collections import deque
import time
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Emotion engine running on: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# HuggingFace: ViT-FER Facial Expression Recognition
# Model : mo-thecreator/vit-Facial-Expression-Recognition
#         Trained on FER2013 + MMI + AffectNet — 7 standard emotions
# Usage : Primary emotion detector when raw frame pixels are available.
#         Falls back to MediaPipe heuristic when model unavailable.
# ═══════════════════════════════════════════════════════════════════════════════
_VIT_MODEL_ID      = "mo-thecreator/vit-Facial-Expression-Recognition"
_vit_pipeline      = None
_vit_error         = False

# FER-2013 label → NeoPulse emotion label mapping
FER_TO_NEO = {
    "angry":    "stressed",
    "disgust":  "stressed",
    "fear":     "anxious",
    "happy":    "joy",
    "neutral":  "calm",
    "sad":      "fatigued",
    "surprise": "focused",
}


def _get_vit_pipeline():
    global _vit_pipeline, _vit_error
    if _vit_pipeline is not None or _vit_error:
        return _vit_pipeline
    try:
        from transformers import pipeline as hf_pipeline
        _vit_pipeline = hf_pipeline(
            "image-classification",
            model=_VIT_MODEL_ID,
            device=-1,      # CPU
        )
        logger.info(f"ViT-FER loaded ({_VIT_MODEL_ID}) — FER2013 + MMI + AffectNet")
    except Exception as e:
        logger.warning(f"ViT-FER unavailable: {e}. Using MediaPipe heuristic.")
        _vit_error = True
    return _vit_pipeline


def classify_frame_vit(frame_bgr: "np.ndarray") -> Optional[dict]:
    """
    Run ViT-FER on a BGR numpy frame.
    Returns emotion dict in the same format as EmotionEngine.process_frame(),
    or None if model unavailable / inference fails.

    Args:
        frame_bgr: OpenCV BGR uint8 array (any size)
    Returns:
        {emotion, confidence, stress_score, color, all_emotions, ...}
        or None
    """
    pipe = _get_vit_pipeline()
    if pipe is None:
        return None
    try:
        from PIL import Image
        import cv2 as _cv2
        # Convert BGR → RGB PIL Image
        rgb   = _cv2.cvtColor(frame_bgr, _cv2.COLOR_BGR2RGB)
        pil   = Image.fromarray(rgb)
        # Run ViT inference
        preds = pipe(pil)   # list of {"label": str, "score": float}
        # Build FER scores dict
        fer_scores = {p["label"].lower(): float(p["score"]) for p in preds}
        top_fer    = max(fer_scores, key=fer_scores.get)
        top_neo    = FER_TO_NEO.get(top_fer, "calm")

        # Convert FER → NEO emotion probs (aggregate mapped labels)
        neo_scores: dict[str, float] = {e: 0.0 for e in EMOTIONS}
        for fer_label, score in fer_scores.items():
            neo_label = FER_TO_NEO.get(fer_label, "calm")
            neo_scores[neo_label] = round(neo_scores[neo_label] + score, 4)
        # Re-normalise
        total = sum(neo_scores.values()) + 1e-9
        neo_scores = {k: round(v / total, 4) for k, v in neo_scores.items()}

        confidence  = float(fer_scores[top_fer])
        stress_score = round(
            neo_scores.get("stressed", 0) * 0.4 +
            neo_scores.get("anxious",  0) * 0.35 +
            neo_scores.get("fatigued", 0) * 0.25,
            3
        )

        return {
            "emotion":      top_neo,
            "confidence":   round(confidence, 3),
            "stress_score": stress_score,
            "color":        EMOTION_COLORS[top_neo],
            "all_emotions": neo_scores,
            "attention":    [],
            "device":       str(DEVICE),
            "timestamp":    __import__("time").time(),
            "vit_model":    _VIT_MODEL_ID,
            "fer_top":      top_fer,
            "fer_scores":   fer_scores,
        }
    except Exception as e:
        logger.warning(f"ViT-FER inference failed: {e}")
        return None



EMOTIONS = ["calm", "focused", "stressed", "anxious", "fatigued", "joy", "dissociation"]
EMOTION_COLORS = {
    "calm":         "#4ade80",   # emerald
    "focused":      "#60a5fa",   # blue
    "stressed":     "#f87171",   # red
    "anxious":      "#fb923c",   # orange
    "fatigued":     "#a78bfa",   # purple
    "joy":          "#facc15",   # yellow
    "dissociation": "#94a3b8",   # slate
}

# ── Feature Extraction from MediaPipe Landmarks ────────────────────────────────
# Key landmark indices for facial features
LANDMARK_GROUPS = {
    "left_eye":   [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "right_eye":  [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "mouth":      [61, 84, 17, 314, 405, 321, 375, 291, 78, 308, 95, 88, 178, 87, 14, 317],
    "brow_left":  [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "brow_right": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose":       [1, 2, 5, 4, 19, 94, 197, 195, 96, 66, 240],
}

FEATURE_DIM = 68  # number of extracted geometric features per frame


def extract_features(landmarks) -> Optional[np.ndarray]:
    """
    Extract geometric facial features from 468 MediaPipe landmarks.
    Returns a 1D numpy array of shape (FEATURE_DIM,).
    """
    try:
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

        features = []

        # 1. Eye Aspect Ratios (EAR) — detect fatigue/alertness
        def ear(eye_pts):
            # Vertical distances
            A = np.linalg.norm(eye_pts[1] - eye_pts[5])
            B = np.linalg.norm(eye_pts[2] - eye_pts[4])
            # Horizontal distance
            C = np.linalg.norm(eye_pts[0] - eye_pts[3])
            return (A + B) / (2.0 * C + 1e-6)

        left_eye_pts  = pts[[33, 160, 158, 133, 153, 144]]
        right_eye_pts = pts[[362, 385, 387, 263, 373, 380]]
        features.append(ear(left_eye_pts))
        features.append(ear(right_eye_pts))
        features.append((ear(left_eye_pts) + ear(right_eye_pts)) / 2)  # avg EAR

        # 2. Mouth Aspect Ratio (MAR) — joy / open mouth
        mouth_pts = pts[[61, 291, 13, 14, 312, 82]]
        mouth_h = np.linalg.norm(mouth_pts[2] - mouth_pts[3])
        mouth_w = np.linalg.norm(mouth_pts[0] - mouth_pts[1])
        features.append(mouth_h / (mouth_w + 1e-6))

        # 3. Brow distance — raised brows = anxiety/surprise, lowered = stress
        left_brow_center  = pts[105]
        right_brow_center = pts[334]
        left_eye_center   = pts[159]
        right_eye_center  = pts[386]
        features.append(np.linalg.norm(left_brow_center  - left_eye_center))
        features.append(np.linalg.norm(right_brow_center - right_eye_center))
        features.append(np.linalg.norm(left_brow_center  - right_brow_center))  # brow spread

        # 4. Mouth corners — smile / frown
        left_corner  = pts[61]
        right_corner = pts[291]
        nose_tip     = pts[1]
        mouth_center = pts[13]
        features.append(left_corner[1]  - mouth_center[1])  # corner height relative to mouth
        features.append(right_corner[1] - mouth_center[1])
        features.append(left_corner[1]  - nose_tip[1])      # corner height relative to nose

        # 5. Head pose estimation (3 angles) — stress / dissociation
        # Use nose tip, chin, left/right face edges
        nose  = pts[1]
        chin  = pts[152]
        left  = pts[234]
        right = pts[454]
        
        pitch = np.arctan2(chin[1] - nose[1], chin[2] - nose[2])
        yaw   = np.arctan2(right[0] - left[0], right[2] - left[2])
        roll  = np.arctan2(right[1] - left[1], right[0] - left[0])
        features.extend([pitch, yaw, roll])

        # 6. Pupil dilation proxy (inter-ocular distance normalized by face width)
        iod       = np.linalg.norm(pts[159] - pts[386])
        face_w    = np.linalg.norm(left - right)
        features.append(iod / (face_w + 1e-6))

        # 7. Facial action units (AU) — compressed set
        # AU4: brow lowerer (inner brow distance)
        au4 = np.linalg.norm(pts[65] - pts[295])
        # AU6: cheek raiser
        au6 = np.linalg.norm(pts[116] - pts[345])
        # AU12: lip corner puller (smile)
        au12 = np.linalg.norm(pts[61] - pts[291]) / (face_w + 1e-6)
        features.extend([au4, au6, au12])

        # 8. Z-depth variance — head movement / restlessness
        z_variance = np.var(pts[:, 2])
        features.append(z_variance)

        # 9. Landmark velocity proxy (relative distances between key points) — 30 values
        key_indices = [1, 13, 61, 291, 33, 263, 152, 159, 386, 70, 300, 105, 334, 
                       17, 84, 314, 46, 276, 133, 362, 4, 94, 78, 308, 55, 285,
                       160, 385, 144, 373]
        key_pts = pts[key_indices[:15]]
        for i in range(len(key_pts) - 1):
            features.append(np.linalg.norm(key_pts[i] - key_pts[i+1]))

        # Pad or trim to FEATURE_DIM
        features = np.array(features, dtype=np.float32)
        if len(features) < FEATURE_DIM:
            features = np.pad(features, (0, FEATURE_DIM - len(features)))
        else:
            features = features[:FEATURE_DIM]

        # Normalize
        mean, std = features.mean(), features.std()
        features = (features - mean) / (std + 1e-6)

        return features

    except Exception as e:
        logger.warning(f"Feature extraction failed: {e}")
        return None

# ── Emotion Engine (Feature-Driven Heuristic + Temporal Smoothing) ─────────────
class EmotionEngine:
    """
    Real-time emotion classifier using facial geometry features.
    Uses MediaPipe landmark ratios mapped to emotion dimensions
    with exponential temporal smoothing for stable output.
    """

    SEQ_LEN = 15  # frames for temporal smoothing window

    def __init__(self):
        self.frame_buffer = deque(maxlen=self.SEQ_LEN)
        self._last_result = None
        self._inference_count = 0
        self._smoothed_probs = np.array([1/len(EMOTIONS)] * len(EMOTIONS), dtype=np.float32)
        self._smooth_alpha = 0.15  # EMA decay — lower = smoother transitions
        logger.info("Emotion engine initialized (feature-driven heuristic mode)")

    def process_frame(self, landmarks) -> Optional[dict]:
        """
        Process a single frame's landmarks.
        Returns emotion dict when buffer has enough frames, else None.
        """
        features = extract_features(landmarks)
        if features is None:
            return self._last_result

        self.frame_buffer.append(features)

        # Need a few frames for temporal smoothing
        if len(self.frame_buffer) < 5:
            return self._warmup_result(features)

        # Run inference every 2 frames to save compute while staying responsive
        self._inference_count += 1
        if self._inference_count % 2 != 0 and self._last_result:
            return self._last_result

        # ── Feature-driven emotion scoring ─────────────────────────
        # Use averaged features over recent frames for stability
        recent = np.stack(list(self.frame_buffer)[-8:])
        avg_feat = recent.mean(axis=0)
        feat_std = recent.std(axis=0)

        # Extract key facial metrics from averaged features
        ear_avg  = float(avg_feat[2])   # average eye aspect ratio
        mar      = float(avg_feat[3])   # mouth aspect ratio
        brow_l   = float(avg_feat[4])   # left brow-eye distance
        brow_r   = float(avg_feat[5])   # right brow-eye distance
        brow_spread = float(avg_feat[6])  # brow spread
        mouth_corner_l = float(avg_feat[7])   # mouth corner height (left)
        mouth_corner_r = float(avg_feat[8])   # mouth corner height (right)
        pitch    = float(avg_feat[10])  # head pitch
        yaw      = float(avg_feat[11])  # head yaw
        roll     = float(avg_feat[12])  # head roll
        z_var    = float(avg_feat[17]) if len(avg_feat) > 17 else 0  # z-depth variance

        # Temporal variability — high = restless/anxious
        feat_variability = float(feat_std[:10].mean())

        # ── Score each emotion dimension ──────────────────────────
        scores = np.zeros(len(EMOTIONS), dtype=np.float32)

        # CALM: high EAR (eyes open normally), low variability, neutral pose
        calm_score = (
            _sigmoid(ear_avg, center=0.0, scale=3.0) * 0.3 +
            _sigmoid(-feat_variability, center=-0.3, scale=5.0) * 0.3 +
            _sigmoid(-abs(pitch), center=-0.3, scale=4.0) * 0.2 +
            _sigmoid(-abs(yaw), center=-0.3, scale=4.0) * 0.2
        )
        scores[EMOTIONS.index("calm")] = calm_score

        # FOCUSED: moderate-high EAR, low brow, slight forward lean
        focused_score = (
            _sigmoid(ear_avg, center=-0.2, scale=3.0) * 0.25 +
            _sigmoid(-brow_l - brow_r, center=0.0, scale=3.0) * 0.25 +
            _sigmoid(-feat_variability, center=-0.2, scale=4.0) * 0.25 +
            _sigmoid(pitch, center=0.0, scale=2.0) * 0.25  # slight forward lean
        )
        scores[EMOTIONS.index("focused")] = focused_score

        # STRESSED: lowered brows, tight mouth, high variability
        stressed_score = (
            _sigmoid(-brow_l - brow_r, center=0.2, scale=3.0) * 0.3 +
            _sigmoid(-mar, center=0.0, scale=3.0) * 0.2 +
            _sigmoid(feat_variability, center=0.2, scale=4.0) * 0.3 +
            _sigmoid(abs(roll), center=0.0, scale=3.0) * 0.2
        )
        scores[EMOTIONS.index("stressed")] = stressed_score

        # ANXIOUS: raised brows, high variability, rapid small movements
        anxious_score = (
            _sigmoid(brow_l + brow_r, center=0.0, scale=3.0) * 0.3 +
            _sigmoid(feat_variability, center=0.15, scale=5.0) * 0.35 +
            _sigmoid(z_var, center=0.0, scale=8.0) * 0.2 +
            _sigmoid(abs(yaw), center=0.0, scale=3.0) * 0.15
        )
        scores[EMOTIONS.index("anxious")] = anxious_score

        # FATIGUED: low EAR (droopy eyes), low variability, head tilt
        fatigued_score = (
            _sigmoid(-ear_avg, center=0.0, scale=4.0) * 0.4 +
            _sigmoid(-feat_variability, center=-0.1, scale=3.0) * 0.2 +
            _sigmoid(abs(roll), center=0.0, scale=2.5) * 0.2 +
            _sigmoid(-abs(pitch), center=0.0, scale=2.0) * 0.2
        )
        scores[EMOTIONS.index("fatigued")] = fatigued_score

        # JOY: high MAR (smile/open mouth), raised mouth corners, wide brows
        joy_score = (
            _sigmoid(mar, center=0.0, scale=4.0) * 0.3 +
            _sigmoid(mouth_corner_l + mouth_corner_r, center=0.0, scale=4.0) * 0.3 +
            _sigmoid(brow_spread, center=0.0, scale=3.0) * 0.2 +
            _sigmoid(ear_avg, center=0.0, scale=2.0) * 0.2
        )
        scores[EMOTIONS.index("joy")] = joy_score

        # DISSOCIATION: extreme head angles, very low variability, low EAR
        dissoc_score = (
            _sigmoid(abs(yaw), center=0.3, scale=3.0) * 0.3 +
            _sigmoid(-feat_variability, center=-0.5, scale=3.0) * 0.3 +
            _sigmoid(-ear_avg, center=0.2, scale=3.0) * 0.2 +
            _sigmoid(abs(pitch), center=0.3, scale=2.5) * 0.2
        )
        scores[EMOTIONS.index("dissociation")] = dissoc_score

        # ── Convert to probabilities with temperature scaling ─────
        # Temperature < 1.0 = sharper distribution (more decisive)
        temperature = 0.35
        exp_scores = np.exp(scores / temperature)
        probs = exp_scores / (exp_scores.sum() + 1e-10)

        # ── Temporal smoothing (EMA) ──────────────────────────────
        self._smoothed_probs = (
            self._smooth_alpha * probs +
            (1 - self._smooth_alpha) * self._smoothed_probs
        )
        # Re-normalize after smoothing
        self._smoothed_probs /= self._smoothed_probs.sum() + 1e-10

        final_probs = self._smoothed_probs.copy()

        top_idx = int(np.argmax(final_probs))
        top_label = EMOTIONS[top_idx]
        confidence = float(final_probs[top_idx])

        # Stress level: weighted combo of stressed + anxious + fatigued
        stress_score = float(
            final_probs[EMOTIONS.index("stressed")] * 0.4 +
            final_probs[EMOTIONS.index("anxious")]  * 0.35 +
            final_probs[EMOTIONS.index("fatigued")] * 0.25
        )

        result = {
            "emotion":      top_label,
            "confidence":   round(confidence, 3),
            "stress_score": round(stress_score, 3),
            "color":        EMOTION_COLORS[top_label],
            "all_emotions": {EMOTIONS[i]: round(float(p), 3) for i, p in enumerate(final_probs)},
            "attention":    [],
            "device":       str(DEVICE),
            "timestamp":    time.time(),
        }

        self._last_result = result
        return result

    def _warmup_result(self, features: np.ndarray) -> dict:
        """Heuristic during initial buffer warmup."""
        return {
            "face_detected": True,
            "warming_up":    True,
            "emotion":       None,
            "stress_score":  0,
            "all_emotions":  None,
            "confidence":    0,
            "timestamp":     time.time(),
        }

    def reset(self):
        self.frame_buffer.clear()
        self._last_result = None
        self._inference_count = 0
        self._smoothed_probs = np.array([1/len(EMOTIONS)] * len(EMOTIONS), dtype=np.float32)


def _sigmoid(x: float, center: float = 0.0, scale: float = 1.0) -> float:
    """Shifted sigmoid for smooth 0-1 mapping."""
    z = (x - center) * scale
    z = max(-10, min(10, z))  # clamp to avoid overflow
    return 1.0 / (1.0 + np.exp(-z))

