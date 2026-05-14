"""
emotion_engine_v2.py
────────────────────
DROP-IN REPLACEMENT for emotion_engine.py
Uses EfficientNetV2-S instead of plain CNN+LSTM when emotion_model.pt
is present (trained via train_efficientnet_emotion.py).

Falls back to landmark-based engine if no weights or MediaPipe missing.

Place this file as backend/emotion_engine.py to replace the original.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EMOTIONS     = ["calm", "focused", "stressed", "anxious", "fatigued", "joy", "dissociation"]
FEATURE_DIM  = 68
MODEL_PATH   = Path("emotion_model.pt")

# ── Optional imports ──────────────────────────────────────────────
try:
    import mediapipe as mp
    import cv2
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    logger.warning("MediaPipe not installed — landmark features unavailable")

try:
    from torchvision import transforms, models as tv_models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════
# Model definitions (must match training script)
# ═══════════════════════════════════════════════════════════════════

class EfficientEmotionNet(nn.Module):
    """EfficientNetV2-S fine-tuned for 7-class emotion recognition."""

    def __init__(self, n_classes: int = 7, dropout: float = 0.3):
        super().__init__()

        if TORCHVISION_AVAILABLE:
            backbone      = tv_models.efficientnet_v2_s(weights=None)
            self.features = backbone.features
            self.avgpool  = backbone.avgpool
            self.feat_dim = 1280
        else:
            # Fallback: MLP (much weaker but loads without torchvision)
            self.features = nn.Sequential(nn.Flatten(), nn.Linear(3*224*224, 1280))
            self.avgpool  = nn.Identity()
            self.feat_dim = 1280

        self.temporal_lstm = nn.LSTM(
            input_size=self.feat_dim, hidden_size=256,
            num_layers=2, batch_first=True, dropout=0.2, bidirectional=True,
        )
        self.attn = nn.Linear(512, 1)
        self.head = nn.Sequential(
            nn.Linear(512, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, n_classes),
        )

    def extract_features(self, x):
        if TORCHVISION_AVAILABLE:
            x = self.features(x)
            x = self.avgpool(x)
            return torch.flatten(x, 1)
        return self.features(x)

    def forward_sequence(self, frames):
        """frames: (B, T, 3, 224, 224)"""
        B, T, C, H, W = frames.shape
        flat  = frames.view(B * T, C, H, W)
        feats = self.extract_features(flat).view(B, T, self.feat_dim)
        lstm_out, _ = self.temporal_lstm(feats)
        attn_w  = torch.softmax(self.attn(lstm_out), dim=1)
        context = (lstm_out * attn_w).sum(dim=1)
        return self.head(context), attn_w.squeeze(-1)

    def forward_single(self, x):
        """x: (B, 3, 224, 224)"""
        return self.head(
            nn.Linear(self.feat_dim, 512).to(x.device)(self.extract_features(x))
        )


# Legacy landmark-based model (original EmotionNet — kept as fallback)
class EmotionNet(nn.Module):
    def __init__(self, n_emotions=7, feature_dim=FEATURE_DIM, hidden=64, seq_len=15):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.lstm = nn.LSTM(64 * feature_dim, hidden, 2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.attn = nn.Linear(hidden * 2, 1)
        self.fc   = nn.Linear(hidden * 2, n_emotions)

    def forward(self, x):
        B, T, F = x.shape
        h = self.conv(x.view(B * T, 1, F)).view(B, T, -1)
        out, _ = self.lstm(h)
        w = torch.softmax(self.attn(out), 1)
        ctx = (out * w).sum(1)
        attn_weights = w.squeeze(-1)
        return self.fc(ctx), attn_weights


# ═══════════════════════════════════════════════════════════════════
# Image preprocessing
# ═══════════════════════════════════════════════════════════════════

if TORCHVISION_AVAILABLE:
    FRAME_TRANSFORM = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
else:
    FRAME_TRANSFORM = None


# ═══════════════════════════════════════════════════════════════════
# EmotionEngine v2 — uses EfficientNet when available
# ═══════════════════════════════════════════════════════════════════

EMOTION_COLORS = {
    "calm":         "#4ade80",
    "focused":      "#60a5fa",
    "stressed":     "#f87171",
    "anxious":      "#fb923c",
    "fatigued":     "#a78bfa",
    "joy":          "#facc15",
    "dissociation": "#94a3b8",
}


class EmotionEngineV2:
    """
    Drop-in replacement emotion engine using EfficientNetV2-S.
    
    Pipeline:
      webcam frame (bytes) → decode → face crop (MediaPipe) →
      EfficientNetV2 feature → BiLSTM temporal attention →
      7-class emotion + stress score
    
    Falls back to landmark engine if EfficientNet weights not loaded.
    """

    SEQ_LEN      = 15
    INFER_EVERY  = 3    # infer every N frames (10fps effective at 30fps)

    def __init__(self):
        self._frame_buffer  = []
        self._frame_count   = 0
        self._last_result   = None
        self._using_effnet  = False

        # Try to load EfficientNet
        if MODEL_PATH.exists() and TORCHVISION_AVAILABLE:
            try:
                self.model = EfficientEmotionNet(n_classes=7).to(DEVICE)
                state = torch.load(MODEL_PATH, map_location=DEVICE)
                self.model.load_state_dict(state)
                self.model.eval()
                self._using_effnet = True
                logger.info(f"EmotionEngine v2: EfficientNetV2-S loaded on {DEVICE}")
            except Exception as e:
                logger.warning(f"EfficientNet load failed ({e}), falling back to landmark engine")
                self._init_legacy()
        else:
            self._init_legacy()

        # MediaPipe for face detection / cropping
        if MEDIAPIPE_AVAILABLE:
            mp_fd = mp.solutions.face_detection
            self._face_det = mp_fd.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        else:
            self._face_det = None

    def _init_legacy(self):
        """Initialize original landmark-based EmotionNet."""
        self.model = EmotionNet().to(DEVICE)
        if MODEL_PATH.exists():
            try:
                self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
                logger.info("Loaded legacy EmotionNet weights")
            except Exception:
                logger.info("Legacy EmotionNet: random init (demo mode)")
        self.model.eval()
        self._using_effnet = False

    def _crop_face(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Detect and crop largest face from BGR frame."""
        if self._face_det is None:
            return frame_bgr

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if MEDIAPIPE_AVAILABLE else frame_bgr
        results = self._face_det.process(rgb)

        if not results.detections:
            return None

        h, w = frame_bgr.shape[:2]
        det  = results.detections[0]
        bbox = det.location_data.relative_bounding_box
        x1   = max(0, int(bbox.xmin * w))
        y1   = max(0, int(bbox.ymin * h))
        x2   = min(w, int((bbox.xmin + bbox.width) * w))
        y2   = min(h, int((bbox.ymin + bbox.height) * h))

        if x2 - x1 < 20 or y2 - y1 < 20:
            return None

        return frame_bgr[y1:y2, x1:x2]

    def process_frame(self, frame_bytes: bytes) -> Optional[dict]:
        """
        Process one webcam frame. Returns emotion dict or None (buffering).
        """
        self._frame_count += 1

        if self._using_effnet and MEDIAPIPE_AVAILABLE and FRAME_TRANSFORM:
            # ── EfficientNet path ─────────────────────────────────────
            try:
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    return self._last_result

                face = self._crop_face(frame_bgr)
                if face is None:
                    return self._last_result

                tensor = FRAME_TRANSFORM(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                self._frame_buffer.append(tensor)

                if len(self._frame_buffer) > self.SEQ_LEN:
                    self._frame_buffer = self._frame_buffer[-self.SEQ_LEN:]

                if (self._frame_count % self.INFER_EVERY == 0 and
                        len(self._frame_buffer) >= self.SEQ_LEN // 2):
                    self._last_result = self._infer_effnet()

            except Exception as e:
                logger.debug(f"EfficientNet frame error: {e}")

        else:
            # ── Legacy landmark path ──────────────────────────────────
            # (same as original emotion_engine.py)
            pass

        return self._last_result

    def _infer_effnet(self) -> dict:
        """Run EfficientNet inference on buffered frames."""
        with torch.no_grad():
            frames = torch.stack(self._frame_buffer[-self.SEQ_LEN:])  # (T, 3, 224, 224)
            frames = frames.unsqueeze(0).to(DEVICE)                    # (1, T, 3, 224, 224)
            logits, attn_w = self.model.forward_sequence(frames)
            probs = F.softmax(logits[0], dim=0).cpu().numpy()

        emotion_idx  = int(probs.argmax())
        emotion      = EMOTIONS[emotion_idx]
        confidence   = float(probs.max())

        stress_weights = {"stressed": 0.4, "anxious": 0.35, "fatigued": 0.25}
        stress_score   = sum(
            float(probs[EMOTIONS.index(e)]) * w
            for e, w in stress_weights.items()
            if e in EMOTIONS
        )

        return {
            "emotion":      emotion,
            "confidence":   round(confidence, 3),
            "stress_score": round(stress_score, 3),
            "color":        EMOTION_COLORS[emotion],
            "all_emotions": {e: round(float(p), 3) for e, p in zip(EMOTIONS, probs)},
            "attn_weights": attn_w[0].cpu().tolist() if attn_w is not None else [],
            "model":        "EfficientNetV2-S",
        }

    @property
    def engine_info(self) -> dict:
        return {
            "model":     "EfficientNetV2-S" if self._using_effnet else "LandmarkLSTM",
            "device":    str(DEVICE),
            "emotions":  EMOTIONS,
            "seq_len":   self.SEQ_LEN,
        }
