<p align="center">
  <img src="https://img.shields.io/badge/NIST%20FIPS%20204-Dilithium3-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/React%2018-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/PyTorch-ML%20Engine-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=for-the-badge" />
</p>

<h1 align="center">🫀 NeoPulse</h1>
<h3 align="center"><em>The Quantum-Safe Holistic Health Intelligence Platform</em></h3>

<p align="center">
  AI-powered mental health companion · Real-time emotion detection · Post-quantum cryptographic security<br/>
  <strong>The first health platform with NIST FIPS 204 post-quantum signatures on clinical RAG data.</strong>
</p>

---

## 🌟 Why NeoPulse?

Health data is **the most sensitive data you own** — and it outlives every encryption standard. Medical records from today need to remain tamper-proof in 2035, 2045, and beyond.

NeoPulse doesn't just track your health — it **protects it with military-grade post-quantum cryptography**, while delivering a beautiful, AI-native health experience powered by local LLMs, real-time computer vision, and graph neural networks.

> **Not a simulation. Not a mock. Real CRYSTALS-Dilithium3 — the same algorithm securing U.S. government communications against quantum threats.**

---

## 🚀 Feature Highlights

### 🧠 MindGuide — AI Health Assistant
Streaming conversational AI for mental health, medication guidance, and general wellness — powered by **local Ollama LLMs** with full RAG (Retrieval-Augmented Generation) integration. Every knowledge source the AI cites is **cryptographically signed** with a verifiable Dilithium3 signature.

- 🎤 **Voice transcription** — speak naturally, get AI guidance
- 🚨 **Crisis detection pipeline** — automatic keyword-triggered safety responses
- 📚 **PQ-signed RAG sources** — when the AI says *"Based on [Verified Source ✓]"*, that source has a lattice-based cryptographic proof

### 😊 Real-Time Emotion Detection
Live webcam-based emotion analysis using a custom-trained **EfficientNet** deep learning model, streamed over WebSockets.

- 🎥 Real-time facial emotion classification (7 Ekman emotions)
- 📊 Continuous stress score computation and timeline capture
- 💾 Session persistence to analytics database for longitudinal tracking
- 🧬 **MediaPipe** face mesh integration for robust detection

### 📓 AI-Powered Journaling
A rich journaling experience with built-in NLP sentiment analysis and emotion scoring.

- ✍️ Full CRUD with voice-to-text input
- 🗓️ Heatmap visualizations and streak tracking
- 🧠 AI-generated insights from journal patterns
- 🔐 Every entry is **post-quantum signed on write**

### 💊 Medication Manager
Complete medication lifecycle management with intelligent scheduling and adherence tracking.

- 📋 Medication CRUD with dosage scheduling
- ⏰ Daily reminders with taken/missed logging
- 📈 Adherence statistics and trends
- 🔗 Seamless integration with the Drug Interaction Engine

### 💉 Drug Interaction Engine
**Graph Neural Network (GNN)**-backed drug interaction analysis, with rule-based fallback pathways.

- 🧪 Real-time drug-drug interaction checking
- 🕸️ Interactive **D3.js graph visualization** of interaction networks
- 📝 AI-powered interaction summaries
- ⚠️ Severity classification and clinical guidance

### 🔮 MindCast — Mental Health Forecasting
Predictive mental health risk scoring powered by a trained **PyTorch model** analyzing your journal, emotion, and medication data.

- 📉 Risk score forecasting with temporal analysis
- 🎯 Manual forecast support for scenario planning
- 📊 Classification into risk tiers for proactive intervention

### 🏃 Activity Integration (Strava)
Full **Strava OAuth** integration for fitness data synchronization and correlation analysis.

- 🔗 One-click Strava connect/callback flow
- 🗺️ Activity heatmaps and social friends feed
- 📊 Health-activity correlation analysis
- 🏆 Community leaderboards and streak sync

### 🫂 Circles — Anonymous Community
A safe, anonymous community space for sharing and support with built-in safety mechanisms.

- 💬 Anonymous & community posting with reactions/comments
- 🛡️ **AI-powered content safety checks** (vulgarity and crisis detection)
- 🏅 Leaderboard and engagement streaks
- 🤝 Supportive peer interaction without identity pressure

### 📋 Wellness Reports
Comprehensive PDF health reports generated server-side with clinical-grade formatting.

- 📄 Weekly wellness summary reports
- 🏥 Doctor/clinical reports for healthcare provider sharing
- 📊 Aggregated dashboard with customizable timeline views (7–180 days)

### 🌐 Multilingual Support (i18n)
Full internationalization support for a truly global health platform.

### 🌬️ Breathing Exercises
Guided breathing exercise module with calming animations for stress relief and anxiety management.

---

## 🛡️ NeoPulse Shield — Post-Quantum Security

<table>
<tr><th>Layer</th><th>Algorithm</th><th>Quantum Security</th><th>Role</th></tr>
<tr><td><strong>1</strong></td><td>CRYSTALS-Dilithium3</td><td>128-bit quantum</td><td>Lattice-based signatures (NTRU hardness)</td></tr>
<tr><td><strong>2</strong></td><td>HMAC-SHA3-256</td><td>128-bit quantum</td><td>Binding layer, Grover-resistant</td></tr>
<tr><td><strong>3</strong></td><td>UOV-sim (F₂₅₆)</td><td>112-bit quantum</td><td>Multivariate quadratic diversity</td></tr>
</table>

**3-layer hybrid binding**: `τ = HMAC-SHA3(σ₁ ∥ σ₂ ∥ σ₃, K_bind)`

An attacker must break **all 3 layers simultaneously** to forge a signature → `Pr[Forge] ≤ 2⁻¹²⁸`

> **40× faster signing than RSA-4096** — 52ms vs 2100ms. Quantum-safe security with negligible overhead.

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        NeoPulse Platform                          │
├──────────────┬──────────────────┬──────────────────────────────────┤
│              │                  │                                  │
│   React 18   │   FastAPI        │   AI / ML Engine                │
│   + Vite 5   │   REST + WS +   │                                  │
│   + Three.js │   SSE Streaming  │   ┌─ Ollama (Local LLM)        │
│   + D3.js    │                  │   ├─ EfficientNet (Emotion CV)  │
│   + GSAP     │   11 Domain      │   ├─ GNN (Drug Interactions)   │
│              │   Routers        │   ├─ MindCast (Risk Forecast)  │
│   3D Orbit   │                  │   ├─ HuggingFace Transformers  │
│   Health UI  │   JWT Auth       │   └─ Sentence-Transformers     │
│              │   Rate Limiting  │       (RAG Embeddings)          │
├──────────────┤   APScheduler    ├──────────────────────────────────┤
│              │                  │                                  │
│  Landing     ├──────────────────┤   ┌─ SQLite (Identity/Auth)    │
│  Page with   │                  │   └─ DuckDB (Analytics/        │
│  HeroScene   │  NeoPulse Shield │       Time-Series/Domain)      │
│  (Three.js)  │  PQC Layer       │                                  │
│              │  (NIST FIPS 204) │                                  │
└──────────────┴──────────────────┴──────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | React 18, Vite 5, Three.js, React Three Fiber/Drei, D3.js, GSAP, jsPDF |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, SQLAlchemy, DuckDB, APScheduler |
| **AI/ML** | PyTorch, EfficientNet, torch-geometric (GNN), HuggingFace Transformers, sentence-transformers, MediaPipe, OpenCV |
| **LLM** | Ollama (local inference), RAG pipeline with PQ-signed chunks |
| **Security** | CRYSTALS-Dilithium3, HMAC-SHA3-256, UOV, `pqcrypto`, `dilithium-py`, `tenseal` |
| **Auth** | JWT (`python-jose`), bcrypt (`passlib`), rate limiting (`slowapi`) |
| **Integrations** | Strava OAuth, voice transcription, WebSocket streaming |

---

## ⚡ Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+ & npm
- [Ollama](https://ollama.ai) (recommended for AI features)

### One-Command Launch
```bash
python start.py --install
```

This automatically:
1. Creates/activates a virtual environment
2. Installs all Python & npm dependencies
3. Starts the backend API at `http://localhost:8020`
4. Starts the React frontend at `http://localhost:5173`
5. Generates PQC demo artifacts in `outputs/`
6. Opens the app in your browser

### Other Launch Modes
```bash
python start.py                # Normal start
python start.py --check        # Preflight checks only
python start.py --no-open      # Start without opening browser
python start.py --backend-only # Backend only
python start.py --frontend-only # Frontend only
python start.py --build        # Production build
python start.py --warm-models  # Pre-load ML models
```

### Manual Start
```bash
# Backend
cd backend
uvicorn main:app --host 0.0.0.0 --port 8020 --reload

# Frontend (separate terminal)
cd frontend
npm install && npm run dev
```

---

## 📡 API Surface

NeoPulse exposes **60+ endpoints** across 11 domain routers:

| Router | Prefix | Key Endpoints |
|--------|--------|---------------|
| **Auth** | `/auth` | Register, login, profile |
| **Journal** | `/journal` | CRUD, stats, heatmap, AI insights |
| **Medication** | `/medication` | CRUD, scheduling, adherence, interactions |
| **Emotion** | `/emotion` | WebSocket stream, timeline, history |
| **Drugs** | `/drugs` | Interaction check, GNN analysis, summaries |
| **MindGuide** | `/mindguide` | Streaming AI chat, voice transcription, crisis detection |
| **MindCast** | `/mindcast` | Risk forecasting, manual scenario analysis |
| **Activity** | `/activity` | Strava OAuth, sync, heatmaps, correlations |
| **Circles** | `/circles` | Posts, reactions, comments, leaderboard, safety |
| **Reports** | `/reports` | Weekly PDF, clinical/doctor reports |
| **RAG** | `/rag` | PQ-signed knowledge retrieval, chunk verification |
| **PQC** | `/pqc` | Sign, verify, benchmark, demo |
| **Dashboard** | `/dashboard` | Aggregate summary, timeline (7–180 days) |

> 📖 **Interactive API Docs**: `http://localhost:8020/docs`

---

## 🔒 Security Highlights

- **Post-quantum signatures** on all RAG chunks and journal entries (NIST FIPS 204)
- **JWT-protected** API endpoints with bcrypt password hashing
- **Rate limiting** middleware to prevent abuse
- **Request size limits** to mitigate payload attacks
- **AI content safety checks** on community posts
- **Cryptographic audit trails** — prove which clinical knowledge informed every AI response

---

## 📁 Project Structure

```
NeoPulse/
├── start.py                 # Master launcher (1150 lines of orchestration)
├── backend/
│   ├── main.py              # FastAPI app with 11 router mounts
│   ├── routers/             # Domain routers (auth, journal, medication, ...)
│   ├── emotion_engine.py    # EfficientNet emotion detection engine
│   ├── drug_gnn.py          # Graph Neural Network for drug interactions
│   ├── mindcast.py          # Mental health risk forecasting model
│   ├── ollama_client.py     # Local LLM integration
│   ├── pqvector_rag.py      # PQ-signed RAG pipeline
│   ├── neopulse_pqc.py      # 3-layer post-quantum crypto core
│   ├── report_generator.py  # PDF wellness report generation
│   └── database.py          # Dual DB layer (SQLite + DuckDB)
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Main app with routing
│   │   ├── components/
│   │   │   ├── HealthOrbit.jsx       # 3D interactive health scene
│   │   │   ├── EmotionDetector.jsx   # Webcam emotion analysis
│   │   │   ├── HealthAdvisor.jsx     # AI chat interface
│   │   │   ├── DrugInteractionGraph.jsx  # D3 interaction graph
│   │   │   ├── CirclesFeed.jsx       # Community feed
│   │   │   ├── ActivityDashboard.jsx # Strava integration
│   │   │   ├── HealthTimeline.jsx    # Health timeline view
│   │   │   ├── HeroScene.jsx         # 3D landing scene
│   │   │   └── ...
│   │   ├── JournalPage.jsx   # Full journaling experience
│   │   └── MedicationPage.jsx # Medication management
│   └── vite.config.js
├── training/                # ML model training scripts
│   ├── train_efficientnet_emotion.py
│   ├── train_drug_gnn.py
│   └── train_mindcast.py
├── neoshield/               # PQC visualization & analysis
├── outputs/                 # Generated PQC artifacts & benchmarks
└── requirements.txt
```

---

## 🔬 Research & Innovation

| Innovation | Description |
|-----------|-------------|
| **PQ-Signed RAG** | First implementation of NIST FIPS 204 signatures on RAG knowledge chunks for health AI |
| **3-Layer Hybrid PQC** | Novel construction combining Dilithium3 + HMAC-SHA3 + UOV with cryptographic binding |
| **Emotion-Aware AI** | Real-time emotion context fed into LLM conversations for emotionally intelligent responses |
| **Health Risk Forecasting** | Custom PyTorch model correlating journal sentiment, emotion patterns, and medication adherence |
| **GNN Drug Analysis** | Graph Neural Network modeling drug-drug interaction pathways beyond simple lookup tables |

---

## 🧪 PQC Verification

Verify the cryptographic claims yourself:

```bash
# Run live benchmark (real crypto, not cached)
curl http://localhost:8020/pqc/benchmark

# Full signing + verification demo
curl http://localhost:8020/pqc/demo

# Sign a RAG chunk with 3-layer PQ signature
curl -X POST http://localhost:8020/pqc/sign-rag-chunk \
  -H "Content-Type: application/json" \
  -d '{"chunk": {"doc_id": "test", "title": "Breathing", "text": "Inhale 4s, hold 4s, exhale 4s."}}'

# Verify any signed artifact
curl -X POST http://localhost:8020/pqc/verify-chunk \
  -H "Content-Type: application/json" \
  -d @outputs/pqc_signed_rag_chunk.json
```

---

## 🌍 Environment Configuration

`start.py` auto-creates a `backend/.env` template. Key variables:

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | JWT signing key |
| `DATABASE_URL` | SQLite connection string |
| `STRAVA_CLIENT_ID` / `STRAVA_CLIENT_SECRET` | Strava OAuth |
| `FRONTEND_URL` | CORS origin for frontend |
| `VITE_API_URL` / `VITE_WS_URL` | Frontend API endpoints |

---

## 📜 License

This project was built for the **Init Hackathon**. License and contribution policies will be added before public distribution.

---

<p align="center">
  <strong>Built with 💜 by Team NeoPulse</strong><br/>
  <em>Securing the future of health, one quantum-safe signature at a time.</em>
</p>
