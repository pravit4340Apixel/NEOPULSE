"""
routers/rag.py
--------------
FastAPI endpoints for the PQVector RAG system.

Endpoints:
  POST /rag/query          — query with emotion context
  POST /rag/verify         — verify a signed response (typed Pydantic schema)
  GET  /rag/status         — system status
  POST /rag/ingest         — add custom documents (admin, async background)
"""

import logging
from typing import Optional, Any
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

import auth
from pqvector_rag import PQVectorRAG, RAGResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rag", tags=["rag"])

# ── Singleton RAG engine (loaded once on startup) ──────────────────────────────
_rag_engine: Optional[PQVectorRAG] = None

def get_rag_engine() -> PQVectorRAG:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = PQVectorRAG()
    return _rag_engine


# ── Schemas ────────────────────────────────────────────────────────────────────
class RAGQueryRequest(BaseModel):
    question:        str
    emotion_context: Optional[str]   = None   # from EmotionDetector
    stress_score:    Optional[float] = None   # 0.0-1.0
    category_filter: Optional[str]  = None   # "cbt" | "sleep" | "medication" etc.


class IngestRequest(BaseModel):
    doc_id:   str
    category: str
    title:    str
    text:     str


class VerifyBundleRequest(BaseModel):
    """
    Typed schema for Falcon-512 signed RAG response bundle.
    Replaces the unsafe raw `dict` that could crash the verifier on malformed input.
    """
    algorithm:    str   = Field(..., description="Signing algorithm, e.g. 'Falcon-512'")
    payload_hash: str   = Field(..., description="SHA-256 hex of the response payload")
    timestamp:    str   = Field(..., description="ISO-8601 timestamp of signing event")
    signature:    str   = Field(..., description="Base64-encoded signature bytes")
    public_key:   str   = Field(..., description="Base64-encoded Falcon public key")
    # Optional extra fields passed through to verifier
    extra:        Optional[Any] = None


class VerifyRequest(BaseModel):
    """
    Schema for verification requests, using a token_id.
    """
    token_id: str


try:
    from limiter import limiter
except ImportError:
    limiter = None
from fastapi import Request

# Dummy decorator if slowapi is missing
def optional_limit(limit_str):
    def decorator(func):
        if limiter:
            return limiter.limit(limit_str)(func)
        return func
    return decorator

# ── Endpoints ──────────────────────────────────────────────────────────────────
@router.post("/query")
@optional_limit("15/minute")
async def rag_query(
    request: Request,
    req: RAGQueryRequest,
    current_user=Depends(auth.get_current_user),
    rag: PQVectorRAG = Depends(get_rag_engine),
):
    """
    Query the PQVector RAG system.

    Emotion context from your webcam session is automatically injected
    to make responses context-aware ("You seem anxious — try box breathing first").

    Response includes:
    - AI answer (grounded in retrieved knowledge)
    - Source documents used
    - Falcon-512 signature bundle (verifiable by doctors)
    - Latency
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        llm_client = _get_llm_client()

        result: RAGResponse = await rag.query(
            question=req.question,
            emotion_context=req.emotion_context,
            stress_score=req.stress_score,
            category_filter=req.category_filter,
            llm_client=llm_client,
        )

        return {
            "answer":          result.answer,
            "sources":         result.sources[:3],   # top 3 for UI
            "emotion_context": result.emotion_context,
            "stress_score":    result.stress_score,
            "latency_ms":      result.latency_ms,
            "signature": {
                "algorithm":    result.signature_bundle["algorithm"],
                "payload_hash": result.signature_bundle["payload_hash"],
                "timestamp":    result.signature_bundle["timestamp"],
                "bundle_id":    result.signature_bundle["payload_hash"][:16],
                "bundle":       result.signature_bundle,
            },
            "security": {
                "encryption":  "CKKS-128bit homomorphic",
                "signing":     result.signature_bundle["algorithm"],
                "note":        "Vector search performed on encrypted embeddings",
            }
        }

    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")


@router.post("/verify")
async def verify_response(
    bundle: VerifyBundleRequest,           # typed — no longer raw dict
    current_user=Depends(auth.get_current_user),
    rag: PQVectorRAG = Depends(get_rag_engine),
):
    """Verify a Falcon-512 signed RAG response bundle."""
    # Convert back to dict for the verifier (which expects a dict interface)
    bundle_dict = bundle.model_dump(exclude_none=True)
    try:
        is_valid = rag.verify_response(bundle_dict)
    except Exception as e:
        logger.error(f"RAG verify failed: {e}")
        raise HTTPException(status_code=422, detail=f"Verification failed: {str(e)}")

    return {
        "valid":     is_valid,
        "algorithm": bundle.algorithm,
        "timestamp": bundle.timestamp,
    }


@router.get("/status")
async def rag_status(rag: PQVectorRAG = Depends(get_rag_engine)):
    """Health check for RAG system."""
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass
    return {
        "documents_indexed": rag.store.count(),
        "embed_model":       "BAAI/bge-base-en-v1.5",
        "cuda_available":    cuda_available,
        "ckks_enabled":      rag.ckks.ctx is not None,
        "falcon_enabled":    rag.signer.pk is not None,
        "status":            "ready",
    }


@router.post("/ingest")
async def ingest_document(
    req: IngestRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(auth.get_current_user),
    rag: PQVectorRAG = Depends(get_rag_engine),
):
    """Add a custom document to the knowledge base (admin use).
    Embedding is computed in a background task — response returns immediately.
    """
    if getattr(current_user, "role", "user") != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required for knowledge ingestion")

    def _do_ingest():
        try:
            embedding = rag.embedder.encode(req.text, normalize_embeddings=True)
            rag.store.index_document(
                doc_id=req.doc_id,
                category=req.category,
                title=req.title,
                text=req.text,
                embedding=embedding,
            )
            logger.info(f"RAG ingested doc_id={req.doc_id} total={rag.store.count()}")
        except Exception as e:
            logger.error(f"RAG background ingest failed for {req.doc_id}: {e}")

    background_tasks.add_task(_do_ingest)
    return {"status": "queued", "doc_id": req.doc_id, "message": "Ingestion running in background"}


# ── LLM client factory ─────────────────────────────────────────────────────────
def _get_llm_client():
    """Returns your existing LLM client (Azure OpenAI preferred, Gemini fallback)."""
    import os

    azure_key = os.getenv("AZURE_OPENAI_KEY")
    if azure_key:
        try:
            from openai import AsyncAzureOpenAI
            return AsyncAzureOpenAI(
                api_key=azure_key,
                api_version="2024-02-01",
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            )
        except ImportError:
            pass

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            return genai.GenerativeModel("gemini-1.5-pro")
        except ImportError:
            pass

    return None   # Will use retrieval-only fallback
