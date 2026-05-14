"""
routers/drugs.py
----------------
Drug interaction endpoints.

POST /drugs/check      — check interactions for a medication list
POST /drugs/summarize  — AI plain-English summary via Ollama
GET  /drugs/list       — all known drugs (for autocomplete)
GET  /drugs/status     — engine health check
"""

import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import auth
from drug_gnn import DrugInteractionEngine

try:
    from ollama_client import chat, resolve_model, is_ollama_running
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/drugs", tags=["drugs"])

# Singleton engine
_engine: Optional[DrugInteractionEngine] = None

def get_engine() -> DrugInteractionEngine:
    global _engine
    if _engine is None:
        _engine = DrugInteractionEngine()
    return _engine


class InteractionCheckRequest(BaseModel):
    medications: list[str]


class SummarizeRequest(BaseModel):
    medications: List[str]
    interactions: List[Dict[str, Any]]
    highest_severity: int
    summary: Dict[str, Any]


_DRUG_SUMMARY_SYSTEM = """You are a clinical pharmacist assistant helping patients understand their drug interactions.
Your job is to convert raw GNN drug-interaction data into a clear, human-friendly safety briefing.

Rules:
- Write in plain English, no jargon.
- Use short paragraphs (2–4 sentences each).
- Organise as: Overall Safety, Key Interactions to Watch, Practical Recommendations.
- If there are dangerous (severity 2) interactions, lead with that warning clearly.
- Never tell the user to stop taking medications — always say "speak to your doctor or pharmacist".
- Keep the total response under 250 words.
- Do NOT use markdown headers like ## or ###. Use plain labels followed by a colon like "Overall Safety:" instead.
"""


@router.post("/summarize")
async def summarize_interactions(req: SummarizeRequest):
    if not HAS_OLLAMA:
        raise HTTPException(status_code=503, detail="Ollama not available")

    if not await is_ollama_running():
        raise HTTPException(status_code=503, detail="Ollama is not running. Start with: ollama serve")

    if not req.interactions:
        return {"summary": "No interactions were found between these medications. They appear to be safe to take together, but always confirm with your doctor or pharmacist."}

    # Build a compact, structured description for the model
    sev_labels = {0: "Safe", 1: "Caution", 2: "DANGEROUS"}
    lines = []
    for ia in req.interactions:
        sev = sev_labels.get(ia.get("severity", 0), "Unknown")
        lines.append(
            f"- {ia['drug_a'].upper()} + {ia['drug_b'].upper()} [{sev}]: "
            f"{ia.get('mechanism', 'unknown mechanism')}. Effect: {ia.get('effect', 'unknown effect')}."
        )

    meds_str  = ", ".join(m.title() for m in req.medications)
    worst_str = sev_labels.get(req.highest_severity, "Unknown")
    body      = "\n".join(lines)

    prompt = (
        f"The patient is taking: {meds_str}.\n"
        f"Overall highest severity: {worst_str}.\n\n"
        f"Detected interactions:\n{body}\n\n"
        "Please write a clear safety briefing for this patient."
    )

    try:
        model = await resolve_model(force_fast=True)
        result = await chat(
            [{"role": "user", "content": prompt}],
            system=_DRUG_SUMMARY_SYSTEM,
            model=model,
            temperature=0.3,
            max_tokens=400,
        )
        return {"summary": result["content"], "model": result.get("model", model)}
    except Exception as e:
        logger.error(f"Drug summary failed: {e}")
        raise HTTPException(status_code=500, detail=f"AI summary error: {str(e)}")


@router.post("/check")
async def check_interactions(
    req: InteractionCheckRequest,
):
    if len(req.medications) < 2:
        raise HTTPException(status_code=400, detail="Provide at least 2 medications")
    if len(req.medications) > 20:
        raise HTTPException(status_code=400, detail="Max 20 medications per check")

    try:
        engine = get_engine()
        result = engine.check_interactions(req.medications)
        return result
    except Exception as e:
        logger.error(f"Drug interaction check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Drug engine error: {str(e)}")


@router.get("/list")
async def list_drugs(engine: DrugInteractionEngine = Depends(get_engine)):
    return {"drugs": engine.get_all_drugs(), "count": len(engine.get_all_drugs())}


@router.get("/status")
async def drug_status(engine: DrugInteractionEngine = Depends(get_engine)):
    cuda_available = False
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        pass
    return {
        "drugs_in_database":       engine.graph.n_drugs,
        "interactions_in_database":len(engine._interaction_lookup) // 2,
        "pyg_available":           __import__("drug_gnn").PYG_AVAILABLE,
        "cuda_available":          cuda_available,
        "model_weights_loaded":    engine.MODEL_PATH.exists(),
    }
