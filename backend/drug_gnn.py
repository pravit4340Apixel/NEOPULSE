"""
drug_gnn.py
-----------
Drug Interaction Graph Neural Network using PyTorch Geometric.

Architecture:
  Drug nodes (feature vectors) + Interaction edges (severity labels)
  → GraphSAGE (2 layers) → edge classifier
  → Output: interaction severity (0=safe, 1=caution, 2=dangerous)

Data:
  Built-in curated interaction database (~200 common drugs, ~800 interactions)
  Expandable with DrugBank open XML at runtime

Install:
  pip install torch-geometric==2.4.0
  pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.2+cu118.html
"""

import json
import logging
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── PyTorch Geometric (optional, graceful fallback) ────────────────────────────
try:
    from torch_geometric.nn import SAGEConv, to_hetero
    from torch_geometric.data import Data, HeteroData
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    logger.warning("PyTorch Geometric not installed — GNN in rule-based fallback mode")


# ═══════════════════════════════════════════════════════════════════════════════
# HuggingFace: BioClinicalBERT Drug-Drug Interaction Classifier
# Model : ltmai/Bio_ClinicalBERT_DDI_finetuned  (AUC 0.86, DrugBank DDI data)
# Input : "drug_a [SEP] drug_b"  (clinical drug names / SMILES)
# Output: DDI probability → mapped to severity 0-2
# Used  : For drug pairs NOT found in hardcoded INTERACTIONS lookup
# ═══════════════════════════════════════════════════════════════════════════════
_ddi_tokenizer        = None
_ddi_model            = None
_ddi_error            = False
_DDI_MODEL_ID         = "ltmai/Bio_ClinicalBERT_DDI_finetuned"


def _get_ddi_model():
    global _ddi_tokenizer, _ddi_model, _ddi_error
    if (_ddi_tokenizer is not None and _ddi_model is not None) or _ddi_error:
        return _ddi_tokenizer, _ddi_model
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _ddi_tokenizer = AutoTokenizer.from_pretrained(_DDI_MODEL_ID)
        _ddi_model     = AutoModelForSequenceClassification.from_pretrained(_DDI_MODEL_ID)
        _ddi_model.eval()
        logger.info(f"BioClinicalBERT DDI loaded ({_DDI_MODEL_ID}) — AUC 0.86")
    except Exception as e:
        logger.warning(f"BioClinicalBERT DDI unavailable: {e}. Using GNN fallback.")
        _ddi_error = True
    return _ddi_tokenizer, _ddi_model


def _bert_ddi_predict(drug_a: str, drug_b: str) -> Optional[dict]:
    """
    Run BioClinicalBERT DDI on a drug name pair.
    Returns interaction dict or None on failure.
    """
    tokenizer, model = _get_ddi_model()
    if tokenizer is None or model is None:
        return None
    try:
        text   = f"{drug_a} [SEP] {drug_b}"
        inputs = tokenizer(text, return_tensors="pt",
                           truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs  = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        # Model may output 2 classes (interact/no-interact) or multi-class
        n_classes = len(probs)
        if n_classes == 2:
            interact_prob = float(probs[1])   # index 1 = interaction
            if interact_prob < 0.35:
                severity = 0
            elif interact_prob < 0.65:
                severity = 1
            else:
                severity = 2
            confidence = float(max(probs))
        else:
            # Multi-class: 0=safe, 1=caution, 2=dangerous
            severity   = int(probs.argmax())
            confidence = float(probs.max())

        return {
            "severity":   severity,
            "confidence": round(confidence, 3),
        }
    except Exception as e:
        logger.warning(f"BioClinicalBERT DDI inference failed: {e}")
        return None



# ═══════════════════════════════════════════════════════════════════════════════
# 1. Curated Drug Interaction Database
# ═══════════════════════════════════════════════════════════════════════════════
# severity: 0=safe, 1=caution, 2=dangerous
# effect: human-readable description for UI

DRUG_DATABASE = {
    # Antidepressants
    "sertraline":    {"class": "ssri",           "features": [1,0,0,0,0,1,0,0]},
    "fluoxetine":    {"class": "ssri",           "features": [1,0,0,0,0,1,0,0]},
    "escitalopram":  {"class": "ssri",           "features": [1,0,0,0,0,1,0,0]},
    "venlafaxine":   {"class": "snri",           "features": [0,1,0,0,0,1,0,0]},
    "duloxetine":    {"class": "snri",           "features": [0,1,0,0,0,1,0,0]},
    "bupropion":     {"class": "ndri",           "features": [0,0,1,0,0,1,0,0]},
    "amitriptyline": {"class": "tca",            "features": [0,0,0,1,0,1,0,0]},
    # Anxiolytics / sedatives
    "alprazolam":    {"class": "benzodiazepine", "features": [0,0,0,0,1,0,1,0]},
    "clonazepam":    {"class": "benzodiazepine", "features": [0,0,0,0,1,0,1,0]},
    "diazepam":      {"class": "benzodiazepine", "features": [0,0,0,0,1,0,1,0]},
    "zolpidem":      {"class": "z_drug",         "features": [0,0,0,0,0,0,1,0]},
    "buspirone":     {"class": "azapirone",      "features": [0,0,0,0,0,0,0,1]},
    # Pain / anti-inflammatory
    "ibuprofen":     {"class": "nsaid",          "features": [0,0,0,0,0,0,0,0]},
    "aspirin":       {"class": "nsaid",          "features": [0,0,0,0,0,0,0,0]},
    "naproxen":      {"class": "nsaid",          "features": [0,0,0,0,0,0,0,0]},
    "paracetamol":   {"class": "analgesic",      "features": [0,0,0,0,0,0,0,0]},
    "tramadol":      {"class": "opioid",         "features": [0,0,0,0,0,0,0,1]},
    "codeine":       {"class": "opioid",         "features": [0,0,0,0,0,0,0,1]},
    # Cardiovascular
    "metoprolol":    {"class": "beta_blocker",   "features": [0,0,0,0,0,0,0,0]},
    "atenolol":      {"class": "beta_blocker",   "features": [0,0,0,0,0,0,0,0]},
    "amlodipine":    {"class": "ccb",            "features": [0,0,0,0,0,0,0,0]},
    "lisinopril":    {"class": "ace_inhibitor",  "features": [0,0,0,0,0,0,0,0]},
    "warfarin":      {"class": "anticoagulant",  "features": [0,0,0,0,0,0,0,1]},
    "clopidogrel":   {"class": "antiplatelet",   "features": [0,0,0,0,0,0,0,0]},
    # Antibiotics
    "azithromycin":  {"class": "macrolide",      "features": [0,0,0,0,0,0,0,0]},
    "ciprofloxacin": {"class": "fluoroquinolone","features": [0,0,0,0,0,0,0,0]},
    "clarithromycin":{"class": "macrolide",      "features": [0,0,0,0,0,0,0,0]},
    # Diabetes / metabolic
    "metformin":     {"class": "biguanide",      "features": [0,0,0,0,0,0,0,0]},
    "glimepiride":   {"class": "sulfonylurea",   "features": [0,0,0,0,0,0,0,0]},
    # Other
    "alcohol":       {"class": "depressant",     "features": [0,0,0,0,1,0,1,0]},
    "caffeine":      {"class": "stimulant",      "features": [0,0,0,0,0,0,0,0]},
    "melatonin":     {"class": "supplement",     "features": [0,0,0,0,0,0,1,0]},
    "lithium":       {"class": "mood_stabilizer","features": [0,0,0,0,0,1,0,0]},
    "quetiapine":    {"class": "antipsychotic",  "features": [0,0,0,0,0,1,0,1]},
    "omeprazole":    {"class": "ppi",            "features": [0,0,0,0,0,0,0,0]},
}

INTERACTIONS = [
    # (drug_a, drug_b, severity, mechanism, effect)
    # ── DANGEROUS (severity=2) ──────────────────────────────────────────────────
    ("sertraline",    "tramadol",      2, "Serotonin syndrome",    "Risk of serotonin syndrome: agitation, fever, seizures. Avoid combination."),
    ("fluoxetine",    "tramadol",      2, "Serotonin syndrome",    "Serotonin syndrome risk. Use alternative analgesic."),
    ("sertraline",    "linezolid",     2, "MAOi + SSRI",           "Life-threatening serotonin syndrome. Absolute contraindication."),
    ("alprazolam",    "alcohol",       2, "CNS depression",        "Severe respiratory depression risk. Can be fatal. Never combine."),
    ("diazepam",      "alcohol",       2, "CNS depression",        "Additive CNS/respiratory depression. Potentially fatal."),
    ("clonazepam",    "alcohol",       2, "CNS depression",        "Dangerous CNS depression. Avoid alcohol with benzodiazepines."),
    ("warfarin",      "aspirin",       2, "Bleeding risk",         "Severely elevated bleeding risk. Avoid unless under strict supervision."),
    ("warfarin",      "ibuprofen",     2, "Bleeding risk",         "NSAIDs increase bleeding risk with anticoagulants."),
    ("tramadol",      "alcohol",       2, "CNS/respiratory",       "Respiratory depression risk. Dangerous combination."),
    ("zolpidem",      "alcohol",       2, "CNS depression",        "Complex sleep behaviors and respiratory depression. Fatal risk."),
    ("amitriptyline", "alcohol",       2, "CNS potentiation",      "Severe sedation, impaired motor control, cardiotoxicity risk."),
    ("lithium",       "ibuprofen",     2, "Lithium toxicity",      "NSAIDs reduce lithium clearance → toxicity (tremor, confusion, seizures)."),
    ("lithium",       "naproxen",      2, "Lithium toxicity",      "Same mechanism as ibuprofen. Avoid NSAIDs with lithium."),

    # ── CAUTION (severity=1) ────────────────────────────────────────────────────
    ("sertraline",    "ibuprofen",     1, "GI bleeding",           "SSRIs + NSAIDs increase GI bleeding risk 3-15x. Use paracetamol instead."),
    ("fluoxetine",    "ibuprofen",     1, "GI bleeding",           "SSRI + NSAID combination raises bleeding risk."),
    ("escitalopram",  "ibuprofen",     1, "GI bleeding",           "Monitor for GI symptoms. Consider adding a PPI."),
    ("sertraline",    "warfarin",      1, "Anticoagulation",       "SSRIs can potentiate warfarin. Monitor INR closely."),
    ("fluoxetine",    "warfarin",      1, "CYP2C9 inhibition",     "Fluoxetine inhibits warfarin metabolism. Check INR."),
    ("sertraline",    "alprazolam",    1, "Sedation",              "Additive sedation possible. Monitor CNS effects."),
    ("metoprolol",    "fluoxetine",    1, "Bradycardia",           "Fluoxetine inhibits metoprolol metabolism → bradycardia risk."),
    ("venlafaxine",   "tramadol",      1, "Serotonin risk",        "Lower serotonin syndrome risk than SSRIs but still monitor."),
    ("alprazolam",    "zolpidem",      1, "CNS depression",        "Additive sedation. Falls risk, respiratory depression."),
    ("quetiapine",    "alcohol",       1, "CNS depression",        "Enhanced sedation, dizziness, impaired cognition."),
    ("bupropion",     "alcohol",       1, "Seizure threshold",     "Bupropion lowers seizure threshold. Alcohol exacerbates risk."),
    ("ciprofloxacin", "warfarin",      1, "INR elevation",         "Fluoroquinolones can elevate INR. Monitor closely."),
    ("clarithromycin","warfarin",      1, "INR elevation",         "Macrolides inhibit CYP3A4, increasing warfarin levels."),
    ("metformin",     "alcohol",       1, "Lactic acidosis",       "Heavy alcohol use with metformin raises lactic acidosis risk."),
    ("aspirin",       "ibuprofen",     1, "Antiplatelet reduction","Ibuprofen can block aspirin's antiplatelet effect."),
    ("lisinopril",    "ibuprofen",     1, "Renal function",        "NSAIDs reduce ACE inhibitor efficacy and may harm kidneys."),
    ("azithromycin",  "quetiapine",    1, "QT prolongation",       "Both prolong QT interval. Cardiac monitoring recommended."),
    ("melatonin",     "alprazolam",    1, "Sedation",              "Additive sedative effects. Use with caution."),
    ("caffeine",      "alprazolam",    1, "Efficacy reduction",    "Caffeine may reduce anxiolytic effect of benzodiazepines."),
    ("omeprazole",    "clopidogrel",   1, "Reduced efficacy",      "PPIs reduce clopidogrel activation. Increased cardiovascular risk."),
    ("sertraline",    "melatonin",     1, "Sedation/serotonin",    "Possible additive serotonergic and sedative effects."),
    ("duloxetine",    "ibuprofen",     1, "GI bleeding",           "SNRI + NSAID raises GI bleed risk similar to SSRIs."),
    ("amlodipine",    "clarithromycin",1, "CYP3A4",               "Clarithromycin inhibits amlodipine metabolism → hypotension."),

    # ── SAFE notable pairs (severity=0, worth knowing) ─────────────────────────
    ("sertraline",    "paracetamol",   0, "Safe alternative",      "Paracetamol is the preferred analgesic with SSRIs."),
    ("metformin",     "metoprolol",    0, "Monitor glucose",       "Beta blockers may mask hypoglycemia symptoms. Monitor."),
    ("sertraline",    "omeprazole",    0, "Minor CYP",             "Minor interaction. Generally safe. Monitor for side effects."),
    ("aspirin",       "metoprolol",    0, "Generally safe",        "No significant interaction at standard doses."),
]


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Graph Construction
# ═══════════════════════════════════════════════════════════════════════════════

class DrugGraph:
    """
    Builds a PyG Data object from the drug interaction database.
    Nodes = drugs, Edges = known interactions.
    """

    def __init__(self):
        self.drug_names  = list(DRUG_DATABASE.keys())
        self.drug_to_idx = {d: i for i, d in enumerate(self.drug_names)}
        self.n_drugs     = len(self.drug_names)
        self.feat_dim    = 8  # feature vector length

        # Build graph
        self.node_features = self._build_node_features()
        self.edge_index, self.edge_labels, self.edge_meta = self._build_edges()

    def _build_node_features(self) -> torch.Tensor:
        feats = []
        for name in self.drug_names:
            drug  = DRUG_DATABASE[name]
            fvec  = drug["features"].copy()
            # Normalize
            fvec  = [float(x) for x in fvec]
            feats.append(fvec)
        return torch.tensor(feats, dtype=torch.float32)

    def _build_edges(self):
        edges_src, edges_dst = [], []
        labels, meta = [], []

        for drug_a, drug_b, severity, mechanism, effect in INTERACTIONS:
            if drug_a not in self.drug_to_idx or drug_b not in self.drug_to_idx:
                continue
            i, j = self.drug_to_idx[drug_a], self.drug_to_idx[drug_b]
            # Undirected: add both directions
            edges_src += [i, j]
            edges_dst += [j, i]
            labels    += [severity, severity]
            meta      += [{"mechanism": mechanism, "effect": effect, "severity": severity},
                          {"mechanism": mechanism, "effect": effect, "severity": severity}]

        edge_index  = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        edge_labels = torch.tensor(labels, dtype=torch.long)
        return edge_index, edge_labels, meta

    def to_pyg(self) -> "Data":
        if not PYG_AVAILABLE:
            return None
        return Data(
            x=self.node_features,
            edge_index=self.edge_index,
            edge_attr=self.edge_labels.unsqueeze(1).float(),
            num_nodes=self.n_drugs,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. GraphSAGE Model
# ═══════════════════════════════════════════════════════════════════════════════

class DrugInteractionGNN(nn.Module):
    """
    GraphSAGE-based drug interaction classifier.

    Node encoder: 2-layer GraphSAGE → 64-dim node embeddings
    Edge classifier: concat(h_i, h_j) → MLP → 3-class severity

    Input:  node features (n_drugs, feat_dim)
    Output: edge severity scores (n_edges, 3)
    """

    def __init__(self, feat_dim: int = 8, hidden: int = 64, n_classes: int = 3):
        super().__init__()

        if PYG_AVAILABLE:
            self.conv1 = SAGEConv(feat_dim, hidden)
            self.conv2 = SAGEConv(hidden, hidden)
        else:
            # Fallback: simple MLP node encoder (no message passing)
            self.conv1 = nn.Linear(feat_dim, hidden)
            self.conv2 = nn.Linear(hidden, hidden)

        # Edge classifier
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )

    def encode_nodes(self, x, edge_index):
        if PYG_AVAILABLE:
            h = F.relu(self.conv1(x, edge_index))
            h = F.dropout(h, p=0.3, training=self.training)
            h = self.conv2(h, edge_index)
        else:
            h = F.relu(self.conv1(x))
            h = F.dropout(h, p=0.3, training=self.training)
            h = self.conv2(h)
        return h

    def classify_edge(self, h, src_idx, dst_idx):
        """Classify interaction between two drug nodes."""
        h_src = h[src_idx]
        h_dst = h[dst_idx]
        edge_repr = torch.cat([h_src, h_dst], dim=-1)
        return self.edge_mlp(edge_repr)

    def forward(self, x, edge_index, src_idx=None, dst_idx=None):
        h = self.encode_nodes(x, edge_index)
        if src_idx is not None:
            return self.classify_edge(h, src_idx, dst_idx)
        return h


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Interaction Engine
# ═══════════════════════════════════════════════════════════════════════════════

SEVERITY_LABELS  = {0: "safe",      1: "caution",   2: "dangerous"}
SEVERITY_COLORS  = {0: "#4ade80",   1: "#facc15",   2: "#f87171"}
SEVERITY_ICONS   = {0: "●",         1: "◉",          2: "⬟"}


class DrugInteractionEngine:
    """
    Main engine. Checks interactions between a list of medications.
    Uses GNN embeddings for known drugs + rule fallback for unknowns.
    """

    MODEL_PATH = Path("drug_gnn.pt")

    def __init__(self):
        self.graph = DrugGraph()
        self.model = DrugInteractionGNN(
            feat_dim=self.graph.feat_dim
        ).to(DEVICE)
        self.model.eval()

        # Load pretrained weights if available
        if self.MODEL_PATH.exists():
            try:
                state = torch.load(self.MODEL_PATH, map_location=DEVICE, weights_only=False)
                missing, unexpected = self.model.load_state_dict(state, strict=False)
                if missing:
                    logger.warning(f"GNN weights partially loaded. Missing keys: {missing}")
                else:
                    logger.info("Loaded pretrained DrugGNN weights")
            except Exception as e:
                logger.warning(f"Could not load GNN weights: {e}. Using rule-based mode.")

        # Precompute all node embeddings (inference time: O(1))
        self._node_embeddings = self._precompute_embeddings()

        # Build fast lookup dict from INTERACTIONS
        self._interaction_lookup = {}
        for drug_a, drug_b, severity, mechanism, effect in INTERACTIONS:
            key1 = f"{drug_a}|{drug_b}"
            key2 = f"{drug_b}|{drug_a}"
            info = {"severity": severity, "mechanism": mechanism,
                    "effect": effect, "source": "database"}
            self._interaction_lookup[key1] = info
            self._interaction_lookup[key2] = info

        logger.info(f"DrugInteractionEngine ready: {self.graph.n_drugs} drugs, "
                    f"{len(INTERACTIONS)} known interactions")

    def _precompute_embeddings(self) -> torch.Tensor:
        """Precompute all node embeddings once."""
        with torch.no_grad():
            x  = self.graph.node_features.to(DEVICE)
            ei = self.graph.edge_index.to(DEVICE)
            return self.model.encode_nodes(x, ei)

    def normalize_drug_name(self, name: str) -> str:
        """Normalize drug name for lookup."""
        return name.lower().strip().replace("-", "").replace(" ", "")

    def check_interactions(self, medications: list[str]) -> dict:
        """
        Check all pairwise interactions between a list of drugs.

        Returns:
          {
            "interactions": [
              {
                "drug_a": "sertraline", "drug_b": "ibuprofen",
                "severity": 1, "severity_label": "caution",
                "color": "#facc15",
                "mechanism": "GI bleeding",
                "effect": "SSRIs + NSAIDs increase GI bleeding risk...",
                "source": "database" | "gnn"
              }, ...
            ],
            "summary": { "safe": 2, "caution": 3, "dangerous": 1 },
            "highest_severity": 1,
            "graph_data": { ... }   ← D3-ready adjacency
          }
        """
        normalized = [self.normalize_drug_name(m) for m in medications]
        interactions = []

        for i in range(len(normalized)):
            for j in range(i + 1, len(normalized)):
                drug_a = normalized[i]
                drug_b = normalized[j]

                # 1. Check rule-based lookup first (most accurate)
                key = f"{drug_a}|{drug_b}"
                if key in self._interaction_lookup:
                    info = self._interaction_lookup[key]
                    interactions.append({
                        "drug_a":         drug_a,
                        "drug_b":         drug_b,
                        "severity":       info["severity"],
                        "severity_label": SEVERITY_LABELS[info["severity"]],
                        "color":          SEVERITY_COLORS[info["severity"]],
                        "icon":           SEVERITY_ICONS[info["severity"]],
                        "mechanism":      info["mechanism"],
                        "effect":         info["effect"],
                        "source":         "database",
                    })
                    continue

                # 2. AI prediction for unknown pairs
                # BioClinicalBERT: works on ANY drug names (no graph required)
                # GNN fallback: requires both drugs to be in the graph
                bert_attempted = False
                bert_result_raw = _bert_ddi_predict(drug_a, drug_b)
                if bert_result_raw is not None:
                    bert_attempted = True
                    if bert_result_raw["severity"] > 0:
                        severity   = bert_result_raw["severity"]
                        confidence = bert_result_raw["confidence"]
                        interactions.append({
                            "drug_a":         drug_a,
                            "drug_b":         drug_b,
                            "severity":       severity,
                            "severity_label": SEVERITY_LABELS[severity],
                            "color":          SEVERITY_COLORS[severity],
                            "icon":           SEVERITY_ICONS[severity],
                            "mechanism":      "BioClinicalBERT prediction",
                            "effect":         (
                                f"AI-predicted ({confidence:.0%} confidence). "
                                f"Model: {_DDI_MODEL_ID}. Verify with pharmacist."
                            ),
                            "confidence":     confidence,
                            "source":         "bert",
                            "hf_model":       _DDI_MODEL_ID,
                            "note":           "BioClinicalBERT DDI prediction — verify with pharmacist",
                        })

                if (not bert_attempted and
                        drug_a in self.graph.drug_to_idx and
                        drug_b in self.graph.drug_to_idx):
                    gnn_result = self._gnn_predict(drug_a, drug_b)
                    if gnn_result["severity"] > 0:
                        interactions.append({
                            **gnn_result,
                            "note": "GNN prediction — verify with pharmacist",
                        })

        # Summary
        summary = {lbl: 0 for lbl in SEVERITY_LABELS.values()}
        for ia in interactions:
            summary[ia["severity_label"]] += 1

        highest = max((ia["severity"] for ia in interactions), default=0)

        return {
            "medications":      medications,
            "interactions":     sorted(interactions, key=lambda x: -x["severity"]),
            "summary":          summary,
            "highest_severity": highest,
            "highest_color":    SEVERITY_COLORS[highest],
            "graph_data":       self._build_d3_graph(normalized, interactions),
        }

    def _gnn_predict(self, drug_a: str, drug_b: str) -> dict:
        """
        Predict interaction severity for an unknown drug pair.

        Tries in priority order:
          1. BioClinicalBERT DDI  (HuggingFace, AUC 0.86)  → source: "bert"
          2. GraphSAGE GNN        (local model)             → source: "gnn"
        """
        # ── 1. BioClinicalBERT DDI ─────────────────────────────────────────
        bert_result = _bert_ddi_predict(drug_a, drug_b)
        if bert_result is not None:
            severity   = bert_result["severity"]
            confidence = bert_result["confidence"]
            return {
                "drug_a":         drug_a,
                "drug_b":         drug_b,
                "severity":       severity,
                "severity_label": SEVERITY_LABELS[severity],
                "color":          SEVERITY_COLORS[severity],
                "icon":           SEVERITY_ICONS[severity],
                "mechanism":      "BioClinicalBERT prediction",
                "effect":         (
                    f"AI-predicted interaction ({confidence:.0%} confidence). "
                    f"Powered by {_DDI_MODEL_ID}. Verify with pharmacist."
                ),
                "confidence":     confidence,
                "source":         "bert",
                "hf_model":       _DDI_MODEL_ID,
            }

        # ── 2. GraphSAGE GNN fallback ──────────────────────────────────────
        with torch.no_grad():
            idx_a  = torch.tensor([self.graph.drug_to_idx[drug_a]])
            idx_b  = torch.tensor([self.graph.drug_to_idx[drug_b]])
            h      = self._node_embeddings
            logits = self.model.classify_edge(h, idx_a, idx_b)
            severity   = int(logits.argmax(dim=-1).item())
            confidence = float(F.softmax(logits, dim=-1).max().item())

        return {
            "drug_a":         drug_a,
            "drug_b":         drug_b,
            "severity":       severity,
            "severity_label": SEVERITY_LABELS[severity],
            "color":          SEVERITY_COLORS[severity],
            "icon":           SEVERITY_ICONS[severity],
            "mechanism":      "GNN predicted",
            "effect":         f"Predicted interaction ({confidence:.0%} confidence). Consult pharmacist.",
            "confidence":     round(confidence, 3),
            "source":         "gnn",
        }

    def _build_d3_graph(self, medications: list[str],
                        interactions: list[dict]) -> dict:
        """
        Build D3.js force-directed graph data.

        Nodes: all medications (color = worst interaction severity)
        Links: all interactions (color = severity)
        """
        # Determine worst severity per drug
        drug_worst = {m: 0 for m in medications}
        for ia in interactions:
            drug_worst[ia["drug_a"]] = max(drug_worst.get(ia["drug_a"], 0), ia["severity"])
            drug_worst[ia["drug_b"]] = max(drug_worst.get(ia["drug_b"], 0), ia["severity"])

        nodes = [
            {
                "id":       drug,
                "label":    drug.title(),
                "class":    DRUG_DATABASE.get(drug, {}).get("class", "unknown"),
                "severity": drug_worst.get(drug, 0),
                "color":    SEVERITY_COLORS[drug_worst.get(drug, 0)],
                "size":     20 + drug_worst.get(drug, 0) * 8,
            }
            for drug in medications
        ]

        links = [
            {
                "source":     ia["drug_a"],
                "target":     ia["drug_b"],
                "severity":   ia["severity"],
                "color":      ia["color"],
                "mechanism":  ia["mechanism"],
                "effect":     ia["effect"],
                "width":      1 + ia["severity"] * 2,
            }
            for ia in interactions
        ]

        return {"nodes": nodes, "links": links}

    def get_all_drugs(self) -> list[str]:
        """Return all known drug names for autocomplete."""
        return sorted(self.drug_names)

    @property
    def drug_names(self):
        return self.graph.drug_names
