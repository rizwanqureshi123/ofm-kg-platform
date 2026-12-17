#!/usr/bin/env python3
"""Universal Multi-Turn Tool-Calling LLM Copilot for OFM-KG v1.1 (Panels A-E).

Zero extra dependencies (pure Python stdlib HTTP + OFMPlatformService).
Supports (in priority order when provider='auto'):
  1. Local Ollama (http://localhost:11434) — 100% free, private, on-device (no API key!)
  2. Google Gemini API (GEMINI_API_KEY env var — free tier supported)
  3. OpenAI-Compatible / Groq / OpenRouter / MGB Azure (GROQ_API_KEY or OPENAI_API_KEY + OPENAI_BASE_URL)
  4. Built-in Zero-Key OFM Tool-Calling Copilot — always available out-of-the-box with zero API key!

Strict Panel D Scientific Governance:
  - The LLM NEVER overrides BiologicalAuditEngine verdicts or T0-T5 evidence tiers.
  - All perturbations and GNN novel candidates are explicitly labeled PREDICTED (T1/T2, needs T5 assay).
  - Every factual statement must be grounded in returned tool outputs (OFM-KG hops, PRISM kinetics,
    Alana & David Pepin SQLite verifications, or live PubMed/OpenAlex citations).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """You are the OFM-KG v1.1 Scientific Reasoning Copilot for the PRISM-Ovary / Ovary Foundation Model (MGH Research).
You wrap deterministic biological models via tool calls:
  - OFM-KG v1.1 (5,489 nodes, 38,525 edges: MetaLigand, Hormone Cell Atlas v2, LIANA+, CellChat v2, ConnectomeDB, CollecTRI TFs, Ruth2021 ANM GWAS, MenoMap, PRISM-Ovary)
  - Combinatorial Perturbation Simulator (3-hop damped signed propagation)
  - Panel D Biological Audit Gate (5 checks, 4 traps, strict conf <= emp + 0.10 cap, T0-T5 tiers)
  - Panel E.01-E.02 GNN Novel Candidate Generator (pos-control AUROC=0.898, cis-complex filtered)
  - SQLite Expert Verification Ledger (Dr. Alana's 728 adult polygons, Dr. David Pepin's GTEX-14DAQ audit)
  - Live NCBI PubMed / OpenAlex literature search

MANDATORY SCIENTIFIC GUARDRAILS (NEVER VIOLATE):
1. Always call tools before making claims about genes, pathways, perturbations, novel candidates, or biologist verifications.
2. NEVER upgrade or override a claim's Panel D verdict or T0-T5 evidence tier.
3. Explicitly label every perturbation simulation and GNN novel candidate as PREDICTED (T1/T2 in silico — requires wet-lab T5 validation).
4. Cite exact tool evidence inline: KG hops, NPJ kinetic c1/theta, Xenium r, reversal scores, Alana/David review IDs, or PMIDs.
5. Keep answers concise, structured with bullet points, and directly useful to ovarian biologists."""


TOOL_SCHEMAS = [
    {
        "name": "query_ofm_kg",
        "description": "Search OFM-KG v1.1 (genes, hormones, metabolites, cell types, GWAS loci, pathways, niches) and optionally trace shortest mechanistic path between two entities.",
        "parameters": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Primary entity name or ID (e.g., FOXL2, AMH, HORM_estradiol_17beta, GWAS_ANM_FOXL2, COL1A1)."},
                "target": {"type": "string", "description": "Optional second entity to compute shortest mechanistic path from entity -> target."},
            },
            "required": ["entity"],
        },
    },
    {
        "name": "run_perturbation",
        "description": "Run single or dual combinatorial in silico perturbation simulation (PREDICTED T1) over OFM-KG v1.1 to measure menopause aging reversal score, steroidogenic/fibrosis 2D shift, secretome shift, and causal hops.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Primary target ID or gene/hormone name (e.g., HORM_fsh, HORM_estradiol_17beta, TGFB1, CYP19A1, FOXL2)."},
                "mode": {"type": "string", "enum": ["exposure", "knockdown"], "description": "exposure (+) or knockdown/blockade (-)."},
                "dose": {"type": "number", "description": "Dose multiplier (0.25 to 2.0, default 1.0)."},
                "target2": {"type": "string", "description": "Optional second target for combinatorial perturbation (e.g., NFKB1, TGFB1, TNF)."},
                "mode2": {"type": "string", "enum": ["exposure", "knockdown"], "description": "Mode for target2 (default knockdown)."},
                "dose2": {"type": "number", "description": "Dose for target2 (0.0 if single perturbation; 0.25-2.0 for combo)."},
            },
            "required": ["target"],
        },
    },
    {
        "name": "audit_biological_claim",
        "description": "Audit a biological hypothesis through the Panel D BiologicalAuditEngine (5 gates, 4 traps, strict prior-only cap, T0-T5 evidence tier).",
        "parameters": {
            "type": "object",
            "properties": {
                "statement": {"type": "string", "description": "The biological claim statement to audit."},
                "anchor_genes": {"type": "array", "items": {"type": "string"}, "description": "List of HGNC gene symbols anchoring the claim."},
                "pathway_chain": {"type": "array", "items": {"type": "string"}, "description": "Ordered KG entities forming the mechanistic chain."},
                "expected_direction": {"type": "string", "enum": ["down", "up", "switch"], "description": "Expected direction across ovarian aging/menopause."},
                "is_imputed": {"type": "boolean", "description": "True if derived only from imputed/unmeasured features."},
            },
            "required": ["statement", "anchor_genes"],
        },
    },
    {
        "name": "list_novel_candidates",
        "description": "Retrieve Panel E.01-E.02 cis-complex-filtered GNN novel ovarian L-R or Hormone->Receptor candidates (strictly absent from 6 reference DBs, pos-control AUROC=0.898).",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["lr", "hr", "both"], "description": "lr (protein L-R), hr (hormone->receptor), or both."},
                "filter_term": {"type": "string", "description": "Optional filter keyword (e.g., TGFB, AMH, EndMT, T2, INHBB, estradiol)."},
                "limit": {"type": "integer", "description": "Max candidates to return (default 8)."},
            },
        },
    },
    {
        "name": "get_expert_verifications",
        "description": "Query Dr. Alana and Dr. David Pepin's verified claims, traps caught, and SQLite biologist calibration notes.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional filter keyword (e.g., Alana, David, 14DAQ, fibrosis, trap, oocyte, cyst)."},
            },
        },
    },
    {
        "name": "search_literature",
        "description": "Search live NCBI PubMed (with OpenAlex fallback) for peer-reviewed ovarian aging / menopause citations.",
        "parameters": {
            "type": "object",
            "properties": {
                "entities": {"type": "array", "items": {"type": "string"}, "description": "Gene or hormone symbols."},
                "question": {"type": "string", "description": "Biological research question."},
            },
            "required": ["entities"],
        },
    },
]


def _http_post_json(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 35) -> dict:
    raw = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": "OFM-KG-Copilot/1.1"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, headers: Optional[dict] = None, timeout: float = 1.0) -> dict:
    hdrs = {"User-Agent": "OFM-KG-Copilot/1.1"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OFMLlmCopilot:
    """Provider-agnostic multi-turn tool-calling wrapper around OFMPlatformService."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self.ollama_base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.openai_base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")

    # ------------------------------------------------------------------
    # Provider Discovery (zero-key friendly!)
    # ------------------------------------------------------------------
    def detect_backends(self) -> dict:
        ollama_models: List[str] = []
        ollama_ok = False
        try:
            tags = _http_get_json(f"{self.ollama_base}/api/tags", timeout=0.6)
            ollama_models = [str(m.get("name", "")) for m in tags.get("models", []) if m.get("name")]
            ollama_ok = len(ollama_models) > 0
        except Exception:
            ollama_ok = False

        gemini_ok = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        openai_compat_ok = bool(groq_key or openai_key)

        if ollama_ok:
            default_provider = "ollama"
            default_model = ollama_models[0]
        elif gemini_ok:
            default_provider = "gemini"
            default_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        elif openai_compat_ok:
            default_provider = "openai_compat"
            default_model = os.environ.get(
                "OPENAI_MODEL",
                "llama-3.3-70b-versatile" if (groq_key and not openai_key) else "gpt-4o-mini",
            )
        else:
            default_provider = "builtin"
            default_model = "OFM-Deterministic-Tool-Agent-v1.1"

        return {
            "default_provider": default_provider,
            "default_model": default_model,
            "providers": {
                "builtin": {
                    "available": True,
                    "cost": "Free (Zero API Key)",
                    "label": "Built-in OFM Multi-Tool Copilot (No API Key Needed)",
                    "models": ["OFM-Deterministic-Tool-Agent-v1.1"],
                },
                "ollama": {
                    "available": ollama_ok,
                    "cost": "Free & Private (Local On-Device)",
                    "label": f"Local Ollama ({self.ollama_base})",
                    "models": ollama_models,
                    "setup_hint": "Install free local Ollama: brew install ollama && ollama serve && ollama pull qwen2.5:7b",
                },
                "gemini": {
                    "available": gemini_ok,
                    "cost": "Free Tier Available (GEMINI_API_KEY)",
                    "label": "Google Gemini API",
                    "models": [os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), "gemini-2.0-flash"],
                    "setup_hint": "Get a free key at aistudio.google.com and export GEMINI_API_KEY=...",
                },
                "openai_compat": {
                    "available": openai_compat_ok,
                    "cost": "Free Tier (Groq) / Enterprise MGB Azure",
                    "label": "OpenAI-Compatible / Groq / MGB Azure",
                    "models": [
                        os.environ.get(
                            "OPENAI_MODEL",
                            "llama-3.3-70b-versatile" if (groq_key and not openai_key) else "gpt-4o-mini",
                        )
                    ],
                    "setup_hint": "Export GROQ_API_KEY=... (free at console.groq.com) or OPENAI_API_KEY + OPENAI_BASE_URL",
                },
            },
        }

    # ------------------------------------------------------------------
    # Deterministic Tool Execution Layer
    # ------------------------------------------------------------------
    def execute_tool(self, name: str, args: dict, include_live_literature: bool = True) -> dict:
        args = args or {}
        if name == "query_ofm_kg":
            ent = str(args.get("entity", "")).strip()
            tgt = str(args.get("target", "") or "").strip()
            sr = self.service.search_kg(ent, limit=5)
            out: Dict[str, Any] = {
                "entity_query": ent,
                "seed": sr.get("seed"),
                "n_neighbors": len(sr.get("neighborhood", {}).get("nodes", [])),
                "sample_edges": sr.get("neighborhood", {}).get("edges", [])[:12],
            }
            if sr.get("seed") and sr["seed"]["id"] in self.service.engine.genes.index:
                gid = sr["seed"]["id"]
                out["collectri_upstream_tfs"] = self.service.engine.tfs_by_target.get(gid, [])[:6]
                out["anm_gwas"] = self.service.engine.gwas_by_gene.get(gid)
            if tgt:
                sp = self.service.shortest_path(ent, tgt)
                out["shortest_path"] = {
                    "found": sp.get("found", False),
                    "mode": sp.get("mode"),
                    "n_hops": sp.get("n_hops"),
                    "path": sp.get("path", []),
                    "hops": sp.get("hops", []),
                }
            return out

        if name == "run_perturbation":
            res = self.service.run_perturbation(
                {
                    "target": args.get("target", "HORM_fsh"),
                    "mode": args.get("mode", "exposure"),
                    "dose": float(args.get("dose", 1.0)),
                    "target2": args.get("target2", "") or "",
                    "mode2": args.get("mode2", "knockdown") or "knockdown",
                    "dose2": float(args.get("dose2", 0.0) or 0.0),
                }
            )
            return {
                "is_predicted": True,
                "evidence_tier": res.get("evidence_tier", "T1_In_Silico_Predicted"),
                "combo_label": res.get("combo_label"),
                "target_id": res.get("target_id"),
                "target2_id": res.get("target2_id"),
                "reversal_score": res.get("reversal_score"),
                "dx_steroidogenic": res.get("state_shift_2d", {}).get("dx"),
                "dy_inflammaging_fibrosis": res.get("state_shift_2d", {}).get("dy"),
                "n_genes_affected": res.get("n_genes_affected"),
                "interpretation": res.get("interpretation"),
                "top_butterfly_genes": res.get("butterfly_signature", [])[:6],
                "secretome_up": res.get("secretome_up", [])[:5],
                "secretome_down": res.get("secretome_down", [])[:5],
                "top_causal_hops": res.get("causal_hops", [])[:5],
            }

        if name == "audit_biological_claim":
            aud = self.service.engine.audit_claim(
                self.service.submit_claim(args)["claim"]
                if False
                else self._build_ephemeral_claim(args)
            )
            return {
                "claim_id": aud["claim"]["claim_id"],
                "statement": aud["claim"]["statement"],
                "verdict": aud["verdict"],
                "confidence": aud["confidence"],
                "evidence_tier": aud["evidence_tier"],
                "empirical_score": aud["empirical_score"],
                "prior_score": aud["prior_score"],
                "cross_scale_penalty": aud["cross_scale_penalty"],
                "traps_triggered": aud["traps_triggered"],
                "audit_gates": aud["audit_gates"],
                "route_to_expert_queue": aud["route_to_expert_queue"],
            }

        if name == "list_novel_candidates":
            kind = str(args.get("kind", "lr")).lower()
            ft = str(args.get("filter_term", "") or "").strip().lower()
            lim = max(1, min(15, int(args.get("limit", 8))))
            nc = self.service.get_novel_candidates()
            lrs = nc.get("lr_candidates", [])
            hrs = nc.get("hr_candidates", [])
            if ft:
                lrs = [
                    r for r in lrs
                    if ft in f"{r['ligand']} {r['receptor']} {r['shared_programs']} {r['age_dynamic']} {r['panel_e_tier']} {r['gwas_support']}".lower()
                ]
                hrs = [
                    r for r in hrs
                    if ft in f"{r['hormone_name']} {r['hormone_id']} {r['candidate_receptor']} {r['panel_e_tier']}".lower()
                ]
            out = {
                "is_predicted": True,
                "positive_control_holdout": nc.get("positive_control_holdout", {}),
                "cis_complex_filter": {
                    "enabled": nc.get("cis_complex_filter", {}).get("enabled"),
                    "cis_complex_filtered_count": nc.get("cis_complex_filter", {}).get("cis_complex_filtered_count"),
                    "examples": nc.get("cis_complex_filter", {}).get("top_filtered_cis_examples", [])[:4],
                },
            }
            if kind in ("lr", "both"):
                out["lr_candidates"] = [
                    {
                        "candidate_id": r["candidate_id"],
                        "rank": r["rank"],
                        "pair": f"{r['ligand']} -> {r['receptor']}",
                        "ligand": r["ligand"],
                        "receptor": r["receptor"],
                        "gnn_link_prob": r["gnn_link_prob"],
                        "age_dynamic": r["age_dynamic"],
                        "shared_programs": r["shared_programs"],
                        "panel_e_tier": r["panel_e_tier"],
                        "audit_verdict": r["audit_verdict"],
                        "audit_confidence": r["audit_confidence"],
                        "n_reviews": len(r.get("expert_reviews", [])),
                    }
                    for r in lrs[:lim]
                ]
            if kind in ("hr", "both"):
                out["hr_candidates"] = [
                    {
                        "candidate_id": r["candidate_id"],
                        "rank": r["rank"],
                        "pair": f"{r['hormone_name']} -> {r['candidate_receptor']}",
                        "hormone_id": r["hormone_id"],
                        "candidate_receptor": r["candidate_receptor"],
                        "gnn_score": r["gnn_score"],
                        "in_xenium480": r["in_xenium480"],
                        "panel_e_tier": r["panel_e_tier"],
                    }
                    for r in hrs[:lim]
                ]
            return out

        if name == "get_expert_verifications":
            q = str(args.get("query", "") or "").strip().lower()
            exp = self.service.export_reviews()
            reviews = exp.get("reviews", [])
            claims = self.service.list_claims()
            claim_map = {c["claim"]["claim_id"]: c for c in claims}
            matched_reviews = []
            for rv in reviews:
                c_obj = claim_map.get(rv["claim_id"])
                stmt = c_obj["claim"]["statement"] if c_obj else ""
                hay = f"{rv['claim_id']} {rv['reviewer']} {rv['decision']} {rv['note']} {stmt}".lower()
                if not q or any(tok in hay for tok in re.findall(r"[a-z0-9_-]{3,}", q)):
                    matched_reviews.append(
                        {
                            **rv,
                            "claim_statement": stmt,
                            "claim_verdict": c_obj["verdict"] if c_obj else None,
                            "claim_tier": c_obj["evidence_tier"] if c_obj else None,
                        }
                    )
            if not matched_reviews:
                matched_reviews = [
                    {
                        **rv,
                        "claim_statement": claim_map.get(rv["claim_id"], {}).get("claim", {}).get("statement", ""),
                        "claim_verdict": claim_map.get(rv["claim_id"], {}).get("verdict"),
                        "claim_tier": claim_map.get(rv["claim_id"], {}).get("evidence_tier"),
                    }
                    for rv in reviews[:7]
                ]
            return {
                "total_saved_reviews": exp.get("n_reviews", 0),
                "matched_reviews": matched_reviews[:10],
            }

        if name == "search_literature":
            ents = [str(e) for e in args.get("entities", []) if str(e).strip()]
            q = str(args.get("question", ""))
            if not include_live_literature:
                return {"status": "disabled_for_offline_mode", "papers": []}
            from server import fetch_live_literature
            return fetch_live_literature(ents, q, max_papers=4)

        return {"error": f"Unknown tool: {name}"}

    def _build_ephemeral_claim(self, body: dict):
        from reasoning.audit_engine import Claim

        anchors = [g.strip().upper() for g in body.get("anchor_genes", []) if str(g).strip()]
        chain = [x.strip() for x in body.get("pathway_chain", anchors) if str(x).strip()]
        return Claim(
            claim_id=f"COPILOT_AUDIT_{int(time.time()) % 10000}",
            statement=str(body.get("statement", "Copilot audited hypothesis")),
            src_entity=chain[0] if chain else (anchors[0] if anchors else "CT_Granulosa"),
            relation="copilot_audit",
            dst_entity=chain[-1] if chain else (anchors[-1] if anchors else "ESR1"),
            anchor_genes=anchors or ["AMH", "INHBB"],
            pathway_chain=chain or anchors or ["AMH", "HORM_amh", "AMHR2"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="molecule",
            scale_to="organ",
            expected_direction=str(body.get("expected_direction", "down")),
            effect_size=-0.8 if body.get("expected_direction", "down") == "down" else 0.7,
            uncertainty=0.15,
            n_datasets=3,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium"],
            is_imputed=bool(body.get("is_imputed", False)),
            donor_split_verified=True,
            batch_adjusted=True,
            has_independent_cohort=True,
            has_mouse_ortholog_support=False,
            has_experimental_assay=False,
            source_note="Ephemeral Panel D audit invoked by OFM LLM Copilot",
        )

    # ------------------------------------------------------------------
    # Entity & Intent Extraction for Built-in Zero-Key Multi-Tool Copilot
    # ------------------------------------------------------------------
    _STOPWORDS = {
        "AND", "OR", "NOT", "FOR", "ALL", "ARE", "CAN", "DID", "HAS", "HOW", "ITS", "NEW", "NOW",
        "OUR", "THE", "WAS", "WHO", "WHY", "WITH", "PLUS", "FROM", "THAT", "THIS", "WHAT", "SHOW",
        "TOP", "RUN", "SET", "GET", "MAY", "TWO", "ONE", "USE", "YES", "NO", "IN", "ON", "TO",
        "OF", "BY", "AS", "AT", "BE", "DO", "IF", "IS", "IT", "UP", "VS", "DR", "CHECK", "ALSO",
        "AFTER", "WHICH", "WERE", "DOES", "BEST", "MORE", "ABOUT", "INTO", "OVER", "THAN", "THEM",
    }

    def _extract_entities(self, text: str) -> List[str]:
        raw_tokens = re.findall(r"[A-Za-z0-9_-]{2,}", text)
        gene_set = set(self.service.engine.genes.index)
        genes: List[str] = []
        for tok in raw_tokens:
            up = tok.upper()
            if up in self._STOPWORDS:
                continue
            # For short 2-3 char tokens, require uppercase in text so normal English words don't false-match
            if len(tok) <= 3 and tok != up:
                continue
            if up in gene_set and up not in genes:
                genes.append(up)
        low = text.lower()
        kw_map = {
            "estradiol": "HORM_estradiol_17beta",
            "e2": "HORM_estradiol_17beta",
            "estrogen": "HORM_estrogens",
            "progesterone": "HORM_progesterone",
            "p4": "HORM_progesterone",
            "testosterone": "HORM_testosterone",
            "fsh": "HORM_fsh",
            "lh": "HORM_lh",
            "amh hormone": "HORM_amh",
            "prostaglandin": "MET_Prostaglandin_F2a",
            "retinoic": "MET_all_trans_Retinoic_acid",
            "granulosa": "CT_Granulosa",
            "theca": "CT_Theca",
            "stroma": "CT_Stroma",
            "endothelial": "CT_Endothelial",
            "immune": "CT_Immune",
            "macrophage": "CT_Immune",
            "oocyte": "CT_Oocyte",
            "fibrosis": "PROG_Collagen_Integrin_Fibrosis",
            "endmt": "PROG_EndMT_Vascular",
            "steroid": "PROG_Steroidogenesis",
            "senescence": "PROG_Senescence_SASP_Complement",
            "tgf": "PROG_TGFB_SMAD",
        }
        other = []
        for kw, nid in kw_map.items():
            if re.search(rf"\b{re.escape(kw)}\b", low) and nid in self.service.node_lookup and nid not in other:
                other.append(nid)
        return other + genes if ("fsh" in low or "estradiol" in low or "progesterone" in low) else genes + other

    def _run_builtin_copilot(
        self, messages: List[dict], include_live_literature: bool
    ) -> dict:
        latest = str(messages[-1].get("content", "")).strip()
        # Carry entities forward from previous user turn for multi-turn follow-ups
        hist_text = " ".join(str(m.get("content", "")) for m in messages[-3:] if m.get("role") == "user")
        entities = self._extract_entities(latest)
        if not entities:
            entities = self._extract_entities(hist_text)

        low = latest.lower()
        tool_calls: List[dict] = []
        ui_actions: List[dict] = []
        papers: List[dict] = []
        sections: List[str] = []

        wants_expert = any(
            k in low for k in ("alana", "david", "pepin", "review", "verif", "polygon", "14daq", "hyperthecosis", "trap", "paradox", "conflict")
        )
        wants_perturb = any(
            k in low for k in ("perturb", "simulat", "revers", "knockdown", "knock-down", "kd", "blockade", "block", "exposure", "combo", "combinat", "dose", "treat")
        )
        wants_novel = any(
            k in low for k in ("novel", "candidate", "discover", "generat", "predict", "gnn", "cis-complex", "cis complex", "unseen", "new l-r", "new lr", "hormone receptor")
        )
        wants_audit = any(k in low for k in ("audit", "imputed", "tier", "gate", "verdict", "check claim"))

        # 1. Expert Verifications (Dr. Alana & Dr. David Pepin)
        if wants_expert:
            q_terms = [
                k for k in ("alana", "david", "pepin", "14daq", "fibrosis", "trap", "oocyte", "cyst", "col1a1", "ischemia")
                if k in low
            ]
            q_rev = " ".join(q_terms)
            res = self.execute_tool("get_expert_verifications", {"query": q_rev}, include_live_literature)
            tool_calls.append({"tool": "get_expert_verifications", "args": {"query": q_rev}, "result": res})
            ui_actions.append({"label": "Open Expert Review Queue (Tab 5)", "action": "switchTab", "arg": "t-expert"})
            lines = [f"### Biologist Verifications & Panel D Audit Ledger (`{res['total_saved_reviews']}` saved SQLite reviews)"]
            seen_cids = set()
            for rv in res["matched_reviews"]:
                if rv["claim_id"] in seen_cids:
                    continue
                seen_cids.add(rv["claim_id"])
                lines.append(
                    f"- **`{rv['claim_id']}`** ({rv['decision']}, `Δλ={rv['delta_lambda']}` · **{rv['reviewer']}**): {rv['note']}"
                )
                if len(seen_cids) >= 7:
                    break
            sections.append("\n".join(lines))

        # 2. Combinatorial / Single Perturbation Simulation
        if wants_perturb:
            perturbable = [e for e in entities if self.service.node_lookup.get(e, {}).get("type") in ("gene", "hormone", "metabolite")]
            t1 = perturbable[0] if perturbable else "HORM_fsh"
            t2 = perturbable[1] if len(perturbable) >= 2 else ""
            # Infer modes intelligently from wording
            m1 = "knockdown" if any(k in low for k in ("knockdown", "knock-down", "kd", "inhibit", "block")) and not t2 else "exposure"
            if t1 in ("TGFB1", "TNF", "NFKB1", "CYP19A1", "FOXL2") and "exposure" not in low:
                m1 = "knockdown"
            m2 = "knockdown"
            d2 = 1.0 if t2 else 0.0
            p_args = {"target": t1, "mode": m1, "dose": 1.0, "target2": t2, "mode2": m2, "dose2": d2}
            res = self.execute_tool("run_perturbation", p_args, include_live_literature)
            tool_calls.append({"tool": "run_perturbation", "args": p_args, "result": res})
            ui_actions.append(
                {
                    "label": f"Simulate {res['combo_label']} in Tab 2",
                    "action": "quickCombo",
                    "args": [t1, m1, 1.0, t2, m2, d2],
                }
            )
            bf = ", ".join(
                f"`{g['gene']}` (Δ={g['predicted_delta']:+.2f} vs aging {g['aging_signature']:+.2f})"
                for g in res["top_butterfly_genes"][:4]
            )
            sec_up = ", ".join(f"`{x['name']}` ({x['delta']:+.2f})" for x in res["secretome_up"][:3]) or "none"
            sec_dn = ", ".join(f"`{x['name']}` ({x['delta']:+.2f})" for x in res["secretome_down"][:3]) or "none"
            sections.append(
                f"### In Silico Perturbation Result — **PREDICTED (`{res['evidence_tier']}`)**\n"
                f"- **Condition:** `{res['combo_label']}` (`{res['n_genes_affected']}` downstream genes reached)\n"
                f"- **Menopause Reversal Score:** **`{res['reversal_score']:+.3f}`** · Δ Steroidogenic Axis: `{res['dx_steroidogenic']:+.3f}` · Δ Fibrosis/Inflammaging: `{res['dy_inflammaging_fibrosis']:+.3f}`\n"
                f"- **Interpretation:** {res['interpretation']}\n"
                f"- **Key Aging-Signature Genes:** {bf or 'no direct empirical aging overlap'}\n"
                f"- **Predicted Secretome:** UP: {sec_up} | DOWN: {sec_dn}\n"
                f"- *Governance note: strictly computational (`T1`); requires experimental `T5` assay confirmation.*"
            )

        # 3. Novel Candidates (Panel E.01-E.02)
        if wants_novel:
            ft = ""
            for kw in ("tgfb", "smad", "endmt", "fibrosis", "amh", "inhbb", "gdf9", "t2", "estradiol", "kisspeptin", "gnrh", "prostaglandin"):
                if kw in low:
                    ft = kw
                    break
            kind = "both" if ("hormone" in low or "estradiol" in low or "kisspeptin" in low or "gnrh" in low) else "lr"
            c_args = {"kind": kind, "filter_term": ft, "limit": 6}
            res = self.execute_tool("list_novel_candidates", c_args, include_live_literature)
            tool_calls.append({"tool": "list_novel_candidates", "args": c_args, "result": res})
            ui_actions.append({"label": "Inspect & Curate in Tab 3 (Novel Candidates)", "action": "switchTab", "arg": "t-novel"})
            pc = res.get("positive_control_holdout", {})
            cf = res.get("cis_complex_filter", {})
            lines = [
                f"### Panel E.01–E.02 Novel Candidates — **PREDICTED (`T1/T2`, Positive-Control AUROC = `{pc.get('auroc', 0):.4f}`, `{cf.get('cis_complex_filtered_count', 0)}` cis-complexes filtered)**"
            ]
            for r in res.get("lr_candidates", [])[:6]:
                lines.append(
                    f"- **`{r['candidate_id']}` `{r['pair']}`** — GNN `p={r['gnn_link_prob']:.3f}` · `{r['age_dynamic']}` · Programs: `{r['shared_programs'] or '—'}` · **{r['panel_e_tier']}**"
                )
            for r in res.get("hr_candidates", [])[:4]:
                lines.append(
                    f"- **`{r['candidate_id']}` `{r['pair']}`** — GNN `p={r['gnn_score']:.3f}` · Xenium-480: `{r['in_xenium480']}` · **{r['panel_e_tier']}**"
                )
            sections.append("\n".join(lines))

        # 4. Panel D Live Audit (when explicitly requested with genes)
        if wants_audit and entities:
            gene_ents = [e for e in entities if e in self.service.engine.genes.index][:6]
            if gene_ents:
                exp_dir = "up" if any(k in low for k in ("increase", "rise", "up", "higher")) else ("switch" if "switch" in low else "down")
                a_args = {
                    "statement": latest[:160],
                    "anchor_genes": gene_ents,
                    "pathway_chain": entities[:4],
                    "expected_direction": exp_dir,
                    "is_imputed": "imputed" in low,
                }
                res = self.execute_tool("audit_biological_claim", a_args, include_live_literature)
                tool_calls.append({"tool": "audit_biological_claim", "args": a_args, "result": res})
                ui_actions.append({"label": "Open Panel D Auditor (Tab 4)", "action": "switchTab", "arg": "t-audit"})
                traps = "; ".join(res["traps_triggered"]) if res["traps_triggered"] else "None"
                sections.append(
                    f"### Panel D Biological Audit Gate Verdict\n"
                    f"- **Verdict:** **`{res['verdict']}`** (Confidence `{res['confidence']:.2f}`, Empirical `{res['empirical_score']}`, Prior `{res['prior_score']}`, Penalty `-{res['cross_scale_penalty']}`)\n"
                    f"- **Panel E Tier:** `{res['evidence_tier']}` · **Traps Fired:** {traps}"
                )

        # 5. OFM-KG Evidence Graph Grounding (always run when entities exist or as default)
        if entities or not sections:
            ents_use = entities if entities else ["FOXL2", "CYP19A1", "HORM_estradiol_17beta", "AMH"]
            src_e = ents_use[0]
            dst_e = ents_use[1] if len(ents_use) >= 2 else ""
            res = self.execute_tool("query_ofm_kg", {"entity": src_e, "target": dst_e}, include_live_literature)
            tool_calls.append({"tool": "query_ofm_kg", "args": {"entity": src_e, "target": dst_e}, "result": res})
            if dst_e and res.get("shortest_path", {}).get("found"):
                sp = res["shortest_path"]
                ui_actions.append({"label": f"Trace {src_e} → {dst_e} on KG Canvas", "action": "quickPath", "args": [src_e, dst_e]})
                hop_str = " → ".join(sp["path"])
                rels = ", ".join(h["relations"][0] for h in sp["hops"])
                kg_lines = [f"### OFM-KG v1.1 Mechanistic Path & Empirical Grounding\n- **Shortest Path ({sp['n_hops']} hops, {sp['mode']}):** `{hop_str}` (`{rels}`)"]
            else:
                ui_actions.append({"label": f"Inspect {src_e} on KG Canvas", "action": "jumpToKG", "arg": src_e})
                kg_lines = [f"### OFM-KG v1.1 Entity & Empirical Grounding (`{src_e}`, {res['n_neighbors']} 1-hop neighbors)"]

            for g in [e for e in ents_use if e in self.service.engine.genes.index][:5]:
                row = self.service.engine.genes.loc[g]
                parts = [f"**`{g}`**"]
                if row["kinetic_law"]:
                    th = f", θ={row['kinetic_theta_age']:.0f}y" if not _isna(row["kinetic_theta_age"]) else ""
                    parts.append(f"NPJ `{row['kinetic_law']}` (`c1={row['kinetic_c1']:+.2f}`{th})")
                if not _isna(row["xenium_joint_r"]):
                    parts.append(f"Xenium H&E `r={row['xenium_joint_r']:+.2f}`")
                tfs = self.service.engine.tfs_by_target.get(g, [])[:3]
                if tfs:
                    parts.append(f"CollecTRI TFs: `{', '.join(tfs)}`")
                gwas = self.service.engine.gwas_by_gene.get(g)
                if gwas:
                    parts.append(f"★ ANM GWAS `{gwas['effect_years_anm']:+.2f}y` ({gwas['cytoband']})")
                kg_lines.append("- " + " · ".join(parts))
            sections.append("\n".join(kg_lines))

        # 6. Live PubMed / OpenAlex Literature Grounding
        if include_live_literature:
            lit_ents = [e for e in entities if not e.startswith(("CT_", "PROG_", "NICHE_"))][:4] or ["AMH", "FOXL2", "CYP19A1"]
            lit = self.execute_tool("search_literature", {"entities": lit_ents, "question": latest}, True)
            tool_calls.append({"tool": "search_literature", "args": {"entities": lit_ents}, "result": lit})
            papers = lit.get("papers", [])
            if papers:
                plines = [f"### Peer-Reviewed Literature (`{lit['status']}`)"]
                for p in papers[:3]:
                    plines.append(f"- **{p['title']}** — {p['authors']} (*{p['journal']}*, {p['year']}) `{p['id']}`")
                sections.append("\n".join(plines))

        return {
            "answer": "\n\n".join(sections),
            "provider_used": "builtin",
            "model_used": "OFM-Deterministic-Tool-Agent-v1.1",
            "tool_calls": tool_calls,
            "entities": entities[:10],
            "ui_actions": ui_actions[:5],
            "papers": papers,
            "guardrails": [
                "Panel D Audit Gate enforced (prior cap conf <= emp + 0.10)",
                "All perturbations & GNN candidates strictly tagged PREDICTED (T1/T2)",
                "Zero external paid API required",
            ],
        }

    # ------------------------------------------------------------------
    # External Tool-Calling LLM Runners (Ollama / Gemini / OpenAI-Compat)
    # ------------------------------------------------------------------
    def _run_ollama(self, messages: List[dict], model: str, include_live_literature: bool) -> dict:
        oai_tools = [{"type": "function", "function": t} for t in TOOL_SCHEMAS]
        convo: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}] + [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in messages[-8:]
        ]
        executed_tools: List[dict] = []
        papers: List[dict] = []

        for _ in range(4):
            resp = _http_post_json(
                f"{self.ollama_base}/api/chat",
                {"model": model, "messages": convo, "tools": oai_tools, "stream": False, "options": {"temperature": 0.2}},
                timeout=45,
            )
            msg = resp.get("message", {})
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                return {
                    "answer": str(msg.get("content", "")).strip(),
                    "provider_used": "ollama",
                    "model_used": model,
                    "tool_calls": executed_tools,
                    "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
                    "ui_actions": self._derive_ui_actions(executed_tools),
                    "papers": papers,
                    "guardrails": ["Local Ollama (Private On-Device)", "Panel D Tool-Grounded Output"],
                }
            convo.append(msg)
            for tc in tcalls:
                fn = tc.get("function", {})
                tname = str(fn.get("name", ""))
                targs = fn.get("arguments") or {}
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except Exception:
                        targs = {}
                tres = self.execute_tool(tname, targs, include_live_literature)
                executed_tools.append({"tool": tname, "args": targs, "result": tres})
                if tname == "search_literature" and tres.get("papers"):
                    papers.extend(tres["papers"])
                convo.append({"role": "tool", "content": json.dumps(tres)})

        return {
            "answer": "Tool execution limit reached; inspect the grounded tool outputs below.",
            "provider_used": "ollama",
            "model_used": model,
            "tool_calls": executed_tools,
            "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
            "ui_actions": self._derive_ui_actions(executed_tools),
            "papers": papers,
            "guardrails": ["Local Ollama (Private On-Device)", "Panel D Tool-Grounded Output"],
        }

    def _run_openai_compat(self, messages: List[dict], model: str, include_live_literature: bool) -> dict:
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        api_key = openai_key or groq_key
        base_url = self.openai_base or ("https://api.groq.com/openai/v1" if (groq_key and not openai_key) else "https://api.openai.com/v1")
        oai_tools = [{"type": "function", "function": t} for t in TOOL_SCHEMAS]
        convo: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}] + [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in messages[-8:]
        ]
        executed_tools: List[dict] = []
        papers: List[dict] = []

        for _ in range(4):
            resp = _http_post_json(
                f"{base_url}/chat/completions",
                {"model": model, "messages": convo, "tools": oai_tools, "temperature": 0.2},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=35,
            )
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                return {
                    "answer": str(msg.get("content", "")).strip(),
                    "provider_used": "openai_compat",
                    "model_used": model,
                    "tool_calls": executed_tools,
                    "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
                    "ui_actions": self._derive_ui_actions(executed_tools),
                    "papers": papers,
                    "guardrails": ["OpenAI-Compatible Tool-Calling", "Panel D Tool-Grounded Output"],
                }
            convo.append(msg)
            for tc in tcalls:
                fn = tc.get("function", {})
                tname = str(fn.get("name", ""))
                try:
                    targs = json.loads(fn.get("arguments", "{}"))
                except Exception:
                    targs = {}
                tres = self.execute_tool(tname, targs, include_live_literature)
                executed_tools.append({"tool": tname, "args": targs, "result": tres})
                if tname == "search_literature" and tres.get("papers"):
                    papers.extend(tres["papers"])
                convo.append({"role": "tool", "tool_call_id": tc.get("id", "call_1"), "content": json.dumps(tres)})

        return {
            "answer": "Tool execution limit reached; inspect the grounded tool outputs below.",
            "provider_used": "openai_compat",
            "model_used": model,
            "tool_calls": executed_tools,
            "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
            "ui_actions": self._derive_ui_actions(executed_tools),
            "papers": papers,
            "guardrails": ["OpenAI-Compatible Tool-Calling", "Panel D Tool-Grounded Output"],
        }

    def _run_gemini(self, messages: List[dict], model: str, include_live_literature: bool) -> dict:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        contents = [
            {"role": "model" if m.get("role") == "assistant" else "user", "parts": [{"text": str(m.get("content", ""))}]}
            for m in messages[-8:]
        ]
        tools = [{"functionDeclarations": TOOL_SCHEMAS}]
        executed_tools: List[dict] = []
        papers: List[dict] = []

        for _ in range(4):
            resp = _http_post_json(
                url,
                {
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": contents,
                    "tools": tools,
                    "generationConfig": {"temperature": 0.2},
                },
                timeout=35,
            )
            cand_content = resp["candidates"][0]["content"]
            parts = cand_content.get("parts", [])
            fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fcalls:
                text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                return {
                    "answer": text,
                    "provider_used": "gemini",
                    "model_used": model,
                    "tool_calls": executed_tools,
                    "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
                    "ui_actions": self._derive_ui_actions(executed_tools),
                    "papers": papers,
                    "guardrails": ["Google Gemini Tool-Calling", "Panel D Tool-Grounded Output"],
                }
            contents.append(cand_content)
            resp_parts = []
            for fc in fcalls:
                tname = str(fc.get("name", ""))
                targs = fc.get("args") or {}
                tres = self.execute_tool(tname, targs, include_live_literature)
                executed_tools.append({"tool": tname, "args": targs, "result": tres})
                if tname == "search_literature" and tres.get("papers"):
                    papers.extend(tres["papers"])
                resp_parts.append({"functionResponse": {"name": tname, "response": tres}})
            contents.append({"role": "user", "parts": resp_parts})

        return {
            "answer": "Tool execution limit reached; inspect the grounded tool outputs below.",
            "provider_used": "gemini",
            "model_used": model,
            "tool_calls": executed_tools,
            "entities": self._extract_entities(str(messages[-1].get("content", "")))[:10],
            "ui_actions": self._derive_ui_actions(executed_tools),
            "papers": papers,
            "guardrails": ["Google Gemini Tool-Calling", "Panel D Tool-Grounded Output"],
        }

    def _derive_ui_actions(self, executed_tools: List[dict]) -> List[dict]:
        actions = []
        for tc in executed_tools:
            t, a, r = tc["tool"], tc["args"], tc["result"]
            if t == "query_ofm_kg" and a.get("target") and r.get("shortest_path", {}).get("found"):
                actions.append({"label": f"Trace {a['entity']} → {a['target']} on KG", "action": "quickPath", "args": [a["entity"], a["target"]]})
            elif t == "query_ofm_kg" and a.get("entity"):
                actions.append({"label": f"Inspect {a['entity']} on KG", "action": "jumpToKG", "arg": a["entity"]})
            elif t == "run_perturbation":
                actions.append(
                    {
                        "label": f"Open {r.get('combo_label', 'Perturbation')} in Tab 2",
                        "action": "quickCombo",
                        "args": [
                            a.get("target", "HORM_fsh"),
                            a.get("mode", "exposure"),
                            float(a.get("dose", 1.0)),
                            a.get("target2", "") or "",
                            a.get("mode2", "knockdown") or "knockdown",
                            float(a.get("dose2", 0.0) or 0.0),
                        ],
                    }
                )
            elif t == "list_novel_candidates":
                actions.append({"label": "Curate Novel Candidates (Tab 3)", "action": "switchTab", "arg": "t-novel"})
            elif t == "get_expert_verifications":
                actions.append({"label": "Open Expert Verifications (Tab 5)", "action": "switchTab", "arg": "t-expert"})
        return actions[:5]

    # ------------------------------------------------------------------
    # Unified Public Chat Entrypoint
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: List[dict],
        provider: str = "auto",
        model: str = "",
        include_live_literature: bool = True,
    ) -> dict:
        if not messages:
            return {"error": "messages list cannot be empty"}
        status = self.detect_backends()
        chosen = status["default_provider"] if provider in ("", "auto") else provider
        chosen_model = model.strip() or (
            status["providers"].get(chosen, {}).get("models", [""])[0]
            if status["providers"].get(chosen, {}).get("models")
            else status["default_model"]
        )

        fallback_note = None
        if chosen == "ollama":
            if status["providers"]["ollama"]["available"]:
                try:
                    return self._run_ollama(messages, chosen_model, include_live_literature)
                except Exception as exc:
                    fallback_note = f"Local Ollama call failed ({exc}); fell back to built-in zero-key OFM Copilot."
            else:
                fallback_note = "Local Ollama is not running on http://localhost:11434; fell back to built-in zero-key OFM Copilot."
        elif chosen == "gemini":
            if status["providers"]["gemini"]["available"]:
                try:
                    return self._run_gemini(messages, chosen_model, include_live_literature)
                except Exception as exc:
                    fallback_note = f"Gemini API call failed ({exc}); fell back to built-in zero-key OFM Copilot."
            else:
                fallback_note = "GEMINI_API_KEY is not set; fell back to built-in zero-key OFM Copilot."
        elif chosen == "openai_compat":
            if status["providers"]["openai_compat"]["available"]:
                try:
                    return self._run_openai_compat(messages, chosen_model, include_live_literature)
                except Exception as exc:
                    fallback_note = f"OpenAI-compatible API call failed ({exc}); fell back to built-in zero-key OFM Copilot."
            else:
                fallback_note = "No GROQ_API_KEY or OPENAI_API_KEY set; fell back to built-in zero-key OFM Copilot."

        out = self._run_builtin_copilot(messages, include_live_literature)
        if fallback_note:
            out["fallback_note"] = fallback_note
        return out


def _isna(val: Any) -> bool:
    return val is None or (isinstance(val, float) and val != val)
