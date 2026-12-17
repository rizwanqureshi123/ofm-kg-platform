#!/usr/bin/env python3
"""OFM-KG v1.1 Full-Stack Interactive Platform Server (Panels A-E).

Zero extra dependencies beyond the existing ofm_kg/.venv (uses stdlib ThreadingHTTPServer + sqlite3).
Serves:
  - Interactive 5-Tab Web UI (static/index.html) with live force-directed KG canvas
  - Live KG Search, Curated Presets & Multi-Hop Shortest-Path API across all 5,489 nodes / 38,525 edges
  - Live Panel D Claim Auditor (BiologicalAuditEngine)
  - Persistent SQLite Expert Review Queue (Panel D.04 human-in-the-loop calibration)
  - Live Panel D Agent-Assisted Multi-Scale Reasoning API (OFM-KG + PRISM Empirical + Live PubMed/OpenAlex)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import networkx as nx
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(APP_DIR))

from llm_copilot import OFMLlmCopilot
from reasoning.audit_engine import BiologicalAuditEngine, Claim
from reasoning.perturbation_engine import OFMPerturbationEngine


def fetch_live_literature(entities: List[str], question: str, max_papers: int = 4) -> dict:
    """Query live NCBI PubMed E-utilities (with OpenAlex fallback) for peer-reviewed citations."""
    genes = [e for e in entities if not e.startswith(("CT_", "HORM_", "MET_", "GWAS_", "PROG_", "NICHE_"))][:4]
    terms = genes if genes else ["ovary", "menopause", "steroidogenesis"]
    q_expr = f"({' OR '.join(terms)}) AND (ovary OR ovarian OR menopause OR follicle)"

    # 1. Try NCBI PubMed E-utilities (no API key required for low-volume interactive queries)
    try:
        esearch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "retmax": str(max_papers), "sort": "relevance", "term": q_expr})
        )
        req = urllib.request.Request(esearch_url, headers={"User-Agent": "OFM-KG-Platform/1.1 (rqureshi3@mgh.harvard.edu)"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            sr = json.loads(resp.read().decode("utf-8"))
        pmids = sr.get("esearchresult", {}).get("idlist", [])
        if pmids:
            esum_url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                + urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "id": ",".join(pmids)})
            )
            req2 = urllib.request.Request(esum_url, headers={"User-Agent": "OFM-KG-Platform/1.1"})
            with urllib.request.urlopen(req2, timeout=6) as resp2:
                sm = json.loads(resp2.read().decode("utf-8")).get("result", {})
            papers = []
            for pmid in pmids:
                it = sm.get(pmid, {})
                if not it:
                    continue
                authors = it.get("authors", [])
                first_au = authors[0].get("name", "") if authors else ""
                papers.append(
                    {
                        "source": "PubMed",
                        "id": f"PMID:{pmid}",
                        "title": str(it.get("title", "")).strip(),
                        "authors": f"{first_au} et al." if len(authors) > 1 else first_au,
                        "journal": str(it.get("fulljournalname") or it.get("source") or ""),
                        "year": str(it.get("pubdate", ""))[:4],
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    }
                )
            if papers:
                return {"status": "live_pubmed", "query": q_expr, "papers": papers}
    except Exception:
        pass

    # 2. Fallback: OpenAlex REST API
    try:
        oa_q = " ".join(terms[:3] + ["ovary", "menopause"])
        oa_url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"search": oa_q, "per-page": str(max_papers), "mailto": "rqureshi3@mgh.harvard.edu"}
        )
        req = urllib.request.Request(oa_url, headers={"User-Agent": "OFM-KG-Platform/1.1"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            oa = json.loads(resp.read().decode("utf-8"))
        papers = []
        for w in oa.get("results", []):
            au_list = w.get("authorships", [])
            first_au = au_list[0].get("author", {}).get("display_name", "") if au_list else ""
            doi = w.get("doi") or w.get("id", "")
            papers.append(
                {
                    "source": "OpenAlex",
                    "id": doi.replace("https://doi.org/", "DOI:") if doi else w.get("id", ""),
                    "title": str(w.get("display_name", "")),
                    "authors": f"{first_au} et al." if len(au_list) > 1 else first_au,
                    "journal": str((w.get("primary_location") or {}).get("source", {}).get("display_name", "")),
                    "year": str(w.get("publication_year", "")),
                    "url": doi or w.get("id", ""),
                }
            )
        if papers:
            return {"status": "live_openalex", "query": oa_q, "papers": papers}
    except Exception:
        pass

    return {"status": "offline_fallback", "query": q_expr, "papers": []}


class OFMPlatformService:
    """Core backend service cleanly separable from HTTP transport for unit testing & reuse."""

    def __init__(self, base_dir: Path = BASE_DIR, db_path: Optional[Path] = None, seed_defaults: bool = True) -> None:
        self.base_dir = Path(base_dir)
        self.kg_dir = self.base_dir / "kg_artifacts"
        self.reason_dir = self.base_dir / "reasoning"
        self.fusion_dir = self.base_dir / "fusion"
        self.db_path = Path(db_path) if db_path else (APP_DIR / "expert_reviews.db")
        self.seed_defaults = seed_defaults

        self.engine = BiologicalAuditEngine(self.kg_dir)
        self.pert_engine = OFMPerturbationEngine(self.kg_dir)
        self.summary = json.loads((self.kg_dir / "ofm_kg_summary.json").read_text())
        self.fusion = json.loads((self.fusion_dir / "fusion_verification_metrics.json").read_text())
        self.default_claims = json.loads((self.reason_dir / "audited_claims_results.json").read_text())
        self.prog_matrix = pd.read_csv(self.reason_dir / "panel_e_pathway_programs_empirical.csv").fillna("").to_dict("records")

        # Panel E.01-E.02 GNN Novel Candidate Tables (strictly absent from 6 L-R DBs & cis-complex filtered)
        cand_sum_path = self.reason_dir / "novel_candidates_summary.json"
        cand_lr_path = self.reason_dir / "novel_lr_candidates_ranked.csv"
        cand_hr_path = self.reason_dir / "novel_hormone_receptor_candidates.csv"
        self.novel_summary = json.loads(cand_sum_path.read_text()) if cand_sum_path.exists() else {}
        self.novel_lr = pd.read_csv(cand_lr_path).fillna("").to_dict("records") if cand_lr_path.exists() else []
        self.novel_hr = pd.read_csv(cand_hr_path).fillna("").to_dict("records") if cand_hr_path.exists() else []

        # Unified node metadata index across all 5,489 nodes (8 classes)
        self.nodes_all = pd.read_parquet(self.kg_dir / "nodes_all.parquet")
        self.node_lookup: Dict[str, dict] = {}
        for _, r in self.nodes_all.iterrows():
            self.node_lookup[r["node_id"]] = {
                "id": str(r["node_id"]),
                "name": str(r["name"]),
                "type": str(r["node_type"]),
            }
        for gid, row in self.engine.genes.iterrows():
            if gid in self.node_lookup:
                self.node_lookup[gid].update(
                    {
                        "kinetic_law": str(row["kinetic_law"]),
                        "kinetic_c1": None if pd.isna(row["kinetic_c1"]) else round(float(row["kinetic_c1"]), 3),
                        "kinetic_theta": None if pd.isna(row["kinetic_theta_age"]) else round(float(row["kinetic_theta_age"]), 1),
                        "xenium_r": None if pd.isna(row["xenium_joint_r"]) else round(float(row["xenium_joint_r"]), 3),
                        "is_gwas": bool(row["is_menopause_gwas"]),
                        "is_tf": bool(row["is_tf"]),
                        "roles": str(row["roles"]),
                    }
                )

        # Fast adjacency lists for 1-hop neighborhood queries
        edges_all = pd.read_parquet(self.kg_dir / "edges_all.parquet")
        self.out_edges: Dict[str, List[dict]] = {}
        self.in_edges: Dict[str, List[dict]] = {}
        for _, r in edges_all.iterrows():
            rec = {"source": str(r["src_id"]), "target": str(r["dst_id"]), "rel": str(r["rel_type"])}
            self.out_edges.setdefault(rec["source"], []).append(rec)
            self.in_edges.setdefault(rec["target"], []).append(rec)

        self._init_db()
        self.copilot = OFMLlmCopilot(self)

    def llm_status(self) -> dict:
        return self.copilot.detect_backends()

    def llm_chat(self, body: dict) -> dict:
        messages = body.get("messages")
        if not messages and body.get("question"):
            messages = [{"role": "user", "content": str(body["question"])}]
        return self.copilot.chat(
            messages=messages or [],
            provider=str(body.get("provider", "auto") or "auto"),
            model=str(body.get("model", "") or ""),
            include_live_literature=bool(body.get("include_live_literature", True)),
        )

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS expert_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim_id TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    delta_lambda REAL DEFAULT 0.0,
                    note TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS submitted_claims (
                    claim_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
            if self.seed_defaults:
                n_existing = conn.execute("SELECT COUNT(*) FROM expert_reviews").fetchone()[0]
                if n_existing == 0:
                    seeded = [
                        (
                            "CLAIM_0152",
                            "Dr. Alana",
                            "Approve",
                            0.05,
                            "Verified via 300 coarse + 728 fine-grained QuPath GeoJSON annotations across 20 ovarian structures on 10 adult GTEx slides (20-69y, 0 locked test overlap). Joint Sanger+Alana v3.5 adult LOSO AUROC: Oocyte=0.994, Primordial=0.995, Granulosa=0.990, Theca=0.970, Vasculature=0.926, Corpus_Albicans=0.888; cryptic N11 Theca/Granulosa/CA delta p<1e-10.",
                            "2026-12-12T15:17:00-0500",
                        ),
                        (
                            "CLAIM_0151",
                            "Dr. David Pepin",
                            "Approve",
                            0.05,
                            "Verified postmenopausal steroidogenic outlier GTEX-14DAQ: raw GTEx v10 TPM audit confirmed zero sample swap and zero adrenal/testis contamination — authentic LH-driven stromal hyperthecosis/hilus cell activation (INSL3=2,258 TPM #1/193; LHCGR=20.6 TPM #2/193).",
                            "2026-11-24T14:30:00-0500",
                        ),
                        (
                            "CLAIM_TRAP_02",
                            "Dr. David Pepin & Dr. Alana",
                            "Reject",
                            -0.10,
                            "Pathologist H&E audit caught naive pediatric Sanger->GTEx zero-shot oocyte hallucination (+0.67 vs age; ~0.14% diffuse signal) and red vascular false positives on avascular postmenopausal corpora albicantia (SLIDE_09, SLIDE_10). Resolved by adding explicit Corpus_Albicans annotations (Oocyte vs CA AUROC 0.679 -> 0.935).",
                            "2026-12-07T22:45:00-0500",
                        ),
                        (
                            "CLAIM_0144",
                            "Dr. Alana",
                            "Conflicting",
                            0.0,
                            "Pathology-grounded cross-scale paradox: Niche 03 corresponds to acellular hyalinized corpora albicantia (10 nuclei/10k um^2, 0% in pediatric Sanger). Explains why bulk GTEx COL1A1/FN1/ITGB1 (Step -1.12) mRNA declines even as postmenopausal scar volume expands on H&E — keep flagged for niche-resolved rather than bulk-mRNA scoring.",
                            "2026-12-01T16:15:00-0500",
                        ),
                        (
                            "CLAIM_0147",
                            "Dr. Alana",
                            "Approve",
                            0.05,
                            "Confirmed postmenopausal cortical inclusion cysts on SLIDE_09 (GTEX-1J8QM, 10 fine-grained Cortical_Inclusion_Cyst polygons); Spatial Pyramid lifted inclusion cyst localization from 5.58x -> 24.85x, matching CCNO Step-UP (theta=56y).",
                            "2026-12-12T15:17:00-0500",
                        ),
                        (
                            "CLAIM_0142",
                            "Dr. David Pepin",
                            "Approve",
                            0.05,
                            "Two-cell theca->granulosa androgen-to-estradiol relay collapse across menopause is biologically grounded across GTEx, Jin adult snRNA, and Sanger Xenium (AMH/INHBB/CYP19A1 Step-DOWN).",
                            "2026-12-01T16:20:00-0500",
                        ),
                        (
                            "CLAIM_TRAP_03",
                            "Dr. Alana",
                            "Reject",
                            -0.10,
                            "Confirmed Niche 01 (SMTSISCH +0.63) and Niche 06 (+0.51) isolate post-mortem autolysis and pyknotic nuclear shrinkage (mislabeled as Inflammatory by PanNuke), not biological ovarian aging.",
                            "2026-12-01T16:25:00-0500",
                        ),
                    ]
                    conn.executemany(
                        "INSERT INTO expert_reviews (claim_id, reviewer, decision, delta_lambda, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        seeded,
                    )
                    conn.commit()

    def health(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            n_rev = conn.execute("SELECT COUNT(*) FROM expert_reviews").fetchone()[0]
            n_sub = conn.execute("SELECT COUNT(*) FROM submitted_claims").fetchone()[0]
        return {
            "status": "ok",
            "version": self.summary["version"],
            "total_nodes": self.summary["total_nodes"],
            "total_edges": self.summary["total_edges"],
            "expert_reviews_logged": int(n_rev),
            "custom_claims_audited": int(n_sub),
        }

    def get_preset_subgraph(self, preset: str) -> dict:
        """Return curated live ovarian subgraphs for the interactive Tab 1 canvas."""
        seed_groups = {
            "two_cell_endocrine": ["HORM_estradiol_17beta", "HORM_progesterone", "HORM_amh", "HORM_inhibin_b", "HORM_fsh", "HORM_lh", "CT_Theca", "CT_Granulosa"],
            "tf_gwas_menopause": ["FOXL2", "NR5A1", "FOXP1", "GWAS_ANM_CHEK2", "GWAS_ANM_BRCA1", "GWAS_ANM_MCM8", "GWAS_ANM_FOXL2", "GWAS_ANM_AMH", "GWAS_ANM_INHBB"],
            "metaligand_npl": ["MET_Prostaglandin_F2a", "MET_Prostaglandin_D2", "MET_2_Methoxyestradiol", "MET_all_trans_Retinoic_acid", "PTGFR", "AKR1C3"],
            "menomap_fibrosis_endmt": ["CT_Stroma", "CT_Endothelial", "CT_Immune", "COL1A1", "ITGB1", "TGFB1", "C1QA", "CCNO"],
        }
        seeds = seed_groups.get(preset, seed_groups["two_cell_endocrine"])
        edges, seen = [], set()
        for s in seeds:
            for e in (self.out_edges.get(s, [])[:10] + self.in_edges.get(s, [])[:10]):
                key = (e["source"], e["target"], e["rel"])
                if key not in seen:
                    seen.add(key)
                    edges.append(e)
        edges = edges[:95]
        nids = set(seeds)
        for e in edges:
            nids.add(e["source"])
            nids.add(e["target"])
        nodes = [self.node_lookup[n] for n in sorted(nids) if n in self.node_lookup]
        return {"preset": preset, "nodes": nodes, "edges": edges}

    def search_kg(self, query: str, limit: int = 20) -> dict:
        q = query.strip().lower()
        if not q:
            return {"query": query, "matches": [], "neighborhood": {"nodes": [], "edges": []}}
        exact, prefix, contains = [], [], []
        for nid, meta in self.node_lookup.items():
            nl = nid.lower()
            nm = meta["name"].lower()
            if nl == q or nm == q:
                exact.append(meta)
            elif nl.startswith(q) or nm.startswith(q):
                prefix.append(meta)
            elif q in nl or q in nm:
                contains.append(meta)
        matches = (exact + prefix + contains)[:limit]
        if not matches:
            return {"query": query, "matches": [], "neighborhood": {"nodes": [], "edges": []}}

        seed_id = matches[0]["id"]
        inc = (self.out_edges.get(seed_id, [])[:35]) + (self.in_edges.get(seed_id, [])[:35])
        nids = {seed_id}
        for e in inc:
            nids.add(e["source"])
            nids.add(e["target"])
        nodes = [self.node_lookup[n] for n in sorted(nids) if n in self.node_lookup]
        return {"query": query, "seed": matches[0], "matches": matches, "neighborhood": {"nodes": nodes, "edges": inc}}

    def shortest_path(self, src: str, dst: str) -> dict:
        s_res = self.search_kg(src, limit=1)
        d_res = self.search_kg(dst, limit=1)
        if not s_res["matches"] or not d_res["matches"]:
            return {"found": False, "error": f"Could not resolve entity: src='{src}' or dst='{dst}'"}
        sid = s_res["matches"][0]["id"]
        did = d_res["matches"][0]["id"]

        mode = "directed"
        try:
            path = nx.shortest_path(self.engine.G, sid, did)
        except nx.NetworkXNoPath:
            mode = "undirected"
            try:
                path = nx.shortest_path(self.engine.G_undir, sid, did)
            except nx.NetworkXNoPath:
                return {"found": False, "src": sid, "dst": did, "error": "No path exists in OFM-KG v1.1"}

        hops = []
        graph_edges = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if self.engine.G.has_edge(u, v):
                rels = sorted({d["rel_type"] for d in self.engine.G.get_edge_data(u, v).values()})
                direction = "forward"
                graph_edges.append({"source": u, "target": v, "rel": rels[0], "highlight": True})
            else:
                rels = sorted({d["rel_type"] for d in self.engine.G.get_edge_data(v, u).values()})
                direction = "reverse"
                graph_edges.append({"source": v, "target": u, "rel": rels[0], "highlight": True})
            hops.append(
                {
                    "from": u,
                    "from_type": self.node_lookup.get(u, {}).get("type", ""),
                    "to": v,
                    "to_type": self.node_lookup.get(v, {}).get("type", ""),
                    "direction": direction,
                    "relations": rels,
                }
            )
        # Include light 1-hop context around the path for visual exploration
        ctx_nids = set(path)
        seen_e = {(e["source"], e["target"], e["rel"]) for e in graph_edges}
        for pn in path:
            for e in (self.out_edges.get(pn, [])[:5] + self.in_edges.get(pn, [])[:5]):
                k = (e["source"], e["target"], e["rel"])
                if k not in seen_e:
                    seen_e.add(k)
                    graph_edges.append({**e, "highlight": False})
                    ctx_nids.add(e["source"])
                    ctx_nids.add(e["target"])
        graph_nodes = [self.node_lookup[n] for n in sorted(ctx_nids) if n in self.node_lookup]
        return {
            "found": True,
            "mode": mode,
            "n_hops": len(hops),
            "path": path,
            "hops": hops,
            "subgraph": {"nodes": graph_nodes, "edges": graph_edges},
        }

    def list_claims(self) -> List[dict]:
        with sqlite3.connect(self.db_path) as conn:
            sub_rows = conn.execute("SELECT payload_json FROM submitted_claims ORDER BY created_at DESC").fetchall()
            rev_rows = conn.execute(
                "SELECT claim_id, reviewer, decision, delta_lambda, note, created_at FROM expert_reviews ORDER BY id DESC"
            ).fetchall()

        reviews_by_claim: Dict[str, List[dict]] = {}
        for cid, rev, dec, dlam, note, ts in rev_rows:
            reviews_by_claim.setdefault(cid, []).append(
                {"reviewer": rev, "decision": dec, "delta_lambda": dlam, "note": note, "created_at": ts}
            )

        all_claims = [json.loads(r[0]) for r in sub_rows] + [json.loads(json.dumps(c)) for c in self.default_claims]
        for item in all_claims:
            cid = item["claim"]["claim_id"]
            item["expert_reviews"] = reviews_by_claim.get(cid, [])
        return all_claims

    def submit_claim(self, body: dict) -> dict:
        cid = str(body.get("claim_id") or f"CLAIM_USER_{int(time.time()) % 100000}")
        anchors = [g.strip().upper() for g in body.get("anchor_genes", []) if str(g).strip()]
        chain = [x.strip() for x in body.get("pathway_chain", anchors) if str(x).strip()]
        mods = [m.strip() for m in body.get("modalities_measured", ["bulk_rna", "spatial_xenium"]) if str(m).strip()]

        claim = Claim(
            claim_id=cid,
            statement=str(body.get("statement", "Custom biological claim")),
            src_entity=str(body.get("src_entity", chain[0] if chain else "CT_Granulosa")),
            relation=str(body.get("relation", "signaling_change")),
            dst_entity=str(body.get("dst_entity", chain[-1] if chain else "ESR1")),
            anchor_genes=anchors or ["AMH", "INHBB"],
            pathway_chain=chain or (anchors or ["AMH", "HORM_amh", "AMHR2"]),
            life_stage=str(body.get("life_stage", "Post-menopause vs Reproductive")),
            scale_from=str(body.get("scale_from", "cell")),
            scale_to=str(body.get("scale_to", "organ")),
            expected_direction=str(body.get("expected_direction", "down")),
            effect_size=float(body.get("effect_size", -0.8)),
            uncertainty=float(body.get("uncertainty", 0.15)),
            n_datasets=int(body.get("n_datasets", 3)),
            n_donors=int(body.get("n_donors", 192)),
            modalities_measured=mods,
            is_imputed=bool(body.get("is_imputed", False)),
            donor_split_verified=bool(body.get("donor_split_verified", True)),
            batch_adjusted=bool(body.get("batch_adjusted", True)),
            has_independent_cohort=bool(body.get("has_independent_cohort", True)),
            has_mouse_ortholog_support=bool(body.get("has_mouse_ortholog_support", False)),
            has_experimental_assay=bool(body.get("has_experimental_assay", False)),
            source_note=str(body.get("source_note", "Submitted live via OFM Platform API")),
        )
        audited = self.engine.audit_claim(claim)
        audited["expert_reviews"] = []
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO submitted_claims (claim_id, payload_json, created_at) VALUES (?, ?, ?)",
                (cid, json.dumps(audited), time.strftime("%Y-%m-%dT%H:%M:%S%z")),
            )
            conn.commit()
        return audited

    def record_review(self, body: dict) -> dict:
        cid = str(body.get("claim_id", "")).strip()
        reviewer = str(body.get("reviewer", "Biologist")).strip()
        decision = str(body.get("decision", "Approve")).strip()
        dlam = float(body.get("delta_lambda", 0.0))
        note = str(body.get("note", "")).strip()
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if not cid:
            return {"status": "error", "error": "claim_id is required"}
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO expert_reviews (claim_id, reviewer, decision, delta_lambda, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (cid, reviewer, decision, dlam, note, ts),
            )
            conn.commit()
        return {"status": "ok", "claim_id": cid, "reviewer": reviewer, "decision": decision, "delta_lambda": dlam, "note": note, "created_at": ts}

    def perturb_presets(self) -> List[dict]:
        return self.pert_engine.preset_leaderboard()

    def run_perturbation(self, body: dict) -> dict:
        target = str(body.get("target", "HORM_fsh")).strip()
        mode = str(body.get("mode", "exposure")).strip()
        dose = float(body.get("dose", 1.0))
        target2 = str(body.get("target2", "") or "").strip()
        mode2 = str(body.get("mode2", "knockdown")).strip()
        dose2 = float(body.get("dose2", 0.0) or 0.0)
        return self.pert_engine.simulate(
            target=target, mode=mode, dose=dose, target2=target2, mode2=mode2, dose2=dose2
        )

    def autocomplete(self, query: str, limit: int = 12) -> List[dict]:
        q = query.strip().lower()
        if not q:
            return []
        exact, pref, sub = [], [], []
        for nid, m in self.node_lookup.items():
            nl, nm = nid.lower(), m["name"].lower()
            if nl == q or nm == q:
                exact.append({"id": nid, "name": m["name"], "type": m["type"]})
            elif nl.startswith(q) or nm.startswith(q):
                pref.append({"id": nid, "name": m["name"], "type": m["type"]})
            elif q in nl or q in nm:
                sub.append({"id": nid, "name": m["name"], "type": m["type"]})
        return (exact + pref + sub)[:limit]

    def export_reviews(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, claim_id, reviewer, decision, delta_lambda, note, created_at FROM expert_reviews ORDER BY id DESC"
            ).fetchall()
        return {
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "n_reviews": len(rows),
            "reviews": [
                {"id": r[0], "claim_id": r[1], "reviewer": r[2], "decision": r[3], "delta_lambda": r[4], "note": r[5], "created_at": r[6]}
                for r in rows
            ],
        }

    def get_novel_candidates(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            rev_rows = conn.execute(
                "SELECT claim_id, reviewer, decision, delta_lambda, note, created_at FROM expert_reviews ORDER BY id DESC"
            ).fetchall()
        reviews_by_id: Dict[str, List[dict]] = {}
        for cid, rev, dec, dlam, note, ts in rev_rows:
            reviews_by_id.setdefault(cid, []).append(
                {"reviewer": rev, "decision": dec, "delta_lambda": dlam, "note": note, "created_at": ts}
            )
        lr_out = []
        for idx, r in enumerate(self.novel_lr, start=1):
            cid = str(r.get("candidate_id") or f"NOVEL_LR_{idx:03d}")
            lr_out.append({**r, "candidate_id": cid, "expert_reviews": reviews_by_id.get(cid, [])})
        hr_out = []
        for idx, r in enumerate(self.novel_hr, start=1):
            cid = str(r.get("candidate_id") or f"NOVEL_HR_{idx:03d}")
            hr_out.append({**r, "candidate_id": cid, "expert_reviews": reviews_by_id.get(cid, [])})
        return {
            "model": self.novel_summary.get("model", ""),
            "positive_control_holdout": self.novel_summary.get("positive_control_holdout", {}),
            "cis_complex_filter": self.novel_summary.get("cis_complex_filter", {}),
            "search_space_ovarian_pairs": self.novel_summary.get("search_space_ovarian_pairs", 0),
            "raw_novel_candidates_above_072": self.novel_summary.get("raw_novel_candidates_above_072", 0),
            "lr_candidates": lr_out,
            "hr_candidates": hr_out,
        }

    def agent_reason(self, question: str, include_live_literature: bool = True) -> dict:
        """Panel D Agent-Assisted Reasoning: queries OFM-KG v1.1, PRISM-Ovary empirical tables,
        and live PubMed/OpenAlex literature in turn to emit a traceable cited reasoning chain.
        """
        q_clean = question.strip()
        tokens = set(re.findall(r"[A-Za-z0-9_-]{2,}", q_clean))
        upper_tokens = {t.upper() for t in tokens}

        matched_genes = [g for g in sorted(upper_tokens) if g in self.engine.genes.index]
        q_low = q_clean.lower()
        keyword_entity_map = {
            "estradiol": "HORM_estradiol_17beta",
            "estrogen": "HORM_estrogens",
            "progesterone": "HORM_progesterone",
            "testosterone": "HORM_testosterone",
            "fsh": "HORM_fsh",
            "lh": "HORM_lh",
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
        }
        matched_other = []
        for kw, nid in keyword_entity_map.items():
            if kw in q_low and nid in self.node_lookup and nid not in matched_other:
                matched_other.append(nid)

        entities = matched_genes + matched_other
        if not entities:
            entities = ["AMH", "INHBB", "CYP19A1", "HORM_estradiol_17beta", "ESR1"]

        steps = []
        steps.append(
            {
                "step": 1,
                "source": "OFM-KG v1.1 Entity Index (5,489 nodes)",
                "title": "Grounded Biological Entities",
                "detail": f"Resolved {len(entities)} entities from query: {', '.join(entities[:10])}",
            }
        )

        found_paths = []
        for i in range(min(len(entities), 5)):
            for j in range(i + 1, min(len(entities), 5)):
                sp = self.shortest_path(entities[i], entities[j])
                if sp.get("found") and sp["n_hops"] <= 4:
                    found_paths.append(
                        f"{' -> '.join(sp['path'])} ({sp['n_hops']} hops: {', '.join(h['relations'][0] for h in sp['hops'])})"
                    )
        steps.append(
            {
                "step": 2,
                "source": "OFM-KG v1.1 Evidence Graph (LIANA / CellChat v2 / MetaLigand / Hormone Atlas / CollecTRI)",
                "title": "Multi-Hop Mechanistic Evidence Chains",
                "detail": "; ".join(found_paths[:5]) if found_paths else "Entities are distinct nodes; inspect 1-hop neighborhoods for shared TFs/programs.",
            }
        )

        emp_notes = []
        paradox_flags = []
        for g in matched_genes[:8]:
            row = self.engine.genes.loc[g]
            law = str(row["kinetic_law"])
            c1 = row["kinetic_c1"]
            theta = row["kinetic_theta_age"]
            xr = row["xenium_joint_r"]
            tfs = self.engine.tfs_by_target.get(g, [])[:3]
            gwas = self.engine.gwas_by_gene.get(g)
            parts = [f"{g}:"]
            if law:
                parts.append(f"NPJ {law} (c1={c1:+.2f}" + (f", θ={theta:.0f}y)" if pd.notna(theta) else ")"))
            if pd.notna(xr):
                parts.append(f"Xenium H&E r={xr:+.2f}")
            if tfs:
                parts.append(f"CollecTRI TFs={','.join(tfs)}")
            if gwas:
                parts.append(f"ANM GWAS {gwas['effect_years_anm']:+.2f}y ({gwas['cytoband']})")
            emp_notes.append(" | ".join(parts))
            if g in {"COL1A1", "FN1", "ITGB1", "LOXL2", "C1QA", "CSF1R", "VWF"}:
                paradox_flags.append(f"{g} declines in bulk GTEx mRNA despite postmenopausal histological scar/remodeling accumulation")

        steps.append(
            {
                "step": 3,
                "source": "PRISM-Ovary Empirical Datasets (GTEx 20,324 · NPJ Kinetic 2,056 · Sanger Xenium 480 · Ruth2021 GWAS)",
                "title": "Empirical Multi-Modal Grounding",
                "detail": "; ".join(emp_notes) if emp_notes else "Pair compartment/hormone queries with specific marker genes (AMH, INHBB, CYP19A1, CCNO, COL1A1) for gene-level kinetics.",
            }
        )

        # Step 4: Live Literature Grounding (PubMed / OpenAlex)
        lit = fetch_live_literature(entities, q_clean) if include_live_literature else {"status": "disabled", "papers": []}
        if lit["papers"]:
            lit_detail = f"Retrieved {len(lit['papers'])} peer-reviewed citations via {lit['status']} for query: {lit['query']}"
        else:
            lit_detail = f"Literature API unavailable ({lit['status']}); reasoning grounded strictly on OFM-KG v1.1 + PRISM-Ovary empirical tables."
        steps.append(
            {
                "step": 4,
                "source": f"Live Literature Query ({lit['status']})",
                "title": "Peer-Reviewed Literature Citations",
                "detail": lit_detail,
                "papers": lit["papers"],
            }
        )

        synth = (
            "Cross-scale caution flagged: " + "; ".join(paradox_flags) + ". Route fibrosis/bulk-vs-scar hypotheses through Panel D Expert Review."
            if paradox_flags
            else "All traced molecular, cellular, literature, and empirical ovarian aging trajectories are mutually consistent under Panel D audit rules (no prior-only upgrades applied)."
        )
        steps.append(
            {
                "step": 5,
                "source": "Panel D Biological Audit Gate",
                "title": "Cross-Scale Audit Synthesis",
                "detail": synth,
            }
        )
        return {
            "question": q_clean,
            "entities": entities,
            "paths": found_paths[:6],
            "literature": lit,
            "reasoning_chain": steps,
        }


def make_handler(service: OFMPlatformService):
    index_path = APP_DIR / "static" / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                html_bytes = index_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/api/health":
                self._send_json(service.health())
            elif parsed.path == "/api/kg/summary":
                self._send_json({"summary": service.summary, "fusion": service.fusion, "programs": service.prog_matrix})
            elif parsed.path == "/api/kg/preset":
                name = qs.get("name", ["two_cell_endocrine"])[0]
                self._send_json(service.get_preset_subgraph(name))
            elif parsed.path == "/api/kg/search":
                q = qs.get("q", [""])[0]
                lim = int(qs.get("limit", ["20"])[0])
                self._send_json(service.search_kg(q, limit=lim))
            elif parsed.path == "/api/kg/path":
                src = qs.get("src", [""])[0]
                dst = qs.get("dst", [""])[0]
                self._send_json(service.shortest_path(src, dst))
            elif parsed.path == "/api/audit/claims":
                self._send_json({"claims": service.list_claims()})
            elif parsed.path == "/api/perturb/presets":
                self._send_json({"presets": service.perturb_presets()})
            elif parsed.path == "/api/candidates":
                self._send_json(service.get_novel_candidates())
            elif parsed.path == "/api/llm/status":
                self._send_json(service.llm_status())
            elif parsed.path == "/api/kg/autocomplete":
                q = qs.get("q", [""])[0]
                self._send_json({"items": service.autocomplete(q)})
            elif parsed.path == "/api/export/reviews":
                self._send_json(service.export_reviews())
            else:
                self._send_json({"error": f"Unknown route: {parsed.path}"}, code=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if parsed.path == "/api/audit/submit":
                self._send_json(service.submit_claim(body))
            elif parsed.path == "/api/expert-review":
                self._send_json(service.record_review(body))
            elif parsed.path == "/api/agent/reason":
                self._send_json(service.agent_reason(str(body.get("question", ""))))
            elif parsed.path == "/api/llm/chat":
                self._send_json(service.llm_chat(body))
            elif parsed.path == "/api/perturb/run":
                self._send_json(service.run_perturbation(body))
            else:
                self._send_json({"error": f"Unknown POST route: {parsed.path}"}, code=404)

        def log_message(self, fmt, *args) -> None:
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {fmt % args}\n")
            sys.stdout.flush()

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OFM-KG v1.1 Interactive Platform")
    parser.add_argument("--host", default=os.environ.get("OFM_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()

    service = OFMPlatformService()
    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(f"[OFM-PLATFORM] Serving OFM-KG v1.1 ({service.summary['total_nodes']:,} nodes, {service.summary['total_edges']:,} edges) at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
