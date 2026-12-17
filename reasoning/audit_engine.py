#!/usr/bin/env python3
"""Panel D & E: Multi-Scale Biological Audit Gate, Evidence-Graph Reasoning,
Calibrated Verdicts, Expert Review Queue, and T1-T5 Evidence Tier Assignment.

Enforces all Panel D design invariants:
  1. Audit is a gate, not a post-hoc filter (5 explicit biological checks + 4 failure-mode traps).
  2. Multi-scale consistency across Molecule <-> Cell <-> Niche <-> Organ <-> Endocrine;
     mismatch across scales lowers calibrated confidence.
  3. Curated interactions are priors: a claim is NEVER upgraded on prior evidence alone.
  4. Rejected/conflicting claims are logged and routed to the expert review queue.
  5. Panel E Evidence Tiers (T1 -> T5) report the highest verified tier reached.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class Claim:
    claim_id: str
    statement: str
    src_entity: str
    relation: str
    dst_entity: str
    anchor_genes: List[str]
    pathway_chain: List[str]
    life_stage: str                           # e.g. "Post-menopause vs Reproductive"
    scale_from: str                           # molecule | cell | niche | organ | endocrine
    scale_to: str                             # molecule | cell | niche | organ | endocrine
    expected_direction: str                   # "up" | "down" | "switch"
    effect_size: float
    uncertainty: float
    n_datasets: int
    n_donors: int
    modalities_measured: List[str]            # e.g. ["bulk_rna", "snrna", "spatial_xenium", "histology_he"]
    is_imputed: bool = False
    donor_split_verified: bool = True
    batch_adjusted: bool = True
    has_independent_cohort: bool = True       # e.g. GTEx locked-49 / locked-28 or Jin LODO
    has_mouse_ortholog_support: bool = False
    has_experimental_assay: bool = False
    source_note: str = ""


class BiologicalAuditEngine:
    """Grounded in OFM-KG v1.1 + PRISM-Ovary empirical multi-modal tables."""

    SCALES = ("molecule", "cell", "niche", "organ", "endocrine")

    def __init__(self, kg_dir: Path) -> None:
        self.kg_dir = Path(kg_dir)
        self.genes = pd.read_parquet(self.kg_dir / "nodes_gene.parquet").set_index("node_id")
        self.hormones = pd.read_parquet(self.kg_dir / "nodes_hormone.parquet").set_index("node_id")
        self.mets = pd.read_parquet(self.kg_dir / "nodes_metabolite.parquet").set_index("node_id")
        self.niches = pd.read_parquet(self.kg_dir / "nodes_histology_niche.parquet").set_index("node_id")
        self.gwas = pd.read_parquet(self.kg_dir / "nodes_gwas_locus.parquet")
        self.progs = pd.read_parquet(self.kg_dir / "nodes_pathway_program.parquet").set_index("node_id")

        self.e_lr = pd.read_parquet(self.kg_dir / "edges_gene__ligand_receptor__gene.parquet")
        self.e_tf = pd.read_parquet(self.kg_dir / "edges_gene__tf_regulates_gene__gene.parquet")
        self.e_gct = pd.read_parquet(self.kg_dir / "edges_gene__expressed_in_celltype__cell_type.parquet")
        self.e_meno = pd.read_parquet(self.kg_dir / "edges_cell_type__menomap_remodels_gene__gene.parquet")
        self.e_prog = pd.read_parquet(self.kg_dir / "edges_gene__member_of_program__pathway_program.parquet")
        self.e_niche = pd.read_parquet(self.kg_dir / "edges_histology_niche__niche_associated_gene__gene.parquet")
        self.e_hprod = pd.read_parquet(self.kg_dir / "edges_gene__produces_hormone__hormone.parquet")
        self.e_hrec = pd.read_parquet(self.kg_dir / "edges_hormone__binds_hormone_receptor__gene.parquet")
        self.e_synth = pd.read_parquet(self.kg_dir / "edges_gene__synthesizes_metabolite__metabolite.parquet")
        self.e_mrec = pd.read_parquet(self.kg_dir / "edges_metabolite__binds_receptor__gene.parquet")

        # Build fast MultiDiGraph over all 38,525 edges for multi-hop reasoning chains
        edges_all = pd.read_parquet(self.kg_dir / "edges_all.parquet")
        self.G = nx.MultiDiGraph()
        for _, r in edges_all.iterrows():
            self.G.add_edge(r["src_id"], r["dst_id"], rel_type=r["rel_type"])
        self.G_undir = self.G.to_undirected()

        # Pre-index helper maps
        self.gwas_by_gene = self.gwas.set_index("implicated_gene").to_dict("index")
        self.progs_by_gene: Dict[str, List[str]] = self.e_prog.groupby("src_id")["dst_id"].apply(list).to_dict()
        self.tfs_by_target: Dict[str, List[str]] = self.e_tf[self.e_tf["is_ovarian_core_tf"]].groupby("dst_id")["src_id"].apply(list).to_dict()
        self.targets_by_tf: Dict[str, List[str]] = self.e_tf.groupby("src_id")["dst_id"].apply(list).to_dict()
        self.cts_by_gene: Dict[str, List[str]] = self.e_gct.groupby("src_id")["dst_id"].apply(lambda s: sorted(set(s))).to_dict()

    # -----------------------------------------------------------------------
    # Audit Gate 1: Marker Consistency
    # -----------------------------------------------------------------------
    def _check_marker_consistency(self, claim: Claim) -> dict:
        genes = [g.upper() for g in claim.anchor_genes]
        present_kg = [g for g in genes if g in self.genes.index]
        grounded_ct = [g for g in present_kg if g in self.cts_by_gene]
        in_gtex = [g for g in present_kg if bool(self.genes.loc[g, "in_gtex_20k"])]

        frac_ct = len(grounded_ct) / max(1, len(genes))
        frac_gtex = len(in_gtex) / max(1, len(genes))
        score = 0.55 * frac_ct + 0.45 * frac_gtex
        status = "PASS" if score >= 0.65 else ("WARN" if score >= 0.35 else "FAIL")
        return {
            "gate": "marker_consistency",
            "status": status,
            "score": round(score, 3),
            "detail": f"{len(grounded_ct)}/{len(genes)} cell-type grounded (Jin/Two-Cell), {len(in_gtex)}/{len(genes)} expressed in GTEx adult ovary",
        }

    # -----------------------------------------------------------------------
    # Audit Gate 2: Pathway Coherence (Multi-Hop OFM-KG v1.1 Verification)
    # -----------------------------------------------------------------------
    def _check_pathway_coherence(self, claim: Claim) -> Tuple[dict, List[dict]]:
        chain = claim.pathway_chain
        verified_hops = []
        n_possible = max(1, len(chain) - 1)
        n_direct = 0
        n_twohop = 0

        for i in range(len(chain) - 1):
            u, v = chain[i], chain[i + 1]
            if self.G.has_edge(u, v):
                rels = sorted({d["rel_type"] for d in self.G.get_edge_data(u, v).values()})
                verified_hops.append({"from": u, "to": v, "hop_type": "direct", "relations": rels})
                n_direct += 1
            elif self.G.has_edge(v, u):
                rels = sorted({d["rel_type"] for d in self.G.get_edge_data(v, u).values()})
                verified_hops.append({"from": u, "to": v, "hop_type": "direct_rev", "relations": rels})
                n_direct += 1
            elif self.G_undir.has_node(u) and self.G_undir.has_node(v):
                try:
                    sp = nx.shortest_path(self.G_undir, u, v)
                    if len(sp) <= 4:
                        verified_hops.append({"from": u, "to": v, "hop_type": f"{len(sp)-1}-hop", "via": sp})
                        n_twohop += 1
                    else:
                        verified_hops.append({"from": u, "to": v, "hop_type": "disconnected", "via": []})
                except nx.NetworkXNoPath:
                    verified_hops.append({"from": u, "to": v, "hop_type": "disconnected", "via": []})
            else:
                verified_hops.append({"from": u, "to": v, "hop_type": "missing_node", "via": []})

        score = min(1.0, (n_direct + 0.6 * n_twohop) / n_possible)
        status = "PASS" if score >= 0.70 else ("WARN" if score >= 0.40 else "FAIL")
        return (
            {
                "gate": "pathway_coherence",
                "status": status,
                "score": round(score, 3),
                "detail": f"{n_direct}/{n_possible} direct KG hops, {n_twohop} multi-hop bridges verified in OFM-KG v1.1",
            },
            verified_hops,
        )

    # -----------------------------------------------------------------------
    # Audit Gate 3: Age / Menopause Signal Preserved (Empirical PRISM-Ovary)
    # -----------------------------------------------------------------------
    def _check_age_signal(self, claim: Claim) -> Tuple[dict, bool]:
        genes = [g.upper() for g in claim.anchor_genes if g.upper() in self.genes.index]
        kinetic_hits = []
        step_hits = []
        dir_matches = 0
        dir_conflicts = 0

        for g in genes:
            row = self.genes.loc[g]
            law = str(row["kinetic_law"])
            c1 = row["kinetic_c1"]
            rho = row["age_gap_rho_disc"]
            if law:
                kinetic_hits.append(f"{g}:{law}({c1:+.2f})" if pd.notna(c1) else f"{g}:{law}")
                if law == "Step":
                    step_hits.append(g)
            # Determine empirical direction from NPJ chronological kinetic slope c1 (primary)
            # or strong within-decade GTEx TWAS rho (|rho| >= 0.12)
            emp_sign = None
            is_strong_kinetic = False
            if pd.notna(c1) and abs(float(c1)) > 0.01:
                emp_sign = "up" if float(c1) > 0 else "down"
                is_strong_kinetic = True
            elif pd.notna(rho) and abs(float(rho)) >= 0.12:
                emp_sign = "up" if float(rho) > 0 else "down"

            if emp_sign is not None:
                weight = 2 if is_strong_kinetic else 1
                if claim.expected_direction == "switch" or claim.expected_direction == emp_sign:
                    dir_matches += weight
                else:
                    dir_conflicts += weight

        # Strong directional conflict trap: replicated chronological kinetic genes or strong majority oppose the claim
        age_conflict_trap = dir_conflicts >= 2 and dir_conflicts > dir_matches
        if age_conflict_trap:
            score = 0.15
            status = "FAIL"
        elif dir_matches > 0 and len(kinetic_hits) > 0:
            score = min(1.0, 0.72 + 0.08 * min(3, len(step_hits)) + 0.05 * min(2, dir_matches))
            status = "PASS"
        elif dir_matches > 0:
            score = 0.65
            status = "PASS"
        else:
            score = 0.45
            status = "WARN"

        detail = (
            f"Kinetic hits={len(kinetic_hits)} (Step={len(step_hits)}), "
            f"direction match={dir_matches}, conflict={dir_conflicts}"
            + (f" [{', '.join(kinetic_hits[:4])}]" if kinetic_hits else "")
        )
        return {"gate": "age_signal_preserved", "status": status, "score": round(score, 3), "detail": detail}, age_conflict_trap

    # -----------------------------------------------------------------------
    # Audit Gate 4: Spatial Plausibility (Sanger Xenium 480 + K=14 Niches)
    # -----------------------------------------------------------------------
    def _check_spatial_plausibility(self, claim: Claim) -> dict:
        genes = [g.upper() for g in claim.anchor_genes if g.upper() in self.genes.index]
        xen_genes = [g for g in genes if bool(self.genes.loc[g, "in_xenium_480"])]
        xen_rs = [
            float(self.genes.loc[g, "xenium_joint_r"])
            for g in xen_genes
            if pd.notna(self.genes.loc[g, "xenium_joint_r"])
        ]
        niche_hits = self.e_niche[self.e_niche["dst_id"].isin(genes)]
        has_spatial_mod = any("spatial" in m.lower() or "xenium" in m.lower() or "histology" in m.lower() for m in claim.modalities_measured)

        mean_r = float(np.mean(xen_rs)) if xen_rs else 0.0
        if len(xen_genes) >= 1 and (mean_r >= 0.20 or len(niche_hits) >= 1):
            score = min(1.0, 0.72 + 0.45 * max(0.0, mean_r) + 0.08 * min(2, len(niche_hits)))
            status = "PASS"
        elif len(xen_genes) >= 1 or has_spatial_mod:
            score = 0.58
            status = "WARN"
        else:
            score = 0.38
            status = "WARN"

        return {
            "gate": "spatial_plausibility",
            "status": status,
            "score": round(score, 3),
            "detail": f"{len(xen_genes)}/{len(genes)} in Xenium-480 (mean joint H&E r={mean_r:+.2f}), {len(niche_hits)} direct K=14 niche links",
        }

    # -----------------------------------------------------------------------
    # Audit Gate 5: Cross-Modal Agreement
    # -----------------------------------------------------------------------
    def _check_cross_modal(self, claim: Claim) -> dict:
        n_mod = len(set(claim.modalities_measured))
        if claim.is_imputed:
            return {
                "gate": "cross_modal_agreement",
                "status": "FAIL",
                "score": 0.15,
                "detail": "TRAP: Claim relies on cross-modal imputed modality without measured confirmation",
            }
        genes = [g.upper() for g in claim.anchor_genes if g.upper() in self.genes.index]
        in_jin = sum(1 for g in genes if bool(self.genes.loc[g, "in_jin_1063"]))
        in_gtex = sum(1 for g in genes if bool(self.genes.loc[g, "in_gtex_20k"]))
        in_xen = sum(1 for g in genes if bool(self.genes.loc[g, "in_xenium_480"]))
        empirical_mods = int(in_gtex > 0) + int(in_jin > 0) + int(in_xen > 0)

        snr = abs(claim.effect_size) / max(0.05, claim.uncertainty)
        score = min(1.0, 0.25 * min(3, n_mod) + 0.10 * empirical_mods + (0.08 if snr >= 2.5 else 0.0))
        if n_mod >= 3 and empirical_mods >= 2:
            status = "PASS"
        elif n_mod >= 2:
            status = "WARN"
        else:
            status = "FAIL"
        return {
            "gate": "cross_modal_agreement",
            "status": status,
            "score": round(score, 3),
            "detail": f"{n_mod} measured modalities ({', '.join(claim.modalities_measured)}); empirical overlap: GTEx={in_gtex}, Jin={in_jin}, Xenium={in_xen}",
        }

    # -----------------------------------------------------------------------
    # Full Panel D + Panel E Audit Pipeline for a Single Claim
    # -----------------------------------------------------------------------
    def audit_claim(self, claim: Claim) -> dict:
        g1 = self._check_marker_consistency(claim)
        g2, hops = self._check_pathway_coherence(claim)
        g3, age_conflict_trap = self._check_age_signal(claim)
        g4 = self._check_spatial_plausibility(claim)
        g5 = self._check_cross_modal(claim)
        gates = [g1, g2, g3, g4, g5]

        # Detect the 4 Panel D Failure-Mode Traps
        traps = []
        if claim.is_imputed:
            traps.append("IMP_AS_MEASURED: Imputed features treated as measured observations")
        if not claim.donor_split_verified:
            traps.append("DONOR_LEAKAGE: Donor-disjoint split integrity not verified")
        if not claim.batch_adjusted:
            traps.append("BATCH_AS_BIOLOGY: Post-mortem/batch confounders (SMTSISCH/DTHHRDY/SMRIN) not adjusted")
        if age_conflict_trap:
            traps.append("AGE_INTEGRATED_AWAY_OR_CONTRADICTED: Claim direction conflicts with empirical PRISM-Ovary aging kinetics")

        # Gather Panel D.03 Evidence-Graph Context (TFs, GWAS, Pathway Programs, Multi-DB LR)
        genes_u = [g.upper() for g in claim.anchor_genes]
        tf_links = sorted({tf for g in genes_u for tf in self.tfs_by_target.get(g, [])})[:10]
        gwas_hits = [
            f"{g} ({self.gwas_by_gene[g]['cytoband']}, {self.gwas_by_gene[g]['effect_years_anm']:+.2f}y ANM)"
            for g in genes_u
            if g in self.gwas_by_gene
        ]
        program_hits = sorted({self.progs.loc[p, "panel_e_axis"] for g in genes_u for p in self.progs_by_gene.get(g, []) if p in self.progs.index})

        # Multi-scale consistency check (Molecule <-> Cell <-> Niche <-> Organ <-> Endocrine)
        scale_scores = {
            "molecule": g2["score"],
            "cell": g1["score"],
            "niche": g4["score"],
            "organ": g3["score"],
            "endocrine": round(0.5 * g2["score"] + 0.5 * g5["score"], 3),
        }
        scale_spread = float(max(scale_scores.values()) - min(scale_scores.values()))
        cross_scale_penalty = max(0.0, (scale_spread - 0.35) * 0.30)

        # Combine empirical evidence vs prior evidence (NEVER upgrade on prior evidence alone!)
        empirical_score = 0.32 * g3["score"] + 0.32 * g5["score"] + 0.20 * g4["score"] + 0.16 * g1["score"]
        prior_score = g2["score"]
        raw_conf = 0.72 * empirical_score + 0.28 * prior_score - cross_scale_penalty

        # Enforce "never upgrade on prior evidence alone": cap confidence at empirical_score + 0.10
        conf = min(raw_conf, empirical_score + 0.10)

        # Apply trap penalties
        hard_trap = claim.is_imputed or (not claim.donor_split_verified)
        if hard_trap:
            conf = min(conf, 0.22)
        if age_conflict_trap:
            conf = min(conf, 0.34)
        if not claim.batch_adjusted:
            conf = max(0.05, conf - 0.22)
        conf = round(float(np.clip(conf, 0.05, 0.96)), 3)

        # Calibrated Verdict (Panel D Box 04)
        if hard_trap or conf < 0.28:
            verdict = "Unsupported"
        elif age_conflict_trap or (not claim.batch_adjusted) or conf < 0.48:
            verdict = "Conflicting"
        elif conf >= 0.72 and all(g["status"] != "FAIL" for g in gates):
            verdict = "Supported"
        else:
            verdict = "Plausible"

        # Panel E Evidence Tier (T1 -> T5: report highest verified tier reached)
        if verdict in ("Unsupported", "Conflicting"):
            tier = "T0_Blocked_By_Audit"
        elif claim.has_experimental_assay:
            tier = "T5_Experimental"
        elif claim.has_mouse_ortholog_support and claim.has_independent_cohort and g4["status"] == "PASS":
            tier = "T4_Cross_Species"
        elif claim.has_independent_cohort and g4["status"] == "PASS":
            tier = "T3_Independent_Cohort"
        elif g4["status"] == "PASS":
            tier = "T2_Spatial_Colocalized"
        else:
            tier = "T1_In_Silico_Audited"

        needs_expert_review = verdict in ("Conflicting", "Plausible") or len(traps) > 0

        return {
            "claim": asdict(claim),
            "verdict": verdict,
            "confidence": conf,
            "evidence_tier": tier,
            "empirical_score": round(empirical_score, 3),
            "prior_score": round(prior_score, 3),
            "cross_scale_penalty": round(cross_scale_penalty, 3),
            "scale_scores": scale_scores,
            "audit_gates": gates,
            "traps_triggered": traps,
            "evidence_graph_context": {
                "verified_hops": hops,
                "upstream_ovarian_tfs_collectri": tf_links,
                "menopause_gwas_loci": gwas_hits,
                "pathway_programs": program_hits,
            },
            "route_to_expert_queue": needs_expert_review,
        }
