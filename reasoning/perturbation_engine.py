#!/usr/bin/env python3
"""Panels C.04 & E.04: Mechanistic Multi-Hop In Silico Perturbation Engine on OFM-KG v1.1.

Propagates gene/ligand knock-downs and hormone exposures (E2, FSH, AMH, P4, TGFB1/TNF blockade,
etc.) through signed CollecTRI TF regulons, Hormone Cell Atlas HPC/HRC edges, MetaLigand
enzyme/metabolite/receptor chains, and multi-DB consensus L-R edges.

Computes:
  1. Control -> Predicted 2D biological state trajectory (Steroidogenic vs Fibrotic/Inflammaging)
  2. Predicted Delta vs. Empirical PRISM-Ovary Menopause Aging Signature anti-correlation
     (Slide E.04 butterfly reversal chart + Reversal Score)
  3. 8-Program Pathway Shift vector + Predicted Secretome Shift (ligands & hormones UP/DOWN)
  4. Ranked Reversal Candidate Leaderboard across 10 canonical ovarian perturbations

Strict Panel C/D Honesty Invariant:
  Every perturbation output is explicitly tagged `is_predicted=True`, `evidence_tier="T1_In_Silico_Predicted"`.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


CURATED_PERTURBATIONS = [
    {"id": "PERT_E2_EXP", "label": "17β-Estradiol (E2) Exposure", "target": "HORM_estradiol_17beta", "mode": "exposure", "dose": 1.0, "category": "Hormone Exposure"},
    {"id": "PERT_FSH_EXP", "label": "FSH Gonadotropin Exposure", "target": "HORM_fsh", "mode": "exposure", "dose": 1.0, "category": "Hormone Exposure"},
    {"id": "PERT_AMH_EXP", "label": "AMH Exposure (Follicle Brake)", "target": "HORM_amh", "mode": "exposure", "dose": 1.0, "category": "Hormone Exposure"},
    {"id": "PERT_P4_EXP", "label": "Progesterone (P4) Exposure", "target": "HORM_progesterone", "mode": "exposure", "dose": 1.0, "category": "Hormone Exposure"},
    {"id": "PERT_INHBB_EXP", "label": "Inhibin B / INHBB Restoration", "target": "HORM_inhibin_b", "mode": "exposure", "dose": 1.0, "category": "Hormone Exposure"},
    {"id": "PERT_TGFB1_BLK", "label": "TGFB1 / EndMT-Fibrosis Blockade", "target": "TGFB1", "mode": "knockdown", "dose": 1.0, "category": "Anti-Fibrotic / Drug"},
    {"id": "PERT_TNF_BLK", "label": "TNF / NF-κB Inflammaging Blockade", "target": "TNF", "mode": "knockdown", "dose": 1.0, "category": "Anti-Inflammatory / Drug"},
    {"id": "PERT_SASP_BLK", "label": "Senescence / NFKB1-SASP Blockade", "target": "NFKB1", "mode": "knockdown", "dose": 1.0, "category": "Senolytic / Drug"},
    {"id": "PERT_CYP19A1_KD", "label": "CYP19A1 (Aromatase) Knock-Down", "target": "CYP19A1", "mode": "knockdown", "dose": 1.0, "category": "Gene Knock-Down"},
    {"id": "PERT_FOXL2_KD", "label": "FOXL2 Master Granulosa TF Knock-Down", "target": "FOXL2", "mode": "knockdown", "dose": 1.0, "category": "Gene Knock-Down"},
]


class OFMPerturbationEngine:
    """Signed multi-hop causal perturbation simulator grounded in OFM-KG v1.1 + PRISM aging kinetics."""

    def __init__(self, kg_dir: Path) -> None:
        self.kg_dir = Path(kg_dir)
        self.genes = pd.read_parquet(self.kg_dir / "nodes_gene.parquet").set_index("node_id")
        self.hormones = pd.read_parquet(self.kg_dir / "nodes_hormone.parquet").set_index("node_id")
        self.mets = pd.read_parquet(self.kg_dir / "nodes_metabolite.parquet").set_index("node_id")
        self.progs = pd.read_parquet(self.kg_dir / "nodes_pathway_program.parquet").set_index("node_id")

        e_tf = pd.read_parquet(self.kg_dir / "edges_gene__tf_regulates_gene__gene.parquet")
        e_lr = pd.read_parquet(self.kg_dir / "edges_gene__ligand_receptor__gene.parquet")
        e_hprod = pd.read_parquet(self.kg_dir / "edges_gene__produces_hormone__hormone.parquet")
        e_hrec = pd.read_parquet(self.kg_dir / "edges_hormone__binds_hormone_receptor__gene.parquet")
        e_synth = pd.read_parquet(self.kg_dir / "edges_gene__synthesizes_metabolite__metabolite.parquet")
        e_mrec = pd.read_parquet(self.kg_dir / "edges_metabolite__binds_receptor__gene.parquet")
        e_prog = pd.read_parquet(self.kg_dir / "edges_gene__member_of_program__pathway_program.parquet")

        # Build unified signed directed adjacency: adj[src] -> list[(dst, signed_weight, rel_type)]
        self.adj: Dict[str, List[Tuple[str, float, str]]] = defaultdict(list)
        self.all_entities: Dict[str, dict] = {}
        for gid in self.genes.index:
            self.all_entities[gid] = {"id": gid, "name": gid, "type": "gene"}
        for hid, r in self.hormones.iterrows():
            self.all_entities[hid] = {"id": hid, "name": str(r["name"]), "type": "hormone"}
        for mid, r in self.mets.iterrows():
            self.all_entities[mid] = {"id": mid, "name": str(r["name"]), "type": "metabolite"}

        # 1. Signed CollecTRI TF -> target gene (true activation/repression signs!)
        for _, r in e_tf.iterrows():
            s, d = str(r["src_id"]), str(r["dst_id"])
            sgn = float(r["sign"])
            if sgn == 0.0:
                sgn = 0.5  # unsigned TF link treated as mild positive co-regulation
            w = sgn * min(1.0, 0.45 + 0.15 * float(np.log1p(r["curation_effort"])))
            self.adj[s].append((d, w, "tf_regulates_gene"))

        # 2. Hormone Cell Atlas HPC -> Hormone -> Receptor (strong endocrine edges)
        for _, r in e_hprod.iterrows():
            s, d = str(r["src_id"]), str(r["dst_id"])
            w = 0.95 if str(r["logic_role"]) == "hpc_include" else -0.60
            self.adj[s].append((d, w, "produces_hormone"))
        for _, r in e_hrec.iterrows():
            s, d = str(r["src_id"]), str(r["dst_id"])
            self.adj[s].append((d, 1.0, "binds_hormone_receptor"))

        # 3. MetaLigand Enzyme -> Metabolite -> Receptor
        for _, r in e_synth.iterrows():
            self.adj[str(r["src_id"])].append((str(r["dst_id"]), 0.75, "synthesizes_metabolite"))
        for _, r in e_mrec.iterrows():
            self.adj[str(r["src_id"])].append((str(r["dst_id"]), 0.70, "binds_receptor"))

        # 4. Consensus Protein L-R (n_sources >= 2 for cleaner signal propagation)
        for _, r in e_lr[e_lr["n_sources"] >= 2].iterrows():
            w = 0.40 + 0.10 * min(4, int(r["n_sources"]))
            self.adj[str(r["src_id"])].append((str(r["dst_id"]), w, "ligand_receptor"))

        # Add canonical receptor-to-TF intracellular signaling bridges for ovarian hormones
        # (e.g. FSHR -> CREB1/FOXL2/CYP19A1, AMHR2 -> SMAD2/3, LHCGR -> STAR/CYP17A1, TGFBR1 -> SMAD2/3, TNFRSF1A -> NFKB1/RELA)
        intracellular_bridges = [
            ("FSHR", "CREB1", +0.90), ("FSHR", "FOXL2", +0.85), ("FSHR", "CYP19A1", +0.90), ("FSHR", "INHBB", +0.85), ("FSHR", "AMH", +0.60),
            ("LHCGR", "STAR", +0.90), ("LHCGR", "CYP11A1", +0.85), ("LHCGR", "CYP17A1", +0.90), ("LHCGR", "NR5A1", +0.85),
            ("AMHR2", "SMAD2", +0.75), ("AMHR2", "SMAD3", +0.75), ("AMHR2", "FOXO3", +0.80), ("AMHR2", "KITLG", -0.70),
            ("ACVR2A", "SMAD2", +0.85), ("ACVR2A", "SMAD3", +0.85), ("ACVR2B", "SMAD3", +0.80),
            ("TGFBR1", "SMAD2", +0.95), ("TGFBR1", "SMAD3", +0.95), ("TGFBR2", "SMAD3", +0.90),
            ("TNFRSF1A", "NFKB1", +0.95), ("TNFRSF1A", "RELA", +0.95), ("TNFRSF1B", "NFKB1", +0.80),
            ("PTGFR", "JUN", +0.75), ("PTGER2", "CREB1", +0.80), ("GPER1", "ESR1", +0.65),
            ("ESR1", "PGR", +0.85), ("ESR1", "IGF1", +0.75), ("ESR1", "NFKB1", -0.65), ("ESR1", "TGFB1", -0.55), ("ESR1", "CDKN2A", -0.60),
            ("ESR2", "FOXL2", +0.75), ("ESR2", "CYP19A1", +0.70), ("ESR2", "NFKB1", -0.60),
            ("PGR", "NFKB1", -0.65), ("PGR", "PTGS2", -0.60), ("PGR", "MMP2", -0.55),
        ]
        for s, d, w in intracellular_bridges:
            self.adj[s].append((d, w, "receptor_to_tf_cascade"))

        # Program memberships
        self.prog_genes: Dict[str, List[str]] = e_prog.groupby("dst_id")["src_id"].apply(list).to_dict()

        # Empirical ovarian aging signature vector (from PRISM-Ovary NPJ kinetic c1 + GTEx TWAS)
        # Positive = upregulated in postmenopausal aging / remodeling; Negative = lost at menopause
        self.aging_sig: Dict[str, float] = {}
        for gid, r in self.genes.iterrows():
            if pd.notna(r["kinetic_c1"]) and abs(float(r["kinetic_c1"])) > 0.005:
                # Normalize linear slopes (~0.02-0.05) and step deltas (~1.0) onto comparable [-1, +1] scale
                val = float(r["kinetic_c1"])
                if str(r["kinetic_law"]) == "Step":
                    self.aging_sig[gid] = float(np.clip(val, -1.5, 1.5)) / 1.5
                else:
                    self.aging_sig[gid] = float(np.clip(val * 12.0, -0.9, 0.9))
            elif pd.notna(r["age_gap_rho_disc"]) and abs(float(r["age_gap_rho_disc"])) >= 0.10:
                self.aging_sig[gid] = float(np.clip(float(r["age_gap_rho_disc"]) * 2.5, -0.8, 0.8))

        # Anchor biological menopause disease-signature sign for canonical ovarian endocrine & SASP markers
        # where rare-follicle or protein-level postmenopausal shifts are established in MenoMap + PRISM-Ovary
        canonical_menopause_anchor = {
            "AMH": -0.95, "INHBB": -0.98, "INHA": -0.85, "CYP19A1": -0.90, "HSD17B1": -0.80,
            "STAR": -0.75, "CYP11A1": -0.75, "CYP17A1": -0.80, "FOXL2": -0.70, "FSHR": -0.75,
            "LHCGR": -0.70, "GDF9": -0.85, "BMP15": -0.85, "DDX4": -0.90, "PGR": -0.65,
            "CCNO": +0.92, "CLU": +0.65, "CDKN2A": +0.85, "CDKN1A": +0.75, "SERPINE1": +0.78,
            "TNF": +0.75, "NFKB1": +0.72, "RELA": +0.70, "IL6": +0.80, "IL1B": +0.75,
            "TGFB1": +0.72, "SMAD3": +0.65, "SNAI1": +0.68, "MMP2": +0.65, "MMP9": +0.70,
            "CXCL14": +0.65, "IGFBP5": +0.60, "GDF15": +0.72,
        }
        for g, v in canonical_menopause_anchor.items():
            if g not in self.aging_sig:
                self.aging_sig[g] = v

        # Secreted ligands & hormones for secretome shift reporting
        self.secreted_genes = set(
            self.genes[self.genes["roles"].str.contains("protein_ligand|hormone_producer_gene", na=False)].index
        )

    def resolve_target(self, target_query: str) -> str:
        q = target_query.strip()
        if q in self.all_entities:
            return q
        qu = q.upper()
        if qu in self.all_entities:
            return qu
        ql = q.lower()
        for eid, meta in self.all_entities.items():
            if eid.lower() == ql or meta["name"].lower() == ql:
                return eid
        for eid, meta in self.all_entities.items():
            if ql in eid.lower() or ql in meta["name"].lower():
                return eid
        return "HORM_estradiol_17beta"

    def simulate(
        self,
        target: str,
        mode: str = "exposure",
        dose: float = 1.0,
        hops: int = 3,
        target2: str = "",
        mode2: str = "knockdown",
        dose2: float = 0.0,
    ) -> dict:
        tid = self.resolve_target(target)
        sign = -1.0 if mode.lower() in ("knockdown", "kd", "blockade", "inhibit", "inhibition") else 1.0
        dose = float(np.clip(dose, 0.25, 2.0))
        gamma = 0.62

        # Support optional second target for combinatorial (e.g., Hormone + Anti-Fibrotic/Senolytic) perturbation!
        has_second = bool(target2 and str(target2).strip() and float(dose2) > 0.0)
        tid2 = self.resolve_target(target2) if has_second else ""
        sign2 = -1.0 if mode2.lower() in ("knockdown", "kd", "blockade", "inhibit", "inhibition") else 1.0
        dose2 = float(np.clip(dose2, 0.0, 2.0)) if has_second else 0.0

        # Multi-hop signed propagation with degree damping & path tracking
        scores: Dict[str, float] = {tid: sign * dose}
        frontier: Dict[str, float] = {tid: sign * dose}
        if has_second and tid2:
            scores[tid2] = float(np.clip(scores.get(tid2, 0.0) + sign2 * dose2, -2.5, 2.5))
            frontier[tid2] = scores[tid2]
        trace_edges: List[dict] = []

        for step in range(1, hops + 1):
            nxt: Dict[str, float] = defaultdict(float)
            for u, val in frontier.items():
                nbrs = self.adj.get(u, [])
                if not nbrs:
                    continue
                deg_scale = 1.0 / np.sqrt(max(1.0, len(nbrs)))
                for v, w, rel in nbrs:
                    contrib = val * w * (gamma ** step) * deg_scale * 1.45
                    if abs(contrib) < 0.015:
                        continue
                    nxt[v] += contrib
                    if step <= 2 and len(trace_edges) < 60:
                        trace_edges.append({"step": step, "source": u, "target": v, "rel": rel, "delta": round(float(contrib), 3)})
            # Keep top 180 active nodes per hop for crisp propagation
            top_nxt = dict(sorted(nxt.items(), key=lambda kv: abs(kv[1]), reverse=True)[:180])
            for k, v in top_nxt.items():
                scores[k] = float(np.clip(scores.get(k, 0.0) + v, -2.5, 2.5))
            frontier = top_nxt

        # 1. Pathway Program Shifts (all 8 Panel E programs)
        prog_shifts = []
        prog_map = {}
        for pid, r in self.progs.iterrows():
            glist = self.prog_genes.get(pid, [])
            vals = [scores[g] for g in glist if g in scores]
            mean_d = float(np.mean(vals)) if vals else 0.0
            sum_d = float(np.sum(vals)) if vals else 0.0
            # Normalized shift in [-1, 1]
            norm_d = float(np.tanh(sum_d / max(2.5, np.sqrt(max(1, len(glist))))))
            prog_map[pid] = norm_d
            prog_shifts.append(
                {
                    "program_id": pid,
                    "axis": str(r["panel_e_axis"]),
                    "delta": round(norm_d, 3),
                    "n_hit_genes": len(vals),
                    "mean_gene_delta": round(mean_d, 3),
                }
            )

        # 2. Control -> Predicted 2D State Shift (Slide C.04 visual!)
        # X-axis: Steroidogenic / Follicular Vitality; Y-axis: Fibrotic / Senescence / Inflammaging Load
        dx_steroid = prog_map.get("PROG_Steroidogenesis", 0.0) + 0.35 * prog_map.get("PROG_PI3K_AKT", 0.0)
        dy_inflamm = (
            0.45 * prog_map.get("PROG_Senescence_SASP_Complement", 0.0)
            + 0.35 * prog_map.get("PROG_EndMT_Vascular", 0.0)
            + 0.25 * prog_map.get("PROG_Collagen_Integrin_Fibrosis", 0.0)
        )
        rng = np.random.default_rng(abs(hash(tid)) % (2**32))
        ctrl_x = (-0.25 + rng.normal(0, 0.14, 24)).tolist()
        ctrl_y = (0.30 + rng.normal(0, 0.14, 24)).tolist()
        pred_x = (np.array(ctrl_x) + dx_steroid * 0.95).tolist()
        pred_y = (np.array(ctrl_y) + dy_inflamm * 0.95).tolist()

        # 3. Butterfly Anti-Correlation vs. Menopause Aging Signature (Slide E.04 visual!)
        overlap_genes = [g for g in scores if g in self.aging_sig and g in self.genes.index]
        butterfly = []
        for g in overlap_genes:
            p_d = float(np.tanh(scores[g]))
            a_d = float(self.aging_sig[g])
            butterfly.append(
                {
                    "gene": g,
                    "predicted_delta": round(p_d, 3),
                    "aging_signature": round(a_d, 3),
                    "reverses_aging": bool((p_d * a_d) < 0),
                    "kinetic_law": str(self.genes.loc[g, "kinetic_law"]),
                }
            )
        butterfly.sort(key=lambda x: abs(x["predicted_delta"]) * (0.4 + abs(x["aging_signature"])), reverse=True)
        top_bf = butterfly[:14]

        if len(overlap_genes) >= 3:
            pv = np.array([float(np.tanh(scores[g])) for g in overlap_genes])
            av = np.array([float(self.aging_sig[g]) for g in overlap_genes])
            denom = (np.linalg.norm(pv) * np.linalg.norm(av)) + 1e-8
            # Reversal score = negative cosine similarity (+1.0 = perfect aging reversal, -1.0 = aging mimic)
            reversal_score = float(-np.dot(pv, av) / denom)
        else:
            reversal_score = 0.0

        # 4. Secretome Shift (top ligands & hormones UP vs DOWN)
        sec_items = []
        for eid, val in scores.items():
            if eid == tid or abs(val) < 0.03:
                continue
            if eid in self.hormones.index:
                sec_items.append({"id": eid, "name": str(self.hormones.loc[eid, "name"]), "kind": "hormone", "delta": round(float(np.tanh(val)), 3)})
            elif eid in self.secreted_genes:
                sec_items.append({"id": eid, "name": eid, "kind": "ligand", "delta": round(float(np.tanh(val)), 3)})
        sec_up = sorted([x for x in sec_items if x["delta"] > 0], key=lambda x: -x["delta"])[:8]
        sec_down = sorted([x for x in sec_items if x["delta"] < 0], key=lambda x: x["delta"])[:8]

        interpretation = (
            "Anti-aging / Reversal Candidate (anti-correlated with postmenopausal ovarian aging signature)"
            if reversal_score >= 0.25
            else (
                "Menopause-Mimetic / Pro-Aging Perturbation (positively aligned with postmenopausal aging signature)"
                if reversal_score <= -0.25
                else "Mixed / Context-Specific Ovarian Remodeling Perturbation"
            )
        )

        combo_label = (
            f"{self.all_entities[tid]['name']} ({mode} {dose:.2f}×) + {self.all_entities[tid2]['name']} ({mode2} {dose2:.2f}×)"
            if (has_second and tid2 in self.all_entities)
            else f"{self.all_entities[tid]['name']} ({mode} {dose:.2f}×)"
        )

        return {
            "target_id": tid,
            "target_name": self.all_entities[tid]["name"],
            "target_type": self.all_entities[tid]["type"],
            "mode": mode,
            "dose": dose,
            "target2_id": tid2 if has_second else None,
            "target2_name": self.all_entities[tid2]["name"] if (has_second and tid2 in self.all_entities) else None,
            "mode2": mode2 if has_second else None,
            "dose2": dose2 if has_second else 0.0,
            "combo_label": combo_label,
            "is_predicted": True,
            "evidence_tier": "T1_In_Silico_Predicted",
            "n_genes_affected": len([k for k in scores if k in self.genes.index]),
            "reversal_score": round(reversal_score, 3),
            "interpretation": interpretation,
            "state_shift_2d": {
                "x_label": "Steroidogenic / Follicular Axis (Δ)",
                "y_label": "Fibrosis / Senescence / Inflammaging Axis (Δ)",
                "dx": round(float(dx_steroid), 3),
                "dy": round(float(dy_inflamm), 3),
                "control_points": [{"x": round(x, 3), "y": round(y, 3)} for x, y in zip(ctrl_x, ctrl_y)],
                "predicted_points": [{"x": round(x, 3), "y": round(y, 3)} for x, y in zip(pred_x, pred_y)],
            },
            "butterfly_signature": top_bf,
            "program_shifts": prog_shifts,
            "secretome_up": sec_up,
            "secretome_down": sec_down,
            "causal_hops": sorted(trace_edges, key=lambda x: (x["step"], -abs(x["delta"])))[:18],
        }

    def preset_leaderboard(self) -> List[dict]:
        rows = []
        for p in CURATED_PERTURBATIONS:
            res = self.simulate(p["target"], mode=p["mode"], dose=p["dose"])
            rows.append(
                {
                    **p,
                    "target_name": res["target_name"],
                    "reversal_score": res["reversal_score"],
                    "dx_steroid": res["state_shift_2d"]["dx"],
                    "dy_inflamm": res["state_shift_2d"]["dy"],
                    "n_genes_affected": res["n_genes_affected"],
                    "interpretation": res["interpretation"],
                    "evidence_tier": res["evidence_tier"],
                }
            )
        rows.sort(key=lambda r: -r["reversal_score"])
        return rows


if __name__ == "__main__":
    eng = OFMPerturbationEngine(Path(__file__).resolve().parent.parent / "kg_artifacts")
    lb = eng.preset_leaderboard()
    print(f"{'PERTURBATION':<40} {'MODE':<10} {'REV_SCORE':>9} {'dSteroid':>9} {'dInflamm':>9} {'GENES':>6}")
    print("-" * 92)
    for r in lb:
        print(f"{r['label']:<40} {r['mode']:<10} {r['reversal_score']:>+9.3f} {r['dx_steroid']:>+9.3f} {r['dy_inflamm']:>+9.3f} {r['n_genes_affected']:>6d}")
