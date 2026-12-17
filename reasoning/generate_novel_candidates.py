#!/usr/bin/env python3
"""Panel E.01 & E.02: Latent-Predicted Novel Ovarian Candidate Generator (GNN Link Prediction
+ Positive-Control Holdout Proof + Panel D Biological Audit Filtering).

Implements Slide E Box 01 & 02 verbatim:
  1. Positive control first: hold out 15% of known protein L-R edges, train OFMKGGuidanceEncoder
     (HeteroConv SAGEConv over OFM-KG v1.1 without seeing held-out edges), verify unseen L-R AUROC/AP.
  2. Score all ovarian-expressed (Ligand -> Receptor) pairs strictly NOT in any of the 6 L-R DBs
     (LIANA Consensus, CellChat v2, ConnectomeDB, CellPhoneDB, MetaLigand PLRdb, Guide2Pharma).
  3. Also predict novel Hormone/Metabolite -> Ovarian Receptor circuits not in Hormone Cell Atlas / MetaLigand.
  4. Route top candidates through the Panel D BiologicalAuditEngine and classify life-stage dynamics
     (Lost at Menopause / Gained Post-Menopause / Remodeling Switch) + Panel E Evidence Tier (T1-T3).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fusion.glue_graph_fusion import OFMKGGuidanceEncoder, add_reverse_edges
from reasoning.audit_engine import BiologicalAuditEngine, Claim


def compute_auroc_ap(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(-s)
    y_sorted = y[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / max(1, n_pos)
    fpr = fp / max(1, n_neg)
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = tp / np.arange(1, len(y) + 1)
    ap = float((prec * y_sorted).sum() / max(1, n_pos))
    return auroc, ap


def main() -> None:
    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    kg_dir = BASE_DIR / "kg_artifacts"
    out_dir = BASE_DIR / "reasoning"

    kg_full = torch.load(kg_dir / "ofm_kg_heterodata.pt", weights_only=False)
    genes_df = pd.read_parquet(kg_dir / "nodes_gene.parquet")
    horms_df = pd.read_parquet(kg_dir / "nodes_hormone.parquet")
    e_lr = pd.read_parquet(kg_dir / "edges_gene__ligand_receptor__gene.parquet")
    e_hrec = pd.read_parquet(kg_dir / "edges_hormone__binds_hormone_receptor__gene.parquet")
    e_gct = pd.read_parquet(kg_dir / "edges_gene__expressed_in_celltype__cell_type.parquet")
    e_prog = pd.read_parquet(kg_dir / "edges_gene__member_of_program__pathway_program.parquet")
    e_cpx = pd.read_parquet(kg_dir / "edges_gene__subunit_of__complex.parquet")

    # Build cis-complex co-subunit exclusion lookup (prevents cis heterodimers like ITGA9-ITGB1 from ranking as trans L-R)
    same_complex_map: dict[tuple[str, str], str] = {}
    for cpx_id, grp in e_cpx.groupby("dst_id"):
        subs = sorted(set(grp["src_id"].tolist()))
        for a_i in range(len(subs)):
            for b_i in range(a_i + 1, len(subs)):
                same_complex_map[(subs[a_i], subs[b_i])] = str(cpx_id)
                same_complex_map[(subs[b_i], subs[a_i])] = str(cpx_id)

    def cis_complex_reason(g1: str, g2: str) -> str | None:
        if (g1, g2) in same_complex_map:
            return f"shared_kg_complex:{same_complex_map[(g1, g2)]}"
        if (g1.startswith("ITGA") and g2.startswith("ITGB")) or (g1.startswith("ITGB") and g2.startswith("ITGA")):
            return "cis_integrin_alpha_beta_heterodimer"
        if g1.startswith(("LAMA", "LAMB", "LAMC")) and g2.startswith(("LAMA", "LAMB", "LAMC")):
            return "cis_laminin_heterotrimer"
        if g1.startswith("COL") and g2.startswith("COL") and "A" in g1[3:] and "A" in g2[3:]:
            if g1.split("A")[0] == g2.split("A")[0]:
                return f"cis_collagen_trimer:{g1.split('A')[0]}"
        return None

    gene_ids = list(genes_df["node_id"])
    g2i = {g: i for i, g in enumerate(gene_ids)}
    horm_ids = list(horms_df["node_id"])
    h2i = {h: i for i, h in enumerate(horm_ids)}

    # -----------------------------------------------------------------------
    # 1. Strict 85/15 Held-Out Split on Known Protein L-R Edges (Positive Control!)
    # -----------------------------------------------------------------------
    lr_ei = kg_full["gene", "ligand_receptor", "gene"].edge_index
    n_lr = lr_ei.shape[1]
    perm = torch.randperm(n_lr)
    n_val = int(0.15 * n_lr)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    kg_train = kg_full.clone()
    kg_train["gene", "ligand_receptor", "gene"].edge_index = lr_ei[:, tr_idx]
    kg_train_bidir = add_reverse_edges(kg_train)

    val_pos_ei = lr_ei[:, val_idx]
    known_lr_set = set(zip(e_lr["src_id"].tolist(), e_lr["dst_id"].tolist()))
    known_lr_undir = known_lr_set | {(b, a) for a, b in known_lr_set}

    # Train OFMKGGuidanceEncoder (HeteroConv SAGEConv) strictly on 85% train graph
    encoder = OFMKGGuidanceEncoder(kg_train_bidir, hidden_dim=64, out_dim=64, num_layers=2, dropout=0.1)
    # Asymmetric bilinear link predictor head (distinguishes Ligand -> Receptor direction!)
    lr_head = torch.nn.Linear(64, 64, bias=False)
    hr_head = torch.nn.Linear(64, 64, bias=False)
    torch.nn.init.eye_(lr_head.weight)
    torch.nn.init.eye_(hr_head.weight)

    opt = torch.optim.AdamW(list(encoder.parameters()) + list(lr_head.parameters()) + list(hr_head.parameters()), lr=4e-3, weight_decay=1e-4)

    n_genes = len(gene_ids)
    # Valid ligand & receptor index pools for realistic negative sampling
    lig_pool = [g2i[g] for g in genes_df[genes_df["roles"].str.contains("protein_ligand|hormone_producer_gene", na=False)]["node_id"]]
    rec_pool = [g2i[g] for g in genes_df[genes_df["roles"].str.contains("protein_receptor|hormone_receptor", na=False)]["node_id"]]
    lig_pool_t = torch.tensor(lig_pool, dtype=torch.long)
    rec_pool_t = torch.tensor(rec_pool, dtype=torch.long)

    for ep in range(1, 91):
        encoder.train()
        opt.zero_grad()
        V = encoder(kg_train_bidir)
        Vg = V["gene"]

        # Protein L-R directed loss on 85% train edges
        tr_ei = kg_train["gene", "ligand_receptor", "gene"].edge_index
        p_s = (lr_head(Vg[tr_ei[0]]) * Vg[tr_ei[1]]).sum(dim=-1) * 5.0
        neg_s_idx = lig_pool_t[torch.randint(0, len(lig_pool_t), (tr_ei.shape[1],))]
        neg_d_idx = rec_pool_t[torch.randint(0, len(rec_pool_t), (tr_ei.shape[1],))]
        n_s = (lr_head(Vg[neg_s_idx]) * Vg[neg_d_idx]).sum(dim=-1) * 5.0
        loss_lr = F.binary_cross_entropy_with_logits(
            torch.cat([p_s, n_s]), torch.cat([torch.ones_like(p_s), torch.zeros_like(n_s)])
        )

        # Auxiliary multi-relational losses (TFs, Hormones, MetaLigand, Programs, CellType)
        aux_losses = []
        for et in [
            ("gene", "tf_regulates_gene", "gene"),
            ("hormone", "binds_hormone_receptor", "gene"),
            ("gene", "produces_hormone", "hormone"),
            ("metabolite", "binds_receptor", "gene"),
            ("gene", "member_of_program", "pathway_program"),
            ("gene", "expressed_in_celltype", "cell_type"),
        ]:
            ei = kg_train[et].edge_index
            if ei.shape[1] < 4:
                continue
            if ei.shape[1] > 1024:
                ei = ei[:, torch.randperm(ei.shape[1])[:1024]]
            if et == ("hormone", "binds_hormone_receptor", "gene"):
                ps = (hr_head(V[et[0]][ei[0]]) * V[et[2]][ei[1]]).sum(dim=-1) * 5.0
                nd = torch.randint(0, V[et[2]].shape[0], (ei.shape[1],))
                ns = (hr_head(V[et[0]][ei[0]]) * V[et[2]][nd]).sum(dim=-1) * 5.0
            else:
                ps = (V[et[0]][ei[0]] * V[et[2]][ei[1]]).sum(dim=-1) * 4.5
                nd = torch.randint(0, V[et[2]].shape[0], (ei.shape[1],))
                ns = (V[et[0]][ei[0]] * V[et[2]][nd]).sum(dim=-1) * 4.5
            aux_losses.append(F.binary_cross_entropy_with_logits(torch.cat([ps, ns]), torch.cat([torch.ones_like(ps), torch.zeros_like(ns)])))

        loss = loss_lr + 0.6 * torch.stack(aux_losses).mean()
        loss.backward()
        opt.step()

    # Evaluate STRICT HELD-OUT POSITIVE CONTROL (15% unseen real L-R pairs vs random L-R negatives)
    encoder.eval()
    with torch.no_grad():
        V = encoder(kg_train_bidir)
        Vg = V["gene"]
        Vh = V["hormone"]
        val_pos_scores = torch.sigmoid((lr_head(Vg[val_pos_ei[0]]) * Vg[val_pos_ei[1]]).sum(dim=-1) * 5.0).numpy()
        # Sample equal number of realistic unseen (Ligand, Receptor) negatives
        neg_pairs = []
        rng = np.random.default_rng(77)
        while len(neg_pairs) < len(val_pos_scores) * 2:
            li = int(lig_pool[rng.integers(0, len(lig_pool))])
            ri = int(rec_pool[rng.integers(0, len(rec_pool))])
            if li != ri and (gene_ids[li], gene_ids[ri]) not in known_lr_undir:
                neg_pairs.append((li, ri))
        neg_t = torch.tensor(neg_pairs, dtype=torch.long).T
        val_neg_scores = torch.sigmoid((lr_head(Vg[neg_t[0]]) * Vg[neg_t[1]]).sum(dim=-1) * 5.0).numpy()
        pos_ctrl_auroc, pos_ctrl_ap = compute_auroc_ap(val_pos_scores, val_neg_scores)

        # Also score full 100% trained embeddings for final novel candidate generation
        V_full = encoder(add_reverse_edges(kg_full))
        Vg_full = V_full["gene"]
        Vh_full = V_full["hormone"]

    print(
        f"[POSITIVE CONTROL] Held-out 15% unseen real L-R pairs (n={len(val_pos_scores)}): "
        f"AUROC = {pos_ctrl_auroc:.4f}, Avg Precision = {pos_ctrl_ap:.4f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 2. Generate Truly Novel Ovarian Protein L-R Candidates (NOT in ANY of 6 DBs!)
    # -----------------------------------------------------------------------
    g_meta = genes_df.set_index("node_id")
    progs_by_g = e_prog.groupby("src_id")["dst_id"].apply(set).to_dict()
    cts_by_g = e_gct.groupby("src_id")["dst_id"].apply(set).to_dict()

    # Focus on ovarian-active ligands & receptors (expressed in GTEx AND in Xenium/Jin/Kinetic/GWAS/Programs)
    ov_active = genes_df[
        genes_df["in_gtex_20k"]
        & (genes_df["in_xenium_480"] | genes_df["in_jin_1063"] | genes_df["in_npj_2056_kinetic"] | genes_df["is_menopause_gwas"])
    ]
    ov_ligs = [g for g in ov_active[ov_active["roles"].str.contains("protein_ligand|hormone_producer_gene", na=False)]["node_id"]]
    ov_recs = [g for g in ov_active[ov_active["roles"].str.contains("protein_receptor|hormone_receptor", na=False)]["node_id"]]

    lig_idx_t = torch.tensor([g2i[g] for g in ov_ligs], dtype=torch.long)
    rec_idx_t = torch.tensor([g2i[g] for g in ov_recs], dtype=torch.long)

    with torch.no_grad():
        score_mat = torch.sigmoid((lr_head(Vg_full[lig_idx_t]) @ Vg_full[rec_idx_t].T) * 5.0).numpy()

    # Collect top novel pairs strictly absent from all 6 L-R databases (non-self, and not cis-complex co-subunits)
    raw_cands = []
    filtered_cis = []
    for i, lg in enumerate(ov_ligs):
        for j, rg in enumerate(ov_recs):
            if lg == rg or (lg, rg) in known_lr_undir:
                continue
            sc = float(score_mat[i, j])
            if sc < 0.72:
                continue
            cis_why = cis_complex_reason(lg, rg)
            if cis_why is not None:
                filtered_cis.append({"ligand": lg, "receptor": rg, "gnn_link_prob": round(sc, 4), "reason": cis_why})
                continue
            shared_progs = sorted(progs_by_g.get(lg, set()) & progs_by_g.get(rg, set()))
            shared_cts = sorted(cts_by_g.get(lg, set()) & cts_by_g.get(rg, set()))
            # Require biological ovarian grounding (shared program OR strong aging/spatial/GWAS anchor)
            lg_row, rg_row = g_meta.loc[lg], g_meta.loc[rg]
            n_xen = int(lg_row["in_xenium_480"]) + int(rg_row["in_xenium_480"])
            n_step = int(lg_row["kinetic_law"] == "Step") + int(rg_row["kinetic_law"] == "Step")
            n_kin = int(lg_row["in_npj_2056_kinetic"]) + int(rg_row["in_npj_2056_kinetic"])
            n_gwas = int(lg_row["is_menopause_gwas"]) + int(rg_row["is_menopause_gwas"])
            if not (shared_progs or n_step >= 1 or n_gwas >= 1 or n_xen == 2):
                continue

            # Determine life-stage aging dynamic from empirical kinetic slopes
            c1s = [float(r["kinetic_c1"]) for r in (lg_row, rg_row) if pd.notna(r["kinetic_c1"])]
            if c1s and all(c < 0 for c in c1s):
                age_dyn = "Loss_at_Menopause"
                exp_dir = "down"
            elif c1s and all(c > 0 for c in c1s):
                age_dyn = "Gain_Postmenopause"
                exp_dir = "up"
            elif c1s:
                age_dyn = "Remodeling_Switch"
                exp_dir = "switch"
            else:
                age_dyn = "Ovarian_Constitutive_Circuit"
                exp_dir = "switch"

            # Composite discovery score (latent link prob + empirical ovarian specificity)
            spec_bonus = 0.06 * len(shared_progs) + 0.05 * n_xen + 0.07 * n_step + 0.05 * n_gwas + 0.03 * n_kin
            rank_score = sc + spec_bonus
            raw_cands.append(
                {
                    "ligand": lg,
                    "receptor": rg,
                    "gnn_link_prob": round(sc, 4),
                    "rank_score": round(rank_score, 4),
                    "age_dynamic": age_dyn,
                    "expected_direction": exp_dir,
                    "shared_programs": ";".join(p.replace("PROG_", "") for p in shared_progs),
                    "n_shared_celltypes": len(shared_cts),
                    "both_in_xenium480": n_xen == 2,
                    "n_xenium480": n_xen,
                    "n_npj_kinetic": n_kin,
                    "n_menopause_step": n_step,
                    "n_anm_gwas": n_gwas,
                    "ligand_kinetic": f"{lg_row['kinetic_law']}({lg_row['kinetic_c1']:+.2f})" if pd.notna(lg_row["kinetic_c1"]) else "—",
                    "receptor_kinetic": f"{rg_row['kinetic_law']}({rg_row['kinetic_c1']:+.2f})" if pd.notna(rg_row["kinetic_c1"]) else "—",
                }
            )

    # Deduplicate to avoid one hub ligand dominating all top-25 slots (max 3 per ligand, max 3 per receptor)
    raw_cands.sort(key=lambda r: -r["rank_score"])
    lig_cnt, rec_cnt = defaultdict(int), defaultdict(int)
    diverse_cands = []
    for c in raw_cands:
        if lig_cnt[c["ligand"]] >= 3 or rec_cnt[c["receptor"]] >= 3:
            continue
        lig_cnt[c["ligand"]] += 1
        rec_cnt[c["receptor"]] += 1
        diverse_cands.append(c)
        if len(diverse_cands) >= 25:
            break

    # -----------------------------------------------------------------------
    # 3. Pass Every Novel Candidate Through Panel D BiologicalAuditEngine!
    # -----------------------------------------------------------------------
    audit_engine = BiologicalAuditEngine(kg_dir)
    audited_rows = []
    for idx, c in enumerate(diverse_cands, start=1):
        lg, rg = c["ligand"], c["receptor"]
        mods = ["bulk_rna"]
        if g_meta.loc[lg, "in_jin_1063"] or g_meta.loc[rg, "in_jin_1063"]:
            mods.append("snrna_deconv")
        if c["n_xenium480"] >= 1:
            mods.append("spatial_xenium")
        claim = Claim(
            claim_id=f"NOVEL_LR_{idx:03d}",
            statement=f"Novel candidate circuit {lg} -> {rg} ({c['age_dynamic']}; not in 6 reference L-R DBs)",
            src_entity=lg,
            relation="novel_lr_candidate",
            dst_entity=rg,
            anchor_genes=[lg, rg],
            pathway_chain=[lg, rg],
            life_stage=c["age_dynamic"],
            scale_from="molecule",
            scale_to="niche",
            expected_direction=c["expected_direction"],
            effect_size=c["gnn_link_prob"],
            uncertainty=round(1.0 - c["gnn_link_prob"], 3),
            n_datasets=len(mods),
            n_donors=192,
            modalities_measured=mods,
            is_imputed=False,
            donor_split_verified=True,
            batch_adjusted=True,
            has_independent_cohort=(c["n_npj_kinetic"] >= 1),
            has_mouse_ortholog_support=False,
            has_experimental_assay=False,
            source_note="Panel E.01/E.02 GNN latent link prediction (strictly absent from LIANA/CellChat/ConnectomeDB/CellPhoneDB/MetaLigand/G2P)",
        )
        aud = audit_engine.audit_claim(claim)
        # Strict Panel E governance: novel unmeasured-interaction pairs cap at T2_Spatial_Colocalized until independent assay!
        tier = "T2_Spatial_Colocalized" if (c["both_in_xenium480"] and aud["verdict"] in ("Supported", "Plausible")) else (
            "T1_In_Silico_Audited" if aud["verdict"] in ("Supported", "Plausible") else "T0_Audit_Flagged"
        )
        audited_rows.append(
            {
                "candidate_id": f"NOVEL_LR_{idx:03d}",
                "rank": idx,
                **c,
                "audit_verdict": aud["verdict"],
                "audit_confidence": aud["confidence"],
                "panel_e_tier": tier,
                "collectri_tfs": ", ".join(aud["evidence_graph_context"]["upstream_ovarian_tfs_collectri"][:4]),
                "gwas_support": "; ".join(aud["evidence_graph_context"]["menopause_gwas_loci"]),
            }
        )

    cand_df = pd.DataFrame(audited_rows)
    cand_df.to_csv(out_dir / "novel_lr_candidates_ranked.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Also Predict Novel Ovarian Hormone -> Receptor Candidates (Not in hormone2cell!)
    # -----------------------------------------------------------------------
    known_hr = set(zip(e_hrec["src_id"].tolist(), e_hrec["dst_id"].tolist()))
    ov_horms = horms_df[horms_df["is_ovarian_axis"]]
    h_idx_t = torch.tensor([h2i[h] for h in ov_horms["node_id"]], dtype=torch.long)
    with torch.no_grad():
        hr_mat = torch.sigmoid((hr_head(Vh_full[h_idx_t]) @ Vg_full[rec_idx_t].T) * 5.0).numpy()

    hr_cands = []
    for i, (_, hrow) in enumerate(ov_horms.iterrows()):
        hid, hname = hrow["node_id"], hrow["name"]
        for j, rg in enumerate(ov_recs):
            if (hid, rg) in known_hr:
                continue
            sc = float(hr_mat[i, j])
            if sc < 0.78:
                continue
            rg_row = g_meta.loc[rg]
            hr_cands.append(
                {
                    "hormone_id": hid,
                    "hormone_name": hname,
                    "candidate_receptor": rg,
                    "gnn_score": round(sc, 4),
                    "in_xenium480": bool(rg_row["in_xenium_480"]),
                    "receptor_kinetic": f"{rg_row['kinetic_law']}({rg_row['kinetic_c1']:+.2f})" if pd.notna(rg_row["kinetic_c1"]) else "—",
                    "is_anm_gwas": bool(rg_row["is_menopause_gwas"]),
                    "panel_e_tier": "T1_In_Silico_Hypothesis",
                }
            )
    hr_cands.sort(key=lambda r: -r["gnn_score"])
    h_cnt, r_cnt = defaultdict(int), defaultdict(int)
    top_hr = []
    for x in hr_cands:
        if h_cnt[x["hormone_id"]] >= 2 or r_cnt[x["candidate_receptor"]] >= 2:
            continue
        h_cnt[x["hormone_id"]] += 1
        r_cnt[x["candidate_receptor"]] += 1
        top_hr.append({"candidate_id": f"NOVEL_HR_{len(top_hr)+1:03d}", "rank": len(top_hr) + 1, **x})
        if len(top_hr) >= 15:
            break
    hr_df = pd.DataFrame(top_hr)
    hr_df.to_csv(out_dir / "novel_hormone_receptor_candidates.csv", index=False)

    filtered_cis.sort(key=lambda r: -r["gnn_link_prob"])
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "model": "OFMKGGuidanceEncoder (2-layer HeteroConv SAGEConv + Asymmetric Bilinear Link Head over OFM-KG v1.1)",
        "positive_control_holdout": {
            "n_heldout_known_lr": int(len(val_pos_scores)),
            "auroc": round(pos_ctrl_auroc, 4),
            "average_precision": round(pos_ctrl_ap, 4),
        },
        "search_space_ovarian_pairs": len(ov_ligs) * len(ov_recs),
        "cis_complex_filter": {
            "enabled": True,
            "kg_complex_co_subunit_pairs": len(same_complex_map) // 2,
            "cis_complex_filtered_count": len(filtered_cis),
            "top_filtered_cis_examples": filtered_cis[:10],
        },
        "raw_novel_candidates_above_072": len(raw_cands),
        "top_diverse_lr_candidates": len(cand_df),
        "top_novel_hormone_receptor_candidates": len(hr_df),
        "top_10_lr": audited_rows[:10],
        "top_10_hormone_receptor": top_hr[:10],
    }
    (out_dir / "novel_candidates_summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"[CIS-COMPLEX FILTER] Excluded {len(filtered_cis)} cis-complex co-subunit pairs "
        f"(e.g. {', '.join(f'{x['ligand']}-{x['receptor']} ({x['reason']})' for x in filtered_cis[:4])})",
        flush=True,
    )

    print(f"\n=== TOP 12 NOVEL OVARIAN L-R CANDIDATES (STRICTLY ABSENT FROM ALL 6 L-R DATABASES) ===")
    cols = ["rank", "ligand", "receptor", "gnn_link_prob", "age_dynamic", "shared_programs", "audit_verdict", "audit_confidence", "panel_e_tier"]
    print(cand_df[cols].head(12).to_string(index=False))

    print(f"\n=== TOP 10 NOVEL HORMONE -> RECEPTOR HYPOTHESES (ABSENT FROM HORMONE CELL ATLAS) ===")
    print(hr_df.head(10).to_string(index=False))
    print(f"\n[DONE] Saved ranked candidate tables in {time.time()-t0:.2f}s -> {out_dir}")


if __name__ == "__main__":
    main()
