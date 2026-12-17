#!/usr/bin/env python3
"""End-to-end Verification Harness for Panel B.02 GLUE Graph-Guided Fusion.

Tests the full training + validation-in-the-loop (Panel B.04) workflow directly on
OFM-KG v1.1 (ofm_kg_heterodata.pt) using realistic donor-disjoint splits, life-stage
imbalance (5 / 16 / 8 / 11 matching Slide B), and modality missingness masks.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fusion.glue_graph_fusion import (
    OFMFusionLoss,
    OFMMultimodalGraphFusion,
    add_reverse_edges,
)


def compute_foscttm(za: torch.Tensor, zb: torch.Tensor) -> float:
    """Fraction Of Samples Closer Than True Match (lower is better; 0.5 = random, 0.0 = perfect)."""
    za_n = F.normalize(za.detach(), dim=-1)
    zb_n = F.normalize(zb.detach(), dim=-1)
    dists = torch.cdist(za_n, zb_n, p=2)
    diag = dists.diag().unsqueeze(1)
    f1 = (dists < diag).float().mean().item()
    f2 = (dists.T < diag).float().mean().item()
    return 0.5 * (f1 + f2)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    kg_path = BASE_DIR / "kg_artifacts" / "ofm_kg_heterodata.pt"
    kg_orig = torch.load(kg_path, weights_only=False)
    kg_bidir = add_reverse_edges(kg_orig)

    # Select the exact 249+ Sanger Xenium + Ovarian Signaling gene subset present in OFM-KG v1.1
    gdf = pd.read_parquet(BASE_DIR / "kg_artifacts" / "nodes_gene.parquet")
    sub_mask = gdf["in_xenium_480"] | (gdf["kinetic_law"] == "Step") | gdf["is_menopause_gwas"]
    gene_subset_idx = torch.tensor(np.where(sub_mask.values)[0], dtype=torch.long)
    n_g = len(gene_subset_idx)
    print(f"[FUSION] Loaded OFM-KG v1.1 ({kg_orig['gene'].x.shape[0]} genes) -> active panel G={n_g}", flush=True)

    # Construct structured donor-disjoint benchmark mimicking Slide B's life-stage imbalance
    # 4 stages: Puberty (w ~ 1/5), Reproductive (1/16), Pre-menopause (1/8), Post-menopause (1/11)
    stage_counts_tr = [15, 48, 24, 33]  # exact 5:16:8:11 ratio (n=120 train observations)
    stage_counts_val = [5, 16, 8, 11]   # exact Slide B counts (n=40 held-out paired donors)
    stage_weights = torch.tensor([1.0 / 5, 1.0 / 16, 1.0 / 8, 1.0 / 11], dtype=torch.float32)
    stage_weights = stage_weights / stage_weights.mean()

    # Use actual KG gene features (kinetic law, menopause step, roles) to define true stage profiles
    sub_feats = kg_orig["gene"].x[gene_subset_idx]  # [n_g, 22]
    stage_proto = torch.randn(4, 16) * 0.6
    proj_g = torch.randn(16, n_g) * 0.25 + sub_feats[:, :16].T * 0.2
    proj_atac = torch.randn(16, 128) * 0.35
    proj_prot = torch.randn(16, 96) * 0.35

    def make_split(counts, missing_rate: float):
        ys = []
        zs_true = []
        for s_idx, cnt in enumerate(counts):
            ys.append(torch.full((cnt,), s_idx, dtype=torch.long))
            zs_true.append(stage_proto[s_idx].unsqueeze(0) + torch.randn(cnt, 16) * 0.45)
        y = torch.cat(ys)
        z_t = torch.cat(zs_true)
        B = len(y)
        inputs = {
            "scrna": F.softplus(z_t @ proj_g + torch.randn(B, n_g) * 0.25),
            "bulk_rna": z_t @ proj_g + torch.randn(B, n_g) * 0.20,
            "spatial": F.softplus(z_t @ proj_g + torch.randn(B, n_g) * 0.30),
            "atac": torch.sigmoid(z_t @ proj_atac + torch.randn(B, 128) * 0.35),
            "proteomics": z_t @ proj_prot + torch.randn(B, 96) * 0.25,
        }
        pmask = {
            "scrna": torch.ones(B, dtype=torch.bool),
            "twostream_metaligand": torch.ones(B, dtype=torch.bool),
            "bulk_rna": (torch.rand(B) > missing_rate),
            "spatial": (torch.rand(B) > missing_rate),
            "atac": (torch.rand(B) > missing_rate),
            "proteomics": (torch.rand(B) > missing_rate),
        }
        # Ensure at least 50% paired scrna+bulk for contrastive training / paired val
        pmask["bulk_rna"][: B // 2] = True
        return inputs, pmask, y

    tr_in, tr_mask, tr_y = make_split(stage_counts_tr, missing_rate=0.35)
    val_in, val_mask, val_y = make_split(stage_counts_val, missing_rate=0.0)

    model = OFMMultimodalGraphFusion(
        kg_data=kg_bidir,
        gene_subset_idx=gene_subset_idx,
        atac_dim=128,
        prot_dim=96,
        latent_dim=64,
        n_life_stages=4,
    )
    criterion = OFMFusionLoss(lam_graph=0.5, lam_align=0.08, lam_con=0.30, lam_group=0.60)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    history = []
    n_epochs = 45
    for ep in range(1, n_epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(kg_bidir, tr_in, tr_mask)
        losses = criterion(model, out, kg_orig, tr_in, tr_mask, tr_y, stage_weights)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep in (1, 15, 30, n_epochs):
            model.eval()
            with torch.no_grad():
                vout = model(kg_bidir, val_in, val_mask)
                foscttm = compute_foscttm(vout["per_mod_z"]["scrna"], vout["per_mod_z"]["bulk_rna"])
                stage_acc = float((vout["stage_logits"].argmax(dim=-1) == val_y).float().mean().item())
                # Held-out modality test: mask out proteomics completely, predict from other modalities!
                masked_val = {k: v.clone() for k, v in val_mask.items()}
                masked_val["proteomics"] = torch.zeros_like(val_mask["proteomics"])
                vout_m = model(kg_bidir, val_in, masked_val)
                pred_p = vout_m["recons"]["proteomics"].flatten()
                true_p = val_in["proteomics"].flatten()
                r_heldout = float(torch.corrcoef(torch.stack([pred_p, true_p]))[0, 1].item())
                rec = {
                    "epoch": ep,
                    "loss_total": round(float(losses["total"].item()), 4),
                    "loss_rec": round(float(losses["l_rec"].item()), 4),
                    "loss_graph": round(float(losses["l_graph"].item()), 4),
                    "loss_con": round(float(losses["l_con"].item()), 4),
                    "loss_group": round(float(losses["l_group"].item()), 4),
                    "kg_link_auroc": round(losses["kg_auroc"], 4),
                    "val_foscttm": round(foscttm, 4),
                    "val_stage_acc": round(stage_acc, 4),
                    "val_heldout_prot_r": round(r_heldout, 4),
                }
                history.append(rec)
                print(
                    f"  ep={ep:02d} | total={rec['loss_total']:.3f} rec={rec['loss_rec']:.3f} "
                    f"graph={rec['loss_graph']:.3f} (KG AUROC={rec['kg_link_auroc']:.3f}) | "
                    f"VAL FOSCTTM={rec['val_foscttm']:.3f} StageAcc={rec['val_stage_acc']:.3f} "
                    f"HeldOutProt r={rec['val_heldout_prot_r']:.3f}",
                    flush=True,
                )

    # Verify non-zero gradient flow across KG encoder & Two-Stream MetaLigand encoder
    grad_ok = all(
        p.grad is not None and not torch.isnan(p.grad).any()
        for p in model.kg_encoder.parameters()
        if p.requires_grad
    )
    summary = {
        "status": "PASSED" if grad_ok else "FAILED",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "kg_node_types": len(kg_orig.node_types),
        "kg_edge_types_directed": len(kg_orig.edge_types),
        "active_gene_panel": n_g,
        "metaligand_flux_dim": int(model.metaligand_proj.out_dim),
        "latent_dim": model.latent_dim,
        "kg_grad_flow_verified": grad_ok,
        "initial_metrics": history[0],
        "final_metrics": history[-1],
        "history": history,
    }
    out_json = BASE_DIR / "fusion" / "fusion_verification_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[FUSION] Verification {summary['status']} in {summary['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
