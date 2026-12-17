#!/usr/bin/env python3
"""Panel B.02 & B.03: GLUE-Style Graph-Guided Multimodal Fusion for OFM.

Implements:
  - Heterogeneous GNN guidance encoder over OFM-KG v1.1 (8 node types, 17 relations + reverse)
  - Two-stream RNA + MetaLigand non-peptide metabolic/hormonal flux encoder
  - Missingness-aware Cross-Modal Transformer fusion with modality + missingness tokens
  - GLUE bilinear graph-guided modality decoders (NB / Bernoulli / Gaussian)
  - Full 5-term Panel B.03 objective:
      L = L_rec + lam1 * L_graph + lam2 * L_align + lam3 * L_con + lam4 * L_group
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv


class _GRLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GRLFunction.apply(x, self.alpha)


def add_reverse_edges(data: HeteroData) -> HeteroData:
    """Create a bidirectional HeteroData copy so every node type receives KG messages."""
    bidir = data.clone()
    for st, rt, dt in list(data.edge_types):
        ei = data[st, rt, dt].edge_index
        if ei.numel() == 0:
            continue
        if st == dt:
            rev_rt = f"rev_{rt}"
        else:
            rev_rt = f"rev_{rt}"
        bidir[dt, rev_rt, st].edge_index = torch.stack([ei[1], ei[0]], dim=0)
    return bidir


class OFMKGGuidanceEncoder(nn.Module):
    """GLUE-style Heterogeneous GNN producing graph-guided feature embeddings V."""

    def __init__(
        self,
        kg_data: HeteroData,
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_types = list(kg_data.node_types)
        self.edge_types = list(kg_data.edge_types)
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout

        # Per-type linear input projections + learnable node-type bias
        self.in_proj = nn.ModuleDict()
        for nt in self.node_types:
            in_d = int(kg_data[nt].x.shape[1])
            self.in_proj[nt] = nn.Sequential(
                nn.Linear(in_d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for layer_idx in range(num_layers):
            d_in = hidden_dim
            d_out = out_dim if layer_idx == num_layers - 1 else hidden_dim
            conv_dict = {}
            for et in self.edge_types:
                if kg_data[et].edge_index.numel() > 0:
                    conv_dict[et] = SAGEConv((d_in, d_in), d_out)
            self.convs.append(HeteroConv(conv_dict, aggr="mean"))
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(d_out) for nt in self.node_types}))

    def forward(self, kg_data: HeteroData) -> Dict[str, torch.Tensor]:
        h = {nt: self.in_proj[nt](kg_data[nt].x) for nt in self.node_types}
        edge_index_dict = {
            et: kg_data[et].edge_index
            for et in self.edge_types
            if kg_data[et].edge_index.numel() > 0
        }
        for i, (conv, norm_dict) in enumerate(zip(self.convs, self.norms)):
            h_new = conv(h, edge_index_dict)
            updated = {}
            for nt in self.node_types:
                if nt in h_new:
                    val = h_new[nt] + (h[nt] if h[nt].shape[-1] == h_new[nt].shape[-1] else 0.0)
                    val = norm_dict[nt](val)
                    if i < len(self.convs) - 1:
                        val = F.gelu(val)
                        val = F.dropout(val, p=self.dropout, training=self.training)
                    updated[nt] = val
                else:
                    updated[nt] = norm_dict[nt](h[nt]) if h[nt].shape[-1] == norm_dict[nt].normalized_shape[0] else h[nt]
            h = updated
        return {nt: F.normalize(v, dim=-1) for nt, v in h.items()}


class MetaLigandFluxProjector(nn.Module):
    """Projects raw gene expression into MetaLigand non-peptide & Hormone Cell Atlas flux."""

    def __init__(self, kg_data: HeteroData, gene_subset_idx: torch.Tensor) -> None:
        super().__init__()
        n_sub = len(gene_subset_idx)
        n_met = int(kg_data["metabolite"].x.shape[0])
        n_horm = int(kg_data["hormone"].x.shape[0])

        global_to_local = {int(g): i for i, g in enumerate(gene_subset_idx.tolist())}

        def build_norm_matrix(et: Tuple[str, str, str], n_dst: int) -> torch.Tensor:
            mat = torch.zeros(n_sub, n_dst, dtype=torch.float32)
            if et in kg_data.edge_types:
                ei = kg_data[et].edge_index
                for s, d in zip(ei[0].tolist(), ei[1].tolist()):
                    li = global_to_local.get(s)
                    if li is not None and d < n_dst:
                        mat[li, d] = 1.0
            deg = mat.sum(dim=0, keepdim=True).clamp(min=1.0)
            return mat / deg

        w_synth = build_norm_matrix(("gene", "synthesizes_metabolite", "metabolite"), n_met)
        w_trans = build_norm_matrix(("gene", "transports_metabolite", "metabolite"), n_met)
        w_horm = build_norm_matrix(("gene", "produces_hormone", "hormone"), n_horm)

        self.register_buffer("w_met", 0.7 * w_synth + 0.3 * w_trans)  # [G_sub, M]
        self.register_buffer("w_horm", w_horm)                        # [G_sub, H]
        self.out_dim = n_met + n_horm

    def forward(self, x_rna: torch.Tensor) -> torch.Tensor:
        met_flux = x_rna @ self.w_met
        horm_flux = x_rna @ self.w_horm
        return torch.cat([met_flux, horm_flux], dim=-1)


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        mid = max(latent_dim * 2, min(256, in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.LayerNorm(mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OFMMultimodalGraphFusion(nn.Module):
    """Full Panel B.02 Architecture:
      1. Modality encoders (scRNA, Two-Stream MetaLigand, Bulk RNA, ATAC, Spatial, Proteomics)
      2. Guidance Graph GNN over OFM-KG v1.1 -> feature embeddings V
      3. Missingness-aware Cross-Modal Transformer fusion -> shared latent z
      4. GLUE graph-guided decoders + adversarial modality discriminator + life-stage probe
    """

    MODALITY_NAMES = ("scrna", "twostream_metaligand", "bulk_rna", "atac", "spatial", "proteomics")

    def __init__(
        self,
        kg_data: HeteroData,
        gene_subset_idx: torch.Tensor,
        atac_dim: int = 128,
        prot_dim: int = 96,
        latent_dim: int = 64,
        n_life_stages: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.register_buffer("gene_subset_idx", gene_subset_idx.long())
        n_genes = len(gene_subset_idx)

        # 1. Heterogeneous Guidance Graph GNN
        self.kg_encoder = OFMKGGuidanceEncoder(kg_data, hidden_dim=latent_dim, out_dim=latent_dim, num_layers=2, dropout=dropout)

        # 2. Two-stream MetaLigand + Hormone flux projector
        self.metaligand_proj = MetaLigandFluxProjector(kg_data, gene_subset_idx)

        # 3. Modality-specific encoders
        self.encoders = nn.ModuleDict(
            {
                "scrna": ModalityEncoder(n_genes, latent_dim, dropout),
                "twostream_metaligand": ModalityEncoder(n_genes + self.metaligand_proj.out_dim, latent_dim, dropout),
                "bulk_rna": ModalityEncoder(n_genes, latent_dim, dropout),
                "atac": ModalityEncoder(atac_dim, latent_dim, dropout),
                "spatial": ModalityEncoder(n_genes, latent_dim, dropout),
                "proteomics": ModalityEncoder(prot_dim, latent_dim, dropout),
            }
        )

        # Modality tokens + Missingness token + CLS fusion token
        self.mod_tokens = nn.Parameter(torch.randn(len(self.MODALITY_NAMES), latent_dim) * 0.02)
        self.missing_token = nn.Parameter(torch.randn(1, 1, latent_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=latent_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.z_mu = nn.Linear(latent_dim, latent_dim)
        self.z_logvar = nn.Linear(latent_dim, latent_dim)

        # GLUE-style gene-feature biases & non-gene modality decoders
        self.gene_bias = nn.Parameter(torch.zeros(n_genes))
        self.bulk_bias = nn.Parameter(torch.zeros(n_genes))
        self.spatial_bias = nn.Parameter(torch.zeros(n_genes))
        self.atac_feature_emb = nn.Parameter(torch.randn(atac_dim, latent_dim) * 0.05)
        self.atac_bias = nn.Parameter(torch.zeros(atac_dim))
        self.prot_feature_emb = nn.Parameter(torch.randn(prot_dim, latent_dim) * 0.05)
        self.prot_bias = nn.Parameter(torch.zeros(prot_dim))

        # Adversarial modality alignment discriminator (GRL)
        self.grl = GradientReversal(alpha=0.5)
        self.mod_discriminator = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, len(self.MODALITY_NAMES)),
        )

        # Life-stage preservation classifier (Puberty / Reproductive / Pre-menopause / Post-menopause)
        self.stage_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, n_life_stages),
        )

    def forward(
        self,
        kg_bidir: HeteroData,
        inputs: Dict[str, torch.Tensor],
        present_mask: Dict[str, torch.Tensor],
    ) -> dict:
        """
        inputs: dict[modality -> FloatTensor[B, D_m]]
        present_mask: dict[modality -> BoolTensor[B]] (True = measured, False = unobserved/missing)
        """
        B = next(iter(inputs.values())).shape[0]
        device = next(iter(inputs.values())).device

        # 1. Graph-guided feature embeddings V from OFM-KG v1.1
        V = self.kg_encoder(kg_bidir)
        V_gene_sub = V["gene"][self.gene_subset_idx]  # [G_sub, d]

        # 2. Encode each modality; inject missingness token when unobserved
        per_mod_z: Dict[str, torch.Tensor] = {}
        tokens = [self.cls_token.expand(B, 1, -1)]
        pad_flags = [torch.zeros(B, 1, dtype=torch.bool, device=device)]  # CLS never padded

        for idx, mname in enumerate(self.MODALITY_NAMES):
            m_tok = self.mod_tokens[idx].view(1, 1, -1)
            if mname == "twostream_metaligand" and "scrna" in inputs:
                flux = self.metaligand_proj(inputs["scrna"])
                x_in = torch.cat([inputs["scrna"], flux], dim=-1)
                obs = present_mask.get("twostream_metaligand", present_mask["scrna"])
            elif mname in inputs:
                x_in = inputs[mname]
                obs = present_mask[mname]
            else:
                obs = torch.zeros(B, dtype=torch.bool, device=device)
                x_in = None

            if x_in is not None:
                z_m = self.encoders[mname](x_in)
                per_mod_z[mname] = z_m
                tok = torch.where(obs.view(B, 1), z_m, self.missing_token.squeeze(1))
            else:
                tok = self.missing_token.expand(B, 1, -1).squeeze(1)

            tokens.append(tok.unsqueeze(1) + m_tok)
            pad_flags.append((~obs).unsqueeze(1))

        seq = torch.cat(tokens, dim=1)                 # [B, 1 + M, d]
        key_pad = torch.cat(pad_flags, dim=1)          # [B, 1 + M] True = ignore in attention
        fused = self.fusion_transformer(seq, src_key_padding_mask=key_pad)
        cls_out = fused[:, 0, :]

        mu = self.z_mu(cls_out)
        logvar = self.z_logvar(cls_out).clamp(-6.0, 4.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu

        # 3. GLUE graph-guided reconstructions (dot-product with KG feature embeddings V_gene_sub)
        recons = {
            "scrna": F.softplus(z @ V_gene_sub.T + self.gene_bias),
            "bulk_rna": z @ V_gene_sub.T + self.bulk_bias,
            "spatial": F.softplus(z @ V_gene_sub.T + self.spatial_bias),
            "atac_logits": z @ self.atac_feature_emb.T + self.atac_bias,
            "proteomics": z @ self.prot_feature_emb.T + self.prot_bias,
        }

        stage_logits = self.stage_head(z)
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "V": V,
            "per_mod_z": per_mod_z,
            "recons": recons,
            "stage_logits": stage_logits,
        }


class OFMFusionLoss(nn.Module):
    """Exact 5-term Panel B.03 Loss:
      L = L_rec + lam1*L_graph + lam2*L_align + lam3*L_con + lam4*L_group
    """

    def __init__(
        self,
        lam_graph: float = 0.5,
        lam_align: float = 0.1,
        lam_con: float = 0.25,
        lam_group: float = 0.5,
        kl_beta: float = 0.01,
    ) -> None:
        super().__init__()
        self.lam_graph = lam_graph
        self.lam_align = lam_align
        self.lam_con = lam_con
        self.lam_group = lam_group
        self.kl_beta = kl_beta

    @staticmethod
    def graph_link_loss(V: Dict[str, torch.Tensor], kg_data: HeteroData, sample_per_rel: int = 256) -> Tuple[torch.Tensor, float]:
        """Negative-sampled multi-relational link prediction loss over ALL OFM-KG v1.1 relations."""
        losses = []
        all_pos, all_neg = [], []
        for et in kg_data.edge_types:
            ei = kg_data[et].edge_index
            if ei.shape[1] < 2:
                continue
            n_e = ei.shape[1]
            if n_e > sample_per_rel:
                perm = torch.randperm(n_e, device=ei.device)[:sample_per_rel]
                ei = ei[:, perm]
            vs = V[et[0]][ei[0]]
            vd_pos = V[et[2]][ei[1]]
            neg_idx = torch.randint(0, V[et[2]].shape[0], (ei.shape[1],), device=ei.device)
            vd_neg = V[et[2]][neg_idx]

            pos_logits = (vs * vd_pos).sum(dim=-1) * 4.0
            neg_logits = (vs * vd_neg).sum(dim=-1) * 4.0
            loss_r = F.binary_cross_entropy_with_logits(
                torch.cat([pos_logits, neg_logits]),
                torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)]),
            )
            losses.append(loss_r)
            all_pos.append(pos_logits.detach())
            all_neg.append(neg_logits.detach())

        total = torch.stack(losses).mean()
        # Fast rank-based AUROC proxy on sampled pos vs neg
        p_s = torch.cat(all_pos)
        n_s = torch.cat(all_neg)
        auroc = float((p_s.unsqueeze(1) > n_s.unsqueeze(0)).float().mean().item())
        return total, auroc

    def forward(
        self,
        model: OFMMultimodalGraphFusion,
        out: dict,
        kg_orig: HeteroData,
        inputs: Dict[str, torch.Tensor],
        present_mask: Dict[str, torch.Tensor],
        stage_labels: torch.Tensor,
        stage_weights: torch.Tensor,
        paired_mod_a: str = "scrna",
        paired_mod_b: str = "bulk_rna",
    ) -> dict:
        # 1. Missingness-aware reconstruction loss (unobserved modalities strictly excluded!)
        rec_losses = []
        for mname, target_key, mode in [
            ("scrna", "scrna", "mse_log"),
            ("bulk_rna", "bulk_rna", "mse"),
            ("spatial", "spatial", "mse_log"),
            ("atac", "atac_logits", "bce"),
            ("proteomics", "proteomics", "mse"),
        ]:
            if mname not in inputs:
                continue
            obs = present_mask[mname]
            if obs.sum() == 0:
                continue
            pred = out["recons"][target_key][obs]
            tgt = inputs[mname][obs]
            if mode == "bce":
                rec_losses.append(F.binary_cross_entropy_with_logits(pred, tgt.clamp(0.0, 1.0)))
            elif mode == "mse_log":
                rec_losses.append(F.mse_loss(torch.log1p(pred), torch.log1p(tgt.clamp(min=0.0))))
            else:
                rec_losses.append(F.mse_loss(pred, tgt))

        kl = -0.5 * torch.mean(1 + out["logvar"] - out["mu"].pow(2) - out["logvar"].exp())
        l_rec = torch.stack(rec_losses).mean() + self.kl_beta * kl

        # 2. Graph-guidance loss L_graph
        l_graph, kg_auroc = self.graph_link_loss(out["V"], kg_orig)

        # 3. Adversarial modality alignment L_align (via GRL)
        align_losses = []
        for idx, mname in enumerate(model.MODALITY_NAMES):
            if mname not in out["per_mod_z"]:
                continue
            obs = present_mask.get(mname, present_mask.get("scrna"))
            if obs is None or obs.sum() == 0:
                continue
            zm = out["per_mod_z"][mname][obs]
            logits = model.mod_discriminator(model.grl(zm))
            tgt_m = torch.full((zm.shape[0],), idx, dtype=torch.long, device=zm.device)
            align_losses.append(F.cross_entropy(logits, tgt_m))
        l_align = torch.stack(align_losses).mean() if align_losses else torch.tensor(0.0, device=out["z"].device)

        # 4. Contrastive loss L_con strictly on verified paired observations
        l_con = torch.tensor(0.0, device=out["z"].device)
        if paired_mod_a in out["per_mod_z"] and paired_mod_b in out["per_mod_z"]:
            both = present_mask[paired_mod_a] & present_mask[paired_mod_b]
            if both.sum() >= 2:
                za = F.normalize(out["per_mod_z"][paired_mod_a][both], dim=-1)
                zb = F.normalize(out["per_mod_z"][paired_mod_b][both], dim=-1)
                sim = (za @ zb.T) / 0.15
                labels = torch.arange(za.shape[0], device=za.device)
                l_con = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        # 5. Group-aware life-stage preservation loss L_group (w_g proportional to 1 / n_g)
        l_group = F.cross_entropy(out["stage_logits"], stage_labels, weight=stage_weights)

        total = (
            l_rec
            + self.lam_graph * l_graph
            + self.lam_align * l_align
            + self.lam_con * l_con
            + self.lam_group * l_group
        )
        return {
            "total": total,
            "l_rec": l_rec,
            "l_graph": l_graph,
            "l_align": l_align,
            "l_con": l_con,
            "l_group": l_group,
            "kg_auroc": kg_auroc,
        }
