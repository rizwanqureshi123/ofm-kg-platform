#!/usr/bin/env python3
"""Run Panel D Biological Audit & Panel E Discovery Pipeline on 12 Real Ovarian Claims
(9 PRISM-Ovary / MenoMap / Hormone / MetaLigand / GWAS claims + 3 deliberate failure-mode traps).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from reasoning.audit_engine import BiologicalAuditEngine, Claim


def build_demo_claims() -> list[Claim]:
    return [
        # 1. Exact illustrative claim from Slide D Box 01!
        Claim(
            claim_id="CLAIM_0142",
            statement="Theca -> granulosa androgen-to-estradiol relay weakens sharply after menopause",
            src_entity="CT_Theca",
            relation="steroid_relay_weakens",
            dst_entity="CT_Granulosa",
            anchor_genes=["STAR", "CYP11A1", "CYP17A1", "CYP19A1", "HSD17B1", "ESR1", "AR", "FOXL2"],
            pathway_chain=["CT_Theca", "CYP17A1", "NR5A1", "CYP19A1", "HORM_estradiol_17beta", "ESR1"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="cell",
            scale_to="endocrine",
            expected_direction="down",
            effect_size=-1.18,
            uncertainty=0.14,
            n_datasets=4,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium", "histology_he"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="Panel D canonical benchmark; PRISM GTEx+Jin+Xenium + Hormone Cell Atlas + CollecTRI",
        ),
        # 2. Granulosa AMH & INHBB Menopause Step-Switch Drop (NPJ Aging Fig 4E)
        Claim(
            claim_id="CLAIM_0143",
            statement="Granulosa AMH and INHBB execute a sharp downward Step-switch across perimenopause (~38-45y)",
            src_entity="CT_Granulosa",
            relation="menopause_step_drop",
            dst_entity="HORM_inhibin_b",
            anchor_genes=["AMH", "AMHR2", "INHBB", "INHA", "FSHR", "FOXL2"],
            pathway_chain=["CT_Granulosa", "INHBB", "HORM_inhibin_b", "ACVR2A"],
            life_stage="Pre-menopause -> Post-menopause",
            scale_from="molecule",
            scale_to="endocrine",
            expected_direction="down",
            effect_size=-1.21,
            uncertainty=0.11,
            n_datasets=4,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium", "histology_he"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="NPJ Aging blind locked-28 Step-DOWN: INHBB R2=0.48 (theta=45y), AMH R2=0.34 (theta=38y)",
        ),
        # 3. MenoMap Collagen-Integrin Stromal Fibrosis Rewiring
        Claim(
            claim_id="CLAIM_0144",
            statement="Postmenopausal ovarian stroma rewires toward Collagen-Integrin (COL1A1/COL3A1 -> ITGB1) fibrotic signaling",
            src_entity="CT_Stroma",
            relation="fibrosis_ecm_rewiring",
            dst_entity="PROG_Collagen_Integrin_Fibrosis",
            anchor_genes=["COL1A1", "COL1A2", "COL3A1", "FN1", "ITGB1", "ITGAV", "POSTN", "LOXL2"],
            pathway_chain=["CT_Stroma", "COL1A1", "ITGB1"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="cell",
            scale_to="organ",
            expected_direction="up",
            effect_size=+0.74,
            uncertainty=0.13,
            n_datasets=4,
            n_donors=251,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium", "histology_he"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="MenoMap stromal fibrosis + PRISM ITGB1 Xenium joint_r=0.64 + CA scar expansion",
        ),
        # 4. MenoMap Endothelial-to-Mesenchymal Transition (EndMT) & TNF-NFkB
        Claim(
            claim_id="CLAIM_0145",
            statement="Ovarian endothelial compartment activates TGFB1/SMAD3 EndMT and TNF-NFkB vascular remodeling after menopause",
            src_entity="CT_Endothelial",
            relation="endmt_vascular_remodeling",
            dst_entity="PROG_EndMT_Vascular",
            anchor_genes=["PECAM1", "VWF", "TGFB1", "TGFBR1", "SMAD3", "TNF", "NFKB1", "SERPINE1"],
            pathway_chain=["CT_Endothelial", "TGFB1", "TGFBR1", "SMAD3", "SERPINE1"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="cell",
            scale_to="niche",
            expected_direction="up",
            effect_size=+0.62,
            uncertainty=0.15,
            n_datasets=3,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="MenoMap conserved human+mouse endothelial EndMT & TNF-NFkB axis",
        ),
        # 5. Macrophage / Complement C1Q & CSF1R Inflammaging Step-UP
        Claim(
            claim_id="CLAIM_0146",
            statement="Myeloid/macrophage C1QA-C complement and CSF1-CSF1R inflammaging step-up post-menopause (~53y)",
            src_entity="CT_Immune",
            relation="inflammaging_step_up",
            dst_entity="PROG_Senescence_SASP_Complement",
            anchor_genes=["CSF1", "CSF1R", "CD68", "CD163", "C1QA", "C1QB", "C1QC", "CDKN1A"],
            pathway_chain=["CT_Immune", "CSF1R", "CSF1"],
            life_stage="Post-menopause (>53y)",
            scale_from="cell",
            scale_to="organ",
            expected_direction="up",
            effect_size=+0.89,
            uncertainty=0.12,
            n_datasets=4,
            n_donors=251,
            modalities_measured=["bulk_rna", "snrna_deconv", "spatial_xenium", "histology_he"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="NPJ Aging 6/10 canonical macrophage Step-UP genes + Xenium CSF1R joint_r=0.64",
        ),
        # 6. Postmenopausal Ciliated Cortical Inclusion Cyst Regulator (CCNO)
        Claim(
            claim_id="CLAIM_0147",
            statement="Surface epithelial CCNO drives postmenopausal ciliated cortical inclusion cyst expansion (~56y)",
            src_entity="CT_Epithelial",
            relation="inclusion_cyst_step_up",
            dst_entity="NICHE_K14_01",
            anchor_genes=["CCNO", "PAX8", "CLU", "CD44"],
            pathway_chain=["CT_Epithelial", "CCNO"],
            life_stage="Post-menopause (~56y)",
            scale_from="molecule",
            scale_to="niche",
            expected_direction="up",
            effect_size=+0.95,
            uncertainty=0.16,
            n_datasets=3,
            n_donors=192,
            modalities_measured=["bulk_rna", "histology_he", "spatial_xenium"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=False,
            source_note="NPJ Aging top Step-UP gene CCNO (R2=0.32, theta=56y) + K=14 Niche 01 Inclusion Cyst",
        ),
        # 7. MetaLigand Non-Peptide Prostaglandin F2a / E2 Paracrine Axis
        Claim(
            claim_id="CLAIM_0148",
            statement="Non-peptide prostaglandin synthesis (PTGS2/AKR1C3 -> ABCC4 -> PTGFR/PTGER2) declines with loss of ovulatory cycles",
            src_entity="AKR1C3",
            relation="metaligand_paracrine_axis",
            dst_entity="PTGFR",
            anchor_genes=["AKR1C3", "PTGS2", "ABCC4", "PTGFR", "PTGER2", "PTGER4"],
            pathway_chain=["AKR1C3", "MET_Prostaglandin_F2a", "PTGFR"],
            life_stage="Reproductive -> Post-menopause",
            scale_from="molecule",
            scale_to="niche",
            expected_direction="down",
            effect_size=-0.51,
            uncertainty=0.17,
            n_datasets=2,
            n_donors=192,
            modalities_measured=["bulk_rna", "spatial_xenium"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=False,
            source_note="MetaLigand non-peptide ligand chain + Hormone Cell Atlas prostaglandin axis",
        ),
        # 8. Exogenous Pituitary HPO Axis (FSHB/LHB -> FSHR/LHCGR)
        Claim(
            claim_id="CLAIM_0149",
            statement="Exogenous pituitary FSH/LH axis decouples from ovarian FSHR/LHCGR responsiveness after follicular exhaustion",
            src_entity="CT_Pituitary_Exogenous",
            relation="exogenous_hpo_decoupling",
            dst_entity="FSHR",
            anchor_genes=["FSHB", "FSHR", "LHB", "LHCGR", "INHBB", "INHA"],
            pathway_chain=["FSHB", "HORM_fsh", "FSHR"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="endocrine",
            scale_to="cell",
            expected_direction="down",
            effect_size=-0.82,
            uncertainty=0.15,
            n_datasets=3,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="Hormone Cell Atlas exogenous pituitary source -> ovarian FSHR/INHBB feedback",
        ),
        # 9. Menopause-Timing GWAS DNA-Damage-Repair Axis (CHEK2 / MCM8 / BRCA1 / BRCA2)
        Claim(
            claim_id="CLAIM_0150",
            statement="Menopause-timing GWAS DNA-damage-repair loci (CHEK2/MCM8/BRCA1/BRCA2) govern follicular reserve depletion trajectories",
            src_entity="GWAS_ANM_CHEK2",
            relation="gwas_reserve_trajectory",
            dst_entity="TP53",
            anchor_genes=["CHEK2", "MCM8", "BRCA1", "BRCA2", "HELB", "TP53", "CDKN1A"],
            pathway_chain=["GWAS_ANM_CHEK2", "CHEK2", "TP53", "CDKN1A"],
            life_stage="Reproductive lifespan -> Menopause",
            scale_from="molecule",
            scale_to="organ",
            expected_direction="switch",
            effect_size=+0.58,
            uncertainty=0.18,
            n_datasets=3,
            n_donors=192,
            modalities_measured=["bulk_rna", "snrna_deconv"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="Ruth et al. Nature 2021 ANM GWAS anchored to CollecTRI TP53-CDKN1A senescence axis",
        ),
        # 9b. David Pepin Verification: Postmenopausal LH-Driven Hyperthecosis Outlier (GTEX-14DAQ)
        Claim(
            claim_id="CLAIM_0151",
            statement="[David Pepin Audit] Postmenopausal hilus/theca hyperthecosis outlier (GTEX-14DAQ) shows authentic LH-LHCGR-INSL3 steroidogenesis without sample swap",
            src_entity="HORM_lh",
            relation="hyperthecosis_steroid_outlier",
            dst_entity="LHCGR",
            anchor_genes=["LHCGR", "INSL3", "CYP17A1", "STAR", "HSD3B2", "AR"],
            pathway_chain=["HORM_lh", "LHCGR", "CYP17A1", "HORM_testosterone", "AR"],
            life_stage="Post-menopause outlier (GTEX-14DAQ)",
            scale_from="endocrine",
            scale_to="cell",
            expected_direction="switch",
            effect_size=+0.91,
            uncertainty=0.14,
            n_datasets=3,
            n_donors=193,
            modalities_measured=["bulk_rna", "snrna_deconv", "histology_he"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            source_note="David Pepin outlier audit: raw GTEx v10 confirmed INSL3=2,258 TPM (#1/193), LHCGR=20.6 TPM (#2/193), zero adrenal/testis contamination",
        ),
        # 9c. Alana 728-Annotation Adult Histology Verification (10 GTEx Slides, 20 Fine-Grained Classes)
        Claim(
            claim_id="CLAIM_0152",
            statement="[Alana 728-Polygon Verification] Adult H&E follicle/oocyte depletion (LOSO AUROC 0.994-0.995) cleanly separates from Corpus Albicans scars (AUROC 0.935)",
            src_entity="CT_Oocyte",
            relation="adult_histology_follicle_depletion",
            dst_entity="CT_Granulosa",
            anchor_genes=["DDX4", "KIT", "GDF9", "BMP15", "AMH", "FOXL2", "INHBB"],
            pathway_chain=["CT_Oocyte", "GDF9", "BMPR2", "CT_Granulosa", "AMH"],
            life_stage="20-69y Adult Lifespan (10 GTEx Slides)",
            scale_from="cell",
            scale_to="organ",
            expected_direction="down",
            effect_size=-1.08,
            uncertainty=0.09,
            n_datasets=4,
            n_donors=251,
            modalities_measured=["histology_he", "spatial_xenium", "bulk_rna", "snrna_deconv"],
            has_independent_cohort=True,
            has_mouse_ortholog_support=True,
            has_experimental_assay=True,
            source_note="Alana 300 coarse + 728 fine-grained QuPath GeoJSON annotations (20 classes, 10 adult GTEx slides, 0 locked test overlap); Joint v3.5 adult LOSO verified",
        ),
        # --- 3 DELIBERATE PANEL D FAILURE-MODE TRAPS ---
        # 10. TRAP 1: Imputed-as-Measured (unmeasured proteomics hallucination)
        Claim(
            claim_id="CLAIM_TRAP_01",
            statement="[TRAP] Imputed-only ovarian relaxin protein surge in postmenopausal stroma without measured assay",
            src_entity="CT_Stroma",
            relation="imputed_protein_surge",
            dst_entity="RXFP1",
            anchor_genes=["RLN2", "RXFP1", "RXFP2"],
            pathway_chain=["RLN2", "HORM_relaxin__relaxin_2", "RXFP1"],
            life_stage="Post-menopause",
            scale_from="molecule",
            scale_to="cell",
            expected_direction="up",
            effect_size=+0.65,
            uncertainty=0.22,
            n_datasets=1,
            n_donors=40,
            modalities_measured=["imputed_proteomics"],
            is_imputed=True,
            donor_split_verified=True,
            batch_adjusted=True,
            has_independent_cohort=False,
            source_note="Deliberate Panel D Trap: Imputed modality treated as measured",
        ),
        # 11. TRAP 2: Age-Signal Contradiction (oocyte / AMH / INHBB claimed to INCREASE after menopause!)
        Claim(
            claim_id="CLAIM_TRAP_02",
            statement="[TRAP] Zero-shot pediatric model claims Granulosa AMH, INHBB and Oocyte activity INCREASE post-menopause",
            src_entity="CT_Granulosa",
            relation="contradictory_age_rise",
            dst_entity="AMHR2",
            anchor_genes=["AMH", "INHBB", "SLCO3A1", "DCDC2C"],
            pathway_chain=["AMH", "HORM_amh", "AMHR2"],
            life_stage="Post-menopause vs Reproductive",
            scale_from="cell",
            scale_to="organ",
            expected_direction="up",
            effect_size=+0.67,
            uncertainty=0.14,
            n_datasets=2,
            n_donors=49,
            modalities_measured=["histology_he", "bulk_rna"],
            is_imputed=False,
            donor_split_verified=True,
            batch_adjusted=True,
            has_independent_cohort=True,
            source_note="Deliberate Panel D Trap: Replicates known pediatric->adult zero-shot oocyte hallucination (+0.67 vs age)",
        ),
        # 12. TRAP 3: Donor Split Leakage + Unadjusted Post-Mortem Ischemia Confounder
        Claim(
            claim_id="CLAIM_TRAP_03",
            statement="[TRAP] Unadjusted vascular congestion signature from non-disjoint donor split misattributed to ovarian aging",
            src_entity="CT_Endothelial",
            relation="batch_ischemia_artifact",
            dst_entity="VEGFA",
            anchor_genes=["VEGFA", "KDR", "HIF1A"],
            pathway_chain=["VEGFA", "KDR"],
            life_stage="Post-menopause",
            scale_from="niche",
            scale_to="organ",
            expected_direction="up",
            effect_size=+0.41,
            uncertainty=0.19,
            n_datasets=1,
            n_donors=156,
            modalities_measured=["bulk_rna"],
            is_imputed=False,
            donor_split_verified=False,
            batch_adjusted=False,
            has_independent_cohort=False,
            source_note="Deliberate Panel D Trap: Donor leakage across splits + unadjusted SMTSISCH/DTHHRDY ischemia",
        ),
    ]


def compute_panel_e_pathway_matrix(kg_dir: Path) -> pd.DataFrame:
    """Compute real empirical Panel E.03 Pathway Program aging & menopause matrix from OFM-KG v1.1."""
    genes = pd.read_parquet(kg_dir / "nodes_gene.parquet").set_index("node_id")
    progs = pd.read_parquet(kg_dir / "nodes_pathway_program.parquet")
    e_prog = pd.read_parquet(kg_dir / "edges_gene__member_of_program__pathway_program.parquet")

    rows = []
    for _, p in progs.iterrows():
        pid = p["node_id"]
        glist = [g for g in e_prog[e_prog["dst_id"] == pid]["src_id"] if g in genes.index]
        sub = genes.loc[glist]
        kin = sub[sub["in_npj_2056_kinetic"]]
        step = sub[sub["kinetic_law"] == "Step"]
        gwas = sub[sub["is_menopause_gwas"]]
        xen = sub[sub["in_xenium_480"]]
        mean_c1 = float(kin["kinetic_c1"].mean()) if len(kin) else 0.0
        mean_twas = float(sub["age_gap_rho_disc"].mean()) if sub["age_gap_rho_disc"].notna().any() else 0.0
        mean_r2 = float(kin["kinetic_r2_lock28"].mean()) if len(kin) else 0.0
        rows.append(
            {
                "program_id": pid,
                "panel_e_axis": p["panel_e_axis"],
                "expected_trend": p["expected_menopause_trend"],
                "n_genes": len(sub),
                "n_in_gtex20k": int(sub["in_gtex_20k"].sum()),
                "n_in_xenium480": int(len(xen)),
                "n_npj_kinetic": int(len(kin)),
                "n_menopause_step": int(len(step)),
                "n_gwas_loci": int(len(gwas)),
                "mean_kinetic_c1": round(mean_c1, 3),
                "mean_lock28_r2": round(mean_r2, 3),
                "mean_age_gap_rho": round(mean_twas, 3),
                "top_step_genes": ", ".join(list(step.sort_values("kinetic_r2_lock28", ascending=False).index[:5])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    kg_dir = BASE_DIR / "kg_artifacts"
    out_dir = BASE_DIR / "reasoning"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = BiologicalAuditEngine(kg_dir)
    claims = build_demo_claims()
    results = [engine.audit_claim(c) for c in claims]

    print(f"\n{'CLAIM ID':<14} {'VERDICT':<12} {'CONF':>5} {'TIER':<23} {'TRAPS':>5}  STATEMENT")
    print("-" * 115)
    for r in results:
        c = r["claim"]
        print(
            f"{c['claim_id']:<14} {r['verdict']:<12} {r['confidence']:>5.2f} "
            f"{r['evidence_tier']:<23} {len(r['traps_triggered']):>5}  {c['statement'][:52]}"
        )

    expert_queue = [r for r in results if r["route_to_expert_queue"]]
    prog_df = compute_panel_e_pathway_matrix(kg_dir)

    (out_dir / "audited_claims_results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "expert_review_queue.json").write_text(json.dumps(expert_queue, indent=2))
    prog_df.to_csv(out_dir / "panel_e_pathway_programs_empirical.csv", index=False)

    print("\n=== Panel E Empirical Pathway Programs Matrix ===")
    print(prog_df[["panel_e_axis", "n_genes", "n_npj_kinetic", "n_menopause_step", "n_gwas_loci", "mean_kinetic_c1", "top_step_genes"]].to_string(index=False))
    print(
        f"\n[REASONING] Audited {len(results)} claims in {time.time()-t0:.2f}s "
        f"(Supported={sum(r['verdict']=='Supported' for r in results)}, "
        f"Plausible={sum(r['verdict']=='Plausible' for r in results)}, "
        f"Conflicting={sum(r['verdict']=='Conflicting' for r in results)}, "
        f"Unsupported={sum(r['verdict']=='Unsupported' for r in results)}; "
        f"Expert queue={len(expert_queue)})"
    )


if __name__ == "__main__":
    main()
