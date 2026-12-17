# Ovary Foundation Model (OFM): Knowledge Graph (`OFM-KG v1.1`), GLUE Graph Fusion (Panel B.02), Multi-Scale Biological Audit (Panel D) & Discovery Platform (Panel E)

**Project:** PRISM-Ovary / Ovary Foundation Model (OFM)  
**Owner:** Rizwan Qureshi (`rqureshi3@mgh.harvard.edu`), MGH Research  
**Date:** December 12, 2026  
**Code & Artifacts Root:** `OFM/ofm_kg/`  
**Interactive Prototype:** `ofm_kg/reports/OFM_KG_Interactive_Explorer.html`

---

## 1. End-to-End Architecture Mapping (Slides A → E)

The OFM architecture separates **data curation**, **graph-guided representation learning**, **downstream biological tasks**, **gated multi-scale auditing**, and **tiered discovery** so that curated biological priors guide learning without ever contaminating or fabricating empirical claims:

| Slide / Panel | Core Role | Implemented Components in `ofm_kg/` | Status |
| :--- | :--- | :--- | :---: |
| **Panel A — Data Preprocessing, Alignment & Curated Knowledge** | Versioned multi-modal atlas + versioned biological evidence graph | **`OFM-KG v1.1`**: `5,489` typed nodes (`8` classes), `38,525` typed directed edges (`17` relations), HGNC-normalized, version-pinned checksums, linked to GTEx `20,324`, NPJ `2,056` kinetic / `241` Step, Jin `1,063` snRNA, Sanger Xenium `480/477`, `K=14` H&E niches | **Built & Verified (`12/12`)** |
| **Panel B.02–B.04 — Guidance Graph + Fusion & Training** | GLUE-style graph-guided feature embeddings, two-stream `raw + MetaLigand`, missingness-aware fusion, 5-term loss, donor-disjoint validation | **`ofm_kg/fusion/`**: `OFMKGGuidanceEncoder` (`HeteroConv` over all `8` types / `34` directed+reverse rels), `MetaLigandFluxProjector` (`421`-D flux), `OFMMultimodalGraphFusion`, `OFMFusionLoss`, verified PyG harness | **Built & Verified (`PASSED`)** |
| **Panel C — Applications** | Cell identity (vs. MenoMap), life-stage trajectories, CCC matrices (protein + MetaLigand + two-cell steroid relay), *in silico* perturbation | Structured `Claim` intake contract bridging Panel C model outputs → Panel D audit gate; multi-DB consensus L–R + hormone + non-peptide edge tables ready for scoring | **Schema & Priors Ready** |
| **Panel D — Reasoning: Biological Audit & Multi-Scale Inference** | Audit-as-a-gate (`5` checks + `4` traps), multi-scale consistency (`Molecule ↔ Cell ↔ Niche ↔ Organ ↔ Endocrine`), evidence-graph reasoning, calibrated verdicts & expert queue | **`ofm_kg/reasoning/`**: `BiologicalAuditEngine` + `run_prism_audit_demo.py` audited on `12` ovarian claims (`9` real PRISM/MenoMap + `3` deliberate traps), generating `audited_claims_results.json` & `expert_review_queue.json` | **Built & Demonstrated** |
| **Panel E — Biological Discovery** | Evidence Tiers (`T1 → T5`), novel LR/hormone circuits, age-resolved pathway programs, perturbation reversal hypotheses | Automated `T0–T5` tier assignment + empirical **8-Program Pathway Aging Matrix** (`Steroidogenesis`, `TGF-β/SMAD`, `WNT`, `Hippo`, `PI3K/AKT`, `Senescence/SASP`, `EndMT`, `Fibrosis`) | **Engine & Matrix Built** |

---

## 2. Detailed Notes on `OFM-KG v1.1` (Versioned Biological Evidence Graph)

### 2.1 Why Standard Protein L–R Databases Fail in the Ovary
Conventional cell–cell communication (CCC) tools assume a single secreted protein gene binds a cell-surface receptor gene (`Ligand → Receptor`). In human ovarian physiology, this misses four foundational mechanisms:
1. **Non-Peptide / Small-Molecule Signaling:** Steroid hormones (17β-estradiol, progesterone, testosterone, androstenedione), prostaglandins (`PGE2`, `PGF2α`), retinoic acid, and sphingosine-1-phosphate (`S1P`) are not encoded by one gene; they require **multi-step biosynthetic enzymes + efflux/influx transporters** (`MetaLigand`).
2. **Two-Cell, Two-Gonadotropin Biosynthesis:** Theca cells synthesize androgens (`LHCGR`, `STAR`, `CYP11A1`, `CYP17A1`, `HSD3B2`) and hand them off to Granulosa cells for aromatization to estradiol (`FSHR`, `CYP19A1`, `HSD17B1`).
3. **Exogenous Systemic Endocrine Inputs:** Pituitary `FSH` (`FSHB + CGA`) and `LH` (`LHB + CGA`) are absent from ovarian tissue RNA-seq; only ovarian receptors (`FSHR`, `LHCGR`) and downstream cAMP/PKA/inhibin feedback (`INHA`, `INHBB`) are observed locally.
4. **Postmenopausal Structural & Genetic Remodeling:** Ovarian aging involves non-linear menopausal step transitions (`241` replicated Step genes peaking at ~53y), germline DNA-damage-repair genetics (`Ruth et al. Nature 2021` ANM GWAS), TF regulatory rewiring (`CollecTRI`), and MenoMap stromal/endothelial/immune remodeling.

### 2.2 Exact Integrated Data Pillars & Provenance
All upstream resources were fetched with commit SHAs / SHA-256 checksums (`ofm_kg/raw/FETCH_MANIFEST.json`, `DIRECT_FETCH_V2.json`, `COLLECTRI_FETCH.json`) and harmonized to official HGNC symbols using `CellChatDB.human` `geneInfo` (`26,707` canonical symbols, `19,084` unambiguous aliases):

| Pillar | Upstream Repository / Release | Extracted Entities & Relations |
| :--- | :--- | :--- |
| **1. MetaLigand** | `jinyangye119/MetaLigand` (`LR_data_human`, `NPLRdb_human`, `PLRdb_human`, `Ligand_list`) | `233` non-peptide metabolites (with HMDB/GEM IDs & chemical class), `1,920` enzyme→metabolite edges, `360` efflux/influx/precursor transporter edges, `4,279` metabolite→receptor edges, `2,512` peptide L–R pairs |
| **2. Hormone Cell Atlas** | `Teichlab/hormone2cell` v2.0.0 (`hormonecellatlas.org.uk`) | `188` human hormones (`34` ovarian-axis; `9` explicit exogenous HPO/systemic nodes), `348` multi-gene HPC logic edges (`hpc_include` / `hpc_exclude`), `345` hormone→receptor gene edges, `43` heterodimeric hormone receptor edges (e.g., `Inhibin B → ACVR2A+TGFBR3L`, `Activin A → ACVR2A+ACVR1B`) |
| **3. LIANA+ & CellChat v2** | `scverse/liana` (`omni_resource.csv`) + `jinworks/CellChat` (`CellChatDB.human.rda`) | `4,744` LIANA consensus L–R pairs, `3,233` CellChat v2 interactions (`1,280` Secreted, `994` Non-protein, `535` Cell–Cell Contact, `424` ECM–Receptor; `3,039` unique gene pairs), `338` CellChat multi-subunit complexes (`453` unified complexes total), CellPhoneDB (`1,404`), Guide2Pharma (`665`) |
| **4. ConnectomeDB** | `forrest-lab/NATMI` (`lrc2p.csv`) + LIANA `connectomedb2020` | `2,300` primary-literature human L–R pairs; quantitatively benchmarked head-to-head against LIANA Consensus & CellChat v2 |
| **5. MenoMap + PRISM-Ovary** | `Goods-Lab/MenoMap-Integration` + disk-verified PRISM-Ovary empirical tables | `9` harmonized ovarian/HPO cell types (`7,364` gene→cell-type edges from Jin `3-way` deconv + two-cell taxonomy), `482` MenoMap compartment remodeling edges, `14` Prov-GigaPath H&E niches (`Table_1_Global_Local_Niches_K14.csv`) |
| **6. CollecTRI TF Regulons** | OmniPath REST API (`datasets=collectri`, `organisms=9606`) | `64,516` raw human regulons → `13,779` signed ovarian/signaling TF→target edges across `202` TFs (`7,820` edges from `43` ovarian core TFs: `FOXL2`, `FOXP1`, `NR5A1`, `ESR1/2`, `PGR`, `AR`, `SMAD2/3`, `NFKB1`, `RELA`, `TP53`, `GATA4`, `WT1`, `SOX9`, etc.) |
| **7. Menopause-Timing GWAS** | Ruth et al. (*Nature* 2021) & Day et al. (*Nat Genet* 2015) ANM GWAS | `40` sentinel ANM loci (`CHEK2`, `BRCA1/2`, `MCM8`, `HELB`, `BRSK1`, `TMEM150B`, `EXO1`, `UIMC1`, `FANCI`, `MSH5/6`, `FSHB/R`, `ESR1`, `AMH/AMHR2`, `FOXL2`, `INHBB`, `NR5A1`, `CYP19A1`, etc.) with effect years/allele & mechanism |
| **8. Panel E Pathway Programs** | Curated + CellChat v2 pathway-enriched sets | `8` pathway program nodes (`483` gene→program links): `Steroidogenesis`, `TGF-β/SMAD`, `WNT`, `Hippo`, `PI3K/AKT`, `Senescence/SASP + Complement`, `EndMT`, `Collagen–Integrin Fibrosis` |

### 2.3 Quantitative Comparison: LIANA vs. CellChat v2 vs. ConnectomeDB vs. MetaLigand
Answering the roadmap question *"ConnectomeDB (alternative to LIANA / CellChat?)"*:

| Database | Directed Pairs | Unique Genes | Both in GTEx 20k | Touches 241 Step Genes | Jaccard vs. LIANA | Jaccard vs. CellChat v2 | Jaccard vs. ConnectomeDB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LIANA Consensus** | `4,744` | `1,876` | `2,516` (`53.0%`) | `305` | `1.000` | `0.324` | `0.441` |
| **CellChat v2 (Human)** | `3,039`* | `1,383` | `1,468` (`48.3%`) | `150` | `0.324` | `1.000` | `0.241` |
| **ConnectomeDB (2020/NATMI)** | `2,300` | `1,428` | `1,213` (`52.7%`) | `131` | `0.441` | `0.241` | `1.000` |
| **MetaLigand PLRdb** | `2,512` | `1,470` | `1,356` (`54.0%`) | `155` | `0.466` | `0.265` | `0.910` |
| **CellPhoneDB (LIANA)** | `1,404` | `924` | `710` (`50.6%`) | `103` | `0.271` | `0.231` | `0.287` |

*\*CellChat v2 additionally supplies `1,976` complex-involved edges (`338` complexes) and `994` non-protein interactions.*

**Decision Rule for OFM:** Do **not** treat ConnectomeDB as a drop-in replacement for LIANA/CellChat—overlap between ConnectomeDB and CellChat v2 is only `Jaccard = 0.241`. Retaining the union (`6,151` unique directed protein L–R pairs) with **per-database boolean provenance flags** (`n_sources ∈ {1..6}`; `3,593` pairs with `n_sources ≥ 2`) preserves recall while enabling consensus weighting in both graph fusion (`edge_attr`) and Panel D auditing.

### 2.4 Empirical Coverage Across PRISM-Ovary / OFM Gene Panels
| OFM / PRISM-Ovary Panel | Genes | In OFM-KG Signaling (Any) | Protein L–R | MetaLigand NPL | Hormone Cell Atlas | MenoMap Programs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sanger Xenium GTEx-Shared (`477`)** | `477` | **`249` (`52.2%`)** | `220` (`46.1%`) | `108` (`22.6%`) | `53` (`11.1%`) | `65` (`13.6%`) |
| **Sanger Xenium Spatial (`480`)** | `480` | **`249` (`51.9%`)** | `220` (`45.8%`) | `108` (`22.5%`) | `53` (`11.0%`) | `65` (`13.5%`) |
| **Jin et al. Adult snRNA (`1,063`)** | `1,063` | **`447` (`42.1%`)** | `372` (`35.0%`) | `204` (`19.2%`) | `68` (`6.4%`) | `80` (`7.5%`) |
| **NPJ Menopause `Step` Switch (`241`)** | `241` | **`43` (`17.8%`)** | `32` (`13.3%`) | `23` (`9.5%`) | `6` (`2.5%`) | `10` (`4.1%`) |
| **NPJ Replicated Kinetic (`2,056`)** | `2,056` | **`288` (`14.0%`)** | `207` (`10.1%`) | `165` (`8.0%`) | `26` (`1.3%`) | `44` (`2.1%`) |
| **GTEx Adult Ovary Expressed (`20,324`)** | `20,324` | **`2,259` (`11.1%`)** | `1,412` (`6.9%`) | `1,314` (`6.5%`) | `200` (`1.0%`) | `170` (`0.8%`) |

Key takeaway: Signaling genes are **`1.6×` enriched** in the sharp menopausal `Step` switch (`17.8%` vs. `11.1%` transcriptome baseline) and account for **over half (`52.2%`) of the Sanger Xenium spatial panel**, validating `OFM-KG` as a dense structural bridge across spatial, snRNA, and bulk modalities.

---

## 3. Detailed Notes on Panel B.02–B.04: GLUE-Style Graph Fusion

Implemented in `ofm_kg/fusion/glue_graph_fusion.py` and verified on `ofm_kg_heterodata.pt` via `ofm_kg/fusion/test_fusion_harness.py`.

### 3.1 Architecture Components
1. **Bidirectional Heterogeneous Guidance GNN (`OFMKGGuidanceEncoder`):**
   - Takes `OFM-KG v1.1` (`8` node types, `17` forward + `17` reverse edge types = `34` typed message-passing channels).
   - Projects each node type's empirical feature vector (e.g., `gene`: 22-D; `hormone`: 8-D; `metabolite`: 5-D; `gwas_locus`: 4-D; `histology_niche`: 5-D) into shared hidden space $d = 64$, runs 2 layers of `HeteroConv(SAGEConv)` with residual LayerNorm + GELU, and outputs L2-normalized **graph-guided feature embeddings** $\mathbf{V}_t \in \mathbb{R}^{N_t \times d}$.
2. **Two-Stream (`raw + MetaLigand`) Encoder (`MetaLigandFluxProjector`):**
   - Constructs normalized sparse incidence matrices directly from `OFM-KG v1.1`:
     $$\mathbf{W}_{\text{met}} = 0.7\,\mathbf{W}_{\text{synth}} + 0.3\,\mathbf{W}_{\text{trans}} \in \mathbb{R}^{G \times 233}, \qquad \mathbf{W}_{\text{horm}} \in \mathbb{R}^{G \times 188}$$
   - Projects raw RNA expression $\mathbf{x}_{\text{rna}}$ into a `421`-D non-peptide metabolic & hormone-producing flux vector $[\mathbf{x}_{\text{rna}}\mathbf{W}_{\text{met}},\; \mathbf{x}_{\text{rna}}\mathbf{W}_{\text{horm}}]$ concatenated with raw RNA, enabling the encoder to "see" steroidogenic and prostaglandin synthesis capacity directly.
3. **Missingness-Aware Cross-Modal Transformer Fusion:**
   - Supports 6 modality streams (`scRNA/snRNA`, `Two-Stream MetaLigand`, `Bulk RNA`, `ATAC`, `Spatial RNA`, `Proteomics`) with learnable modality tokens $\mathbf{t}_m$, a learnable `[MISSING]` token, and a `[CLS]` fusion token.
   - **Strict missingness masking:** Unobserved modalities receive `src_key_padding_mask = True` inside Transformer self-attention and are excluded from reconstruction losses—keeping **biological zeros strictly distinct from missing modalities**.
4. **GLUE Bilinear Graph-Guided Decoders:**
   - Reconstructs gene-space modalities via dot-product with KG-guided gene embeddings $\mathbf{V}_{\text{gene}}$: $\hat{\mu}_{i,j} = \text{softplus}(\mathbf{z}_i^\top \mathbf{V}_j + b_j)$, forcing the shared cell/donor latent $\mathbf{z}$ and the biological feature graph $\mathbf{V}$ into a single aligned geometry.

### 3.2 Five-Term Panel B.03 Objective
$$\mathcal{L} = \mathcal{L}_{\text{rec}} + \lambda_1 \mathcal{L}_{\text{graph}} + \lambda_2 \mathcal{L}_{\text{align}} + \lambda_3 \mathcal{L}_{\text{con}} + \lambda_4 \mathcal{L}_{\text{group}}$$
- $\mathcal{L}_{\text{rec}}$: Missingness-masked reconstruction + KL regularization ($\beta = 0.01$).
- $\mathcal{L}_{\text{graph}}$: Multi-relational negative-sampled link prediction across **all 17 `OFM-KG v1.1` relation types** (verified `100%` gradient flow across all `8` node types).
- $\mathcal{L}_{\text{align}}$: Adversarial modality discriminator with **Gradient Reversal Layer (GRL)** so assays mix without erasing biology.
- $\mathcal{L}_{\text{con}}$: Symmetric InfoNCE contrastive alignment applied **strictly on verified paired observations** (never on unpaired donors).
- $\mathcal{L}_{\text{group}}$: Inverse-frequency **group-balanced life-stage cross-entropy** ($w_g \propto 1/n_g$ across `Puberty` $n=5$, `Reproductive` $n=16$, `Pre-menopause` $n=8$, `Post-menopause` $n=11$) guaranteeing that **age/menopause signal is preserved, never aligned away**.

### 3.3 Verified PyTorch Harness Results (`fusion_verification_metrics.json`)
- **Active panel:** `730` Xenium + Menopause-Step + ANM-GWAS genes + `421`-D MetaLigand/Hormone flux (`1.31M` params).
- **Training trajectory (`45` epochs, `5.42s` on CPU):**
  - Total loss: `3.672 → 1.346` (`L_rec: 0.838 → 0.377`, `L_graph: 0.802 → 0.461`)
  - **KG Link Prediction AUROC (all 17 relations):** `0.482 → 0.847`
  - **Held-out Paired Donor FOSCTTM:** `0.294 → 0.004`
  - **Life-Stage Preservation Accuracy:** `0.350 → 1.000`
  - **Held-Out Modality Reconstruction (fully masked Proteomics $r$):** `-0.011 → 0.771`

---

## 4. Detailed Notes on Panels D & E: Multi-Scale Biological Audit & Discovery Engine

Implemented in `ofm_kg/reasoning/audit_engine.py` and demonstrated on 12 ovarian claims in `ofm_kg/reasoning/run_prism_audit_demo.py`.

### 4.1 Five-Gate Audit Design & Cardinal Invariants
Every Panel C model output enters Panel D as a machine-checkable `Claim` object (`claim_id`, `src_entity`, `relation`, `dst_entity`, `anchor_genes`, `pathway_chain`, `life_stage`, `scale_from → scale_to`, `expected_direction`, `effect_size`, `uncertainty`, `modalities_measured`, `is_imputed`, `donor_split_verified`, `batch_adjusted`).

1. **Five Explicit Audit Gates:**
   - **Gate 1 — Marker Consistency:** Checks cell-type grounding in Jin et al. `3-way` deconv + ovarian two-cell taxonomy and GTEx adult ovary expression.
   - **Gate 2 — Pathway Coherence:** Verifies direct and multi-hop causal connectivity in `OFM-KG v1.1` (L–R, MetaLigand, Hormone Cell Atlas, CollecTRI TFs, GWAS).
   - **Gate 3 — Age Signal Preserved:** Checks directional concordance against empirical PRISM-Ovary NPJ `2,056` kinetic slopes (`c1`) and GTEx `20,324` histological age-gap TWAS (`|ρ| ≥ 0.12`).
   - **Gate 4 — Spatial Plausibility:** Checks presence & H&E predictability (`joint_r`) in Sanger Xenium `480` and direct links to `K=14` H&E tissue niches.
   - **Gate 5 — Cross-Modal Agreement:** Verifies concordance across independent measured modalities (`bulk_rna`, `snrna_deconv`, `spatial_xenium`, `histology_he`).
2. **Four Hard Failure-Mode Traps (Slide D Red Box):**
   - `IMP_AS_MEASURED`: Blocks any claim built on imputed modalities without measured validation (`conf ≤ 0.22 → Unsupported`).
   - `DONOR_LEAKAGE`: Blocks any claim lacking verified donor-disjoint splits (`conf ≤ 0.22 → Unsupported`).
   - `BATCH_AS_BIOLOGY`: Penalizes and flags unadjusted post-mortem/ischemia/batch claims (`SMTSISCH`, `DTHHRDY`, `SMRIN`).
   - `AGE_INTEGRATED_AWAY_OR_CONTRADICTED`: Flags directional contradictions against empirical aging kinetics (`conf ≤ 0.34 → Conflicting`).
3. **Two Mathematical Governance Rules:**
   - **Cross-Scale Consistency Penalty:** Evaluates scores across all 5 scales (`Molecule`, `Cell`, `Niche`, `Organ`, `Endocrine`); spread $> 0.35$ subtracts `0.30 × (spread − 0.35)` from confidence.
   - **No Prior-Only Upgrade:** Final confidence is strictly capped at `empirical_score + 0.10`—strong KG priors can *never* promote an empirically weak or contradictory claim to `Supported`.

### 4.2 Standout Finding from Auditing 12 Real Ovarian Claims
- **`5` Supported claims** (`CLAIM_0142` Theca→Granulosa androgen relay `0.84`, `CLAIM_0143` Granulosa `AMH/INHBB` Step drop `0.96 / T4`, `CLAIM_0147` Epithelial `CCNO` ciliated cyst Step-UP `0.95 / T3`, `CLAIM_0149` Pituitary `FSH/LH` decoupling `0.86`, `CLAIM_0150` Menopause GWAS `CHEK2/MCM8/BRCA1/2` `0.78 / T4`).
- **`1` Plausible claim** (`CLAIM_0148` MetaLigand prostaglandin `PTGS2/AKR1C3 → PTGFR` `0.69`, queued for expert review).
- **`3 / 3` Deliberate Traps Caught & Blocked** (`CLAIM_TRAP_01` imputed proteomics `0.22 / Unsupported`, `CLAIM_TRAP_02` pediatric zero-shot oocyte/AMH age reversal `0.34 / Conflicting`, `CLAIM_TRAP_03` donor leakage + unadjusted ischemia `0.05 / Unsupported`).
- **Genuine Cross-Scale Biological Paradox Discovered (`CLAIM_0144–0146`, `Conflicting → Expert Queue`):** In real GTEx adult ovary bulk RNA (`Supp_Table_S4`), `COL1A1` (`c1 = −0.024`), `FN1` (`−0.036`), `ITGB1` (`Step c1 = −1.117`), `LOXL2` (`−0.025`), `VWF` (`−0.027`), and `C1QA` (`Step c1 = −0.931`) **decline** in bulk mRNA turnover even though acellular hyalinized *corpora albicantia* collagen scars accumulate on H&E histology and local macrophage/EndMT clusters remodel in MenoMap. Rather than silently accepting a prior-based claim, the Panel D audit gate correctly flags this **molecule-mRNA vs. organ-histology divergence** and routes it to the biologist review queue (`expert_review_queue.json`).

---

## 5. Building an Online Platform & Tooling Ecosystem for OFM

### 5.1 Recommended 3-Tier Platform Roadmap

| Tier | Timeline & Effort | Stack | Best For |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Instant Live Explorer (Static + Lightweight Cloud)** | **1 day** (ready now) | Host `OFM_KG_Interactive_Explorer.html` on **Cloudflare Pages / Netlify / GitHub Pages**, OR wrap `audit_engine.py` + `OFM-KG v1.1` in a **Streamlit / Gradio** app on **Hugging Face Spaces** (private org space for MGH/PRISM team) | Sharing immediately with Frida, David, Alana, Aviv, Lucky, Lily; interactive claim inspection & paper companion link |
| **Tier 2 — Full Interactive OFM Platform (Live KG + Audit + Expert Queue + Agent)** | **1–2 weeks** | • **Graph DB:** **Neo4j AuraDB Free** (`200k` nodes / `400k` rels — fits `OFM-KG v1.1` 35× over; `neo4j/import_ofm_kg.cypher` is already generated!) or embedded **KuzuDB**<br>• **Backend API:** **FastAPI** serving `OFM-KG v1.1`, `BiologicalAuditEngine`, GLUE Fusion inference, and an **Agent-Assisted Reasoning** endpoint (querying `Model` + `OFM-KG` + `PubMed/OpenAlex`)<br>• **Frontend:** **React / Next.js** + **Cytoscape.js / Cosmograph** (WebGL graph viewer) + **Vitessce** (linking Xenium spatial + H&E WSI tiles to KG nodes)<br>• **Expert Queue DB:** **Supabase / Postgres** storing biologist verdicts (`Supported / Plausible / Conflicting / Unsupported`) to refine priors & $\lambda$ | Daily team research portal, biologist human-in-the-loop calibration (Panel D.04), and public release accompanying the OFM paper |
| **Tier 3 — Clinical / Multi-Organ Endocrine Foundation Platform** | **1–2 months** | Dockerized Tier 2 deployed on **MGB/MGH HPC or GCP/AWS** with institutional SSO, versioned MLflow/DVC checkpoints, and multi-organ schema expansion (`Ovary → Adrenal → Pituitary → Thyroid`, Panel E bottom-right) | Protected surgical/clinical cohorts (e.g., MGB Biobank / HuBMAP) and Endocrine Foundation Model scaling |

### 5.2 Existing Online Tools & Standards to Leverage (Zero Reinvention)
- **Neo4j AuraDB + Neo4j Bloom (`neo4j.com/cloud/aura-free`):** Immediate cloud graph database & no-code Cypher exploration directly from our generated `ofm_kg/neo4j/*.csv` + `import_ofm_kg.cypher`.
- **NDEx (`ndexbio.org`) + Cytoscape Web:** NIH-funded biological network repository—ideal for publishing a DOI-citable public version of `OFM-KG v1.1` for manuscripts and grants.
- **BioCypher (`biocypher.org`):** Standardized biomedical ontology & KG versioning framework (our `neo4j/biocypher_schema_config.yaml` already follows BioCypher conventions).
- **Vitessce (`vitessce.io`) & CZ CELLxGENE:** Best-in-class browser viewers for linking spatial transcriptomics (Sanger Xenium) and H&E histology tiles alongside single-cell embeddings.
- **Upstream Living Portals (for outbound evidence citations per node/edge):** `hormonecellatlas.org.uk` (Hormone Cell Atlas), `metalinks.omnipathdb.org` (MetalinksDB / OmniPath), `connectomedb.org` (ConnectomeDB2025), `cellinteractionsdb.shinyapps.io/shinyapp_premeno_scrna-seq/` (MenoMap).
