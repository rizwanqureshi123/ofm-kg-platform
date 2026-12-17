# OFM-KG v1.1 — Ovary Foundation Model Knowledge Graph, GLUE Graph Fusion & Multi-Scale Biological Audit Platform

[![Live Explorer](https://img.shields.io/badge/Live%20Interactive%20Platform-GitHub%20Pages-0d9488?style=for-the-badge)](https://rizwanqureshi123.github.io/ofm-kg-platform/)
[![PDF Monograph](https://img.shields.io/badge/Technical%20Report-5--Page%20PDF-4f46e5?style=for-the-badge)](https://rizwanqureshi123.github.io/ofm-kg-platform/OFM_KG_Fusion_and_Reasoning_Report.pdf)

Unified 8-layer biological evidence graph, **Panel B.02 GLUE-style graph-guided multimodal fusion**, **Panel C.04/E.04 visual perturbation & menopause reversal simulator**, and **Panel D multi-scale biological audit gate** for the **Ovary Foundation Model (OFM / PRISM-Ovary)**.

- **Live Interactive Web Explorer (4 Tabs + PDF):** https://rizwanqureshi123.github.io/ofm-kg-platform/
- **5-Page Technical Monograph (PDF):** https://rizwanqureshi123.github.io/ofm-kg-platform/OFM_KG_Fusion_and_Reasoning_Report.pdf

## Highlights
- **OFM-KG v1.1:** `5,489` typed nodes across `8` entity classes · `38,525` typed directed edges across `17` relations integrating **MetaLigand**, **Hormone Cell Atlas (`hormone2cell v2`)**, **LIANA+ & CellChat v2**, **ConnectomeDB**, **CollecTRI signed human TF regulons (`13,779` edges)**, **Ruth et al. *Nature* 2021 Menopause-Timing ANM GWAS (`40` sentinel loci)**, **MenoMap**, and empirical **PRISM-Ovary** tables (GTEx `20,324`, NPJ `2,056` kinetic / `241` Step-switch, Jin `1,063` adult snRNA, Sanger Xenium `480/477`, `K=14` H&E niches).
- **Panel B.02–B.04 GLUE Graph Fusion (`fusion/glue_graph_fusion.py`):** Bidirectional `HeteroConv(SAGEConv)` guidance GNN + Two-Stream (`raw + MetaLigand`) flux projector + missingness-aware Cross-Modal Transformer (`KG Link AUROC 0.482 → 0.847`, `Val FOSCTTM 0.294 → 0.004`, `Held-Out Proteomics r = 0.771`).
- **Panels C.04 & E.04 Perturbation Analysis (`reasoning/perturbation_engine.py`):** Signed multi-hop propagation (`E2`, `FSH`, `AMH`, `P4`, `TGFB1/TNF/NFKB1` blockade, `CYP19A1/FOXL2` knock-down) with 2D `Control → Δ → Predicted` trajectories, menopause aging butterfly anti-correlation charts, and ranked reversal candidates.
- **Panel D Multi-Scale Biological Audit (`reasoning/audit_engine.py`):** 5 explicit audit gates, 4 failure-mode traps (`IMP_AS_MEASURED`, `DONOR_LEAKAGE`, `BATCH_AS_BIOLOGY`, `AGE_CONTRADICTED`), cross-scale consistency penalty, no prior-only upgrade cap, and persistent SQLite Expert Review Queue.

## Run Full Live Backend Locally (with Custom Claims, SQLite Expert Queue & Live PubMed Agent)
```bash
pip install pandas pyarrow networkx numpy
python3 app/server.py --port 7860
# Open http://localhost:7860
```

## 1-Click Cloud Backend Deployment
- **Render (Free Docker Tier):** Connect this GitHub repo at https://dashboard.render.com/blueprints (`render.yaml` + `Dockerfile` auto-detected).
- **Hugging Face Spaces (Docker SDK):** Push this repo to a blank Docker Space (`app_port: 7860`).
- **Neo4j AuraDB Free:** Import `neo4j/import_ofm_kg.cypher` for live Cypher & Bloom queries.
