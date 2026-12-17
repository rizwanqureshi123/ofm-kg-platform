# Deploying the OFM-KG v1.1 Live Reasoning Platform

## 1. Run Locally (Zero Extra Installs)
```bash
cd /Users/rizwanai/Downloads/MGH-Research/Projects/OFM/ofm_kg
.venv/bin/python app/server.py --port 7860
# Open http://localhost:7860
```

## 2. Deploy Online in 2 Minutes — Hugging Face Spaces (Recommended for Team Sharing)
1. Create a new Space on Hugging Face (`SDK: Docker`, `Visibility: Private` for MGH team or `Public` for paper release).
2. Push `ofm_kg/kg_artifacts/`, `ofm_kg/reasoning/`, `ofm_kg/fusion/fusion_verification_metrics.json`, and `ofm_kg/app/` (with `app/Dockerfile` copied to repo root `Dockerfile`).
3. HF Spaces exposes port `7860` automatically at `https://<org>-ofm-kg-platform.hf.space`.

## 3. Cloud Graph Mirror — Neo4j AuraDB Free
1. Create a Free AuraDB instance (`200k` nodes / `400k` rels; fits `OFM-KG v1.1` 35× over).
2. Import `ofm_kg/neo4j/*.csv` using `ofm_kg/neo4j/import_ofm_kg.cypher` for live Cypher & Neo4j Bloom exploration.

## 4. REST API Endpoints
- `GET  /api/health`
- `GET  /api/kg/summary`
- `GET  /api/kg/search?q=FOXL2`
- `GET  /api/kg/path?src=GWAS_ANM_FOXL2&dst=ESR1`
- `GET  /api/audit/claims`
- `POST /api/audit/submit`
- `POST /api/expert-review`
- `POST /api/agent/reason`
