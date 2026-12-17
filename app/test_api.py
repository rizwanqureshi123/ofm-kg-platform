#!/usr/bin/env python3
"""Integration Test Suite for OFM-KG v1.1 Live Reasoning Platform (in-process, zero port bind required)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from server import OFMPlatformService


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        svc = OFMPlatformService(db_path=Path(td) / "test_reviews.db")

        # 1. Health check
        h = svc.health()
        assert h["status"] == "ok" and h["total_nodes"] == 5489 and h["total_edges"] == 38525, h

        # 2. Live KG search
        sr = svc.search_kg("FOXL2")
        assert sr["seed"]["id"] == "FOXL2" and len(sr["neighborhood"]["edges"]) > 10, sr

        # 3. Live multi-hop shortest path
        sp = svc.shortest_path("GWAS_ANM_FOXL2", "ESR1")
        assert sp["found"] and sp["n_hops"] <= 4, sp

        # 4. Live custom claim submission (positive + deliberate imputed trap)
        res_ok = svc.submit_claim(
            {
                "claim_id": "TEST_LIVE_OK",
                "statement": "Granulosa AMH and INHBB decline sharply across menopause",
                "anchor_genes": ["AMH", "INHBB", "FOXL2"],
                "pathway_chain": ["AMH", "HORM_amh", "AMHR2"],
                "expected_direction": "down",
                "modalities_measured": ["bulk_rna", "snrna_deconv", "spatial_xenium", "histology_he"],
            }
        )
        assert res_ok["verdict"] == "Supported", res_ok

        res_trap = svc.submit_claim(
            {
                "claim_id": "TEST_LIVE_TRAP",
                "statement": "Imputed-only claim",
                "anchor_genes": ["AMH"],
                "pathway_chain": ["AMH", "HORM_amh", "AMHR2"],
                "is_imputed": True,
            }
        )
        assert res_trap["verdict"] == "Unsupported" and len(res_trap["traps_triggered"]) >= 1, res_trap

        # 5. Persistent SQLite expert review round-trip (starts with 7 seeded Alana & David verifications)
        init_exp = svc.export_reviews()
        assert init_exp["n_reviews"] == 7, init_exp
        rv = svc.record_review(
            {
                "claim_id": "CLAIM_0144",
                "reviewer": "Dr. Alana",
                "decision": "Conflicting",
                "delta_lambda": -0.05,
                "note": "Bulk COL1A1 mRNA drops while acellular CA scars accumulate on H&E",
            }
        )
        assert rv["status"] == "ok"
        claims = svc.list_claims()
        assert any(c["claim"]["claim_id"] == "CLAIM_0151" for c in claims), "Missing David Pepin CLAIM_0151"
        assert any(c["claim"]["claim_id"] == "CLAIM_0152" for c in claims), "Missing Alana CLAIM_0152"
        c144 = [c for c in claims if c["claim"]["claim_id"] == "CLAIM_0144"][0]
        assert len(c144["expert_reviews"]) == 2 and c144["expert_reviews"][0]["reviewer"] == "Dr. Alana"

        # 6. Preset subgraph + Agent-assisted reasoning chain (offline mode for sandbox test)
        pr = svc.get_preset_subgraph("two_cell_endocrine")
        assert len(pr["nodes"]) > 10 and len(pr["edges"]) > 10, pr
        ag = svc.agent_reason("How do FOXL2, CYP19A1, and Estradiol link to AMH, and why does COL1A1 conflict?", include_live_literature=False)
        assert len(ag["reasoning_chain"]) == 5 and len(ag["paths"]) >= 1, ag

        # 7. Perturbation presets & live signed simulation (Panels C.04 & E.04)
        lb = svc.perturb_presets()
        assert len(lb) == 10 and lb[0]["reversal_score"] > 0.5, lb
        prun = svc.run_perturbation({"target": "HORM_fsh", "mode": "exposure", "dose": 1.25})
        assert prun["is_predicted"] and prun["reversal_score"] > 0.5 and len(prun["butterfly_signature"]) >= 5, prun
        prun_kd = svc.run_perturbation({"target": "TGFB1", "mode": "knockdown", "dose": 1.0})
        assert prun_kd["state_shift_2d"]["dy"] < 0, prun_kd
        prun_combo = svc.run_perturbation(
            {"target": "HORM_fsh", "mode": "exposure", "dose": 1.0, "target2": "NFKB1", "mode2": "knockdown", "dose2": 1.0}
        )
        assert prun_combo["target2_id"] == "NFKB1" and prun_combo["state_shift_2d"]["dx"] > 0 and prun_combo["state_shift_2d"]["dy"] < 0, prun_combo
        ac = svc.autocomplete("FOX")
        assert len(ac) >= 2 and any(x["id"] == "FOXL2" for x in ac), ac

        # 8. Novel Candidates (Panel E.01-E.02) + Cis-Complex Exclusion + Biologist Curation Round-Trip
        nc = svc.get_novel_candidates()
        assert nc["positive_control_holdout"]["auroc"] > 0.85, nc["positive_control_holdout"]
        assert nc["cis_complex_filter"]["enabled"] and nc["cis_complex_filter"]["cis_complex_filtered_count"] >= 10, nc["cis_complex_filter"]
        assert len(nc["lr_candidates"]) == 25 and len(nc["hr_candidates"]) == 15
        lr_pairs = {(r["ligand"], r["receptor"]) for r in nc["lr_candidates"]}
        assert ("ITGA9", "ITGB1") not in lr_pairs and ("ITGB1", "ITGA9") not in lr_pairs, "Cis-complex artifact leaked!"
        assert ("ITGA1", "ITGB1") not in lr_pairs and ("ITGB1", "ITGA1") not in lr_pairs, "Cis-complex artifact leaked!"
        rv_cand = svc.record_review(
            {
                "claim_id": "NOVEL_LR_001",
                "reviewer": "Dr. David Pepin",
                "decision": "Approve",
                "delta_lambda": 0.05,
                "note": "AMH->ACVR2A non-canonical BMP/TGFB crosstalk merits Xenium niche check",
            }
        )
        assert rv_cand["status"] == "ok"
        nc2 = svc.get_novel_candidates()
        assert len(nc2["lr_candidates"][0]["expert_reviews"]) == 1 and nc2["lr_candidates"][0]["expert_reviews"][0]["decision"] == "Approve"

        exp = svc.export_reviews()
        assert exp["n_reviews"] == 9, exp

        # 9. Universal LLM Copilot (zero-key built-in multi-tool orchestrator + backend detection)
        lstat = svc.llm_status()
        assert lstat["providers"]["builtin"]["available"] is True and "ollama" in lstat["providers"], lstat
        chat1 = svc.llm_chat(
            {
                "messages": [{"role": "user", "content": "What did Dr. Alana and Dr. David Pepin verify, and simulate FSH exposure plus NFKB1 blockade?"}],
                "provider": "builtin",
                "include_live_literature": False,
            }
        )
        t_names1 = [t["tool"] for t in chat1["tool_calls"]]
        assert "get_expert_verifications" in t_names1 and "run_perturbation" in t_names1, chat1
        assert "PREDICTED" in chat1["answer"] and "CLAIM_015" in chat1["answer"], chat1
        chat2 = svc.llm_chat(
            {
                "messages": [
                    {"role": "user", "content": "Show top novel TGFB/SMAD L-R candidates after cis-complex filtering"},
                    {"role": "assistant", "content": "Listed top TGFB/SMAD candidates."},
                    {"role": "user", "content": "Also trace AMH to ACVR2A and check hormone receptor candidates"},
                ],
                "provider": "builtin",
                "include_live_literature": False,
            }
        )
        t_names2 = [t["tool"] for t in chat2["tool_calls"]]
        assert "list_novel_candidates" in t_names2 and "query_ofm_kg" in t_names2, chat2

        print(
            "[PLATFORM TEST] 13/13 API integration tests PASSED:\n"
            f"  1. Health: {h['total_nodes']:,} nodes / {h['total_edges']:,} edges\n"
            f"  2. Search(FOXL2): {len(sr['neighborhood']['edges'])} 1-hop edges\n"
            f"  3. ShortestPath(GWAS_ANM_FOXL2 -> ESR1): {' -> '.join(sp['path'])} ({sp['n_hops']} hops, {len(sp['subgraph']['nodes'])} canvas nodes)\n"
            f"  4. Preset(two_cell_endocrine): {len(pr['nodes'])} nodes / {len(pr['edges'])} edges\n"
            f"  5. Live Audit: OK={res_ok['verdict']} ({res_ok['confidence']}), Trap={res_trap['verdict']} ({res_trap['confidence']})\n"
            f"  6. SQLite Expert Review persisted & exported (n={exp['n_reviews']}, reviewer={c144['expert_reviews'][0]['reviewer']})\n"
            f"  7. Agent Reasoner: {len(ag['paths'])} KG paths + 5 cited steps\n"
            f"  8. Perturb Leaderboard: 10 curated perturbations (Top={lb[0]['label']}, Rev={lb[0]['reversal_score']:+.3f})\n"
            f"  9. Live Perturbations: FSH Exposure Rev={prun['reversal_score']:+.3f}; TGFB1 KD dInflamm={prun_kd['state_shift_2d']['dy']:+.3f}\n"
            f" 10. Combinatorial Perturbation (FSH + NFKB1 KD): Rev={prun_combo['reversal_score']:+.3f}, dSteroid={prun_combo['state_shift_2d']['dx']:+.3f}, dInflamm={prun_combo['state_shift_2d']['dy']:+.3f}\n"
            f" 11. Live Autocomplete('FOX'): {[x['id'] for x in ac[:5]]}\n"
            f" 12. Novel Candidates (E.01-E.02): PosCtrl AUROC={nc['positive_control_holdout']['auroc']:.4f}, CisFiltered={nc['cis_complex_filter']['cis_complex_filtered_count']}, Top1={nc['lr_candidates'][0]['ligand']}->{nc['lr_candidates'][0]['receptor']} (curated in SQLite)\n"
            f" 13. Universal LLM Copilot (zero-key): default={lstat['default_provider']}, turn1_tools={t_names1}, turn2_tools={t_names2}"
        )


if __name__ == "__main__":
    main()
