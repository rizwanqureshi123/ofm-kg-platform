// OFM-KG v1.0 Neo4j Schema Constraints & LOAD CSV Import Script
// Place neo4j/*.csv into your Neo4j import/ directory or use neo4j-admin database import.

CREATE CONSTRAINT ofm_gene_id IF NOT EXISTS FOR (n:Gene) REQUIRE n.node_id IS UNIQUE;
CREATE CONSTRAINT ofm_metabolite_id IF NOT EXISTS FOR (n:Metabolite) REQUIRE n.node_id IS UNIQUE;
CREATE CONSTRAINT ofm_hormone_id IF NOT EXISTS FOR (n:Hormone) REQUIRE n.node_id IS UNIQUE;
CREATE CONSTRAINT ofm_complex_id IF NOT EXISTS FOR (n:ProteinComplex) REQUIRE n.node_id IS UNIQUE;
CREATE CONSTRAINT ofm_cell_type_id IF NOT EXISTS FOR (n:CellType) REQUIRE n.node_id IS UNIQUE;
CREATE CONSTRAINT ofm_histology_niche_id IF NOT EXISTS FOR (n:HistologyNiche) REQUIRE n.node_id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes_gene.csv' AS row
MERGE (n:Gene {node_id: row.`node_id:ID(Gene)`})
SET n.name = row.name;
LOAD CSV WITH HEADERS FROM 'file:///nodes_metabolite.csv' AS row
MERGE (n:Metabolite {node_id: row.`node_id:ID(Metabolite)`})
SET n.name = row.name;
LOAD CSV WITH HEADERS FROM 'file:///nodes_hormone.csv' AS row
MERGE (n:Hormone {node_id: row.`node_id:ID(Hormone)`})
SET n.name = row.name;
LOAD CSV WITH HEADERS FROM 'file:///nodes_complex.csv' AS row
MERGE (n:ProteinComplex {node_id: row.`node_id:ID(ProteinComplex)`})
SET n.name = row.name;
LOAD CSV WITH HEADERS FROM 'file:///nodes_cell_type.csv' AS row
MERGE (n:CellType {node_id: row.`node_id:ID(CellType)`})
SET n.name = row.name;
LOAD CSV WITH HEADERS FROM 'file:///nodes_histology_niche.csv' AS row
MERGE (n:HistologyNiche {node_id: row.`node_id:ID(HistologyNiche)`})
SET n.name = row.name;

LOAD CSV WITH HEADERS FROM 'file:///edges_gene__ligand_receptor__gene.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:LIGAND_RECEPTOR]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__synthesizes_metabolite__metabolite.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:Metabolite {node_id: row.`:END_ID(Metabolite)`})
MERGE (a)-[r:SYNTHESIZES_METABOLITE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__transports_metabolite__metabolite.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:Metabolite {node_id: row.`:END_ID(Metabolite)`})
MERGE (a)-[r:TRANSPORTS_METABOLITE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_metabolite__binds_receptor__gene.csv' AS row
MATCH (a:Metabolite {node_id: row.`:START_ID(Metabolite)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:BINDS_RECEPTOR]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__produces_hormone__hormone.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:Hormone {node_id: row.`:END_ID(Hormone)`})
MERGE (a)-[r:PRODUCES_HORMONE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_hormone__binds_hormone_receptor__gene.csv' AS row
MATCH (a:Hormone {node_id: row.`:START_ID(Hormone)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:BINDS_HORMONE_RECEPTOR]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_hormone__binds_hormone_complex__complex.csv' AS row
MATCH (a:Hormone {node_id: row.`:START_ID(Hormone)`})
MATCH (b:ProteinComplex {node_id: row.`:END_ID(ProteinComplex)`})
MERGE (a)-[r:BINDS_HORMONE_COMPLEX]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__subunit_of__complex.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:ProteinComplex {node_id: row.`:END_ID(ProteinComplex)`})
MERGE (a)-[r:SUBUNIT_OF]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__expressed_in_celltype__cell_type.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:CellType {node_id: row.`:END_ID(CellType)`})
MERGE (a)-[r:EXPRESSED_IN_CELLTYPE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_cell_type__menomap_remodels_gene__gene.csv' AS row
MATCH (a:CellType {node_id: row.`:START_ID(CellType)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:MENOMAP_REMODELS_GENE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_histology_niche__niche_associated_gene__gene.csv' AS row
MATCH (a:HistologyNiche {node_id: row.`:START_ID(HistologyNiche)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:NICHE_ASSOCIATED_GENE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_complex__complex_signals_to_complex__complex.csv' AS row
MATCH (a:ProteinComplex {node_id: row.`:START_ID(ProteinComplex)`})
MATCH (b:ProteinComplex {node_id: row.`:END_ID(ProteinComplex)`})
MERGE (a)-[r:COMPLEX_SIGNALS_TO_COMPLEX]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_complex__complex_signals_to_gene__gene.csv' AS row
MATCH (a:ProteinComplex {node_id: row.`:START_ID(ProteinComplex)`})
MATCH (b:Gene {node_id: row.`:END_ID(Gene)`})
MERGE (a)-[r:COMPLEX_SIGNALS_TO_GENE]->(b);
LOAD CSV WITH HEADERS FROM 'file:///edges_gene__gene_signals_to_complex__complex.csv' AS row
MATCH (a:Gene {node_id: row.`:START_ID(Gene)`})
MATCH (b:ProteinComplex {node_id: row.`:END_ID(ProteinComplex)`})
MERGE (a)-[r:GENE_SIGNALS_TO_COMPLEX]->(b);

// --- Example Ovarian Foundation Model Queries ---
// 1. Two-cell ovarian hormone producers -> hormone -> ovarian receptors:
// MATCH (g1:Gene)-[:PRODUCES_HORMONE]->(h:Hormone {is_ovarian_axis: 'True'})-[:BINDS_HORMONE_RECEPTOR]->(g2:Gene) RETURN g1.name, h.name, g2.name LIMIT 50;
// 2. Menopause Step-Switch Ligand-Receptor edges supported by >=2 databases:
// MATCH (l:Gene)-[r:LIGAND_RECEPTOR]->(rec:Gene) WHERE r.has_menopause_step_gene = 'True' AND toInteger(r.n_sources) >= 2 RETURN l.name, rec.name, r.pathway_name, r.n_sources;
// 3. Non-peptide metabolite signaling (Enzyme -> Metabolite -> Receptor):
// MATCH (e:Gene)-[:SYNTHESIZES_METABOLITE]->(m:Metabolite)-[:BINDS_RECEPTOR]->(r:Gene) WHERE m.name CONTAINS 'Prostaglandin' OR m.name CONTAINS 'Estradiol' RETURN e.name, m.name, r.name LIMIT 50;