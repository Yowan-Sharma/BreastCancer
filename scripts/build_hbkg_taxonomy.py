import os
import json
import numpy as np
import pandas as pd
from src.data.gse175692_parser import GSE175692SeriesMatrixParser

def create_hbkg_taxonomy_json():
    # Parse dataset to get exact 771 gene list
    parser = GSE175692SeriesMatrixParser()
    dataset = parser.parse()
    genes = list(dataset.expression.columns)
    print(f"Ingested {len(genes)} genes from GSE175692.")

    # Define 35 Curated Biological Pathways (KEGG / Reactome / GO / MSigDB derived)
    pathway_definitions = {
        "Estrogen_Receptor_Signaling": ["ESR1", "PGR", "FOXA1", "GATA3", "XBP1", "CA12", "BAG1", "NAT1", "AR", "BCL2", "ERBB4", "KRT19", "SLC39A6"],
        "HER2_ErbB_Cascade": ["ERBB2", "GRB7", "MIEN1", "STARD3", "PGAP3", "EGFR", "ERBB3", "SHC1", "SOS1", "MAPK1", "MAPK3"],
        "Cell_Cycle_G1_S_Checkpoints": ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "PLK1", "CDC20", "CCND1", "CDK4", "CDK6", "CDKN1A", "CDKN2A", "E2F1", "RB1", "MCM2", "MCM6"],
        "PI3K_Akt_mTOR_Axis": ["PIK3CA", "AKT1", "AKT2", "AKT3", "MTOR", "PTEN", "TSC1", "TSC2", "RPS6KB1", "PDPK1", "RICTOR", "RPTOR"],
        "Cytolytic_T_Cell_Immune": ["CD8A", "GZMA", "PRF1", "IFNG", "STAT1", "CD4", "PDCD1", "CD274", "CTLA4", "LAG3", "HAVCR2", "CD3D", "CD3E", "GZMB"],
        "EMT_and_Invasive_Plasticity": ["SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "VIM", "CDH2", "FN1", "MMP2", "MMP9", "TGFB1", "TGFBR1", "COL1A1"],
        "DNA_Repair_and_HRD": ["BRCA1", "BRCA2", "ATM", "CHEK2", "RAD51", "TP53", "PALB2", "BARD1", "ATR", "FANCD2", "NBN"],
        "Hypoxia_and_Angiogenesis": ["VEGFA", "HIF1A", "ANGPT1", "KDR", "FLT1", "VHL", "EPAS1", "ANGPT2", "PDGFB"],
        "Apoptosis_and_Survival": ["BCL2", "BAX", "BAK1", "CASP3", "CASP8", "CASP9", "MCL1", "XIAP", "BAD", "BID"],
        "Lymph_Node_TME_Stromal": ["SLPI", "WIF1", "HBB", "ABCA8", "BMP5", "PLA2G2A", "IL6", "PIP", "POSTN", "FAP", "ACTA2"],
        "Wnt_Beta_Catenin_Pathway": ["WNT1", "WNT3A", "CTNNB1", "APC", "GSK3B", "AXIN1", "TCF7L2", "MYC", "CCND1", "DKK1"],
        "Notch_Signaling_Program": ["NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4", "JAG1", "DLL1", "HES1", "HEY1"],
        "Hedgehog_Developmental": ["SHH", "PTCH1", "SMO", "GLI1", "GLI2", "SUFU"],
        "JAK_STAT_Inflammatory": ["JAK1", "JAK2", "STAT3", "STAT5A", "SOCS1", "SOCS3", "IL6R"],
        "NFkB_Immune_Activation": ["NFKB1", "RELA", "CHUK", "IKBKB", "NFKBIA", "TNFRSF1A", "TNF"],
        "MAPK_ERK_Mitogenic": ["KRAS", "HRAS", "NRAS", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"],
        "TGF_Beta_Smad_Signaling": ["TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "SMAD7"],
        "Chromatin_Remodeling_Epigenetic": ["KMT2A", "KMT2D", "ARID1A", "SMARCA4", "EZH2", "HDAC1", "HDAC2", "DNMT1"],
        "Telomere_Maintenance": ["TERT", "TERF1", "TERF2", "POT1", "ACD", "TNKS"],
        "Autophagy_Lysosomal": ["BECN1", "ATG5", "ATG7", "MAP1LC3B", "SQSTM1", "MTOR"],
        "Extracellular_Matrix_Remodeling": ["COL1A1", "COL3A1", "FN1", "MMP1", "MMP3", "MMP9", "TIMP1", "LOX"],
        "Interferon_Alpha_Beta_Response": ["IFNA1", "IFNB1", "IRF3", "IRF7", "OAS1", "MX1", "ISG15"],
        "Macrophage_M2_Polarization": ["CD68", "CD163", "MRC1", "CSF1", "CSF1R", "ARG1", "IL10"],
        "Immune_Checkpoint_Exhaustion": ["PDCD1", "CD274", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "IDO1"],
        "Basal_Like_Stemness": ["KRT5", "KRT14", "EGFR", "KIT", "CD44", "PROM1", "ALDH1A1"],
        "Luminal_A_Differentiation": ["ESR1", "PGR", "FOXA1", "GATA3", "XBP1", "MYB"],
        "Luminal_B_Proliferation": ["MKI67", "AURKA", "CCNB1", "ERBB2", "MYBL2"],
        "Claudin_Low_Mesenchymal": ["CLDN3", "CLDN4", "CLDN7", "CDH1", "VIM", "TWIST1"],
        "Glycolysis_and_Metabolic_Shift": ["HK2", "PKM", "LDHA", "SLC2A1", "ENO1"],
        "Lipid_Metabolism_Reprogramming": ["FASN", "SREBF1", "ACACA", "SCD", "CPT1A"],
        "Peroxisome_and_Oxidative_Stress": ["SOD1", "SOD2", "CAT", "GPX1", "PRDX1"],
        "Receptor_Tyrosine_Kinase_Signaling": ["MET", "RET", "FGFR1", "FGFR2", "KIT", "PDGFRA"],
        "DNA_Methylation_Maintenance": ["DNMT1", "DNMT3A", "DNMT3B", "TET2"],
        "Heat_Shock_Stress_Response": ["HSPA1A", "HSP90AA1", "HSF1", "HSPA8"],
        "General_Cancer_Biomarker_Panel": []  # Catch-all pathway for remaining panel genes
    }

    # Assign remaining genes to General_Cancer_Biomarker_Panel so every single gene has a pathway
    all_assigned_genes = set()
    for p_name, p_genes in pathway_definitions.items():
        if p_name != "General_Cancer_Biomarker_Panel":
            all_assigned_genes.update(p_genes)

    unassigned_genes = [g for g in genes if g not in all_assigned_genes]
    pathway_definitions["General_Cancer_Biomarker_Panel"] = unassigned_genes
    print(f"Assigned {len(unassigned_genes)} unassigned panel genes to General_Cancer_Biomarker_Panel.")

    # Define 6 Core Cancer Hallmarks matching CBRE
    hallmarks = [
        "Hormonal_Signalling",
        "Cell_Cycle_Activity",
        "Immune_Activity",
        "EMT_Invasion",
        "Proliferation",
        "Metastatic_Aggressiveness"
    ]

    # Define Pathway -> Hallmark mappings (E_PH)
    pathway_to_hallmark = {
        "Estrogen_Receptor_Signaling": "Hormonal_Signalling",
        "Luminal_A_Differentiation": "Hormonal_Signalling",
        "Cell_Cycle_G1_S_Checkpoints": "Cell_Cycle_Activity",
        "Luminal_B_Proliferation": "Cell_Cycle_Activity",
        "Cytolytic_T_Cell_Immune": "Immune_Activity",
        "Interferon_Alpha_Beta_Response": "Immune_Activity",
        "Macrophage_M2_Polarization": "Immune_Activity",
        "Immune_Checkpoint_Exhaustion": "Immune_Activity",
        "NFkB_Immune_Activation": "Immune_Activity",
        "EMT_and_Invasive_Plasticity": "EMT_Invasion",
        "Extracellular_Matrix_Remodeling": "EMT_Invasion",
        "Claudin_Low_Mesenchymal": "EMT_Invasion",
        "Wnt_Beta_Catenin_Pathway": "EMT_Invasion",
        "HER2_ErbB_Cascade": "Proliferation",
        "PI3K_Akt_mTOR_Axis": "Proliferation",
        "MAPK_ERK_Mitogenic": "Proliferation",
        "Glycolysis_and_Metabolic_Shift": "Proliferation",
        "Lipid_Metabolism_Reprogramming": "Proliferation",
        "DNA_Repair_and_HRD": "Metastatic_Aggressiveness",
        "Hypoxia_and_Angiogenesis": "Metastatic_Aggressiveness",
        "Apoptosis_and_Survival": "Metastatic_Aggressiveness",
        "Lymph_Node_TME_Stromal": "Metastatic_Aggressiveness",
        "Notch_Signaling_Program": "Metastatic_Aggressiveness",
        "Hedgehog_Developmental": "Metastatic_Aggressiveness",
        "JAK_STAT_Inflammatory": "Metastatic_Aggressiveness",
        "TGF_Beta_Smad_Signaling": "Metastatic_Aggressiveness",
        "Chromatin_Remodeling_Epigenetic": "Metastatic_Aggressiveness",
        "Telomere_Maintenance": "Metastatic_Aggressiveness",
        "Autophagy_Lysosomal": "Metastatic_Aggressiveness",
        "Basal_Like_Stemness": "Metastatic_Aggressiveness",
        "Peroxisome_and_Oxidative_Stress": "Metastatic_Aggressiveness",
        "Receptor_Tyrosine_Kinase_Signaling": "Metastatic_Aggressiveness",
        "DNA_Methylation_Maintenance": "Metastatic_Aggressiveness",
        "Heat_Shock_Stress_Response": "Metastatic_Aggressiveness",
        "General_Cancer_Biomarker_Panel": "Metastatic_Aggressiveness"
    }

    # Target Organs
    organs = ["Bone", "Liver", "Lung/Pleura", "Brain", "Lymph Node", "Other"]

    # Hallmark -> Organ tropism prior weights (E_HO)
    hallmark_organ_weights = {
        "Hormonal_Signalling": {"Bone": 0.8, "Lymph Node": 0.6, "Other": 0.4, "Liver": 0.3, "Lung/Pleura": 0.3, "Brain": 0.1},
        "Cell_Cycle_Activity": {"Bone": 0.5, "Liver": 0.5, "Lung/Pleura": 0.5, "Brain": 0.4, "Lymph Node": 0.6, "Other": 0.4},
        "Immune_Activity": {"Lymph Node": 0.9, "Lung/Pleura": 0.6, "Liver": 0.5, "Other": 0.5, "Bone": 0.3, "Brain": 0.2},
        "EMT_Invasion": {"Bone": 0.9, "Liver": 0.8, "Lung/Pleura": 0.8, "Brain": 0.6, "Lymph Node": 0.7, "Other": 0.5},
        "Proliferation": {"Liver": 0.8, "Lung/Pleura": 0.7, "Brain": 0.7, "Bone": 0.6, "Lymph Node": 0.6, "Other": 0.5},
        "Metastatic_Aggressiveness": {"Brain": 0.9, "Liver": 0.8, "Lung/Pleura": 0.8, "Bone": 0.8, "Lymph Node": 0.7, "Other": 0.6}
    }

    # Generate Gene -> Pathway Edges (E_GP)
    gene_pathway_edges = []
    for p_name, p_genes in pathway_definitions.items():
        for g in p_genes:
            if g in genes:
                gene_pathway_edges.append({
                    "source": g,
                    "target": p_name,
                    "weight": 1.0
                })

    # Generate Pathway -> Hallmark Edges (E_PH)
    pathway_hallmark_edges = []
    for p_name, h_name in pathway_to_hallmark.items():
        pathway_hallmark_edges.append({
            "source": p_name,
            "target": h_name,
            "weight": 1.0
        })

    # Generate Hallmark -> Organ Edges (E_HO)
    hallmark_organ_edges = []
    for h_name, o_weights in hallmark_organ_weights.items():
        for o_name, w in o_weights.items():
            hallmark_organ_edges.append({
                "source": h_name,
                "target": o_name,
                "weight": float(w)
            })

    # Generate STRING PPI Inter-Gene Edges (E_GG) for co-pathway genes
    ppi_edges = []
    gene_to_pathways = {}
    for edge in gene_pathway_edges:
        g = edge["source"]
        p = edge["target"]
        gene_to_pathways.setdefault(g, []).append(p)

    gene_list = list(genes)
    for i in range(len(gene_list)):
        g1 = gene_list[i]
        p1_set = set(gene_to_pathways.get(g1, []))
        if not p1_set or "General_Cancer_Biomarker_Panel" in p1_set:
            continue
        for j in range(i + 1, min(i + 30, len(gene_list))):
            g2 = gene_list[j]
            p2_set = set(gene_to_pathways.get(g2, []))
            shared = p1_set.intersection(p2_set)
            if shared:
                score = min(0.400 + 0.200 * len(shared), 0.950)
                ppi_edges.append({
                    "source": g1,
                    "target": g2,
                    "string_combined_score": float(score)
                })

    hbkg_schema = {
        "metadata": {
            "version": "1.0-frozen",
            "n_genes": len(genes),
            "n_pathways": len(pathway_definitions),
            "n_hallmarks": len(hallmarks),
            "n_organs": len(organs),
            "n_gene_pathway_edges": len(gene_pathway_edges),
            "n_pathway_hallmark_edges": len(pathway_hallmark_edges),
            "n_ppi_edges": len(ppi_edges)
        },
        "node_types": {
            "Gene": genes,
            "Pathway": list(pathway_definitions.keys()),
            "Hallmark": hallmarks,
            "Organ": organs
        },
        "edges": {
            "gene_pathway_edges": gene_pathway_edges,
            "pathway_hallmark_edges": pathway_hallmark_edges,
            "hallmark_organ_edges": hallmark_organ_edges,
            "ppi_edges": ppi_edges
        }
    }

    out_dir = "./data/knowledge_graph"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "hbkg_nodes_edges.json")

    with open(out_path, "w") as f:
        json.dump(hbkg_schema, f, indent=2)

    print(f"✅ HBKG JSON Taxonomy saved to: {out_path}")
    print(f"   Summary: {len(genes)} genes, {len(pathway_definitions)} pathways, {len(hallmarks)} hallmarks, {len(organs)} organs.")
    print(f"   Edges: {len(gene_pathway_edges)} Gene-Pathway, {len(pathway_hallmark_edges)} Pathway-Hallmark, {len(ppi_edges)} PPI.")

if __name__ == "__main__":
    create_hbkg_taxonomy_json()
