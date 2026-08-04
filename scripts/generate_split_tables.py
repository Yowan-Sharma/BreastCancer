import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def generate_split_audit_tables():
    # Complete Data Dictionary
    raw_data = [
        # Demographics
        {"cat": "Demographics", "param": "Age", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal & GSE175692. Used for Disease_Progression_Index (Age * FGA) & Interaction_Age_x_Burden. Scaled in Harmonizer and fed to AMSOE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},
        
        {"cat": "Demographics", "param": "Menopausal Status", "status": "Partial", 
         "where": "Dataset, Preprocessing",
         "how": "Parsed from GEO metadata and one-hot encoded in Harmonizer. Not explicitly incorporated into downstream domain feature equations in Clinical Engine.", 
         "add": "Create Post_Menopausal_Flag in Clinical Engine and interact with Hormone_Activity_Index for endocrine resistance.", "priority": "Medium"},

        # Tumor
        {"cat": "Tumor", "param": "Tumor Size", "status": "✗ Missing", 
         "where": "None",
         "how": "Not parsed, engineered, or used anywhere in data ingestion, feature matrices, or prediction pipeline.", 
         "add": "Extract continuous tumor diameter (mm) or T-stage (T1–T4) from metadata and add to Tumour_Burden_Index.", "priority": "High"},

        {"cat": "Tumor", "param": "Tumor Grade", "status": "Derived", 
         "where": "Feature Engineering, Model",
         "how": "Molecular proliferation grade derived biologically in BSEE via Proliferation Signature (MKI67, AURKA, etc.). Histological grade text column not parsed.", 
         "add": "Ingest explicit histological grade (GRADE/NEOPLASM_HISTOLOGIC_GRADE) and combine with Proliferation Signature.", "priority": "Medium"},

        {"cat": "Tumor", "param": "TNM Stage", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal (Tumour_Stage) & parsed to numeric (1.0–4.0). Used for Tumour_Burden_Index & Interaction_Stage_x_Mutations. Fed to AMSOE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        # Receptors
        {"cat": "Receptors", "param": "ER Status", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal & ESR1 expression. Used in BSEE (Hormone_ER_Pathway, ER_x_HER2_Crosstalk) and Clinical Engine. Latent state in CBRE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Receptors", "param": "PR Status", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal & PGR expression. Used in BSEE (Hormone_ER_Pathway) and Clinical Engine (Hormone_Activity_Index, PR_x_HER2). Input to CBRE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Receptors", "param": "HER2 Status", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal & ERBB2 expression. Used in BSEE (HER2_Amplicons, ER_x_HER2_Crosstalk) and Clinical Engine. Fed to CBRE and AMSOE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Receptors", "param": "Ki-67", "status": "Derived", 
         "where": "Preprocessing, Feature Eng, Model",
         "how": "Derived directly via MKI67 transcript expression in BSEE Proliferation Signature & Proliferation_vs_Hormone. Clinical IHC Ki-67 % not parsed.", 
         "add": "Ingest clinical IHC Ki-67 percentage (if present in metadata) alongside MKI67 expression in Clinical Engine.", "priority": "Low"},

        # Pathology
        {"cat": "Pathology", "param": "Lymph Node Status", "status": "Derived", 
         "where": "Dataset, Feature Eng, Evaluation",
         "how": "Metastasis_Lymph Node is a primary target organ class. BSEE computes Lymph_Node_TME_Signature. Baseline clinical N-stage predictor missing.", 
         "add": "Parse LYMPH_NODES_EXAMINED_POSITIVE / N_STAGE from clinical metadata into Clinical Engine for Tumour_Burden_Index.", "priority": "High"},

        {"cat": "Pathology", "param": "Necrosis", "status": "Derived", 
         "where": "Preprocessing, Feature Eng",
         "how": "Derived biologically via cell death & DNA damage repair pathways (BSEE_DNA_Repair_Genomic). No explicit pathology necrosis score.", 
         "add": "Define dedicated Necrosis_Apoptosis_Signature (CASP3, FAS, BAX, VEGFA, CA9) or parse pathology report necrosis %.", "priority": "Medium"},

        {"cat": "Pathology", "param": "Tumor Purity", "status": "Derived", 
         "where": "Preprocessing, Feature Eng",
         "how": "Estimated in Clinical Engine via Immune_Score (immune_purity) as an inverse surrogate for tumor cellularity.", 
         "add": "Compute explicit ESTIMATE tumor purity scores from bulk RNA-seq or parse ABSOLUTE/ESTIMATE purity columns from cBioPortal.", "priority": "Medium"},

        {"cat": "Pathology", "param": "Stromal %", "status": "Derived", 
         "where": "Preprocessing, Feature Eng, Model",
         "how": "Derived biologically via BSEE_EMT_Invasion_Pathway (SNAI1, ZEB1, VIM, etc.) and mapped to CBRE EMT_Invasion state. Histopathological stroma % missing.", 
         "add": "Add an ESTIMATE Stromal Score gene signature (COL1A1, COL3A1, DCN) or parse histopathological stroma %.", "priority": "Low"},

        {"cat": "Pathology", "param": "Normal Tissue %", "status": "Derived", 
         "where": "Feature Engineering",
         "how": "Derived indirectly as residual proportion of non-tumorous/non-immune compartment (1 - (Purity + Immune)). No standalone feature.", 
         "add": "Apply cell-type deconvolution (CIBERSORT / xCell) on bulk expression data to compute normal epithelial/stromal fractions.", "priority": "Low"},

        # Genomics
        {"cat": "Genomics", "param": "Mutation Count", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal (Mutation_Count). Used for Genomic_Instability_Score (Mutations * FGA), Tumour_Burden_Index & interactions in AMSOE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Genomics", "param": "Fraction Genome Altered", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal. Used for Genomic_Instability_Score, Disease_Progression_Index (Age * FGA) & Immune_State_Ratio. Passed to AMSOE.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Genomics", "param": "PIK3CA", "status": "Derived", 
         "where": "Dataset, Knowledge Graph, Model",
         "how": "PIK3CA mRNA expression present in panel; PI3K pathway nodes in HBKG graph. Discrete somatic mutation status (mutant vs WT call) not parsed.", 
         "add": "Query discrete mutation status via cBioPortal API (mutation-data endpoint) and add binary PIK3CA_Mutated feature.", "priority": "High"},

        {"cat": "Genomics", "param": "TP53", "status": "✓ Fully Implemented", 
         "where": "Preprocessing, Feature Eng, Model",
         "how": "TP53 mRNA expression integrated into BSEE_DNA_Repair_Genomic (BRCA1, BRCA2, ATM, TP53) and primary hub node in HBKG graph.", 
         "add": "Ingest discrete mutation calls to create a combined TP53_Mutation_Status binary feature alongside expression.", "priority": "Medium"},

        {"cat": "Genomics", "param": "BRCA1/2", "status": "✓ Fully Implemented", 
         "where": "Preprocessing, Feature Eng, Model",
         "how": "BRCA1 & BRCA2 mRNA expression integrated into BSEE_DNA_Repair_Genomic signature and PPI nodes in HBKG. Mutation calls not separated.", 
         "add": "Ingest explicit germline/somatic mutation calls (BRCA1_Mutation, BRCA2_Mutation) from clinical sequencing data.", "priority": "Medium"},

        # Immune
        {"cat": "Immune", "param": "Lymphocyte Infiltration", "status": "✓ Fully Implemented", 
         "where": "Dataset, Preprocessing, Model",
         "how": "Ingested in cBioPortal (Immune_Score). Calculated in BSEE via BSEE_Immune_Cytolytic_Score (CD8A, PRF1, etc.). Mapped to CBRE Immune_Activity.", 
         "add": "N/A (Fully Implemented)", "priority": "N/A"},

        {"cat": "Immune", "param": "Inflammatory Infiltration", "status": "Derived", 
         "where": "Preprocessing, Feature Eng",
         "how": "Derived biologically via cytokine expression (IL6, STAT1, CD274) across BSEE Cytolytic & Lymph Node signatures. Standalone feature missing.", 
         "add": "Construct a standalone BSEE_Inflammatory_Signature using pro-inflammatory genes (IL1B, IL6, TNF, CXCL8, PTGS2).", "priority": "Medium"},

        # Treatment
        {"cat": "Treatment", "param": "Surgery", "status": "✗ Missing", 
         "where": "None",
         "how": "Not parsed or utilized anywhere in data ingestion, harmonizer, feature engineering, or model training.", 
         "add": "Extract surgical intervention fields (SURGERY_TYPE e.g. Mastectomy vs Lumpectomy) from cBioPortal/GEO and encode in Harmonizer.", "priority": "High"},

        {"cat": "Treatment", "param": "Chemotherapy", "status": "Derived", 
         "where": "Feature Engineering",
         "how": "Biological chemo-sensitivity derived via Proliferation & DNA Repair signatures. Recorded patient chemo treatment record (Yes/No) not parsed.", 
         "add": "Extract CHEMOTHERAPY (Yes/No) from cBioPortal clinical attributes and add Treatment_Chemo_Binary into Clinical Engine.", "priority": "High"},

        {"cat": "Treatment", "param": "Targeted Therapy", "status": "Derived", 
         "where": "Feature Engineering, Model",
         "how": "Targeted therapy eligibility (anti-HER2) derived biologically via HER2_Status & HER2_Amplicons. Recorded administration of targeted agents missing.", 
         "add": "Ingest TARGETED_THERAPY flag from clinical files and compute interaction term HER2_Status x Targeted_Therapy.", "priority": "Medium"},

        {"cat": "Treatment", "param": "Endocrine Therapy", "status": "Derived", 
         "where": "Feature Engineering, Model",
         "how": "Endocrine sensitivity derived biologically via Hormone_ER_Pathway (ESR1, PGR, FOXA1) & Hormone_Activity_Index. Administration record missing.", 
         "add": "Ingest HORMONE_THERAPY (Yes/No) from clinical attributes and add interaction term Hormone_Activity_Index x Endocrine_Therapy.", "priority": "High"},

        # Outcomes
        {"cat": "Outcomes", "param": "Disease-Free Survival", "status": "Derived", 
         "where": "Preprocessing, Feature Eng",
         "how": "Surrogate Disease_Progression_Index (Age * FGA) derived in Clinical Engine. Explicit DFS time/event columns stripped to prevent target leakage.", 
         "add": "Retain DFS_MONTHS and DFS_STATUS specifically for a post-prediction survival module (Cox PH / Kaplan-Meier) separate from organ site.", "priority": "Medium"},

        {"cat": "Outcomes", "param": "Overall Survival", "status": "Partial", 
         "where": "Dataset, Preprocessing",
         "how": "Extracted in raw cBioPortal & GEO metadata (os months since dxmet), but explicitly dropped under target_leakage_cols to prevent data leakage.", 
         "add": "Pass OS_MONTHS and OS_STATUS to evaluation pipeline for post-prediction survival stratification across predicted organ sites.", "priority": "Medium"}
    ]

    # --- PART 1: 4 COLUMNS (Category, Parameter, Status, Where & How It Is Used) ---
    p1_rows = []
    for item in raw_data:
        where_and_how = f"[{item['where']}] {item['how']}"
        p1_rows.append([item['cat'], item['param'], item['status'], where_and_how])

    p1_cols = ["Category", "Parameter", "Status", "Where & How It Is Used in Framework"]
    df_p1 = pd.DataFrame(p1_rows, columns=p1_cols)

    # --- PART 2: 4 COLUMNS (Category, Parameter, If Missing / How to Add, Priority) ---
    p2_rows = []
    for item in raw_data:
        p2_rows.append([item['cat'], item['param'], item['add'], item['priority']])

    p2_cols = ["Category", "Parameter", "If Missing / Partial, How Can It Be Added?", "Priority"]
    df_p2 = pd.DataFrame(p2_rows, columns=p2_cols)

    # Output paths
    paths = [
        ("/Users/yowansharma/Desktop/BreastCancer/paper_figures/clinical_audit_part1_status.png",
         "/Users/yowansharma/Desktop/BreastCancer/output/figures/clinical_audit_part1_status.png",
         df_p1, p1_cols,
         "Clinical Parameter Audit (Part 1: Implementation Status & Usage)",
         "Status and functional usage of 27 clinical parameters in the prediction framework",
         [0.12, 0.16, 0.16, 0.56]),

        ("/Users/yowansharma/Desktop/BreastCancer/paper_figures/clinical_audit_part2_gap_analysis.png",
         "/Users/yowansharma/Desktop/BreastCancer/output/figures/clinical_audit_part2_gap_analysis.png",
         df_p2, p2_cols,
         "Clinical Parameter Audit (Part 2: Gap Analysis & Integration Plan)",
         "Extension roadmap, addition strategy, and priority for missing/derived clinical parameters",
         [0.14, 0.18, 0.56, 0.12])
    ]

    status_styles = {
        "✓ Fully Implemented": {"bg": "#dcfce7", "fg": "#15803d"},
        "Derived": {"bg": "#e0f2fe", "fg": "#0369a1"},
        "Partial": {"bg": "#fef3c7", "fg": "#b45309"},
        "✗ Missing": {"bg": "#fee2e2", "fg": "#b91c1c"}
    }

    priority_styles = {
        "High": {"bg": "#ffedd5", "fg": "#c2410c"},
        "Medium": {"bg": "#fef9c3", "fg": "#a16207"},
        "Low": {"bg": "#f1f5f9", "fg": "#475569"},
        "N/A": {"bg": "#f8fafc", "fg": "#94a3b8"}
    }

    for path_paper, path_out, df_table, col_names, title, subtitle, col_widths in paths:
        fig, ax = plt.subplots(figsize=(18, 20), dpi=300)
        ax.axis('off')

        fig.text(0.5, 0.975, title, fontsize=18, fontweight='bold', ha='center', va='top', color='#0f172a', fontfamily='sans-serif')
        fig.text(0.5, 0.960, subtitle, fontsize=11, fontweight='normal', ha='center', va='top', color='#475569', fontfamily='sans-serif')

        table = ax.table(
            cellText=df_table.values,
            colLabels=df_table.columns,
            colWidths=col_widths,
            loc='center',
            cellLoc='left'
        )

        table.auto_set_font_size(False)
        table.set_fontsize(9.0)
        table.scale(1.0, 1.80)

        # Header Row
        for col_idx in range(len(col_names)):
            cell = table[(0, col_idx)]
            cell.set_facecolor('#1e293b')
            cell.get_text().set_color('#ffffff')
            cell.get_text().set_weight('bold')
            cell.get_text().set_fontsize(10.5)
            cell.get_text().set_ha('center')
            cell.set_height(0.032)

        current_cat = None
        row_bg_toggle = False

        for row_idx in range(len(df_table)):
            row_data = df_table.iloc[row_idx]
            cat = row_data["Category"]
            
            if cat != current_cat:
                current_cat = cat
                row_bg_toggle = not row_bg_toggle

            row_bg = "#ffffff" if row_bg_toggle else "#f8fafc"

            for col_idx in range(len(col_names)):
                cell = table[(row_idx + 1, col_idx)]
                cell.set_facecolor(row_bg)
                cell.set_edgecolor('#cbd5e1')
                cell.set_linewidth(0.5)

                col_header = col_names[col_idx]

                if col_header in ["Category", "Parameter", "Status", "Priority"]:
                    cell.get_text().set_ha('center')
                else:
                    cell.get_text().set_ha('left')

                if col_header == "Category":
                    cell.get_text().set_weight('bold')
                    cell.get_text().set_color('#1e293b')
                elif col_header == "Parameter":
                    cell.get_text().set_weight('bold')
                    cell.get_text().set_color('#0f172a')
                elif col_header == "Status":
                    val = row_data["Status"]
                    if val in status_styles:
                        st = status_styles[val]
                        cell.set_facecolor(st["bg"])
                        cell.get_text().set_color(st["fg"])
                        cell.get_text().set_weight('bold')
                elif col_header == "Priority":
                    val = row_data["Priority"]
                    if val in priority_styles:
                        pr = priority_styles[val]
                        cell.set_facecolor(pr["bg"])
                        cell.get_text().set_color(pr["fg"])
                        cell.get_text().set_weight('bold')

        plt.tight_layout()
        os.makedirs(os.path.dirname(path_paper), exist_ok=True)
        os.makedirs(os.path.dirname(path_out), exist_ok=True)
        plt.savefig(path_paper, dpi=300, bbox_inches='tight', pad_inches=0.4)
        plt.savefig(path_out, dpi=300, bbox_inches='tight', pad_inches=0.4)
        plt.close()
        print(f"✅ Generated 4-column split table PNG: {path_paper}")

if __name__ == "__main__":
    generate_split_audit_tables()
