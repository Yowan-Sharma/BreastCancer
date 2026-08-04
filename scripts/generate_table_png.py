import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np

def create_audit_table_png(output_path: str):
    # Table Data
    data = [
        # Demographics
        ["Demographics", "Age", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal & GSE175692. Used for Disease_Progression_Index (Age * FGA) & Interaction_Age_x_Burden. Scaled in Harmonizer and fed to AMSOE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Demographics", "Menopausal Status", "Partial", "Dataset, Preprocessing", 
         "Parsed from GEO metadata and one-hot encoded in Harmonizer. Not explicitly incorporated into downstream domain feature equations in Clinical Engine.", 
         "Create Post_Menopausal_Flag in Clinical Engine and interact with Hormone_Activity_Index for endocrine resistance.", "Medium"],
        
        # Tumor
        ["Tumor", "Tumor Size", "✗ Missing", "None", 
         "Not parsed, engineered, or used anywhere in data ingestion, feature matrices, or prediction pipeline.", 
         "Extract continuous tumor diameter (mm) or T-stage (T1–T4) from metadata and add to Tumour_Burden_Index.", "High"],
        ["Tumor", "Tumor Grade", "Derived", "Feature Engineering, Model", 
         "Molecular proliferation grade derived biologically in BSEE via Proliferation Signature (MKI67, AURKA, BIRC5, etc.). Histological grade text column not parsed.", 
         "Ingest explicit histological grade (GRADE/NEOPLASM_HISTOLOGIC_GRADE) and combine with Proliferation Signature.", "Medium"],
        ["Tumor", "TNM Stage", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal (Tumour_Stage) & parsed to numeric (1.0–4.0). Used for Tumour_Burden_Index & Interaction_Stage_x_Mutations. Fed to AMSOE.", 
         "N/A (Fully Implemented)", "N/A"],

        # Receptors
        ["Receptors", "ER Status", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal & ESR1 gene expression. Used in BSEE (Hormone_ER_Pathway, ER_x_HER2_Crosstalk) and Clinical Engine. Latent state in CBRE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Receptors", "PR Status", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal & PGR gene expression. Used in BSEE (Hormone_ER_Pathway) and Clinical Engine (Hormone_Activity_Index, PR_x_HER2). Input to CBRE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Receptors", "HER2 Status", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal & ERBB2 gene expression. Used in BSEE (HER2_Amplicons, ER_x_HER2_Crosstalk) and Clinical Engine. Fed to CBRE and AMSOE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Receptors", "Ki-67", "Derived", "Preprocessing, Feature Eng, Model", 
         "Derived directly via MKI67 transcript expression in BSEE Proliferation Signature & Proliferation_vs_Hormone. Clinical IHC Ki-67 % not parsed.", 
         "Ingest clinical IHC Ki-67 percentage (if present in metadata) alongside MKI67 expression in Clinical Engine.", "Low"],

        # Pathology
        ["Pathology", "Lymph Node Status", "Derived", "Dataset, Feature Eng, Evaluation", 
         "Metastasis_Lymph Node is a primary target organ class. BSEE computes Lymph_Node_TME_Signature. Baseline clinical N-stage predictor missing.", 
         "Parse LYMPH_NODES_EXAMINED_POSITIVE / N_STAGE from clinical metadata into Clinical Engine for Tumour_Burden_Index.", "High"],
        ["Pathology", "Necrosis", "Derived", "Preprocessing, Feature Eng", 
         "Derived biologically via cell death & DNA damage repair pathways (BSEE_DNA_Repair_Genomic). No explicit pathology necrosis score.", 
         "Define dedicated Necrosis_Apoptosis_Signature (CASP3, FAS, BAX, VEGFA, CA9) or parse pathology report necrosis %.", "Medium"],
        ["Pathology", "Tumor Purity", "Derived", "Preprocessing, Feature Eng", 
         "Estimated in Clinical Engine via Immune_Score (immune_purity) as an inverse surrogate for tumor cellularity.", 
         "Compute explicit ESTIMATE tumor purity scores from bulk RNA-seq or parse ABSOLUTE/ESTIMATE purity columns from cBioPortal.", "Medium"],
        ["Pathology", "Stromal %", "Derived", "Preprocessing, Feature Eng, Model", 
         "Derived biologically via BSEE_EMT_Invasion_Pathway (SNAI1, ZEB1, VIM, etc.) and mapped to CBRE EMT_Invasion state. Histopathological stroma % missing.", 
         "Add an ESTIMATE Stromal Score gene signature (COL1A1, COL3A1, DCN) or parse histopathological stroma %.", "Low"],
        ["Pathology", "Normal Tissue %", "Derived", "Feature Engineering", 
         "Derived indirectly as residual proportion of non-tumorous/non-immune compartment (1 - (Purity + Immune)). No standalone feature.", 
         "Apply cell-type deconvolution (CIBERSORT / xCell) on bulk expression data to compute normal epithelial/stromal fractions.", "Low"],

        # Genomics
        ["Genomics", "Mutation Count", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal (Mutation_Count). Used for Genomic_Instability_Score (Mutations * FGA), Tumour_Burden_Index & interactions in AMSOE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Genomics", "Fraction Genome Altered", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal. Used for Genomic_Instability_Score, Disease_Progression_Index (Age * FGA) & Immune_State_Ratio. Passed to AMSOE.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Genomics", "PIK3CA", "Derived", "Dataset, Knowledge Graph, Model", 
         "PIK3CA mRNA expression present in panel; PI3K pathway nodes in HBKG graph. Discrete somatic mutation status (mutant vs WT call) not parsed.", 
         "Query discrete mutation status via cBioPortal API (mutation-data endpoint) and add binary PIK3CA_Mutated feature.", "High"],
        ["Genomics", "TP53", "✓ Fully Implemented", "Preprocessing, Feature Eng, Model", 
         "TP53 mRNA expression integrated into BSEE_DNA_Repair_Genomic (BRCA1, BRCA2, ATM, TP53) and primary hub node in HBKG graph.", 
         "Ingest discrete mutation calls to create a combined TP53_Mutation_Status binary feature alongside expression.", "Medium"],
        ["Genomics", "BRCA1/2", "✓ Fully Implemented", "Preprocessing, Feature Eng, Model", 
         "BRCA1 & BRCA2 mRNA expression integrated into BSEE_DNA_Repair_Genomic signature and PPI nodes in HBKG. Mutation calls not separated.", 
         "Ingest explicit germline/somatic mutation calls (BRCA1_Mutation, BRCA2_Mutation) from clinical sequencing data.", "Medium"],

        # Immune
        ["Immune", "Lymphocyte Infiltration", "✓ Fully Implemented", "Dataset, Preprocessing, Model", 
         "Ingested in cBioPortal (Immune_Score). Calculated in BSEE via BSEE_Immune_Cytolytic_Score (CD8A, PRF1, IFNG, etc.). Mapped to CBRE Immune_Activity.", 
         "N/A (Fully Implemented)", "N/A"],
        ["Immune", "Inflammatory Infiltration", "Derived", "Preprocessing, Feature Eng", 
         "Derived biologically via cytokine expression (IL6, STAT1, CD274) across BSEE Cytolytic & Lymph Node signatures. Standalone feature missing.", 
         "Construct a standalone BSEE_Inflammatory_Signature using pro-inflammatory genes (IL1B, IL6, TNF, CXCL8, PTGS2).", "Medium"],

        # Treatment
        ["Treatment", "Surgery", "✗ Missing", "None", 
         "Not parsed or utilized anywhere in data ingestion, harmonizer, feature engineering, or model training.", 
         "Extract surgical intervention fields (SURGERY_TYPE e.g. Mastectomy vs Lumpectomy) from cBioPortal/GEO and encode in Harmonizer.", "High"],
        ["Treatment", "Chemotherapy", "Derived", "Feature Engineering", 
         "Biological chemo-sensitivity derived via Proliferation & DNA Repair signatures. Recorded patient chemo treatment record (Yes/No) not parsed.", 
         "Extract CHEMOTHERAPY (Yes/No) from cBioPortal clinical attributes and add Treatment_Chemo_Binary into Clinical Engine.", "High"],
        ["Treatment", "Targeted Therapy", "Derived", "Feature Engineering, Model", 
         "Targeted therapy eligibility (anti-HER2) derived biologically via HER2_Status & HER2_Amplicons. Recorded administration of targeted agents missing.", 
         "Ingest TARGETED_THERAPY flag from clinical files and compute interaction term HER2_Status x Targeted_Therapy.", "Medium"],
        ["Treatment", "Endocrine Therapy", "Derived", "Feature Engineering, Model", 
         "Endocrine sensitivity derived biologically via Hormone_ER_Pathway (ESR1, PGR, FOXA1) & Hormone_Activity_Index. Administration record missing.", 
         "Ingest HORMONE_THERAPY (Yes/No) from clinical attributes and add interaction term Hormone_Activity_Index x Endocrine_Therapy.", "High"],

        # Outcomes
        ["Outcomes", "Disease-Free Survival", "Derived", "Preprocessing, Feature Eng", 
         "Surrogate Disease_Progression_Index (Age * FGA) derived in Clinical Engine. Explicit DFS time/event columns stripped to prevent target leakage.", 
         "Retain DFS_MONTHS and DFS_STATUS specifically for a post-prediction survival module (Cox PH / Kaplan-Meier) separate from organ site.", "Medium"],
        ["Outcomes", "Overall Survival", "Partial", "Dataset, Preprocessing", 
         "Extracted in raw cBioPortal & GEO metadata (os months since dxmet), but explicitly dropped under target_leakage_cols to prevent data leakage.", 
         "Pass OS_MONTHS and OS_STATUS to evaluation pipeline for post-prediction survival stratification across predicted organ sites.", "Medium"]
    ]

    columns = [
        "Category", "Parameter", "Status", "Where Used", 
        "How It Is Used", "If Missing, How Can It Be Added?", "Priority"
    ]

    df = pd.DataFrame(data, columns=columns)

    # Set up matplotlib figure
    fig, ax = plt.subplots(figsize=(26, 22), dpi=300)
    ax.axis('off')

    # Title block
    title_text = "Clinical Parameter Audit Matrix — Breast Cancer Metastasis Prediction Framework"
    subtitle_text = "Comprehensive evaluation of 27 clinical parameters across Datasets, Preprocessing, Feature Engineering, Models, and Evaluation"
    
    fig.text(0.5, 0.975, title_text, fontsize=22, fontweight='bold', ha='center', va='top', color='#0f172a', fontfamily='sans-serif')
    fig.text(0.5, 0.960, subtitle_text, fontsize=13, fontweight='normal', ha='center', va='top', color='#475569', fontfamily='sans-serif')

    # Column widths (relative)
    col_widths = [0.09, 0.11, 0.12, 0.14, 0.26, 0.22, 0.06]
    
    # Render table using matplotlib.table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        colWidths=col_widths,
        loc='center',
        cellLoc='left'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.85)

    # Color definitions
    header_bg = '#1e293b'
    header_fg = '#ffffff'
    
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

    # Format Header Row
    for col_idx, col_name in enumerate(columns):
        cell = table[(0, col_idx)]
        cell.set_facecolor(header_bg)
        cell.get_text().set_color(header_fg)
        cell.get_text().set_weight('bold')
        cell.get_text().set_fontsize(10)
        cell.get_text().set_ha('center')
        cell.set_height(0.035)

    # Format Data Rows
    current_category = None
    row_bg_toggle = False

    for row_idx in range(len(df)):
        row_data = df.iloc[row_idx]
        cat = row_data["Category"]
        status = row_data["Status"]
        priority = row_data["Priority"]

        # Alternating background by Category group
        if cat != current_category:
            current_category = cat
            row_bg_toggle = not row_bg_toggle

        row_bg = "#ffffff" if row_bg_toggle else "#f8fafc"

        for col_idx in range(len(columns)):
            cell = table[(row_idx + 1, col_idx)]
            cell.set_facecolor(row_bg)
            cell.set_edgecolor('#cbd5e1')
            cell.set_linewidth(0.5)

            # Horizontal alignment
            if col_idx in [0, 1, 2, 3, 6]:
                cell.get_text().set_ha('center')
            else:
                cell.get_text().set_ha('left')

            # Column specific formatting
            if col_idx == 0:  # Category
                cell.get_text().set_weight('bold')
                cell.get_text().set_color('#1e293b')
            elif col_idx == 1:  # Parameter
                cell.get_text().set_weight('bold')
                cell.get_text().set_color('#0f172a')
            elif col_idx == 2:  # Status
                if status in status_styles:
                    st = status_styles[status]
                    cell.set_facecolor(st["bg"])
                    cell.get_text().set_color(st["fg"])
                    cell.get_text().set_weight('bold')
            elif col_idx == 6:  # Priority
                if priority in priority_styles:
                    pr = priority_styles[priority]
                    cell.set_facecolor(pr["bg"])
                    cell.get_text().set_color(pr["fg"])
                    cell.get_text().set_weight('bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.4)
    plt.close()
    print(f"✅ Saved clinical audit table PNG to: {output_path}")

if __name__ == "__main__":
    output_png = "/Users/yowansharma/Desktop/BreastCancer/paper_figures/clinical_parameters_audit_table.png"
    create_audit_table_png(output_png)
    
    # Also save copy to output/figures
    output_png_2 = "/Users/yowansharma/Desktop/BreastCancer/output/figures/clinical_parameters_audit_table.png"
    create_audit_table_png(output_png_2)
