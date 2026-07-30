import pytest
from src.data.geo_loader import GEODatasetLoader
from src.knowledge.clinical_integration import ClinicalKnowledgeIntegrationEngine

def test_clinical_biomarker_engineering():
    loader = GEODatasetLoader()
    ds = loader.load()
    
    engine = ClinicalKnowledgeIntegrationEngine()
    enriched_ds = engine.transform(ds)

    new_cols = [
        "Hormone_Activity_Index",
        "Genomic_Instability_Score",
        "Tumour_Burden_Index",
        "Disease_Progression_Index",
        "Immune_State_Ratio",
        "Metastatic_Aggressiveness_Index",
        "Interaction_ER_x_HER2"
    ]

    for col in new_cols:
        assert col in enriched_ds.features.columns
        assert not enriched_ds.features[col].isnull().any()
