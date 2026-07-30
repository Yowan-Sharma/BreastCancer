import os
import yaml
import numpy as np
from src.data.cbioportal_loader import CBioPortalDatasetLoader
from src.knowledge.clinical_integration import ClinicalKnowledgeIntegrationEngine
from src.data.harmonizer import DataHarmonisationEngine
from src.models.cbre import CancerBiologyRepresentationEngine

def run_cbre_pretraining(harmonizer: DataHarmonisationEngine, config_path: str = "./config/config.yaml") -> CancerBiologyRepresentationEngine:
    print("==================================================")
    print("Phase 1: Pre-training CBRE on TCGA-BRCA Data")
    print("==================================================")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # 1. Load TCGA-BRCA dataset
    loader = CBioPortalDatasetLoader()
    raw_dataset = loader.load(dataset_key="tcga_brca")
    print(f"Loaded TCGA-BRCA: {len(raw_dataset)} samples")

    # 2. Knowledge integration
    knowledge_engine = ClinicalKnowledgeIntegrationEngine()
    enriched_dataset = knowledge_engine.transform(raw_dataset)

    # 3. Data harmonisation using pre-fitted harmonizer schema
    X_tcga, _ = harmonizer.transform(enriched_dataset)
    print(f"Harmonized feature matrix shape: {X_tcga.shape}")

    # 4. Pre-train CBRE Autoencoder
    cbre = CancerBiologyRepresentationEngine(
        latent_dim=config["cbre"]["latent_dim"],
        epochs=config["cbre"]["epochs"],
        batch_size=config["cbre"]["batch_size"]
    )
    history = cbre.pretrain(X_tcga)
    print(f"CBRE Pre-training complete. Loss: {history['initial_loss']:.4f} -> {history['final_loss']:.4f}")

    return cbre
