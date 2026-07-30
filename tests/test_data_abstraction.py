import pytest
import pandas as pd
import numpy as np
from src.data.base_dataset import UnifiedPatientDataset
from src.data.geo_loader import GEODatasetLoader
from src.data.cbioportal_loader import CBioPortalDatasetLoader
from src.data.local_loader import LocalDatasetLoader

def test_unified_dataset_creation():
    features = pd.DataFrame({"Age": [50, 60], "Mutation_Count": [2, 5]})
    target = pd.Series(["Bone", "Liver"])
    ds = UnifiedPatientDataset(
        dataset_name="TestDS",
        patient_ids=["P1", "P2"],
        features=features,
        target_organ=target
    )
    assert len(ds) == 2
    assert ds.get_summary()["n_samples"] == 2
    assert ds.get_summary()["n_features"] == 2

def test_geo_loader():
    loader = GEODatasetLoader()
    ds = loader.load(force_download=False)
    assert len(ds) == 184
    assert ds.dataset_name == "GEO GSE175692"

def test_cbioportal_loader():
    loader = CBioPortalDatasetLoader()
    ds = loader.load(dataset_key="metabric", force_download=False)
    assert len(ds) > 0
    assert "METABRIC" in ds.dataset_name

def test_local_loader():
    loader = LocalDatasetLoader()
    ds = loader.load()
    assert len(ds) == 155
    assert ds.dataset_name == "AURORA 2023 Clinical Data"
