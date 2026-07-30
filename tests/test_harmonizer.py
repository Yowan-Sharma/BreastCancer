import pytest
import pandas as pd
import numpy as np
from src.data.geo_loader import GEODatasetLoader
from src.data.harmonizer import DataHarmonisationEngine

def test_harmonisation_pipeline():
    loader = GEODatasetLoader()
    ds = loader.load()
    
    harmonizer = DataHarmonisationEngine()
    X_train, y_train, quality_report = harmonizer.fit_transform(ds)

    assert isinstance(X_train, np.ndarray)
    assert X_train.shape[0] == len(ds)
    assert not np.isnan(X_train).any()
    assert quality_report["total_samples"] == len(ds)
