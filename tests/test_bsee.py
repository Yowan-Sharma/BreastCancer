import pytest
from src.data.gse175692_parser import GSE175692SeriesMatrixParser
from src.knowledge.bsee import BiologicalSignatureExtractionEngine

def test_bsee_signature_extraction():
    parser = GSE175692SeriesMatrixParser()
    ds = parser.parse()

    bsee = BiologicalSignatureExtractionEngine()
    enriched_ds = bsee.transform(ds)

    bsee_cols = [c for c in enriched_ds.features.columns if c.startswith("BSEE_")]
    assert len(bsee_cols) >= 6
    for col in bsee_cols:
        assert not enriched_ds.features[col].isnull().any()
