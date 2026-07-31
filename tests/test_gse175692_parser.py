import pytest
from src.data.gse175692_parser import GSE175692SeriesMatrixParser

def test_gse175692_parser():
    parser = GSE175692SeriesMatrixParser()
    dataset = parser.parse()

    assert len(dataset) == 184
    assert dataset.dataset_name == "GEO GSE175692 (771 Genes)"
    assert dataset.expression is not None
    assert dataset.expression.shape[1] == 771
    assert dataset.target_organ is not None
    assert "organ" not in dataset.features.columns
    assert "Sex" in dataset.features.columns
    assert "pre-post menopausal" in dataset.features.columns
