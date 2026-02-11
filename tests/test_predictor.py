from pathlib import Path

import pytest

from src.pipeline.predictor import Predictor


@pytest.fixture(scope="session")
def predictor() -> Predictor:
    return Predictor(device="cpu")


def test_model_loads_checkpoint(predictor: Predictor) -> None:
    assert predictor.model is not None


def test_predictor_prob_range(predictor: Predictor) -> None:
    sample = Path("data/raw/rsna/stage_2_test_images/0066ba32-08b6-4ac9-8d5a-abec69825d53.dcm")
    if not sample.exists():
        pytest.skip("Sample DICOM not available")
    x = predictor.preprocess_file(sample)
    prob = predictor.predict_tensor(x)
    assert 0.0 <= prob <= 1.0
