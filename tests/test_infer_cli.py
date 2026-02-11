from pathlib import Path

from src import infer


class DummyPredictor:
    def __init__(self, ckpt_path=None, device="auto", index_csv=None) -> None:
        self.ckpt_path = Path("dummy.pt")

    def predict_file(self, path, threshold=0.5):
        return {
            "patientId": "dummy",
            "path": str(path),
            "prob": 0.123,
            "pred_frozen": 0,
            "threshold": float(threshold),
            "model_ckpt": "dummy.pt",
            "warnings": ["Decision support only."],
        }

    def preprocess_file(self, path):
        return None

    def gradcam_overlay(self, x):
        raise RuntimeError("Grad-CAM disabled")


def test_cli_dry_run(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(infer, "Predictor", DummyPredictor)

    input_path = tmp_path / "fake.dcm"
    input_path.write_text("fake")
    out_dir = tmp_path / "out"

    rc = infer.main(
        [
            "--input",
            str(input_path),
            "--out",
            str(out_dir),
            "--no-save_csv",
        ]
    )

    assert rc == 0
    assert (out_dir / "prediction.json").exists()
