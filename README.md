# RSNA Pneumonia X-ray - Decision Support Prototype

This repository delivers a **frozen, reproducible decision-support pipeline** for pneumonia assessment on chest X‑rays.
It is explicitly **not diagnostic** and must be used only to support clinician judgment.

## Why This Matters (Plain‑English)

Chest X‑ray interpretation is high‑stakes and time‑pressured. Human performance varies with case complexity,
fatigue, workload, and subtle presentation. A decision‑support tool can help **surface risk signals**
and provide consistent, reproducible outputs that clinicians can integrate with history, exam, and labs.

This project is designed to **augment** clinical expertise. It **does not diagnose**, and it **must not** be used
as an autonomous system. Think of it as a structured second‑opinion that outputs a probability and
supporting artifacts (Grad‑CAM + confounder checks).

Medical disclaimer: **Decision support only. Not diagnostic.** Model probabilities are **not calibrated** (ECE ~0.25 on val/test).
Do not use for autonomous triage or clinical diagnosis.

## Model Metrics (Frozen Artifacts, Explained)

Metrics are loaded from the frozen artifact:
`notebooks/outputs/metrics_efficientnet_b0_val_test.json`.

**How to read these metrics (for non‑experts):**
- **AUC**: overall ranking quality of the model (higher is better).
- **Sensitivity**: how often true pneumonia cases are flagged.
- **Specificity**: how often non‑pneumonia cases are correctly not flagged.
- **Frozen threshold**: fixed cut‑off chosen during validation. We do **not** tune it on test.

Validation (val):
- AUC: 0.8855
- Sensitivity @ specificity 0.90: 0.6541
- Frozen operating point threshold: 0.8489854335784912
- Specificity at operating point: 0.90035

Test:
- AUC: 0.8822
- Sensitivity @ frozen threshold: 0.6619
- Specificity @ frozen threshold: 0.8804
- Confusion matrix @ frozen threshold: TN=2730, FP=371, FN=305, TP=597

## Project Structure

- `src/`: model, data pipeline, inference, and reporting
- `notebooks/`: exploratory and training notebooks (frozen artifacts)
- `data/`: dataset index/splits/preprocessing summary (ignored in git)
- `outputs/`: inference outputs (ignored in git)
- `demo/`: Streamlit demo app

## End‑to‑End Workflow (Step by Step, Why Each Step Exists)

1. **Freeze preprocessing**  
   **Why:** Prevents train/test drift and makes results reproducible.  
   The preprocessing rules are locked to avoid train/test drift:
   - DICOM → float32 with `RescaleSlope/RescaleIntercept`
   - Percentile windowing (1st–99th)
   - Per‑image scaling to `[0,1]`
   - Resize to `512x512` (aspect ratio preserved)
   - Grayscale → 3 channels

   **Augmentations note:**  
   - **Training only:**  
     - Shift/Scale/Rotate: `shift_limit=0.02`, `scale_limit=0.05`, `rotate_limit=7`, `p=0.5`  
     - Brightness/Contrast: `brightness_limit=0.05`, `contrast_limit=0.05`, `p=0.3`  
   - **Evaluation/Inference:** **no augmentations** (only `ToTensorV2()`).

2. **Train a baseline**  
   **Why:** Establishes a reference point and validates data loading, labels, and metrics.  
   A simple baseline is trained to establish a reference point and validate the pipeline.

3. **Train the final model**  
   **Why:** Produces the final frozen model used for all inference and demos.  
   EfficientNet‑B0 is trained with frozen preprocessing and saved as the final checkpoint.

4. **Freeze clinical threshold**  
   **Why:** Prevents optimistic bias and enforces a stable clinical operating point.  
   The operating point is chosen on validation and **never tuned on test**.

5. **Analyze errors and confounders**  
   **Why:** Identifies common failure modes and shortcut learning.  
   Qualitative review with Grad‑CAM and heuristic probes (border/corner).

6. **Run inference**  
   **Why:** Provides a reproducible, auditable decision‑support output.  
   The CLI or demo applies frozen preprocessing and returns probability + decision support fields.

7. **Generate reports**  
   **Why:** Produces clinician‑friendly artifacts suitable for review and documentation.  
   Clinician‑friendly PDF reports can be generated (with optional LLM narrative).

## How To Run Inference (CLI)

Single file:

```bash
python -m src.infer --input <dicom.dcm> --out outputs/demo
```

Directory (recursive):

```bash
python -m src.infer --input <dicom_dir> --out outputs/demo
```

Key options:
- `--ckpt`: checkpoint path (default: `notebooks/outputs/models/efficientnet_b0_best.pt`)
- `--threshold`: frozen clinical threshold (default: `0.8489854335784912`)
- `--device`: `auto|cpu|mps|cuda`
- `--gradcam`: save Grad-CAM overlays if supported
- `--report-pdf`: save a clinician-friendly PDF report (decision support only)
- `--report-org`: organization name for the PDF report
- `--index_csv`: optional `data/processed/index.csv` for patientId mapping

Outputs:
- Single file: `outputs/demo/prediction.json` (plus `outputs/demo/json/<stem>.json`)
- Directory: `outputs/demo/predictions.csv` and `outputs/demo/json/*.json`

## How To Run Demo (Streamlit)

Local-only demo for interactive testing:

```bash
streamlit run demo/streamlit_app.py
```

If Streamlit is not installed, add it to your environment first:

```bash
pip install streamlit
```

The demo does not save PHI by default. A checkbox allows saving metadata JSON only (no images).

## PDF Reports

- CLI: add `--report-pdf` to save a clinician-friendly PDF (decision support only).
- Demo: use the “Generate PDF report” button. The report includes a second page with the original image and Grad-CAM (if available).

## Notebook Walkthrough (1 by 1, What Each Does + Why)

These notebooks define the frozen artifacts and evaluation policy. **Do not change** preprocessing or thresholds after training.

1. `01_preprocessing.ipynb`  
   Purpose: make preprocessing reproducible and frozen.  
   Why: ensures all downstream training/evaluation uses the same image normalization.  
   What it does:
   - Loads raw RSNA DICOMs.
   - Applies windowing and normalization rules.
   - Writes `preprocessing_summary.json` (authoritative settings).
   Outputs:
   - `data/processed/preprocessing_summary.json`
   - `data/processed/index.csv`
   Key decisions:
   - Percentile windowing (1–99%) to reduce outlier intensity spikes.
   - Per‑image normalization to `[0,1]` to stabilize model input scale.
   - Resize to `512x512` with aspect ratio preserved to standardize input while keeping anatomy.
   Conclusions:
   - Preprocessing is frozen and must not change after this point.
   Inputs:
   - Raw DICOMs (`data/raw/rsna/...`)
   - Label CSVs from RSNA dataset
   Parameters:
   - Percentile windowing: 1–99
   - Target size: 512×512
   - Output scaling: [0,1]

2. `02_train_baseline.ipynb`  
   Purpose: baseline training to compare against the final model.  
   Why: validates the pipeline and gives a minimum expected performance.  
   What it does:
   - Builds loaders from frozen preprocessing artifacts.
   - Trains a baseline ResNet model.
   - Logs metrics and checkpoints.
   Outputs:
   - baseline checkpoint(s)
   - baseline metrics
   Key decisions:
   - Keep augmentations minimal to preserve anatomy.
   - Use baseline to sanity‑check label joins and preprocessing.
   Conclusions:
   - Baseline establishes a lower bound; final model must exceed it.
   Inputs:
   - `data/processed/index.csv`
   - `data/splits/*.csv`
   Parameters:
   - Minimal augmentation
   - Baseline architecture: ResNet

3. `03_train_final.ipynb`  
   Purpose: train the **final EfficientNet‑B0** model.  
   Why: produces the frozen model and frozen operating point.  
   What it does:
   - Loads frozen preprocessing and split files.
   - Trains EfficientNet‑B0.
   - Saves the best checkpoint.
   - Computes validation and test metrics.
   Outputs:
   - `notebooks/outputs/models/efficientnet_b0_best.pt`
   - `notebooks/outputs/metrics_efficientnet_b0_val_test.json`
   Key decisions:
   - Use validation for the operating point selection; do not tune on test.
   - Save the best AUC checkpoint only.
   Conclusions:
   - Model + threshold are frozen and become the only artifacts used in inference.
   Inputs:
   - `data/processed/preprocessing_summary.json`
   - `data/processed/index.csv`
   - `data/splits/*.csv`
   Parameters:
   - Architecture: EfficientNet‑B0
   - Threshold: chosen at 0.90 specificity on validation

4. `04_gradcam_gallery.ipynb`  
   Purpose: generate Grad‑CAM visualizations to inspect model attention and potential shortcuts.  
   Why: supports interpretability and highlights confounders.  
   What it does:
   - Loads the final checkpoint.
   - Generates Grad‑CAM overlays for selected cases.
   Outputs:
   - `notebooks/outputs/gradcam_selected_cases.json`
   - (optional) saved figures/overlays
   Key decisions:
   - Use Grad‑CAM only for qualitative review (not a decision rule).
   Conclusions:
   - Some attention patterns suggest potential shortcut risks.
   Inputs:
   - Final checkpoint
   Parameters:
   - Grad‑CAM target layer: last feature block

5. `05_error_buckets.ipynb`  
   Purpose: error analysis and confounder probes.  
   Why: identifies high‑risk failure patterns and supports QA review.  
   What it does:
   - Reconstructs FP/FN buckets at frozen threshold.
   - Computes border/corner heuristics.
   - Flags suspicious cases for review.
   Outputs:
   - `notebooks/outputs/error_buckets_val_predictions.csv`
   - `notebooks/outputs/error_buckets_test_predictions.csv`
   - `notebooks/outputs/error_bucket_confounder_flags_val.csv`
   Key decisions:
   - Use simple heuristic probes (border/corner) as non‑causal checks.
   Conclusions:
   - Confounder signals exist in a minority of high‑confidence errors; requires caution.
   Inputs:
   - Frozen predictions on val/test
   Parameters:
   - Border fraction: 6%
   - Corner fraction: 10%

## Configs (Baseline + Final)

- `configs/baseline.yaml`: baseline ResNet settings used as a sanity check.
- `configs/efficientnet.yaml`: final EfficientNet‑B0 training settings and frozen threshold.

## Lessons Learned (Clinician‑Facing)

- **Frozen preprocessing is essential**: even small changes can invalidate metrics.
- **Operating point matters**: the threshold is a clinical choice; do not re‑tune on test.
- **Grad‑CAM helps review, not decisions**: use it to investigate, not to diagnose.
- **Confounders exist**: border/corner artifacts can drive false positives in a minority of cases.

## Key Risks & Mitigations

- **Risk:** Over‑reliance on a single probability.  
  **Mitigation:** Use outputs only as decision support; always correlate with clinical context.
- **Risk:** Domain shift (new scanners, protocols, populations).  
  **Mitigation:** Treat as non‑diagnostic; monitor performance before any clinical use.
- **Risk:** Confounder‑driven false positives (tubes/lines, portable AP).  
  **Mitigation:** Review Grad‑CAM and heuristics; manual clinician review required.
- **Risk:** Calibration error (probability ≠ true risk).  
  **Mitigation:** Do not interpret as absolute risk; follow frozen threshold guidance.

## Limitations & Non‑Clinical Use

- Not validated for triage or autonomous decisions.
- Not a substitute for radiologist interpretation.
- Performance metrics are dataset‑specific and may not generalize.

## Environment Setup (Step‑by‑Step)

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Install dev tools:
   ```bash
   pip install -e .[dev]
   ```

## Tests

```bash
pytest -q
```

## Notes

- Preprocessing is frozen to Notebook 01 artifacts.
- No retraining or threshold tuning is performed.
