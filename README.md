# AutoPart-Vision: Fine-Grained Multi-Task Vehicle Attribute Recognition for Visual Spare-Part Compatibility Lookup

Inspired by the two-stage **EfficientNet-B2** transfer learning architecture of *Volkswagen Model Identifier*, **AutoPart-Vision** turns a single vehicle photo into a structured spare-parts compatibility query.

## System Pipeline
1. **Stage 1 — Vehicle Localization & OOD Gate (`src/detector.py`)**:
   - YOLOv8 detects and crops the vehicle body from cluttered garage/street photos (with graceful full-frame fallback).
   - Energy-based OOD check ($E(x) = -T \log \sum_i \exp(z_i / T)$) flags non-vehicle or unsupported-make uploads.
2. **Stage 2 — Shared EfficientNet-B2 & 5-Head Multi-Task Learning (`src/model.py`, `src/train.py`)**:
   - `260×260×3` input with `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(10)`, `ColorJitter`, and `RandomErasing(0.25)`.
   - Two-stage transfer learning (`AdamW` + `CosineAnnealingLR` + `CrossEntropyLoss(label_smoothing=0.05)`) with Kendall et al. homoscedastic **uncertainty-weighted multi-task loss**:
     - **Model Family** (10 VW models)
     - **Generation / Facelift Era** (Mk5, Mk6, Mk7, Mk7.5 Facelift, Mk8)
     - **Body Type** (Hatchback, Sedan, Variant/Wagon, SUV, Pickup)
     - **Exterior Paint Color** (White, Black, Silver, Grey, Blue, Red)
     - **Camera Viewpoint** (Auxiliary head + rear-facelift ambiguity warning)
3. **Stage 3 — Explainability & Compatibility Engine (`src/gradcam.py`, `src/database.py`)**:
   - Pure-PyTorch **Grad-CAM++** on `model.features[-1]` for any selected attribute head.
   - Relational **SQLite** catalog (`data/autopart_catalog.db`) mapping predicted attributes to compatible OEM/aftermarket SKUs and evaluating **Part Lookup Precision@K**.

## Project Structure
- `app.py` — Streamlit web interface (`streamlit run app.py`)
- `autopart_vision.ipynb` — Full training, MTL inductive bias ablation, Grad-CAM++, and ONNX benchmark notebook
- `src/taxonomy.py` — Label spaces, VW compatibility rules, and viewpoint ambiguity checks
- `src/database.py` — SQLite OEM/aftermarket parts catalog and Precision@K evaluator
- `src/detector.py` — Stage 1 YOLOv8 vehicle localizer & OOD energy gate
- `src/model.py` — `AutoPartMultiTaskNet` (EfficientNet-B2) & `UncertaintyWeightedMTLLoss`
- `src/dataset.py` — `MultiTaskVehicleDataset` + synthetic demo dataset generator
- `src/train.py` — Two-stage transfer learning CLI
- `src/gradcam.py` — Pure-PyTorch Grad-CAM++ overlay engine
- `src/export_onnx.py` — ONNX / FP16 export & latency benchmarking

## Quickstart
```bash
# 1. Train (quick smoke test on synthetic demo data, or pass --csv your_dataset.csv)
python -m src.train --quick --no-pretrained

# 2. Export & Benchmark (PyTorch FP32/FP16 & ONNX Runtime)
python -m src.export_onnx

# 3. Launch Streamlit Demo
streamlit run app.py
```
