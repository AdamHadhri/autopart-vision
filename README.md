# AutoPart-Vision: Fine-Grained Multi-Task Vehicle Attribute Recognition for Visual Spare-Part Compatibility Lookup

Inspired by the two-stage **EfficientNet-B2** transfer learning architecture of *Volkswagen Model Identifier*, **AutoPart-Vision** turns a single smartphone photo of a Volkswagen vehicle into a structured spare-parts compatibility query—eliminating manual 17-character VIN decoding and generation-fitment guesswork.

---

## System Architecture

```mermaid
flowchart LR
    A["Smartphone Photo"] --> B["Stage 1: YOLOv8n Crop + Energy OOD Gate"]
    B --> C["Stage 2: EfficientNet-B2 Shared Backbone (1408-dim)"]
    C --> D1["Head 1: Model Family (10)"]
    C --> D2["Head 2: Generation (40)"]
    C --> D3["Head 3: Body Type (5)"]
    C --> D4["Head 4: Paint Color (6)"]
    C --> D5["Head 5: Viewpoint Aux (5)"]
    D1 & D2 & D3 & D4 --> E["Stage 3: SQLite OEM Catalog (1,140 SKUs)"]
    C --> F["Stage 3: Grad-CAM++ / ONNX CAM"]
```

1. **Stage 1 — Vehicle Localization & OOD Gate** (`src/detector.py`):
   - **YOLOv8n** localizes and crops the vehicle body (`5%` padding margin), dedicating all `260×260` pixels to headlights, grilles, and body silhouettes.
   - Energy-based OOD check ($E(x) = -T \log \sum_i \exp(z_i / T)$) flags non-vehicle or unsupported-make uploads.
2. **Stage 2 — Shared EfficientNet-B2 & 5-Head Multi-Task Learning** (`src/model.py`, `src/train.py`):
   - `260×260×3` input with `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(10)`, `ColorJitter(0.1)`, and `RandomErasing(0.25)`.
   - Two-stage transfer learning (`AdamW` + `CosineAnnealingLR` + `CrossEntropyLoss(label_smoothing=0.05, ignore_index=-100)`) with Kendall et al. **uncertainty-weighted multi-task loss**.
3. **Stage 3 — Explainability & Compatibility Engine** (`src/gradcam.py`, `src/database.py`):
   - **Grad-CAM++** (PyTorch) and pure-NumPy **CAM** (ONNX Runtime) on `features[-1]` confirm focus on headlights, grilles, and bumper contours.
   - Relational **SQLite** catalog (`data/autopart_catalog.db`, **1,140 VW SKUs**) filters compatible parts with `ANY` wildcards on `body_type` and `color` for mechanical/maintenance items.

---

## Real Multi-Generation Dataset (`1,679` Photos)

Manually curated and MD5-deduplicated `.jpg` dataset across **10 VW models** and **40 exact generation eras** (`>= 40` images per generation, `70 / 15 / 15` stratified split: `1,175` train / `252` val / `252` test). Exterior paint colors are extracted via **3-cluster K-Means in HSV** on the lower-middle body-panel band (`[58:96, 26:102]`).

![Sample VW Dataset](docs/images/dataset_samples.png)

---

## Training Curves, Ablation & Results

### Two-Stage Learning Progression (Epochs 1–23)
Stage 1 (`8` epochs, frozen backbone, `1.19%` trainable params) followed by Stage 2 (`15` epochs, `100%` unfrozen, `7,793,988` params) on an **NVIDIA GeForce RTX 3050 Laptop GPU**:

![Training Loss and Validation Accuracy Curves](docs/images/loss_acc_curves.png)

### Test-Set Results (`n = 252`) & MTL Ablation

| Setup | Model Family Acc (F1) | Generation 40-cls Acc (F1) | Body Type Acc (F1) | Paint Color Acc | Part Lookup Precision@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **2-Head Baseline** *(Model + Gen)* | **78.97%** (`0.80`) | **72.62%** (`0.72`) | — | — | — |
| **5-Head MTL** *(Full Catalog Heads)* | 74.60% (`0.76`) | 68.65% (`0.67`) | **96.21%** (`0.97`) | 53.17% | **52.06%** |

### Model Family Confusion Matrix

![Model Family Confusion Matrix](docs/images/confusion_matrix.png)

### Visual Explainability (Grad-CAM++)

![Grad-CAM++ Visualization on VW Golf Mk8](docs/images/gradcam_golf.png)

---

## Edge & Mobile Latency Benchmark (`260×260`)

| Runtime | Precision | Single-Image Latency |
| :--- | :---: | :---: |
| PyTorch (CUDA) | FP16 | **13.12 ms** |
| PyTorch (CUDA) | FP32 | **15.20 ms** |
| **ONNX Runtime (CPU)** | FP32 | **16.62 ms** (`29.71 MB` model) |
| PyTorch (CPU) | FP32 | 61.97 ms |

---

## Project Structure

- `app.py` — Streamlit web interface
- `api.py` — Full PyTorch + YOLOv8 + Grad-CAM++ FastAPI backend
- `api_onnx.py` — Lightweight ONNX Runtime + NumPy CAM FastAPI backend (for 512 MB free cloud tiers)
- `frontend/` — React + Vite web UI
- `autopart_vision.ipynb` — Full training, ablation, confusion matrix, Grad-CAM++, and ONNX benchmark notebook
- `src/` — Core modules (`taxonomy.py`, `database.py`, `detector.py`, `model.py`, `dataset.py`, `prepare_real_dataset.py`, `train.py`, `gradcam.py`, `export_onnx.py`)

---

## Quickstart

### 1. Train & Export ONNX
```bash
# Prepare real dataset manifest + HSV color estimation
python -m src.prepare_real_dataset --estimate-color

# Train 5-Head EfficientNet-B2 MTL
python -m src.train --csv data/real_cars/dataset.csv

# Export ONNX + head weights for lightweight deployment
python -m src.export_onnx
```

### 2. Run Locally (React + FastAPI)
```bash
# Terminal 1: FastAPI backend (or use api_onnx:app for lightweight CPU mode)
uvicorn api:app --reload --port 8000

# Terminal 2: React frontend
cd frontend && npm install && npm run dev
```
Or launch the Streamlit demo:
```bash
streamlit run app.py
```

### 3. Free Cloud Deployment (Render + Vercel)
- **Backend (Render Free)**: Build `pip install -r requirements-render.txt`, Start `uvicorn api_onnx:app --host 0.0.0.0 --port $PORT`.
- **Frontend (Vercel Free)**: Set Root Directory to `frontend`, Build `npm run build`, Output `dist`, and update `frontend/vercel.json` with your Render service URL.
