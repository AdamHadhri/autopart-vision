"""FastAPI backend for AutoPart-Vision React frontend."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.database import init_and_seed_database, query_compatible_parts
from src.dataset import get_eval_transforms
from src.detector import VehicleDetector, evaluate_ood_status
from src.gradcam import GradCAMPlusPlus, overlay_heatmap
from src.model import AutoPartMultiTaskNet, compute_energy_ood_score
from src.taxonomy import (
    GENERATION_LABELS,
    HEAD_DISPLAY_NAMES,
    HEAD_SPECS,
    VALID_GENS_FOR_MODEL,
    check_viewpoint_ambiguity,
)

CKPT_PATH = Path("checkpoints/autopart_efficientnet_b2.pth")
SAMPLES_DIR = Path("data/real_cars")

app = FastAPI(title="AutoPart-Vision API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _PipelineState:
    model: Optional[AutoPartMultiTaskNet] = None
    detector: Optional[VehicleDetector] = None
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_status: str = "uninitialized"


state = _PipelineState()


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _format_label(head: str, label: str) -> str:
    if head == "generation":
        return GENERATION_LABELS.get(label, label)
    return label.replace("_", " ").title()


@app.on_event("startup")
def startup_event() -> None:
    init_and_seed_database()
    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=state.device, weights_only=False)
        heads = ckpt.get("active_heads", list(HEAD_SPECS.keys()))
        model = AutoPartMultiTaskNet(pretrained=False, active_heads=heads)
        model.load_state_dict(ckpt["model_state_dict"])
        state.ckpt_status = f"Loaded {CKPT_PATH.name}"
    else:
        model = AutoPartMultiTaskNet(pretrained=True)
        state.ckpt_status = "Using ImageNet-pretrained backbone (no checkpoint found)"

    state.model = model.to(state.device).eval()
    state.detector = VehicleDetector()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": str(state.device),
        "cuda_available": torch.cuda.is_available(),
        "checkpoint": state.ckpt_status,
    }


@app.get("/api/taxonomy")
def taxonomy() -> Dict[str, Any]:
    return {
        "heads": HEAD_SPECS,
        "head_display_names": HEAD_DISPLAY_NAMES,
        "generation_labels": GENERATION_LABELS,
        "valid_gens_for_model": VALID_GENS_FOR_MODEL,
    }


@app.get("/api/samples")
def list_samples(limit: int = 12) -> Dict[str, List[Dict[str, str]]]:
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    samples: List[Dict[str, str]] = []
    for model_dir in sorted(SAMPLES_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        imgs = sorted(model_dir.rglob("*.jpg"))
        if imgs:
            p = imgs[0]
            samples.append(
                {
                    "id": str(p.as_posix()),
                    "label": f"{model_dir.name.title()} — {p.parent.name}",
                }
            )
        if len(samples) >= limit:
            break
    return {"samples": samples}


@app.get("/api/parts")
def get_parts(
    model_family: str,
    generation: str,
    body_type: str,
    color: str,
    category: str = "ALL",
    limit: int = 25,
) -> Dict[str, Any]:
    return query_compatible_parts(
        model_family=model_family,
        generation=generation,
        body_type=body_type,
        color=color,
        category=category,
        limit=limit,
    )


@app.post("/api/predict")
async def predict(
    file: Optional[UploadFile] = File(default=None),
    sample_path: Optional[str] = Form(default=None),
    cam_head: str = Form(default="model_family"),
    energy_threshold: float = Form(default=-2.0),
    category: str = Form(default="ALL"),
) -> Dict[str, Any]:
    if state.model is None or state.detector is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    if file is not None:
        raw_bytes = await file.read()
        raw_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    elif sample_path:
        p = Path(sample_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        raw_img = Image.open(p).convert("RGB")
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or sample_path")

    if cam_head not in state.model.head_names:
        cam_head = "model_family"

    # Stage 1: Vehicle Localization
    det = state.detector.detect_and_crop(raw_img)

    # Stage 2: 5-Head MTL Prediction
    tensor = get_eval_transforms()(det.cropped_image).unsqueeze(0).to(state.device)
    with torch.no_grad():
        logits_dict = state.model(tensor)
        energy = float(compute_energy_ood_score(logits_dict["model_family"]).item())

    predictions: Dict[str, List[Dict[str, Any]]] = {}
    top1: Dict[str, str] = {}
    for head, logits in logits_dict.items():
        probs = F.softmax(logits, dim=1)[0]
        classes = HEAD_SPECS[head]
        k = min(3, len(classes))
        vals, idxs = torch.topk(probs, k=k)
        top_list = [
            {
                "key": classes[int(i)],
                "label": _format_label(head, classes[int(i)]),
                "confidence": round(float(v), 4),
            }
            for v, i in zip(vals.tolist(), idxs.tolist())
        ]
        predictions[head] = top_list
        top1[head] = top_list[0]["key"]

    top1_model_prob = predictions["model_family"][0]["confidence"]
    is_ood, ood_msg = evaluate_ood_status(
        energy_score=energy,
        max_model_prob=top1_model_prob,
        vehicle_detected=det.vehicle_detected,
        energy_threshold=energy_threshold,
    )

    # Stage 3A: Grad-CAM++
    cam_engine = GradCAMPlusPlus(state.model)
    try:
        heatmap, _, _ = cam_engine.generate(tensor, head_name=cam_head)
        cam_overlay = overlay_heatmap(det.cropped_image, heatmap, alpha=0.45)
    finally:
        cam_engine.remove_hooks()

    # Stage 3B: SQLite Catalog Lookup
    catalog = query_compatible_parts(
        model_family=top1["model_family"],
        generation=top1["generation"],
        body_type=top1["body_type"],
        color=top1["color"],
        category=category,
        limit=25,
    )

    ambiguity_warning = check_viewpoint_ambiguity(
        top1.get("viewpoint", "front"), top1["generation"]
    )

    return {
        "stage1": {
            "vehicle_detected": det.vehicle_detected,
            "detector_conf": round(det.detector_conf, 4),
            "detector_label": det.detector_label,
            "status_message": det.status_message,
            "is_ood": is_ood,
            "ood_message": ood_msg,
            "energy_score": round(energy, 3),
            "annotated_image": _pil_to_data_url(det.annotated_image),
            "cropped_image": _pil_to_data_url(det.cropped_image.resize((260, 260))),
        },
        "stage2": {
            "top1": top1,
            "predictions": predictions,
            "ambiguity_warning": ambiguity_warning,
        },
        "stage3": {
            "gradcam_head": cam_head,
            "gradcam_image": _pil_to_data_url(cam_overlay),
            "catalog": catalog,
        },
    }
