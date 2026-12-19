"""Lightweight ONNX-only FastAPI backend for Render Free (512 MB RAM)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.database import init_and_seed_database, query_compatible_parts
from src.taxonomy import (
    GENERATION_LABELS,
    HEAD_DISPLAY_NAMES,
    HEAD_SPECS,
    VALID_GENS_FOR_MODEL,
    check_viewpoint_ambiguity,
)

ONNX_PATH = Path("checkpoints/autopart_efficientnet_b2.onnx")
HEAD_WEIGHTS_PATH = Path("checkpoints/head_weights.npz")
SAMPLES_DIR = Path("data/real_cars")
IMG_SIZE = 260
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = FastAPI(title="AutoPart-Vision ONNX API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _ONNXState:
    session: Optional[ort.InferenceSession] = None
    input_name: str = "image"
    output_names: List[str] = []
    head_weights: Dict[str, np.ndarray] = {}


state = _ONNXState()


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _preprocess(img: Image.Image) -> np.ndarray:
    resized = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 260, 260]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _jet_colormap(x: np.ndarray) -> np.ndarray:
    """Map [0, 1] float array [H, W] to uint8 RGB JET colormap."""
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.uint8(np.stack([r, g, b], axis=-1) * 255.0)


def _compute_cam_overlay(
    pil_img: Image.Image,
    feat_map: np.ndarray,
    weights_1d: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Compute Class Activation Map from EfficientNet-B2 features[-1] and overlay."""
    cam = np.maximum(0.0, np.tensordot(weights_1d, feat_map, axes=([0], [0])))
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam_pil = Image.fromarray(np.uint8(cam * 255.0)).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    cam_01 = np.asarray(cam_pil, dtype=np.float32) / 255.0
    heat_rgb = _jet_colormap(cam_01)
    base_rgb = np.asarray(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    blended = np.uint8((1.0 - alpha) * base_rgb + alpha * heat_rgb)
    return Image.fromarray(blended)


def _format_label(head: str, label: str) -> str:
    if head == "generation":
        return GENERATION_LABELS.get(label, label)
    return label.replace("_", " ").title()


@app.on_event("startup")
def startup_event() -> None:
    init_and_seed_database()
    if ONNX_PATH.exists():
        state.session = ort.InferenceSession(
            str(ONNX_PATH), providers=["CPUExecutionProvider"]
        )
        state.input_name = state.session.get_inputs()[0].name
        state.output_names = [o.name for o in state.session.get_outputs()]
    if HEAD_WEIGHTS_PATH.exists():
        with np.load(HEAD_WEIGHTS_PATH) as npz:
            state.head_weights = {k: npz[k] for k in npz.files}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok" if state.session is not None else "missing_onnx",
        "device": "cpu-onnx",
        "cuda_available": False,
        "checkpoint": ONNX_PATH.name if state.session is not None else "Not found",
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
    if state.session is None:
        raise HTTPException(status_code=503, detail="ONNX model not loaded")

    if file is not None:
        raw_bytes = await file.read()
        raw_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    elif sample_path:
        p = Path(sample_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        raw_img = Image.open(p).convert("RGB")
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded file or sample_path")

    inp = _preprocess(raw_img)
    outputs = state.session.run(None, {state.input_name: inp})
    out_map = dict(zip(state.output_names, outputs))
    feat_map = out_map.pop("feat_map", None)
    logits_map = out_map

    predictions: Dict[str, List[Dict[str, Any]]] = {}
    top1: Dict[str, str] = {}
    for head, logits in logits_map.items():
        probs = _softmax(logits[0])
        classes = HEAD_SPECS[head]
        k = min(3, len(classes))
        top_idxs = np.argsort(-probs)[:k]
        top_list = [
            {
                "key": classes[int(i)],
                "label": _format_label(head, classes[int(i)]),
                "confidence": round(float(probs[int(i)]), 4),
            }
            for i in top_idxs
        ]
        predictions[head] = top_list
        top1[head] = top_list[0]["key"]

    model_logits = logits_map["model_family"][0]
    m_max = float(np.max(model_logits))
    energy = -(m_max + float(np.log(np.sum(np.exp(model_logits - m_max)))))
    top1_prob = predictions["model_family"][0]["confidence"]
    is_ood = energy > energy_threshold or top1_prob < 0.25
    ood_msg = (
        f"OOD Warning: Low confidence (Energy={energy:.2f}, Top-1={top1_prob:.1%})."
        if is_ood
        else f"In-Distribution VW Vehicle (Energy={energy:.2f}, Top-1={top1_prob:.1%})."
    )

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
    resized_img = raw_img.resize((IMG_SIZE, IMG_SIZE))
    resized_b64 = _pil_to_data_url(resized_img)

    target_head = cam_head if cam_head in top1 else "model_family"
    if feat_map is not None and target_head in state.head_weights:
        top_cls_idx = HEAD_SPECS[target_head].index(top1[target_head])
        cam_img = _compute_cam_overlay(
            resized_img,
            feat_map[0],
            state.head_weights[target_head][top_cls_idx],
        )
        gradcam_b64 = _pil_to_data_url(cam_img)
    else:
        gradcam_b64 = resized_b64

    return {
        "stage1": {
            "vehicle_detected": True,
            "detector_conf": 1.0,
            "detector_label": "onnx_center_frame",
            "status_message": "Lightweight ONNX mode (full frame 260x260).",
            "is_ood": is_ood,
            "ood_message": ood_msg,
            "energy_score": round(energy, 3),
            "annotated_image": _pil_to_data_url(raw_img),
            "cropped_image": resized_b64,
        },
        "stage2": {
            "top1": top1,
            "predictions": predictions,
            "ambiguity_warning": ambiguity_warning,
        },
        "stage3": {
            "gradcam_head": target_head,
            "gradcam_image": gradcam_b64,
            "catalog": catalog,
        },
    }
