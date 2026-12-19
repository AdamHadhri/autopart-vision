"""AutoPart-Vision Streamlit Web App: Visual Spare-Part Compatibility Lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st
import torch
import torch.nn.functional as F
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
    check_viewpoint_ambiguity,
)

st.set_page_config(
    page_title="AutoPart-Vision | Visual Spare-Part Lookup",
    page_icon="🔧",
    layout="wide",
)

CKPT_PATH = Path("checkpoints/autopart_efficientnet_b2.pth")


@st.cache_resource
def load_pipeline(ckpt_path_str: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        heads = ckpt.get("active_heads", list(HEAD_SPECS.keys()))
        model = AutoPartMultiTaskNet(pretrained=False, active_heads=heads)
        model.load_state_dict(ckpt["model_state_dict"])
        ckpt_status = f"Loaded trained weights ({ckpt_path.name})"
    else:
        model = AutoPartMultiTaskNet(pretrained=True)
        ckpt_status = "No local checkpoint found — using ImageNet-pretrained backbone + random heads."

    model.to(device).eval()
    detector = VehicleDetector()
    init_and_seed_database()
    return model, detector, device, ckpt_status


def format_label(head: str, label: str) -> str:
    if head == "generation":
        return GENERATION_LABELS.get(label, label)
    return label.replace("_", " ").title()


def predict_attributes(
    model: AutoPartMultiTaskNet,
    cropped_img: Image.Image,
    device: torch.device,
) -> Tuple[Dict[str, List[Tuple[str, float]]], float, torch.Tensor]:
    transform = get_eval_transforms()
    tensor = transform(cropped_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits_dict = model(tensor)
        energy = float(compute_energy_ood_score(logits_dict["model_family"]).item())

    top3_by_head: Dict[str, List[Tuple[str, float]]] = {}
    for head, logits in logits_dict.items():
        probs = F.softmax(logits, dim=1)[0]
        classes = HEAD_SPECS[head]
        k = min(3, len(classes))
        vals, idxs = torch.topk(probs, k=k)
        top3_by_head[head] = [
            (classes[int(i)], float(v)) for v, i in zip(vals.tolist(), idxs.tolist())
        ]
    return top3_by_head, energy, tensor


def main() -> None:
    st.title("AutoPart-Vision: Visual Spare-Part Compatibility Lookup")
    st.caption(
        "Two-stage Computer Vision & Multi-Task EfficientNet-B2 pipeline "
        "(YOLOv8 Localization + 5-Head MTL + Grad-CAM++ + SQLite OEM Catalog)"
    )

    with st.sidebar:
        st.header("Pipeline Controls")
        ckpt_input = st.text_input("Checkpoint Path", value=str(CKPT_PATH))
        cam_head = st.selectbox(
            "Grad-CAM++ Target Head",
            options=list(HEAD_SPECS.keys()),
            format_func=lambda h: HEAD_DISPLAY_NAMES[h],
        )
        energy_thresh = st.slider("OOD Energy Threshold", -10.0, 2.0, -2.0, 0.5)
        part_cat = st.selectbox(
            "Spare-Part Category Filter",
            options=["ALL", "maintenance", "braking", "lighting", "body_exterior", "suspension"],
        )

    model, detector, device, ckpt_status = load_pipeline(ckpt_input)
    st.sidebar.info(f"Device: `{device}`\n\n{ckpt_status}")

    uploaded = st.file_uploader(
        "Upload a vehicle photo (.jpg, .jpeg, .png, .webp)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    sample_dir = Path("data/synthetic_cars/images")
    sample_files = sorted(sample_dir.glob("*.jpg"))[:12] if sample_dir.exists() else []
    selected_sample = None
    if not uploaded and sample_files:
        selected_sample = st.selectbox(
            "Or choose a sample test image:",
            options=[None] + sample_files,
            format_func=lambda p: "Select a sample..." if p is None else p.name,
        )

    if uploaded is not None:
        raw_img = Image.open(uploaded).convert("RGB")
    elif selected_sample is not None:
        raw_img = Image.open(selected_sample).convert("RGB")
    else:
        st.info("Upload a vehicle photo or select a sample image above to run AutoPart-Vision.")
        return

    # Stage 1: Vehicle Localization
    det = detector.detect_and_crop(raw_img)

    # Stage 2: 5-Head MTL Prediction
    top3_by_head, energy, input_tensor = predict_attributes(model, det.cropped_image, device)
    top1_model, top1_model_prob = top3_by_head["model_family"][0]
    is_ood, ood_msg = evaluate_ood_status(
        energy_score=energy,
        max_model_prob=top1_model_prob,
        vehicle_detected=det.vehicle_detected,
        energy_threshold=energy_thresh,
    )

    # Stage 3A: Grad-CAM++
    cam_engine = GradCAMPlusPlus(model)
    try:
        heatmap, _, _ = cam_engine.generate(input_tensor, head_name=cam_head)
        cam_overlay = overlay_heatmap(det.cropped_image, heatmap, alpha=0.45)
    finally:
        cam_engine.remove_hooks()

    # Visual Pipeline Row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Stage 1: Detection")
        st.image(det.annotated_image, use_container_width=True)
        st.caption(det.status_message)
    with col2:
        st.subheader("Cropped Input (260x260)")
        st.image(det.cropped_image.resize((260, 260)), use_container_width=True)
        if is_ood:
            st.warning(ood_msg)
        else:
            st.success(ood_msg)
    with col3:
        st.subheader(f"Stage 3: Grad-CAM++ ({HEAD_DISPLAY_NAMES[cam_head]})")
        st.image(cam_overlay, use_container_width=True)
        st.caption("Highlights automotive landmarks driving the selected head.")

    st.divider()
    st.subheader("Stage 2: Multi-Task Attribute Breakdown (Top-3)")

    head_cols = st.columns(5)
    predicted_top1: Dict[str, str] = {}
    for idx, head in enumerate(HEAD_SPECS.keys()):
        preds = top3_by_head[head]
        predicted_top1[head] = preds[0][0]
        with head_cols[idx]:
            st.markdown(f"**{HEAD_DISPLAY_NAMES[head]}**")
            for cls_name, prob in preds:
                st.write(f"{format_label(head, cls_name)} ({prob:.1%})")
                st.progress(min(max(prob, 0.0), 1.0))

    ambiguity_warn = check_viewpoint_ambiguity(
        predicted_top1["viewpoint"], predicted_top1["generation"]
    )
    if ambiguity_warn:
        st.warning(ambiguity_warn)

    # Stage 3B: One-Tap Mechanic Confirmation & Catalog Lookup
    st.divider()
    st.subheader("Stage 3: Mechanic Confirmation & Compatible Spare Parts")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sel_model = st.selectbox(
            "Confirmed Model",
            options=HEAD_SPECS["model_family"],
            index=HEAD_SPECS["model_family"].index(predicted_top1["model_family"]),
            format_func=lambda x: format_label("model_family", x),
        )
    with c2:
        sel_gen = st.selectbox(
            "Confirmed Generation",
            options=HEAD_SPECS["generation"],
            index=HEAD_SPECS["generation"].index(predicted_top1["generation"]),
            format_func=lambda x: format_label("generation", x),
        )
    with c3:
        sel_body = st.selectbox(
            "Confirmed Body Type",
            options=HEAD_SPECS["body_type"],
            index=HEAD_SPECS["body_type"].index(predicted_top1["body_type"]),
            format_func=lambda x: format_label("body_type", x),
        )
    with c4:
        sel_color = st.selectbox(
            "Confirmed Paint Color",
            options=HEAD_SPECS["color"],
            index=HEAD_SPECS["color"].index(predicted_top1["color"]),
            format_func=lambda x: format_label("color", x),
        )

    catalog_res = query_compatible_parts(
        model_family=sel_model,
        generation=sel_gen,
        body_type=sel_body,
        color=sel_color,
        category=part_cat,
        limit=25,
    )

    with st.expander("Structured Compatibility Query (JSON)"):
        st.code(json.dumps(catalog_res["query"], indent=2), language="json")

    parts = catalog_res["parts"]
    st.write(f"Found **{catalog_res['match_count']}** compatible SKUs in catalog:")
    if parts:
        st.dataframe(
            parts,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No exact parts matched this combination (try switching Body Type or Category to ALL).")


if __name__ == "__main__":
    main()
