"""Streamlit interface for PCB defect detection using trained YOLOv8n models."""
from pathlib import Path
import sys, io, hashlib, os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import CLASSES, MODELS, SHIFTS, SEEDS
from src.imaging import load_gray, compose

st.set_page_config(page_title="Pixels | PCB inspection",page_icon="🔎",layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"] {background:var(--background-color)}
[data-testid="stHeader"] {background:var(--background-color)}
[data-testid="stSidebar"] {background:#e9eef5}
.block-container {max-width:1200px;padding-top:2rem}
div[data-testid="stMetric"] {background:var(--secondary-background-color);padding:1rem;border:1px solid #dce4ec;border-radius:12px}
.stButton>button {background:#176b68;color:white;border:0;border-radius:8px}
h1,h2,h3 {letter-spacing:-.025em}
</style>""",unsafe_allow_html=True)
st.title("Pixels — PCB inspection")
st.caption("Group 15 | Phase III | DeepPCB · YOLOv8n · Multi-seed evaluation")
inspect_tab,metrics_tab,about_tab=st.tabs(["Inspect board","Experiment results","Methodology"])

DISPLAY_NAMES = {
    "image_scratch": "Image-only CNN — trained from scratch",
    "image_transfer": "Image-only CNN — transfer learning",
    "template_transfer": "Template-guided CNN — transfer learning",
}

def checkpoints():
    result = {}
    for name in DISPLAY_NAMES:
        for seed in SEEDS:
            path = ROOT / "runs" / f"{name}_s{seed}" / "weights/best_map50.pt"
            if path.is_file():
                result.setdefault(name, {})[seed] = path
    return result

@st.cache_resource
def get_model(path,modified):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = YOLO(path)
    if [model.names[i] for i in range(len(model.names))] != CLASSES:
        raise ValueError("Checkpoint class order does not match DeepPCB.")
    return model

def preview(gray,boxes,classes,confidence):
    base=Image.fromarray(gray).convert("RGB"); draw=ImageDraw.Draw(base)
    colors=["#53d8a5","#ff7b54","#70afff","#ffe068","#e1a5ff","#ff96b5"]
    for (x1,y1,x2,y2),idx,score in zip(boxes,classes,confidence):
        label=f"{CLASSES[idx]} {score:.0%}"
        draw.rectangle((x1,y1,x2,y2),outline=colors[idx],width=max(2,gray.shape[1]//300))
        draw.text((x1,max(0,y1-13)),label,fill=colors[idx],stroke_width=1,stroke_fill="black")
    return base

with inspect_tab:
    options=checkpoints()
    if not options:
        st.info(
            "No checkpoint found. Place a trusted file in "
            "`runs/<model>_s<seed>/weights/best_map50.pt` "
            f"using one of these seeds {', '.join(map(str, SEEDS))}. You can still preview the images."
        )
    left,right=st.columns([1,2])
    with left:
        mode = None
        if options:
            labels = {DISPLAY_NAMES[name]: name for name in options}
            default = list(options).index("template_transfer") if "template_transfer" in options else 0
            mode = labels[st.selectbox("Model", list(labels), index=default)]
            seed = st.selectbox("Random seed", list(options[mode]))
            variant = MODELS[mode][0]
        else:
            variant = st.selectbox("Input representation (preview only)", ["image", "template"])
        st.caption("Use a 640 × 640 binary PCB inspection image like DeepPCB. Color photos are converted to grayscale and may give unreliable predictions.")
        if variant == "template":
            st.caption("Match the board design, crop and alignment. A shifted reference can make normal traces look defective. Leave shift at 0 for standard inspection.")
        demo=st.checkbox("Use included DeepPCB example",value=True)
        if demo:
            image_file=ROOT/"frontend/demo/inspection.jpg"
            template_file=ROOT/"frontend/demo/template.jpg" if variant=="template" else None
            st.caption("Official holdout example; intended for the interface demonstration only.")
        else:
            image_file=st.file_uploader("Inspected PCB",type=["png","jpg","jpeg"],key="inspection")
            template_file=st.file_uploader("Matched defect-free template",type=["png","jpg","jpeg"],key="template") if variant=="template" else None
        shift=st.select_slider("Rightward template shift (pixels)",options=list(SHIFTS),value=0) if variant=="template" else 0
        conf=st.slider("Confidence threshold",.05,.95,.25,.05)
        size=640
        st.caption("Inference: 640 × 640 on CPU (no GPU required).")
        run=st.button("Detect defects",disabled=not (mode and image_file and (variant=="image" or template_file)),type="primary",width="stretch")
    with right:
        if image_file:
            try:
                i=load_gray(image_file); t=load_gray(template_file) if template_file else None
                if i.shape != (640, 640):
                    st.warning("This image differs from the 640 × 640 benchmark. Shift and box coordinates use original image pixels.")
                if t is not None and t.shape != i.shape:
                    raise ValueError(f"Reference is {t.shape[1]} × {t.shape[0]}. Use an aligned reference matching the inspection image ({i.shape[1]} × {i.shape[0]}).")
                a,b=st.columns(2)
                a.image(i,caption="Inspected image",clamp=True,width="stretch")
                if t is not None: b.image(t,caption="Defect-free reference",clamp=True,width="stretch")
                if variant=="template" and t is None: st.warning("Upload the matching reference image.")
                else:
                    arr=compose(i,t if variant=="template" else None,shift)
                    if variant=="template": st.image(arr,caption="Three-channel model input [I, T, I]",width="stretch")
                    signature = None
                    if mode:
                        path=options[mode][seed]
                        signature=(str(path),path.stat().st_mtime,arr.shape,
                                   hashlib.sha256(arr.tobytes()).hexdigest(),size,float(conf),shift)
                    if run:
                        with st.spinner("Detecting defects using the trained CNN…"):
                            model=get_model(str(path),path.stat().st_mtime)
                            # NumPy input is BGR; outer channels are identical.
                            pred=model.predict(arr,imgsz=size,conf=conf,iou=.7,device="cpu",max_det=300,verbose=False)[0]
                            st.session_state["prediction"]=(signature,pred.boxes.xyxy.cpu().numpy(),
                                pred.boxes.cls.cpu().numpy().astype(int),pred.boxes.conf.cpu().numpy())
                    saved=st.session_state.get("prediction")
                    if saved is not None and signature is not None and saved[0]==signature:
                        _,boxes,classes,scores=saved
                        st.caption(f"{DISPLAY_NAMES[mode]} · Seed {seed} · Threshold {conf:.2f} · Shift {shift} px")
                        st.metric("Detected candidate defects",len(scores))
                        st.image(preview(i,boxes,classes,scores),caption="Model predictions (not verified defects)",width="stretch")
                        df=pd.DataFrame({"Defect":[CLASSES[c] for c in classes],"Confidence":scores,"x1":boxes[:,0],"y1":boxes[:,1],"x2":boxes[:,2],"y2":boxes[:,3]})
                        st.dataframe(df,width="stretch",hide_index=True)
                        export = df.assign(model=mode, seed=seed, confidence_threshold=round(conf, 2), shift_px=shift)
                        st.download_button("Download detections CSV",export.to_csv(index=False),f"{mode}_s{seed}_shift{shift}_conf{conf:.2f}.csv","text/csv",on_click="ignore")
                        if not len(scores): st.warning("No detections at this threshold; this does not establish a defect-free board.")
            except Image.UnidentifiedImageError:
                st.error("Unable to read the image. Upload a valid PNG or JPEG.")
            except (ValueError,OSError,RuntimeError,ImportError) as e:
                st.error(f"Cannot inspect this input: {e}")
        else:
            st.info("Upload an inspection image. For template mode, also upload the correctly aligned reference from the same PCB design.")

with metrics_tab:
    folder = ROOT / "outputs" / "phase3"
    st.subheader("Aligned test results")
    st.caption("500 DeepPCB test pairs · Mean mAP@50 ± sample standard deviation across seeds 42, 123 and 2026. These fixed results are independent of the inspection controls.")
    try:
        df = pd.read_csv(folder / "metrics.csv")
        expected = {(m, seed, k) for m in MODELS for seed in SEEDS
                    for k in (SHIFTS if m == "template_transfer" else (0,))}
        keys = list(zip(df.model, df.seed, df["shift"]))
        if (set(keys) != expected or len(keys) != len(expected)
                or not df.map50.between(0, 1).all() or not df.images.eq(500).all()):
            raise ValueError("Check the model, seed, shift and test metrics.")
        aligned = df.loc[df["shift"] == 0].groupby("model").map50
        for col, name in zip(st.columns(3), DISPLAY_NAMES):
            values = aligned.get_group(name) * 100
            col.metric(DISPLAY_NAMES[name], f"{values.mean():.2f} ± {values.std(ddof=1):.2f}%")
        st.caption("Raw scores below are fractions. Positive shifts are separate template alignment tests.")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download results CSV", df.to_csv(index=False), "phase3_metrics.csv", "text/csv")
        for name, title in [("03_models", "Model comparison"), ("05_classes", "Per-class performance"),
                            ("06_shift", "Sensitivity to template displacement")]:
            figure = folder / "figures" / f"{name}.png"
            if figure.is_file():
                st.image(str(figure), caption=title, width="stretch")
            else:
                st.warning(f"Missing figure — {title}")
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        st.error(f"Phase III results unavailable. {exc}")

with about_tab:
    st.subheader("Experiment design")
    st.markdown("**Image-only:** [I, I, I]. **Template-guided:** [I, T, I]. Both use the same YOLOv8n detector architecture and six defect labels. The image-only scratch model controls for the benefit of pretraining.")
    st.markdown("**Evaluation:** official DeepPCB test set, per-class AP@50, mAP@50, object-level confusion matrix, precision, recall and F1. Background denotes missed detections or false positives, not an annotated seventh defect.")
    st.markdown("This research prototype cannot replace a qualified industrial inspection process. Template alignment, imaging conditions and unseen PCB designs can change reliability.")

