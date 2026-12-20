"""Local Streamlit frontend for trained detectors. No predictions are fabricated."""
from pathlib import Path
import sys, io, hashlib, os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import CLASSES, MODELS, SHIFTS
from src.imaging import load_gray, compose

st.set_page_config(page_title="Pixels | PCB inspection",page_icon="🔎",layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"] {background:#f4f7fa}
[data-testid="stHeader"] {background:#f4f7fa}
[data-testid="stSidebar"] {background:#e9eef5}
.block-container {max-width:1200px;padding-top:2rem}
div[data-testid="stMetric"] {background:white;padding:1rem;border:1px solid #dce4ec;border-radius:12px}
.stButton>button {background:#176b68;color:white;border:0;border-radius:8px}
h1,h2,h3 {letter-spacing:-.025em}
</style>""",unsafe_allow_html=True)
st.title("Pixels — PCB inspection")
st.caption("Group 15 | Phase II | Seed 42 · 640 × 640 · trained model checkpoints")
inspect_tab,metrics_tab,about_tab=st.tabs(["Inspect board","Experiment results","Methodology"])

DISPLAY_NAMES = {
    "image_scratch": "Image-only CNN — trained from scratch",
    "image_transfer": "Image-only CNN — transfer learning",
    "template_transfer": "Template-guided CNN — transfer learning",
}

def checkpoints():
    result={}
    for folder in ("runs",):
        for p in sorted((ROOT/folder).glob("*/weights/best_map50.pt")):
            key=p.parent.parent.name
            name=key.rsplit("_s",1)[0]
            if name in MODELS: result[f"{DISPLAY_NAMES[name]} (seed {key.rsplit('_s',1)[-1]})"]=(p,name)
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
        st.info("No trained checkpoint found. Run training or copy your own trusted best_map50.pt file into runs/<model>_s42/weights/. You can preview an input pair before training.")
    left,right=st.columns([1,2])
    with left:
        mode=st.selectbox("Checkpoint",list(options),index=next((i for i,k in enumerate(options) if options[k][1]=="template_transfer"),0)) if options else None
        variant=MODELS[options[mode][1]][0] if mode else st.selectbox("Input representation (preview only)",["image","template"])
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
                a,b=st.columns(2)
                a.image(i,caption="Inspected image",clamp=True,width="stretch")
                if t is not None: b.image(t,caption="Defect-free reference",clamp=True,width="stretch")
                if variant=="template" and t is None: st.warning("Upload the matching reference image.")
                else:
                    arr=compose(i,t if variant=="template" else None,shift)
                    if variant=="template": st.image(arr,caption="Three-channel model input [I, T, I]",width="stretch")
                    signature = None
                    if mode:
                        path=options[mode][0]
                        signature=(str(path),path.stat().st_mtime,arr.shape,
                                   hashlib.sha256(arr.tobytes()).hexdigest(),size,float(conf))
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
                        st.metric("Detected candidate defects",len(scores))
                        st.image(preview(i,boxes,classes,scores),caption="Model predictions (not verified defects)",width="stretch")
                        df=pd.DataFrame({"Defect":[CLASSES[c] for c in classes],"Confidence":scores,"x1":boxes[:,0],"y1":boxes[:,1],"x2":boxes[:,2],"y2":boxes[:,3]})
                        st.dataframe(df,width="stretch",hide_index=True)
                        st.download_button("Download detections CSV",df.to_csv(index=False),"pcb_detections.csv","text/csv",on_click="ignore")
                        if not len(scores): st.warning("No detections at this threshold; this does not establish a defect-free board.")
            except (ValueError,OSError,RuntimeError,ImportError) as e:
                st.error(f"Cannot inspect this input: {e}")
        else:
            st.info("Upload an inspection image. For template mode, also upload the correctly aligned reference from the same PCB design.")

with metrics_tab:
    available={"Seed 42 · 640 × 640": ROOT/"outputs"} if (ROOT/"outputs"/"metrics.csv").is_file() else {}
    if not available: st.info("Run the evaluation workflow to populate real metrics and figures.")
    else:
        key=st.selectbox("Completed experiment",list(available))
        folder=available[key]
        st.caption("Actual fixed holdout metrics from the completed 500-pair test set. Only seed 42 has been evaluated.")
        df=pd.read_csv(folder/"metrics.csv")
        aligned=df[df["shift"]==0].set_index("model")
        columns=st.columns(3)
        for column, name in zip(columns, DISPLAY_NAMES):
            if name in aligned.index:
                column.metric(DISPLAY_NAMES[name], f"{aligned.loc[name,'map50']:.2%}", help="Test mAP@50 at zero reference shift")
        st.dataframe(df,hide_index=True,width="stretch")
        for name in ("model_comparison","per_class_comparison","misalignment","misalignment_per_class"):
            p=folder/"figures"/f"{name}.png"
            if p.exists(): st.image(str(p),width="stretch")
        st.download_button("Download results CSV",df.to_csv(index=False),"metrics.csv","text/csv")

with about_tab:
    st.subheader("Experiment design")
    st.markdown("**Image-only:** [I, I, I]. **Template-guided:** [I, T, I]. Both use the same YOLOv8n detector architecture and six defect labels. The image-only scratch model controls for the benefit of pretraining.")
    st.markdown("**Evaluation:** official DeepPCB test set, per-class AP@50, mAP@50, object-level confusion matrix, precision, recall and F1. Background denotes missed detections or false positives, not an annotated seventh defect.")
    st.markdown("This research prototype cannot replace a qualified industrial inspection process. Template alignment, imaging conditions and unseen PCB designs can change reliability.")
