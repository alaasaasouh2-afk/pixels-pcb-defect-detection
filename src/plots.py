"""Reproducible report figures. PNG + vector PDF where applicable."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import CLASSES

COLORS=["#34699a","#ee9b54","#529c83","#aa73a5","#e0ba55","#6f8296"]

def save(fig, base):
    base=Path(base); base.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(base.with_suffix(".png"),dpi=180,bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"),bbox_inches="tight")
    plt.close(fig)

def dataset_figures(rows,summary,output):
    from .imaging import load_gray
    from matplotlib.patches import Rectangle
    fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    x=np.arange(6); bottom=np.zeros(6)
    for s,c in zip(("train","val","test"),("#365c87","#65aa96","#e4a356")):
        values=np.array([summary["class_counts"][s][k] for k in CLASSES])
        ax.bar(x,values,bottom=bottom,label=s,color=c); bottom+=values
    ax.set_xticks(x,CLASSES,rotation=15); ax.set_ylabel("Annotated defect instances")
    ax.set_title("DeepPCB class distribution by split"); ax.legend()
    save(fig,output/"figures/class_distribution")
    # Select deterministic, visually informative training examples (not based on model predictions).
    candidates=[r for r in rows if r.split=="train"]
    balance={r.uid:abs(float(load_gray(r.inspected).mean()/255)-.5) for r in candidates}
    used=set()
    fig,axs=plt.subplots(2,3,figsize=(11,7),layout="constrained")
    for ax,k in zip(axs.ravel(),range(6)):
        eligible=[r for r in candidates if r.uid not in used and any(b[4]==k for b in r.boxes)]
        row=min(eligible,key=lambda r:(balance[r.uid],r.uid)) if eligible else None
        if row: used.add(row.uid)
        ax.set_title(CLASSES[k]); ax.axis("off")
        if row:
            ax.imshow(load_gray(row.inspected),cmap="gray",vmin=0,vmax=255)
            for x1,y1,x2,y2,c in row.boxes:
                if c==k: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="#ff633a",lw=2))
    save(fig,output/"figures/class_examples")
    r=min(candidates,key=lambda r:(-len({b[4] for b in r.boxes}),balance[r.uid],r.uid))
    fig,axs=plt.subplots(1,2,figsize=(8,4),layout="constrained")
    for ax,path,title in zip(axs,(r.inspected,r.template),("Inspected board","Defect-free template")):
        ax.imshow(load_gray(path),cmap="gray",vmin=0,vmax=255); ax.set_title(title); ax.axis("off")
        if path==r.inspected:
            for x1,y1,x2,y2,c in r.boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="#ff633a",lw=1.3))
    fig.suptitle(f"Training pair {r.uid} | annotation boxes on inspected image",fontsize=12)
    save(fig,output/"figures/paired_example")

def training_curves(run, output):
    df=pd.read_csv(Path(run)/"results.csv"); df.columns=df.columns.str.strip()
    x=df["epoch"]
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,loss in zip(axs,("box_loss","cls_loss","dfl_loss")):
        for split in ("train","val"):
            key=f"{split}/{loss}"
            if key in df: ax.plot(x,df[key],label=split,marker="." if len(df)<5 else None)
        ax.set_title(loss.replace("_"," ")); ax.set_xlabel("Epoch"); ax.legend()
    save(fig,Path(output)/"loss_curves")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for key,label in (("metrics/mAP50(B)","mAP@50"),("metrics/mAP50-95(B)","mAP@50–95"),
                      ("metrics/precision(B)","precision"),("metrics/recall(B)","recall")):
        if key in df: ax.plot(x,df[key],label=label,marker="." if len(df)<5 else None)
    accuracy=Path(run)/"validation_accuracy.csv"
    if accuracy.exists():
        a=pd.read_csv(accuracy); ax.plot(a["epoch"],a["object_accuracy"],label="object accuracy (validation)",ls="--",marker="o" if len(a)<5 else None)
    ax.set(xlabel="Epoch",ylabel="Score",ylim=(0,1),title="Validation detection performance"); ax.legend(ncol=2)
    save(fig,Path(output)/"accuracy_metrics_curves")

def matrix_figure(matrix,output):
    fig,ax=plt.subplots(figsize=(8,7),layout="constrained")
    im=ax.imshow(matrix,cmap="Blues"); fig.colorbar(im,ax=ax,shrink=.8)
    labels=CLASSES+["background"]
    ax.set_xticks(range(7),labels,rotation=35,ha="right"); ax.set_yticks(range(7),labels)
    ax.set(xlabel="Predicted label",ylabel="True label",title="Object-level confusion matrix")
    for r in range(7):
        for c in range(7):
            ax.text(c,r,str(matrix[r,c]),ha="center",va="center",color="white" if matrix[r,c]>.55*matrix.max() else "#183145")
    save(fig,output)

def seed_sd(values):
    """Return sample SD across seeds, omitting the error bar for a single run."""
    return values.std(ddof=1) if len(values) > 1 else None


def aggregate_figures(output):
    output=Path(output); df=pd.read_csv(output/"metrics.csv")
    aligned=df[df["shift"]==0]
    order=["image_scratch","image_transfer","template_transfer"]
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for j,name in enumerate(order):
        values=aligned[aligned.model==name]["map50"]
        if not values.empty:
            ax.bar(j, values.mean(), yerr=seed_sd(values), color=COLORS[j])
            ax.scatter([j] * len(values), values, c="#243747", s=14, zorder=4)
    ax.set_xticks(range(3), ["Image scratch", "Image transfer", "Template transfer"])
    ax.set(ylim=(0, 1.04), ylabel="mAP@50",
           title="Aligned test results by seed (mean ± sample SD for multiple seeds)")
    save(fig,output/"figures/model_comparison")
    p=pd.read_csv(output/"per_class_ap.csv")
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    x=np.arange(6)
    for j,name in enumerate(order):
        group=p[(p.model==name)&(p["shift"]==0)].groupby("class")["ap50"].mean()
        if len(group): ax.bar(x+(j-1)*.25,[group.get(k,np.nan) for k in CLASSES],.25,label=name.replace("_"," "),color=COLORS[j])
    ax.set_xticks(x,CLASSES,rotation=15); ax.set(ylim=(0,1.04),ylabel="AP@50",title="Per-defect AP@50"); ax.legend()
    save(fig,output/"figures/per_class_comparison")
    g=df[df.model=="template_transfer"].groupby("shift")["map50"].agg(["mean","std"]).sort_index()
    if len(g):
        fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        ax.errorbar(g.index,g["mean"],yerr=g["std"].fillna(0),marker="o",capsize=4,color=COLORS[0])
        ax.set(xlabel="Rightward template translation (source pixels)",ylabel="mAP@50",ylim=(0,1.04),title="Template misalignment sensitivity"); ax.set_xticks(g.index)
        save(fig,output/"figures/misalignment")
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        for name,c in zip(CLASSES,COLORS):
            vals=p[(p.model=="template_transfer")&(p["class"]==name)].groupby("shift")["ap50"].mean().sort_index()
            ax.plot(vals.index,vals.values,marker="o",label=name,color=c)
        ax.set(xlabel="Rightward template translation (source pixels)",ylabel="AP@50",ylim=(0,1.04),title="Misalignment sensitivity by defect class")
        ax.set_xticks(g.index); ax.legend(ncol=2)
        save(fig,output/"figures/misalignment_per_class")
    scores=["map50","map50_95","macro_f1","object_accuracy"]
    df.groupby(["model","shift"])[scores].agg(["count","mean","std"]).to_csv(output/"metrics_summary.csv")
    aligned_pivot=aligned.pivot(index="seed",columns="model",values="map50")
    if {"image_transfer","template_transfer"}.issubset(aligned_pivot.columns):
        delta=aligned_pivot["template_transfer"]-aligned_pivot["image_transfer"]
        delta.rename("template_minus_image_map50").to_csv(output/"rq1_paired_deltas.csv")
    ap=p[p["shift"]==0].pivot(index=["seed","class"],columns="model",values="ap50")
    if {"image_transfer","template_transfer"}.issubset(ap.columns):
        (ap["template_transfer"]-ap["image_transfer"]).rename("template_minus_image_ap50").to_csv(output/"rq2_paired_deltas.csv")
    shifted=p[p.model=="template_transfer"].pivot(index=["seed","class"],columns="shift",values="ap50")
    if 0 in shifted.columns:
        shifted.subtract(shifted[0],axis=0).to_csv(output/"rq3_ap50_change_from_aligned.csv")
