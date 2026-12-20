"""Detection metrics and an explicit, fixed-threshold object classification report."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from .config import CLASSES, CONFIDENCE, MATCH_IOU, NMS_IOU, SHIFTS, MODELS
from .plots import matrix_figure, aggregate_figures

BG=len(CLASSES)

def iou_matrix(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4); b=np.asarray(b,dtype=float).reshape(-1,4)
    top=np.maximum(a[:,None,:2],b[None,:,:2])
    bottom=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(bottom-top,0).prod(2)
    area_a=np.maximum(a[:,2:]-a[:,:2],0).prod(1)
    area_b=np.maximum(b[:,2:]-b[:,:2],0).prod(1)
    return inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-12)

def match_objects(gt_boxes,gt_cls,pred_boxes,pred_cls,threshold=MATCH_IOU):
    """Greedy descending IoU, class-agnostic one-to-one matches. Rows true, columns predicted."""
    g=np.asarray(gt_cls,dtype=int); p=np.asarray(pred_cls,dtype=int)
    overlaps=iou_matrix(gt_boxes,pred_boxes); m=np.zeros((BG+1,BG+1),dtype=int)
    used_g=set(); used_p=set()
    candidates=[(float(overlaps[i,j]),i,j) for i,j in zip(*np.where(overlaps>=threshold))]
    for _,i,j in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        if i in used_g or j in used_p: continue
        used_g.add(i); used_p.add(j); m[g[i],p[j]]+=1
    for i,c in enumerate(g):
        if i not in used_g: m[c,BG]+=1
    for j,c in enumerate(p):
        if j not in used_p: m[BG,c]+=1
    return m

def object_accuracy(matrix):
    return float(np.trace(matrix[:BG,:BG])/matrix.sum()) if matrix.sum() else 0.0

def classification_report(matrix):
    rows=[]
    for k,name in enumerate(CLASSES):
        tp=int(matrix[k,k]); support=int(matrix[k,:].sum()); predicted=int(matrix[:,k].sum())
        precision=tp/predicted if predicted else 0.0
        recall=tp/support if support else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        rows.append(dict(class_name=name,precision=precision,recall=recall,f1=f1,
                         support=support,tp=tp,fp=predicted-tp,fn=support-tp))
    return pd.DataFrame(rows)

def load_labels(path,w,h):
    boxes=[]; labels=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        cls,cx,cy,bw,bh=map(float,line.split())
        boxes.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        labels.append(int(cls))
    return np.asarray(boxes).reshape(-1,4),np.asarray(labels)

def draw_errors(image_path,gt,gt_cls,pred,pred_cls,conf,out):
    # The outer channel is always inspected I. Visualization does not use pseudo-color.
    with Image.open(image_path) as im: base=im.convert("RGB").getchannel("R").convert("RGB")
    w,h=base.size
    canvas=Image.new("RGB",(w*2,h+30),"#152b39")
    canvas.paste(base,(0,30)); canvas.paste(base,(w,30))
    draw=ImageDraw.Draw(canvas); draw.text((6,7),"GROUND TRUTH",fill="white"); draw.text((w+6,7),"PREDICTIONS",fill="white")
    for offset,boxes,classes,scores,color in [(0,gt,gt_cls,None,"#35e291"),(w,pred,pred_cls,conf,"#ff8b51")]:
        for j,(box,cls) in enumerate(zip(boxes,classes)):
            x1,y1,x2,y2=box; label=CLASSES[int(cls)]
            if scores is not None: label+=f" {scores[j]:.2f}"
            draw.rectangle((x1+offset,y1+30,x2+offset,y2+30),outline=color,width=2)
            draw.text((x1+offset,max(30,y1+17)),label,fill=color,stroke_width=1,stroke_fill="black")
    canvas.save(out)

def _upsert(path, rows, keys):
    new=pd.DataFrame(rows)
    if path.exists():
        new=pd.concat([pd.read_csv(path),new],ignore_index=True)
    new.drop_duplicates(keys,keep="last").to_csv(path,index=False)

def evaluate_one(weights,data_yaml,model_name,seed,shift,output,img_size=640,batch=16,device="0"):
    from ultralytics import YOLO
    output=Path(output); dest=output/"evaluation"/f"{model_name}_s{seed}_shift{shift}"
    dest.mkdir(parents=True,exist_ok=True)
    detector=YOLO(str(weights))
    # Low confidence sweep is essential for AP; fixed-threshold report is separate.
    result=detector.val(data=str(Path(data_yaml).resolve()),split="test",imgsz=img_size,
                        batch=batch,device=device,conf=.001,iou=NMS_IOU,plots=True,
                        project=str(dest),name="ultralytics",exist_ok=True,workers=0,max_det=300)
    ap_by_id={int(k):float(v) for k,v in zip(result.box.ap_class_index,result.box.ap50)}
    p=Path(data_yaml).parent/"images/test"
    imgs=sorted(p.glob("*.png"))
    if not imgs: raise ValueError(f"No test images: {p}")
    matrix=np.zeros((BG+1,BG+1),dtype=int); errors=[]
    predicted=detector.predict(source=[str(i) for i in imgs],stream=True,imgsz=img_size,
                               batch=batch,device=device,conf=CONFIDENCE,iou=NMS_IOU,
                               verbose=False,max_det=300)
    for pred in predicted:
        image=Path(pred.path); h,w=pred.orig_shape
        gt,gt_classes=load_labels(p.parent.parent/"labels/test"/f"{image.stem}.txt",w,h)
        boxes=pred.boxes.xyxy.cpu().numpy(); classes=pred.boxes.cls.cpu().numpy().astype(int)
        conf=pred.boxes.conf.cpu().numpy()
        cm=match_objects(gt,gt_classes,boxes,classes); matrix+=cm
        mistakes=int(cm.sum()-np.trace(cm[:BG,:BG]))
        # Save first five deterministic error cases; not manually cherry-picked.
        if mistakes and len(errors)<5:
            name=f"error_{len(errors)+1}_{image.stem}.png"
            draw_errors(image,gt,gt_classes,boxes,classes,conf,dest/name)
            errors.append({"pair_id":image.stem,"error_events":mistakes,"file":name})
    labels=CLASSES+["background"]
    pd.DataFrame(matrix,index=labels,columns=labels).to_csv(dest/"confusion_matrix.csv")
    report=classification_report(matrix)
    report.to_csv(dest/"classification_report.csv",index=False)
    matrix_figure(matrix,dest/"confusion_matrix")
    (dest/"error_cases.json").write_text(json.dumps(errors,indent=2))
    row=dict(model=model_name,seed=seed,shift=shift,images=len(imgs),
             map50=float(result.box.map50),map50_95=float(result.box.map),
             precision=float(report.precision.mean()),recall=float(report.recall.mean()),
             macro_f1=float(report.f1.mean()),object_accuracy=object_accuracy(matrix),
             match_iou=MATCH_IOU,confidence=CONFIDENCE,img_size=img_size)
    _upsert(output/"metrics.csv",[row],["model","seed","shift"])
    _upsert(output/"per_class_ap.csv",
            [{"model":model_name,"seed":seed,"shift":shift,"class":name,
              "ap50":ap_by_id.get(k,0.0 if int(report.iloc[k].support)>0 else float("nan"))} for k,name in enumerate(CLASSES)],
            ["model","seed","shift","class"])
    print(json.dumps(row,indent=2))
    return row

def evaluate_all(prepared,runs,output,models,seeds,img_size,batch,device,shifts):
    for name in models:
        for seed in seeds:
            weights=Path(runs)/f"{name}_s{seed}"/"weights/best_map50.pt"
            if not weights.exists(): raise FileNotFoundError(weights)
            representation=MODELS[name][0]
            offsets=shifts if name=="template_transfer" else [0]
            for shift in offsets:
                variant=f"shift_{shift}" if shift else representation
                evaluate_one(weights,Path(prepared)/variant/"data.yaml",name,seed,shift,output,img_size,batch,device)
    aggregate_figures(output)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared",type=Path,default=Path("data/prepared"))
    ap.add_argument("--runs",type=Path,default=Path("runs"))
    ap.add_argument("--outputs",type=Path,default=Path("outputs"))
    ap.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    ap.add_argument("--seeds",nargs="+",type=int,default=[42,123,2026])
    ap.add_argument("--imgsz",type=int,default=640); ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--device",default="0"); ap.add_argument("--shifts",nargs="+",type=int,choices=SHIFTS,default=list(SHIFTS))
    a=ap.parse_args()
    evaluate_all(a.prepared,a.runs,a.outputs,a.models,a.seeds,a.imgsz,a.batch,a.device,a.shifts)

if __name__=="__main__":
    main()
