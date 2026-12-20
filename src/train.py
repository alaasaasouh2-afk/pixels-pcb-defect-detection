"""Train CNN detectors using one fixed split and matched hyperparameters."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from .config import MODELS, SEEDS
from .plots import training_curves
from .evaluate import object_accuracy

def train_one(prepared,runs,outputs,name,seed,epochs=100,img_size=640,batch=16,device="0",patience=20):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.torch_utils import strip_optimizer
    SETTINGS.update({"wandb":False,"tensorboard":False,"mlflow":False})
    torch.manual_seed(seed)
    representation,starting_weights=MODELS[name]
    dest=Path(runs).resolve()/f"{name}_s{seed}"
    from ultralytics.data.augment import Albumentations
    # Disable optional photometric transforms for every representation.
    Albumentations.__call__ = lambda self, labels: labels
    resume_path = dest/"weights/last.pt"
    resuming = dest.exists()
    if resuming and not resume_path.is_file():
        raise RuntimeError(f"Incomplete run without last.pt: {dest}. Preserve it elsewhere before restarting.")
    data=Path(prepared)/representation/"data.yaml"
    if not data.is_file(): raise FileNotFoundError(data)
    expected={"model":name,"seed":seed,"epochs_max":epochs,"img_size":img_size,"batch":batch}
    manifest=dest/"requested.json"
    if resuming:
        if not manifest.exists() or json.loads(manifest.read_text()) != expected:
            raise RuntimeError(f"Resume settings missing or different: {dest}")
        # Only load checkpoints created by this notebook in your own Drive.
        state=torch.load(resume_path,map_location="cpu",weights_only=False)
        if state.get("optimizer") is None or state.get("epoch",-1)<0:
            raise RuntimeError("last.pt is finalized or not resumable; inspect saved run before restarting.")
        resume_epoch=int(state["epoch"])+1
        del state
    else:
        resume_epoch=0
    model=YOLO(str(resume_path) if resuming else starting_weights)
    model.info()
    best={"score":-1.0,"epoch":None}
    rows=[]
    if resuming:
        history=dest/"validation_accuracy.csv"
        selection=dest/"best_map50.json"
        if not history.exists() or not selection.exists() or not (dest/"weights/best_map50.pt").exists():
            raise RuntimeError("Resume metadata incomplete; inspect run before restarting.")
        with history.open() as f:
            rows=[float(r["object_accuracy"]) for r in csv.DictReader(f)]
        best=json.loads(selection.read_text())
        if len(rows)!=resume_epoch or best["epoch"]>resume_epoch:
            raise RuntimeError("Checkpoint and validation history disagree; inspect run before restarting.")
    def record_manifest(trainer):
        (Path(trainer.save_dir)/"requested.json").write_text(json.dumps(expected,indent=2))
    def force_matrix(validator):
        # Default Ultralytics saves plots only near final epochs. Enable confusion
        # matrix computation every epoch to obtain a genuine validation accuracy curve.
        if validator.training: validator.args.plots=True
    def record_matrix(validator):
        if not validator.training: return
        cm=np.asarray(validator.confusion_matrix.matrix)
        rows.append(object_accuracy(cm.T))
    def select_checkpoint(trainer):
        # on_model_save occurs AFTER last.pt is written. Use validation mAP50
        # (the research endpoint), not default weighted fitness, to select weights.
        score=float(trainer.metrics["metrics/mAP50(B)"])
        if score>best["score"]:
            best.update(score=score,epoch=int(trainer.epoch)+1)
            shutil.copy2(trainer.last,Path(trainer.save_dir)/"weights/best_map50.pt")
        if len(rows):
            with (Path(trainer.save_dir)/"validation_accuracy.csv").open("w",newline="") as f:
                w=csv.writer(f); w.writerow(["epoch","object_accuracy"])
                w.writerows(enumerate(rows,1))
        (Path(trainer.save_dir)/"best_map50.json").write_text(json.dumps(best,indent=2))
    model.add_callback("on_train_start",record_manifest)
    model.add_callback("on_val_start",force_matrix)
    model.add_callback("on_val_end",record_matrix)
    model.add_callback("on_model_save",select_checkpoint)
    if resuming:
        model.train(resume=True,device=device)
    else:
        model.train(data=str(data.resolve()),project=str(Path(runs).resolve()),name=dest.name,
                exist_ok=False,epochs=epochs,imgsz=img_size,batch=batch,device=device,
                workers=0,seed=seed,deterministic=True,optimizer="AdamW",lr0=.001,
                patience=patience,pretrained=(starting_weights.endswith(".pt")),
                # Spatial transforms apply to all 3 channels and labels together.
                fliplr=.5,flipud=.5,degrees=0,translate=0,scale=0,shear=0,perspective=0,
                hsv_h=0,hsv_s=0,hsv_v=0,mosaic=0,mixup=0,copy_paste=0,
                bgr=0,cutmix=0,close_mosaic=0,plots=True,amp=(device!="cpu"),
                save=True,cache=False,val=True,verbose=True)
    checkpoint=dest/"weights/best_map50.pt"
    if not checkpoint.exists(): raise RuntimeError("No best mAP50 checkpoint; inspect validation output.")
    strip_optimizer(checkpoint)
    figout=Path(outputs)/"figures/training"/dest.name
    training_curves(dest,figout)
    (dest/"completed.json").write_text(json.dumps({"model":name,"seed":seed,"epochs_max":epochs,"img_size":img_size,"batch":batch,"best_map50":best},indent=2))
    return checkpoint

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared",type=Path,default=Path("data/prepared"))
    ap.add_argument("--runs",type=Path,default=Path("runs"))
    ap.add_argument("--outputs",type=Path,default=Path("outputs"))
    ap.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    ap.add_argument("--epochs",type=int,default=100); ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--batch",type=int,default=16); ap.add_argument("--device",default="0")
    ap.add_argument("--patience",type=int,default=20)
    a=ap.parse_args()
    for name in a.models:
        for seed in a.seeds:
            train_one(a.prepared,a.runs,a.outputs,name,seed,a.epochs,a.imgsz,a.batch,a.device,a.patience)

if __name__=="__main__":
    main()
