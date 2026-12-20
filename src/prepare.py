"""Convert original DeepPCB data to paired YOLO inputs; preserve official holdout."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
import yaml

from .config import CLASSES, SHIFTS, SPLIT_SEED
from .imaging import load_gray, compose, yolo_box


@dataclass
class Pair:
    uid: str
    group: str
    inspected: Path
    template: Path
    annotation: Path
    boxes: list
    width: int
    height: int
    digest: str
    split: str = ""


def find_dataset(root):
    """Find the original dataset root, including Kaggle nested wrappers."""
    root = Path(root).resolve()
    matches = sorted({p.parent for p in root.rglob("trainval.txt")
                      if (p.parent / "test.txt").is_file()})
    if len(matches) != 1:
        raise ValueError(f"Need exactly one directory with trainval.txt and test.txt. Found {matches}. "
                         "Attach original DeepPCB, not a detection-only preconverted copy.")
    return matches[0]


def parse_boxes(path, width, height):
    boxes = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = re.split(r"[\s,]+", line.strip())
        if len(fields) != 5:
            raise ValueError(f"Invalid annotation {path}:{line_no}")
        x1, y1, x2, y2, raw_cls = map(int, fields)
        if not (1 <= raw_cls <= 6 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid class or box {path}:{line_no}: {line}")
        boxes.append([x1, y1, x2, y2, raw_cls - 1])
    return boxes


def parse_split(path):
    # Official manifests may contain paths to both image and annotation.
    # Extract the unique numerical/image basename, independent of folder separators.
    ids = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        candidates = set(re.findall(r"(?<![\w])([0-9]{6,})(?:_test|_temp)?\.(?:jpg|jpeg|png|txt)\b",
                                    line, flags=re.I))
        if not candidates:
            # Some exports contain bare numeric IDs.
            candidates = set(re.findall(r"(?<![\w])([0-9]{6,})(?![\w])", line))
        if len(candidates) != 1:
            raise ValueError(f"Cannot identify one pair in {path}: {line}")
        ids.append(candidates.pop())
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {path}")
    return ids


def read_pairs(root, strict=True):
    base = find_dataset(root)
    def index(pattern, suffix):
        result = {}
        for p in base.rglob(pattern):
            key = p.stem.removesuffix(suffix)
            if key in result:
                raise ValueError(f"Duplicate file stem: {key}")
            result[key] = p
        return result
    inspected = index("*_test.*", "_test")
    templates = index("*_temp.*", "_temp")
    annotations = {p.stem: p for p in base.rglob("*.txt") if p.stem.isdigit()}
    train, test = parse_split(base/"trainval.txt"), parse_split(base/"test.txt")
    if set(train) & set(test):
        raise ValueError("Official manifest overlap.")
    if strict and (len(train),len(test)) != (1000,500):
        raise ValueError(f"Expected original 1000/500 split; got {len(train)}/{len(test)}.")
    rows = []
    for split, ids in (("trainval", train), ("test", test)):
        for uid in ids:
            if uid not in inspected or uid not in templates or uid not in annotations:
                raise FileNotFoundError(f"Missing inspected/template/annotation for {uid}")
            i, t, a = inspected[uid], templates[uid], annotations[uid]
            ig, tg = load_gray(i), load_gray(t)
            if ig.shape != tg.shape:
                raise ValueError(f"Pair dimension mismatch: {uid}")
            h, w = ig.shape
            group = next((p for p in i.parts if re.fullmatch(r"group\d+", p, re.I)), None)
            if group is None:
                raise ValueError(f"Cannot infer source group from {i}")
            digest = hashlib.sha256(ig.tobytes()+tg.tobytes()).hexdigest()
            rows.append(Pair(uid,group,i,t,a,parse_boxes(a,w,h),w,h,digest,split))
    return rows, base


def choose_validation(rows, seed=SPLIT_SEED, fraction=.20):
    """Choose reproducible group holdout near 20%, using trainval labels only."""
    eligible=[r for r in rows if r.split=="trainval"]
    groups=[r.group for r in eligible]
    if len(set(groups)) < 2:
        raise ValueError("Need at least two source groups in official trainval.")
    n=len(eligible)
    counts=np.array([np.bincount([b[4] for b in r.boxes], minlength=6) for r in eligible])
    total=counts.sum(0)
    best=None
    for tr,va in GroupShuffleSplit(n_splits=256,test_size=fraction,random_state=seed).split(np.zeros(n),groups=groups):
        trc, vac=counts[tr].sum(0),counts[va].sum(0)
        # Penalize missing classes first, then image count and class proportion.
        missing=int(((trc==0)|(vac==0))[(total>0)].sum())
        score=(missing, abs(len(va)/n-fraction)+np.mean(np.abs(vac/np.maximum(total,1)-fraction)))
        if best is None or score<best[0]:
            best=(score,tr,va)
    _,tr,va=best
    for idx in tr: eligible[idx].split="train"
    for idx in va: eligible[idx].split="val"
    return rows


def audit(rows, dest):
    dest.mkdir(parents=True,exist_ok=True)
    groups={s:{r.group for r in rows if r.split==s} for s in ("train","val","test")}
    hashes={s:{r.digest for r in rows if r.split==s} for s in groups}
    if groups["train"] & groups["val"] or hashes["train"] & hashes["val"]:
        raise ValueError("Training/validation leakage detected.")
    summary={"pairs":{s:sum(r.split==s for r in rows) for s in groups},
             "group_counts":{s:len(v) for s,v in groups.items()},
             "train_test_groups":sorted(groups["train"] & groups["test"]),
             "val_test_groups":sorted(groups["val"] & groups["test"]),
             "train_test_exact_pairs":len(hashes["train"] & hashes["test"]),
             "val_test_exact_pairs":len(hashes["val"] & hashes["test"]),
             "class_counts":{s:{name:sum(b[4]==k for r in rows if r.split==s for b in r.boxes)
                                for k,name in enumerate(CLASSES)} for s in groups}}
    (dest/"dataset_audit.json").write_text(json.dumps(summary,indent=2))
    with (dest/"split_manifest.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["pair_id","source_group","split","width","height","defects","pair_sha256"])
        for r in rows: w.writerow([r.uid,r.group,r.split,r.width,r.height,len(r.boxes),r.digest])
    print(json.dumps(summary,indent=2))
    return summary


def write_yaml(folder, name="data.yaml"):
    # Absolute dataset path; regenerate after moving work directory.
    data={"path":str(folder.resolve()),"train":"images/train",
          "val":"images/val","test":"images/test","names":dict(enumerate(CLASSES))}
    path=folder/name
    path.write_text(yaml.safe_dump(data,sort_keys=False))
    return path


def materialize(rows, target, shifts=SHIFTS):
    variants=[("image",0),("template",0)]+[(f"shift_{s}",s) for s in shifts if s]
    for name,shift in variants:
        folder=target/name
        for part in ("train","val","test"):
            (folder/"images"/part).mkdir(parents=True,exist_ok=True)
            (folder/"labels"/part).mkdir(parents=True,exist_ok=True)
        for row in rows:
            if shift and row.split!="test": continue
            i=load_gray(row.inspected)
            t=None if name=="image" else load_gray(row.template)
            im=compose(i,t,shift)
            Image.fromarray(im).save(folder/"images"/row.split/f"{row.uid}.png")
            label=folder/"labels"/row.split/f"{row.uid}.txt"
            label.write_text("".join(f"{b[0]} "+" ".join(f"{x:.8f}" for x in b[1:])+"\n"
                                      for b in (yolo_box(b,row.width,row.height) for b in row.boxes)))
        if shift:
            # val API needs train/val keys even when split='test'; point to aligned sets.
            data={"path":str(folder.resolve()),"train":str((target/"template/images/train").resolve()),
                  "val":str((target/"template/images/val").resolve()),"test":"images/test",
                  "names":dict(enumerate(CLASSES))}
            (folder/"data.yaml").write_text(yaml.safe_dump(data,sort_keys=False))
        else:
            write_yaml(folder)


def prepare(raw, target, outputs, strict=True):
    from .plots import dataset_figures
    rows,base=read_pairs(raw,strict)
    rows=choose_validation(rows)
    summary=audit(rows,outputs)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Prepared output already exists: {target}. Use a fresh directory to avoid stale data.")
    materialize(rows,target)
    dataset_figures(rows,summary,outputs)
    return rows,summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--prepared",type=Path,default=Path("data/prepared"))
    ap.add_argument("--outputs",type=Path,default=Path("outputs"))
    a=ap.parse_args()
    prepare(a.raw,a.prepared,a.outputs)

if __name__=="__main__":
    main()
