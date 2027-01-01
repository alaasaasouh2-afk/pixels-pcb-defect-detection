# DeepPCB Dataset

Original repository: https://github.com/tangsanli5201/DeepPCB  
Paper: Tang, He, Huang & Yang (2019), *Online PCB Defect Detector On A New PCB Defect Dataset*, https://doi.org/10.48550/arXiv.1902.06197

Our experiments use the original paired DeepPCB dataset to retain the reference images required for template-guided detection. Download and extract the GitHub source ZIP or clone the repository. The original repository carries an MIT license; the full raw dataset is not redistributed in this project. One attributed official-test example pair is included for the interface demonstration. The example figures are derived from the original dataset; the original license notice is included in [third-party notices](THIRD_PARTY_NOTICES.md).

- 1,500 inspection/template pairs; 3,000 images; 640 × 640 aligned, binarized source patches.
- Six box-annotated defects; multiple defects may occur in one inspection.
- Official manifests: `PCBData/trainval.txt` (1,000) and `PCBData/test.txt` (500).
- Source class IDs 1–6 map to YOLO indices 0–5 in this order: open, short, mousebite, spur, spurious copper, pin hole.
- Some defects were artificially added by the dataset authors. Consequently this is a benchmark, not a production validation.
- The original trainval set is divided using a group-aware seeded holdout near 20%. We retain the official test set. Our dataset split consists of **789 training, 211 validation and 500 test pairs**. Some source groups occur in the official training and test sets. Exact paired-image hashes did not overlap across these splits, but this does not eliminate similar-design leakage or establish generalization to new board types.
- The original paper's evaluation threshold is different from our fixed IoU .50 endpoint; published numbers must not be directly compared without harmonizing protocols.

See `outputs/dataset_audit.json` and `outputs/split_manifest.csv` for the reproducible counts.

Verified source revision: `08e98c4db5922613fb97176eb3d6497d48260cb1`.
Downloaded master ZIP SHA-256: `188ce2f58e0d53081ef8559263e34d745ac1d5e2f46e875002f5de68d8cc43dd`. The fixed revision archive may have different ZIP metadata.
Official YOLOv8n preload SHA-256: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
