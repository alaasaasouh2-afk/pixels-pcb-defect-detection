# Pixels — Template-Guided Detection of Printed Circuit Board Defects

**UE Pattern Recognition · Phase III · Group 15**  
Alaa Saasouh and Arslan Saifi

How much does an aligned reference image help a detector find PCB defects? On the official DeepPCB test set, adding the reference raised mean mAP@50 from **93.23% to 98.58%** across three training seeds. Shifting the reference four pixels right reduced the guided mean to 91.27%.

[Phase III notebook](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/phase3/notebooks/Phase3_DeepPCB_Multi_Seed_Executed.ipynb) · [Executed copy](notebooks/Phase3_DeepPCB_Multi_Seed_Executed.ipynb) · [Figures and tables](outputs/phase3/README.md) · [Streamlit demo](https://pixels-pcb-defect-detection-lk4rg9b7yd2n47svp4xjr4.streamlit.app/)

## Experimental design

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) contains 1,500 inspection/template pairs (3,000 image files) with six box-annotated categories: open, short, mousebite, spur, spurious copper and pin hole. We preserve the official 500-pair test set and split the official trainval set by source group into 789 training and 211 validation pairs using seed 42. See [dataset information](docs/DATASET.md) and [dataset audit](outputs/dataset_audit.json).

| Model | Three-channel input | Starting weights |
|---|---|---|
| image_scratch | [I, I, I] | Random YOLOv8n |
| image_transfer | [I, I, I] | COCO-pretrained YOLOv8n |
| template_transfer | [I, T, I] | Same COCO-pretrained YOLOv8n |

I is the inspected image, T the aligned template. Images are 640 × 640; Ultralytics normalizes pixel values, and training-only augmentation preserves paired geometry. The two transfer conditions isolate the input representation; the scratch control isolates the effect of transfer learning. Batch size 16, up to 100 epochs, patience 20. Validation mAP@50 selects the saved checkpoint; Ultralytics' built-in validation fitness controls early stopping. The official test set is used only after training.

![Three matched YOLOv8n configurations and their input channels](outputs/phase3/figures/01_method.png)

## Test results

Each entry gives the mean percentage ± one sample standard deviation in percentage points across seeds 42, 123 and 2026. All runs used the same 500 test pairs.

| YOLOv8n configuration | mAP@50 | mAP@50–95 | Macro F1 | Object-event accuracy |
|---|---:|---:|---:|---:|
| Image-only scratch | 89.52 ± 1.32 | 63.51 ± 2.20 | 83.80 ± 1.39 | 73.17 ± 2.34 |
| Image-only transfer | 93.23 ± 0.82 | 71.47 ± 1.01 | 89.25 ± 0.21 | 81.79 ± 0.59 |
| Template-guided transfer | 98.58 ± 0.10 | 77.33 ± 1.98 | 95.31 ± 0.96 | 92.83 ± 1.39 |

![Test performance with sample standard deviations across three seeds](outputs/phase3/figures/03_models.png)

### Does template guidance improve detection?

Guidance improved mAP@50 in every seed. The [mean paired gain](outputs/phase3/tables/06_paired_pp.csv) was 5.35 percentage points. Pretraining alone improved image-only mAP@50 by 3.72 points. At the fixed operating threshold, guidance reduced average misses from 129 to 31 per run, while [wrong-class matches](outputs/phase3/tables/12_errors.csv) rose from 60 to 77.

### Which defects benefit most?

Mean AP@50 improved in all six categories. [Short circuits and pin holes](outputs/phase3/tables/09_class_gain_pp.csv) showed the largest gains at 13.47 and 10.19 percentage points respectively.

### How sensitive is the detector to alignment?

For each guided checkpoint we held the inspection image and labels fixed. Rightward shifts of 0, 2, 4, 8 and 16 pixels yielded mean mAP@50 of 98.58%, 97.13%, 91.27%, 68.11% and 49.53%. Four pixels was the first tested shift below the image-only transfer mean.

![Mean guided detection performance as the reference moves right](outputs/phase3/figures/06_shift.png)

## Reproduce the study

1. **Inspect the evidence.** Review [all 21 conditions](outputs/phase3/metrics.csv), [classification summaries](outputs/phase3/tables/11_classification_summary_percent.csv) and [checkpoint selection](outputs/phase3/tables/13_epochs.csv). The nine [run folders](runs/) each contain a validation-selected `weights/best_map50.pt`.
2. **Rebuild the paper figures.** In a separate Python environment, run the following from the repository root. The script regenerates the derived tables and figures in place.

```bash
python -m pip install -r outputs/phase3/requirements.txt
python outputs/phase3/build.py
```

3. **Repeat the GPU experiments.** Open the [Phase III notebook](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/phase3/notebooks/Phase3_DeepPCB_Multi_Seed_Executed.ipynb) and choose an empty Google Drive directory for a fresh run. To evaluate existing weights, first copy the six complete seed-123 and seed-2026 run directories into the chosen directory under `runs/`. Confirm Cell 5 reports all six as completed. Cell 6 imports the archived seed-42 results. See [experiment provenance](docs/EXPERIMENT_PROVENANCE.md) for the pinned revisions and restart behavior.

## Demonstration and Phase II archive

The [quick evaluation notebook](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/phase3/notebooks/Pixels_Quick_Evaluation.ipynb) reproduces the archived seed-42 experiment. The Phase III Streamlit dashboard compares all three seeds and shows how template shifts affect detection. The inspection tab lets you choose a model and seed. The [original training notebook](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/phase3/notebooks/Phase2_DeepPCB_Colab_Full_Training_Executed.ipynb), [Phase II metrics](outputs/metrics.csv), [release v1.0.1](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/releases/tag/v1.0.1) and [Phase II Zenodo record](https://doi.org/10.5281/zenodo.25499976) preserve the original experiment.

## Streamlit Community Cloud

Set the entry point to `frontend/app.py`. Community Cloud installs Python packages from the root [requirements.txt](requirements.txt) and Linux system libraries from [packages.txt](packages.txt). The cloud environment resolves PyTorch and torchvision for its Python runtime. The Windows CPU installation instructions below apply only to local use.

## Run the inspection frontend (Windows)

Extract the repository, install Python 3.12, and double-click `START_PIXELS_WINDOWS.cmd`. The first run creates a virtual environment and downloads CPU dependencies. The local app opens at http://localhost:8501. Select a trained checkpoint, use the included paired example or upload your own images, and click Detect defects. For guided mode a corresponding aligned reference is required. No training or GPU is needed for inference.

Manual alternative, from Command Prompt in the repository root:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1
```

The app is a prototype, not a production inspection system. Use trusted supplied checkpoints only; PyTorch model files can contain executable serialized objects.

## Limitations and attribution

The three seeds measure training variability on one fixed split. Some source groups occur in both development and test data. DeepPCB includes artificially introduced defects. Performance on unfamiliar board designs, defect-free boards and production images remains unverified. Future work should test other shift directions, rotations and automatic registration.

DeepPCB is attributed to Tang, He, Huang and Yang (2019), [paper](https://doi.org/10.48550/arXiv.1902.06197), with the original MIT notice in [third-party notices](docs/THIRD_PARTY_NOTICES.md). The trained YOLO-based software package includes the AGPL-3.0 license. Raw dataset files and generated caches are excluded from the repository. The Phase II implementation and experimental results are archived on [Zenodo](https://doi.org/10.5281/zenodo.25499976) (release v1.0.1). The [original experimental snapshot](https://doi.org/10.5281/zenodo.25494580) remains available.

AI tools assisted with code development and documentation. We have reviewed and tested the implementation and remain responsible for verifying the work and following course academic-integrity requirements.
