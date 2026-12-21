# Pixels — Template-Guided Detection of Printed Circuit Board Defects

**UE Pattern Recognition · Phase II · Group 15**  
Alaa Saasouh and Arslan Saifi

We investigate how using an aligned, defect-free reference image affects printed circuit board (PCB) defect detection. The project compares three YOLOv8n model configurations using DeepPCB and includes a web application for testing the trained models.

![Paired example](outputs/figures/paired_example.png)

## Quick demonstration

Training the three models requires considerable computational time. The quick evaluation notebook loads the saved model checkpoints from release v1.0.0 and allows the user to test the detectors without repeating the training process. It runs inference on an included DeepPCB image pair and displays the recorded training curves and test results. The default demonstration runs on CPU without mounting Google Drive. Set `FULL_TEST = True` to run a fresh evaluation on the official 500-pair test set. The full training notebook is also available for reproducing the experiments.

- [Open quick evaluation in Colab](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/main/notebooks/Pixels_Quick_Evaluation.ipynb) ([executed notebook](notebooks/Pixels_Quick_Evaluation.ipynb))
- [Full training notebook](notebooks/Phase2_DeepPCB_Colab_Full_Training_Executed.ipynb) ([original Colab session](https://colab.research.google.com/drive/1vn2A6oHuqlHYv4rCKO90AimYkhc6CDb6?usp=sharing))
- [Live Streamlit PCB inspector](https://pixels-pcb-defect-detection-lk4rg9b7yd2n47svp4xjr4.streamlit.app/)
- [GitHub release v1.0.1](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/releases/tag/v1.0.1) · [Zenodo archive](https://doi.org/10.5281/zenodo.25499976)

## Research questions

1. Does template-guided input improve mAP@50 compared with the image-only pretrained detector?
2. How do improvements vary across the six defect categories?
3. How does template misalignment affect the guided detector's performance?

## Dataset and experimental design

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) contains 1,500 inspection/template pairs (3,000 image files) with six box-annotated categories: open, short, mousebite, spur, spurious copper and pin hole. We preserve the official 500-pair test set and split the official trainval set by source group into 789 training and 211 validation pairs using seed 42. See [dataset information](docs/DATASET.md) and [dataset audit](outputs/dataset_audit.json).

| Model | Three-channel input | Starting weights |
|---|---|---|
| image_scratch | [I, I, I] | Random YOLOv8n |
| image_transfer | [I, I, I] | COCO-pretrained YOLOv8n |
| template_transfer | [I, T, I] | Same COCO-pretrained YOLOv8n |

I is the inspected image, T the aligned template. Images are 640 × 640; Ultralytics normalizes pixel values, and training-only augmentation preserves paired geometry. The two transfer conditions isolate the input representation; the scratch control isolates the effect of transfer learning. Batch size 16, up to 100 epochs, patience 20. Validation mAP@50 selects the saved checkpoint; Ultralytics' built-in validation fitness controls early stopping. The official test set is used only after training.

## Completed Phase II experiment (seed 42)

The archived full-size experiment ran all three models and the four additional template-shift evaluations. The table summarizes the test-set performance of the three models. Only seed 42 is complete; the proposal's additional seeds 123 and 2026 are not included as completed experiments.

| Model | mAP@50 | mAP@50–95 | Macro-F1 | Object-event accuracy |
|---|---:|---:|---:|---:|
| Image-only scratch | 88.03% | 61.73% | 82.27% | 70.55% |
| Image-only transfer | 92.68% | 70.30% | 89.46% | 82.13% |
| Template-guided transfer | 98.58% | 79.61% | 95.60% | 93.24% |

![Model comparison](outputs/figures/model_comparison.png)

The guided model gains 5.90 percentage points of mAP@50 over the image-only transfer model for this seed; transfer gains 4.65 points over scratch. These are descriptive single-seed differences, not a significance claim.

![Reference misalignment](outputs/figures/misalignment.png)

Rightward reference translations of 0, 2, 4, 8 and 16 source pixels yield mAP@50 of 98.58%, 97.65%, 92.99%, 70.05% and 50.98%, respectively. The same frozen guided checkpoint, inspected images and labels are used for every shift.

For a multi-object detector, whole-image classification accuracy is not appropriate. The custom object-event accuracy counts correct one-to-one matches divided by all matched and unmatched object events, at confidence 0.25 and match IoU 0.50. True-negative pixels are excluded from this object-level metric. Ranked detection AP uses low-confidence predictions. See saved classification reports, confusion matrices, error examples and plots in `outputs/evaluation/`; the full metric table is `outputs/metrics.csv`.

## Repository contents

- `src/` — data preparation, input composition, training, evaluation and plotting.
- `notebooks/` — executed quick evaluation, full-training Colab notebook and earlier smoke test.
- `runs/` — selected checkpoints and original run metadata for the three seed-42 models.
- `outputs/` — measured metrics, dataset audit, training/validation figures and evaluation artifacts.
- `frontend/` — Streamlit inspection interface and attributed demo pair.
- `tests/` — pipeline unit tests and frontend inference smoke test.
- `docs/` — provenance, dataset and third-party notices, local frontend verification.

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

## Reproduce the experiments

The executed full notebook is `notebooks/Phase2_DeepPCB_Colab_Full_Training_Executed.ipynb`. Its saved outputs are from the original Colab session, and some evaluation cells have no saved display output. The separate archived CSVs, figures and checkpoints are the complete result evidence. The Colab notebook mounts Google Drive; choose a GPU runtime and configure a **new** project directory for a fresh run instead of overwriting the evidence. The one-epoch 320 px smoke notebook is historical feasibility evidence using an earlier training script; the preliminary smoke-test metrics are excluded from the final comparison.

For local reproduction, install Python 3.11 or 3.12, a compatible PyTorch and torchvision build (CUDA recommended for training; see https://pytorch.org/get-started/locally/), and the requirements. In the activated environment, from the repository root:

```bash
pip install -r requirements.txt
git clone https://github.com/tangsanli5201/DeepPCB.git data/raw/DeepPCB
git -C data/raw/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
python -m unittest discover -s tests -p test_pipeline.py -v
python -m src.prepare --raw data/raw/DeepPCB --prepared data/prepared --outputs reproduction/outputs
python -m src.train --prepared data/prepared --runs reproduction/runs --outputs reproduction/outputs --seeds 42 --epochs 100 --imgsz 640 --batch 16 --device 0
python -m src.evaluate --prepared data/prepared --runs reproduction/runs --outputs reproduction/outputs --seeds 42 --imgsz 640 --batch 16 --device 0
```

The separate reproduction directory protects the original results. Numerical results may vary with hardware and runtime versions. To extend the study, train seeds 123 and 2026 using the same settings; evaluate all seeds only after their runs complete. The frontend uses the saved model checkpoints directly. See [experiment provenance](docs/EXPERIMENT_PROVENANCE.md) for the actual versions and validation choices.

## Limitations and attribution

The benchmark includes artificially generated defects and some source-board groups appear in both official trainval and test. Exact pair hashes do not overlap, but this does not establish generalization to unseen PCB designs. Template alignment, real-world lighting and defect-free boards require further evaluation. This was a single-seed experiment; additional runs are needed for variability and robustness estimates.

DeepPCB is attributed to Tang, He, Huang and Yang (2019), [paper](https://doi.org/10.48550/arXiv.1902.06197), with the original MIT notice in [third-party notices](docs/THIRD_PARTY_NOTICES.md). The trained YOLO-based software package includes the AGPL-3.0 license. Raw dataset files and generated caches are excluded from the repository. The Phase II implementation and experimental results are archived on [Zenodo](https://doi.org/10.5281/zenodo.25499976) (release v1.0.1). The [original experimental snapshot](https://doi.org/10.5281/zenodo.25494580) remains available.

AI tools assisted with code development and documentation. We have reviewed and tested the implementation and remain responsible for verifying the work and following course academic-integrity requirements.
