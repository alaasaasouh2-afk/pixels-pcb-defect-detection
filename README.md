# Pixels — Template-Guided Detection of Printed Circuit Board Defects

[![Phase III DOI 10.5281/zenodo.25880175](https://zenodo.org/badge/DOI/10.5281/zenodo.25880175.svg)](https://doi.org/10.5281/zenodo.25880175)

**UE Pattern Recognition · Phase III · Group 15**  
Alaa Saasouh and Arslan Saifi

On the official DeepPCB test set, adding the reference raised mean mAP@50 from **93.23% to 98.58%** across three training seeds. Shifting the reference four pixels right reduced the guided mean to 91.27%.

[Phase III notebook](https://colab.research.google.com/github/alaasaasouh2-afk/pixels-pcb-defect-detection/blob/main/notebooks/Pixels_Phase3_Final.ipynb) · [View on GitHub](notebooks/Pixels_Phase3_Final.ipynb) · [Figures and tables](outputs/phase3/README.md) · [Streamlit demo](https://pixels-pcb-defect-detection-lk4rg9b7yd2n47svp4xjr4.streamlit.app/)

## Research questions

1. Does an aligned, defect-free template improve detection over an image-only detector?
2. Which of the six defect classes benefit most?
3. How does performance change when the reference shifts to the right?

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) contains 1,500 inspection/template pairs (3,000 image files) with six box-annotated categories: open, short, mousebite, spur, spurious copper and pin hole. We preserve the official 500-pair test set and split the official trainval set by source group into 789 training and 211 validation pairs using seed 42. See [dataset information](docs/DATASET.md) and [dataset audit](outputs/phase3/dataset_audit.json).

| Split | Image pairs | Annotated defects |
|---|---:|---:|
| Training | 789 | 5,738 |
| Validation | 211 | 1,135 |
| Official test | 500 | 3,140 |
| **Total** | **1,500** | **10,013** |

[Counts by class](outputs/phase3/tables/01_dataset.csv) · [Split manifest](outputs/phase3/split_manifest.csv)

## Method

| Model | Three-channel input | Starting weights |
|---|---|---|
| image_scratch | [I, I, I] | Random YOLOv8n |
| image_transfer | [I, I, I] | COCO-pretrained YOLOv8n |
| template_transfer | [I, T, I] | Same COCO-pretrained YOLOv8n |

I denotes the inspection image and T its aligned reference. Both are 640 × 640 pixels. Horizontal and vertical flips apply to all three channels and the bounding boxes together. The two pretrained models differ only in their input channels.

## Experimental setup

We trained with AdamW at an initial learning rate of 0.001 and a batch size of 16 for up to 100 epochs. Early stopping used validation fitness with patience 20. Each test used the checkpoint with the highest validation mAP@50.

AP uses detections down to confidence 0.001. The object-level classification report uses confidence 0.25, non-maximum suppression IoU 0.70 and one-to-one matching at IoU 0.50. Event accuracy divides correctly classified matches by all matched and unmatched events.

![Three matched YOLOv8n configurations and their input channels](outputs/phase3/figures/01_method.png)

## Test results

Each entry gives the mean percentage ± one sample standard deviation in percentage points across seeds 42, 123 and 2026. All runs used the same 500 test pairs.

| YOLOv8n configuration | mAP@50 | mAP@50–95 | Macro F1 | Object-event accuracy |
|---|---:|---:|---:|---:|
| Image-only scratch | 89.52 ± 1.32 | 63.51 ± 2.20 | 83.80 ± 1.39 | 73.17 ± 2.34 |
| Image-only transfer | 93.23 ± 0.82 | 71.47 ± 1.01 | 89.25 ± 0.21 | 81.79 ± 0.59 |
| Template-guided transfer | 98.58 ± 0.10 | 77.33 ± 1.98 | 95.31 ± 0.96 | 92.83 ± 1.39 |

![Test performance with sample standard deviations across three seeds](outputs/phase3/figures/03_models.png)

### RQ1 · Effect of the reference

The aligned template improved mAP@50 for all three seeds. The [mean paired gain](outputs/phase3/tables/06_paired_pp.csv) was **5.35 percentage points**. For image-only detection, pretraining contributed 3.72 points. At confidence 0.25, guidance reduced mean misses from 129 to 31 per run. [Wrong-class matches](outputs/phase3/tables/12_errors.csv) increased from 60 to 77.

### RQ2 · Differences by defect class

Mean AP@50 improved in all six classes. [Short circuits and pin holes](outputs/phase3/tables/09_class_gain_pp.csv) gained the most, at 13.47 and 10.19 percentage points respectively. See the [classification results](outputs/phase3/tables/11_classification_summary_percent.csv) for precision, recall and F1.

### RQ3 · Sensitivity to alignment

We held the inspection image, labels and weights fixed and moved only the template. At 2 px, the guided detector averaged 97.13% mAP@50. At 4 px, it averaged 91.27%, below the image-only transfer baseline of 93.23%. The [five tested offsets](outputs/phase3/tables/07_shift_percent.csv) leave the exact crossover unknown.

![Mean guided detection performance as the reference moves right](outputs/phase3/figures/06_shift.png)

## Limitations and future work

The three seeds measure training variability on one fixed split. Some source groups occur in both development and test data. DeepPCB includes artificially introduced defects. Performance on unfamiliar board designs, defect-free boards and production images remains unverified. Future work should test other shift directions, rotations and automatic registration.

## Reproduce the study

Open the [final notebook](notebooks/Pixels_Phase3_Final.ipynb) and select **Run all**. The default mode runs on CPU. Change `MODE` in the first code cell only for an independent run.

| Mode | What it does |
|---|---|
| `review` | Recomputes 13 tables and 12 paper figures from the recorded data. No training or inference. |
| `evaluate` | Downloads DeepPCB and verifies all nine saved checkpoints before testing them under 21 conditions. |
| `train` | Repeats training for three configurations and three seeds on a GPU, then evaluates the results. |

See [setup and tests](docs/SETUP.md) for local installation, figure regeneration and the Streamlit application. [Experiment provenance](docs/EXPERIMENT_PROVENANCE.md) records dataset revisions, training interruptions and checkpoint selection.

## Repository guide

| Directory | Contents |
|---|---|
| [notebooks](notebooks/README.md) | Final notebook and the historical experiments |
| [src](src/) | Image composition, dataset preparation, training, evaluation and plots |
| [outputs](outputs/README.md) | Phase III tables, figures and measurements alongside the seed-42 archive |
| [runs](runs/) | Nine validation-selected checkpoints and run metadata |
| [frontend](frontend/) | Streamlit inspector and a paired DeepPCB sample |
| [tests](tests/) | Pipeline checks and CPU inference tests |
| [docs](docs/) | Setup, dataset, provenance and third-party notices |

## Citation and license

For the three-seed study, cite [Pixels v2.0.0 on Zenodo](https://doi.org/10.5281/zenodo.25880175). See [CITATION.cff](CITATION.cff) for citation metadata and the [GitHub release](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/releases/tag/v2.0.0) for the archived source. The [Phase II archive](https://doi.org/10.5281/zenodo.25499976) covers the original seed-42 study. The software is distributed under [AGPL-3.0](LICENSE).

DeepPCB was introduced by [Tang, He, Huang and Yang (2019)](https://doi.org/10.48550/arXiv.1902.06197). See the [third-party notices](docs/THIRD_PARTY_NOTICES.md) for the original MIT notice.

## Acknowledgment

AI assistance was used for code and documentation.
