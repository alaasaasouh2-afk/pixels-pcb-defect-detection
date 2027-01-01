# Experiment provenance

## Phase III replication

[Zenodo DOI 10.5281/zenodo.25880175](https://doi.org/10.5281/zenodo.25880175) identifies [release v2.0.0](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/releases/tag/v2.0.0) at commit `715c72a`. This archive includes the nine selected checkpoints, the consolidated notebook and the three-seed evaluation records.

The [consolidated notebook](../notebooks/Pixels_Phase3_Final.ipynb) rebuilds the reported results from measurements. Its optional training mode repeats all nine runs.

The [original experiment notebook](../notebooks/Phase3_DeepPCB_Multi_Seed_Executed.ipynb) pins the [Phase II code](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/tree/47b61bc1104372a97fc6bf138bbec64f61c01e59) and DeepPCB revision `08e98c4db5922613fb97176eb3d6497d48260cb1`. The split seed remains 42. Only the training seed varies. The notebook checks the split manifest and the pretrained file digest before training.

The final execution reused six completed runs and reevaluated their validation-selected checkpoints. Earlier Colab sessions resumed image scratch for seeds 123 and 2026 and template transfer for seed 123. These runs have continuous recorded epochs. Resumption can change the stochastic training trajectory. The [training histories](../outputs/phase3/training/) preserve the recorded runs.

Each seed contributes three aligned conditions and four additional rightward shifts of the frozen guided detector. Across the three seeds this gives 21 conditions and 126 class AP values. Seed 42 comes from the Phase II archive. The official 500 pairs are reused throughout.

## Evaluation and reporting

AP uses ranked detections. The object-level report uses confidence 0.25, NMS IoU 0.70 and one-to-one matching at IoU 0.50. Event accuracy divides correctly classified matches by all matches plus missed objects and unmatched predictions. Macro F1 averages the six class F1 scores. The [publication script](../outputs/phase3/build.py) computes sample SD across seeds and sums aligned confusion matrices for display. The current [diagnostic plot](../src/plots.py) and final notebook also use sample SD for multiple seeds and omit the error bar for one seed. The original pinned training code used population SD in its diagnostic model comparison. This affects the displayed spread only. The underlying measurements and published tables are unchanged. Use the [publication figures](../outputs/phase3/Figures.pdf) for the report.

In the original multi-seed notebook, cell 9 replaces the compact results ZIP. Preserve any earlier copy before running it. Back up weights separately. For interrupted training, keep the original run directory and its resumable last.pt plus metadata. The published best_map50.pt is for evaluation. Use a fresh directory to repeat training independently.

## Phase II archive (seed 42)

The [v1.0.1 archive](https://doi.org/10.5281/zenodo.25499976) preserves the seed-42 implementation and measurements. The [earlier snapshot](https://doi.org/10.5281/zenodo.25494580) is retained for version history.

- Dataset: official DeepPCB revision 08e98c4db5922613fb97176eb3d6497d48260cb1.
- 1,500 pairs and 10,013 annotations; train/validation/test 789/211/500 pairs.
- Colab GPU training: Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.3.161, 640 px, batch size 16, seed 42, maximum 100 epochs. See outputs/run_environment.json.
- All six embedded source-module cells in the full notebook match the archived source text. The original executable cells and experimental outputs are preserved. Its saved evaluation logs are incomplete, and later display cells contain no saved output. The complete artifact archive supplies all seven evaluated conditions, including their numeric metrics, figures and classification reports.
- The preliminary smoke-test notebook retains its original code and outputs. It used one epoch, 320 px and an earlier training-module version; it is not a substitute for final evaluation.
- Checkpoints are the original validation-selected best_map50.pt files, with their training settings, history and completion metadata under runs/. Early stopping is based on Ultralytics validation fitness; final checkpoint selection is by validation mAP@50.
- Streamlit exercises the actual trained weights, without fitting a new model. The included sample pair belongs to the original official test set. Predicted candidate counts are not ground-truth counts or evaluation scores.

## Local seed-42 reproduction

Choose a fresh output directory when repeating training. Historical notebooks may reuse existing Google Drive files.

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

The separate reproduction directory protects the original results. Numerical results may vary with hardware and runtime versions. The frontend uses the saved model checkpoints directly.
