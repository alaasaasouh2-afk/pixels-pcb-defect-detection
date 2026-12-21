# Phase II experiment provenance

This repository packages the completed seed-42 study. It preserves the final archived implementation and measured outputs from `phase2_full_outputs.zip` and our executed training notebooks. The reported results were obtained from our original training and evaluation runs.

- Dataset: official DeepPCB revision 08e98c4db5922613fb97176eb3d6497d48260cb1.
- 1,500 pairs and 10,013 annotations; train/validation/test 789/211/500 pairs.
- Colab GPU training: Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.3.161, 640 px, batch size 16, seed 42, maximum 100 epochs. See outputs/run_environment.json.
- All six embedded source-module cells in the full notebook match the archived source text. The original executable cells and experimental outputs are preserved. Its saved evaluation logs are incomplete, and later display cells contain no saved output. The complete artifact archive supplies all seven evaluated conditions, including their numeric metrics, figures and classification reports.
- The preliminary smoke-test notebook retains its original code and outputs. It used one epoch, 320 px and an earlier training-module version; it is not a substitute for final evaluation.
- Checkpoints are the original validation-selected best_map50.pt files, with their training settings, history and completion metadata under runs/. Early stopping is based on Ultralytics validation fitness; final checkpoint selection is by validation mAP@50.
- Seeds 123 and 2026 are planned for future experiments and have not been trained. The single-seed results do not support reporting three-seed mean/std, statistical significance or industrial generalizability.
- Streamlit exercises the actual trained weights, without fitting a new model. The included sample pair belongs to the original official test set. Predicted candidate counts are not ground-truth counts or evaluation scores.
- Trained checkpoints and experimental result files are unchanged. Documentation, non-functional source wording, requirements and repository organization were updated to support reproducibility. The implementation and experimental results are available through [GitHub](https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection) and [Zenodo](https://doi.org/10.5281/zenodo.25499976). An interactive [Streamlit application](https://pixels-pcb-defect-detection-lk4rg9b7yd2n47svp4xjr4.streamlit.app/) is also available for testing the trained models.
