# Frontend verification — 20 December 2026

Tested in a Linux CPU execution environment, using Python 3.12.16, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, Ultralytics 8.3.161 and Streamlit 1.68.0. All three checkpoints are identical to the selected checkpoints in the seed-42 full Colab experiment archive.

The Streamlit AppTest smoke test switched checkpoint selection, ran each model at confidence 0.25 and size 640, checked the displayed metrics and data tables, checked prediction persistence on reruns, and changed the reference shift to 16 pixels. All assertions passed. The example is original DeepPCB test pair 12000052.

| Model | Rightward shift | Predicted candidate defects |
|---|---:|---:|
| Image-only scratch | 0 | 11 |
| Image-only transfer | 0 | 9 |
| Template-guided transfer | 0 | 9 |
| Template-guided transfer | 16 | 20 |

Counts are predictions, not verified ground-truth defect counts. The test does not establish industrial accuracy. The Windows installation and visual browser interaction on the user's computer still need confirmation. No public hosting or GitHub publication was performed.

Run the test after installing the frontend dependencies with:
```bat
.venv\Scripts\python.exe tests/test_frontend.py
```
