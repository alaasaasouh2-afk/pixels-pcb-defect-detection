# Phase III frontend verification

The Streamlit AppTest passed on 1 January 2027 in a Linux CPU environment with Python 3.12, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, Ultralytics 8.3.161 and Streamlit 1.68.0.

## Predictions on DeepPCB pair 12000052

Candidate counts at confidence 0.25, inference size 640 and zero shift are shown below. These are predictions on one example. Use the full test-set metrics for comparisons of model quality.

| Model | Seed 42 | Seed 123 | Seed 2026 |
|---|---:|---:|---:|
| Image-only scratch | 11 | 9 | 9 |
| Image-only transfer | 9 | 9 | 10 |
| Template-guided transfer | 9 | 10 | 9 |

Shifting the reference 16 pixels right changed the seed-42 template-guided count from 9 to 20.

## Coverage

The test exercised all nine checkpoints, the default selection, persistence on rerun, clearing stale predictions after model, seed, shift or threshold changes, and disabling detection when uploads are absent. It checked all three aligned mAP@50 summaries and the 21-row results table.

Run from the repository root after installing the frontend dependencies.

```sh
python tests/test_frontend.py
```

The hosted app also returned nine candidates on the bundled guided example at seed 42. The automated test covers the example workflow. It does not check external uploads or downloaded CSV contents.
