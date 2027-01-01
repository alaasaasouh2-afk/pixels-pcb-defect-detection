# Notebook guide

Start with **[Pixels_Phase3_Final.ipynb](Pixels_Phase3_Final.ipynb)**. This is the only notebook needed for the final study. The saved outputs show the recorded analysis. Use **Run all** with the default `review` setting to regenerate the results locally.

| Sections | Contents |
|---|---|
| 1–3 | Run settings, data checks, example pair and detector inputs |
| 4–8 | Training curves, model comparison, class errors, alignment experiment and conclusions |
| 9–10 | Data preparation, matching, plotting and training code |
| 11–12 | Optional independent evaluation or training and comparison with the recorded study |

See [setup instructions](../docs/SETUP.md) for dependencies and [the results guide](../outputs/README.md) for CSVs and figures.

## Experiment history

These files preserve the previous runs and their settings. They share data with the final notebook and should not be counted as additional experiments.

| Notebook | Purpose |
|---|---|
| [Phase III multi-seed run](Phase3_DeepPCB_Multi_Seed_Executed.ipynb) | Adds seeds 123 and 2026 to the original seed-42 results. |
| [Phase II full training](Phase2_DeepPCB_Colab_Full_Training_Executed.ipynb) | Records the original seed-42 training workflow at 640 × 640. |
| [Quick evaluation](Pixels_Quick_Evaluation.ipynb) | Checks the archived seed-42 experiment. |
| [Phase II smoke test](Phase2_DeepPCB_Smoke_Test_Executed.ipynb) | Tests feasibility for one epoch at 320 × 320. Excluded from the reported scores. |

The original notebooks can reuse Google Drive folders. Read [experiment provenance](../docs/EXPERIMENT_PROVENANCE.md) before rerunning them.
