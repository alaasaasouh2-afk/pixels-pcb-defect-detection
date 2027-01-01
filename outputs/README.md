# Results guide

Use **[phase3/](phase3/README.md)** for the final three-seed study. The files directly under `outputs/` preserve the earlier seed-42 experiment. Phase III already includes those measurements.

| Question | Evidence |
|---|---|
| What was in each partition? | [Dataset counts](phase3/tables/01_dataset.csv) and [pair manifest](phase3/split_manifest.csv) |
| How did the three detectors compare? | [Individual aligned runs](phase3/tables/04_aligned_percent.csv), [model summary](phase3/tables/05_summary_percent.csv) and [paired changes](phase3/tables/06_paired_pp.csv) |
| Which defects were difficult? | [Per-class report](phase3/tables/11_classification_summary_percent.csv), [error counts](phase3/tables/12_errors.csv) and [confusion matrices](phase3/evaluation/) |
| What happened when the template moved? | [Shift results](phase3/tables/07_shift_percent.csv) |
| Which weights were selected? | [Validation epochs](phase3/tables/13_epochs.csv), [histories](phase3/training/) and [checkpoints](../runs/) |
| Where are the figures? | [All 12 in one PDF](phase3/Figures.pdf) and [individual PNG and PDF files](phase3/figures/) |

The [raw metrics](phase3/metrics.csv) and [per-class AP](phase3/per_class_ap.csv) use proportions from 0 to 1. Tables ending in `_percent.csv` use percentages. Differences in `_pp.csv` are percentage points. The 21 conditions consist of nine aligned evaluations and twelve additional shifts of the three guided checkpoints.

## Phase II records

[Seed-42 metrics](metrics.csv), [evaluation files](evaluation/) and [figures](figures/) remain at their original paths for reproducibility. Use a separate directory for new runs as described in [setup](../docs/SETUP.md).
