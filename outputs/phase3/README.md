# Pixels — Phase III figures and tables
Group 15, Alaa Saasouh and Arslan Saifi

[Figures.pdf](Figures.pdf) contains the twelve plots in file order. Each figure is available as a 320 dpi PNG and a vector PDF. The CSV tables retain up to eight decimal places. Figure numbers in the paper follow the order of discussion.

## Data and reproduction
Run python -m pip install -r requirements.txt and python build.py from this folder. No GPU or weights needed. The script reads the bundled data, checks completeness, validation maxima, per-class AP consistency and object-event metrics, then regenerates the charts and CSV tables. The inputs combine the exported seed-123 and seed-2026 results with the seed-42 aligned confusion matrices, training histories and selection metadata from https://github.com/alaasaasouh2-afk/pixels-pcb-defect-detection/tree/47b61bc1104372a97fc6bf138bbec64f61c01e59 . Phase II DOI https://doi.org/10.5281/zenodo.25499976 . DeepPCB by Tang et al. https://github.com/tangsanli5201/DeepPCB . This companion package does not train models or include checkpoints.

## Figure captions
1. Three YOLOv8n configurations for six-class defect detection. The image-only comparison isolates initialization. The two COCO-pretrained configurations isolate template input.
2. Annotated defect counts across the fixed 789/211/500 train, validation and official test pairs. Each pair may contain multiple defects.
3. Aligned test performance across seeds 42, 123 and 2026. Points show means and bars show one sample standard deviation. Precision and recall are macro averages.
4. Aligned test mAP@50 by training seed. Lines connect runs using the same seed.
5. Per-class AP@50 across seeds, mean ± one sample standard deviation.
6. Guided mAP@50 under rightward template shifts. Error bars show one sample standard deviation. The dashed line shows mean image-only transfer performance.
7. Class-specific mean guided AP@50 under rightward template shifts. The inspection image and labels stayed fixed.
8. Training and validation bounding-box losses for all nine runs. Curves stop at each run’s last recorded epoch.
9. Validation mAP@50 and mAP@50–95. Checkpoint selection used maximum validation mAP@50. Early stopping used validation fitness.
10. Aligned object-level confusion matrices summed across three evaluations of the same 500 test pairs. Rows are actual classes, columns are predictions. Background row counts unmatched predictions and background column counts misses. Cell labels give raw event counts. Color intensity uses log(1 + count).
11. Per-class F1 at confidence 0.25 and match IoU 0.50, mean ± one sample standard deviation.
12. Mean missed defects, unmatched predictions and wrong-class matches per 500 test pairs at the same operating point. A wrong-class match contributes one event here.

## Interpretation
Sample SD describes training variability on a fixed split. The test set shares source groups with development data. Avoid claims of unseen-board generalization or statistical significance. Three new runs resumed from checkpoints. The experiment measures sensitivity to rightward shifts only. Use tables 05 and 11 for overall and per-class classification. Table 13 contains validation results only. The 3,140 test objects are evaluated repeatedly across seeds.

## Results and file layout
The three-seed mean test mAP@50 was 89.52% for image-only training from scratch, 93.23% for image-only transfer and 98.58% for aligned template transfer. The mean paired improvement from template guidance was 5.35 percentage points. With a four-pixel rightward shift, the guided mean fell to 91.27%.

- [All test conditions](metrics.csv) and [per-class AP](per_class_ap.csv) use proportions. The tables marked percent use a 0–100 scale.
- [Model comparison](tables/05_summary_percent.csv) and [classification results](tables/11_classification_summary_percent.csv) report sample standard deviations.
- [Figures](Figures.pdf) are also available individually in [figures](figures/).
- [Training histories](training/) include the archived seed-42 runs. [Evaluation](evaluation/) contains confusion matrices and classification reports for the new seeds and aligned seed-42 matrices. The original seed-42 reports remain in [Phase II evaluation](../evaluation/).
- [Executed Colab notebook](../../notebooks/Phase3_DeepPCB_Multi_Seed_Executed.ipynb) records the evaluation workflow. Run build.py from this directory to regenerate the publication figures and tables, with sample SD across the three seeds.
