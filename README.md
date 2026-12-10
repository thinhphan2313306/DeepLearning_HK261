# RDD2022 road damage detection with YOLO26 Nano

One model throughout: `yolo26n.pt`. No YOLOE or YOLO11 comparison is required.

## Run in Colab

Open **RDD2022_YOLO26n_Colab.ipynb** and select GPU. Run in order:

1. Download/reuse the official full RDD2022 ZIP and inspect images/labels.
2. Prepare four-class YOLO labels and approximately 80/10/10 splits per source.
3. Run **TRAIN baseline YOLO26n** (30 epochs by default).
4. Review validation metrics, confusion matrices and prediction failures.
5. Run selected controlled variants: no mosaic, narrow scale, and their combination.
6. Compare validation; freeze decisions; run final TEST comparison.
7. Export `rdd_yolo26_results.zip` and download the executed notebook.

Validation also runs automatically after every training epoch. It does not update weights.
Test scores must not be used to pick subsequent hyperparameters. The final test cell
compares baseline and all completed predeclared variants. All runs initialize from the
same checkpoint and share data, seed, optimizer and epochs. If time permits repeat
matched runs with seeds 42, 43, 44 in separate output roots.

## Data

Full archive about 12.353 GiB; allow additional space for extraction and country ZIPs.
Source: https://github.com/sekilab/RoadDamageDetector#dataset
Download: https://figshare.com/articles/dataset/21431547
Images from all seven acquisition sources (six countries) are used.
Only labeled original train folders enter our splits. Official unlabeled test folders
are not treated as negative examples. Exact/hash groups stay in one split; additional
capture-group review is needed to establish leakage control. Inspect actual ratios.

## Experiment status

The baseline and augmentation ablations are implemented but not yet run on YOLO26n.
Standard hyperparameter changes are not automatically a novel model contribution.
The assignment still requires a justified model-related contribution, related-work
comparison, evidence, and ablations. No improvement is promised or fabricated.

## Repository

- `RDD2022_YOLO26n_Colab.ipynb`: current complete experiment workflow.
- `requirements.txt`: environment dependencies (setup also appears in notebook).
- `report/`: English LNCS source draft; results pending. See report/README.txt.
- `archive/yoloe/`: previous work, kept for reference; not current results.
- `scripts/rebuild_yolo26.py`: notebook construction source.

Framework: https://docs.ultralytics.com/models/yolo26/
Reused: Ultralytics model/trainer/validator and RDD2022 data.
Project implementation: audit, VOC conversion, group split, experiment orchestration,
and artifact export. Check dataset/framework licenses before use or redistribution.
Raw datasets, weights and result ZIPs are excluded from Git.
