# Road Damage Detection with YOLOE

Course project: RDD2022 road damage detection with YOLOE-11s and supervised baselines.

## Current status

The project is in progress. Preliminary zero-shot validation has run successfully.
The latest full-data split, supervised runs, proposed model adaptation and ablations
still require execution/design. No improvement claim is established.

## Run on Google Colab

1. Upload `RDD2022_YOLOE_Pipeline_Colab.ipynb` to Colab and select a GPU runtime.
2. Run setup and data preparation in order. The official full ZIP is about 12.353 GiB;
   allow additional disk space for extracted images and temporary country archives.
3. Audit the exported examples, labels and source/class distributions.
4. The current protocol targets 80/10/10 within each of seven acquisition sources,
   using multilabel group stratification. Inspect actual ratios and leakage limitations.
5. Run validation. Enable `RUN_TRAIN` only after checking the data.
6. Freeze method/configuration choices before enabling `RUN_FINAL_TEST`.
7. Download the exported artifacts/checkpoints before the Colab runtime expires.

Install dependencies using the notebook setup cell (Ultralytics 8.4.233).
The original official test folders have no public labels and are not treated as negatives.
Data and checkpoint weights are not stored in Git.

## Files

- `RDD2022_YOLOE_Pipeline_Colab.ipynb`: maintained full-data pipeline.
- `Result_new.ipynb`: historical corrected three-source zero-shot execution.
- `RDD2022_YOLOE_Pipeline_Colab_result.ipynb`: earlier execution, superseded data filtering.
- `YOLOE_Colab_Demo.ipynb`: small image-upload inference demo.
- `report/main.tex`: English LNCS working draft; see `report/README.txt` for Overleaf setup.
- `report/preliminary_*`: measured results from the historical three-source protocol.

Historical outputs are not results for the revised full-data split. Colab paths embedded
in notebook outputs refer to the original runtime and will not exist on a new machine.

## Data and references

- Official dataset: https://github.com/sekilab/RoadDamageDetector#dataset
- Download: https://figshare.com/articles/dataset/21431547
- YOLOE: https://arxiv.org/abs/2503.07465
- Framework: https://docs.ultralytics.com/models/yoloe/

Respect the dataset/framework usage conditions. No dataset redistribution license is
asserted by this repository. Reused framework models/trainers are credited in the report.
AI assistance in coding and writing is disclosed in the draft report.
