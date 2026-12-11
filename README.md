# RDD2022 / YOLO26n: local GPU handoff

## Read these three files

- [Assignment PDF](HK252_NMLT_BTL.pdf): authoritative requirements and rubric.
- [Current notebook](RDD2022_YOLO26n_Colab_Drive.ipynb): Colab/Drive data preparation and baseline training. It has NOT yet been ported to local execution.
- This README: dataset access, current status, local adaptation brief, and expected deliverables.

Other repository files are existing material, not the execution guide for this handoff. Prioritize the three files above.

## Dataset access

Google Drive folder supplied by the project owner:
https://drive.google.com/drive/folders/1IqqfllV3kFyLlD9DKcxUYTq3L71H5DYF?usp=sharing

The owner must grant the runner read/download access. Folder contents and access permissions were not verified during this handoff.

Download `RDD2022_released_through_CRDDC2022.zip` to the local machine. No Drive mount or owner account credentials are needed. The notebook currently expects `/content/drive/MyDrive/RDD_Project/data/`; replace this with a configurable local path.

Saved output also mentions `RDD2022_YOLO.zip`, an exported prepared dataset. If available, it can be reused with code changes: the current notebook does not directly load this prepared ZIP. Allow disk space for archives, extracted data, and outputs. Do not commit datasets or weights to Git.

## Actual notebook status

- Converts XML annotations to YOLO; class order: `D00`, `D10`, `D20`, `D40`.
- Random 80/10/10 split within each acquisition source/country, seed 42, using original labeled `train` folders only.
- Saved counts: 30,704 train / 3,839 validation / 3,842 test images. This test split is derived from labeled training data, not the official unlabeled test folders.
- Duplicate/related road-scene leakage has not been fully audited. Do not claim leakage-free evaluation from this split alone.
- Baseline: pretrained `yolo26n.pt`, `ultralytics==8.4.233`, 30 epochs, `imgsz=416`, `batch=64`, `device=0`, `workers=1`, `cache='disk'`, seed 42, `patience=0`, AdamW, `lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`, `cos_lr=True`.
- Saved run used a Tesla T4, finished epoch 1, and ended with `KeyboardInterrupt` near the end of epoch 2. These are NOT completed 30-epoch results.
- Training cache requested about 178.4 GB and exceeded available disk in the saved run. Consider `cache=False` locally.
- No automatic resume, separate final test evaluation, or proposed model improvement is implemented in this notebook.

## Prompt / implementation brief for the local runner

Read the assignment PDF, current notebook, and this README. Adapt the notebook to a local machine with an NVIDIA GPU. First establish the actual operating system, GPU/VRAM, and dataset paths.

1. Remove Google Drive mounting. Add configurable local paths for the source ZIP, extracted data, YOLO data, and results. Replace Colab/Linux shell commands with Python or OS-appropriate commands. Document installation and verify that PyTorch detects CUDA.
2. Preserve the four-class order, XML conversion, per-source 80/10/10 split, and seed 42 for reproducing the current baseline. Check extracted layout, image/label counts, and bounding boxes. `os.link` requires the same filesystem/drive; use copying when necessary. Handle dataloader workers/multiprocessing appropriately on Windows.
3. Preserve pretrained model, Ultralytics version, 30 epochs, image size, and learning settings. Batch/workers/cache may be adjusted to hardware, with every change recorded. Do not let older repository requirements or scripts silently override this notebook's configuration.
4. Check data/GPU and do a short smoke run before full training. Start from pretrained weights unless an existing checkpoint is explicitly supplied. If resuming from `last.pt`, implement and document resume; the supplied notebook does not already support it automatically. Use a separate output directory for smoke runs.
5. Use validation for checkpoint selection. After configuration is frozen, evaluate `best.pt` separately on the held-out test split. Report mAP50, mAP50-95, precision/recall overall and per class, plus representative successful and failed predictions. Never tune on test results.
6. Return the executed local notebook, environment/setup and execution instructions, actual configuration/hardware/software versions/training time, and the full run directory. Clearly distinguish newly measured results from saved historical output.

Immediate scope: complete the baseline. Do not automatically expand into model improvements or claim unsupported gains. If the split is revised to address leakage, version the new split and rerun all compared methods on that same split.

## Required return package

- Executed local notebook and reproducible setup/run instructions.
- Full actual run directory: `best.pt`, `last.pt` if produced, `args.yaml`, `results.csv`, plots, and other generated artifacts.
- Final test metrics overall/per class, evaluation settings, and success/failure prediction examples.
- GPU, software versions, runtime, and all deviations from the original configuration.

Screenshots alone are insufficient. Share large checkpoints/results through Drive or another agreed storage location rather than Git.

## Assignment context

Baseline training alone does not fulfill the assignment. The PDF requires an original model-related contribution, a testable hypothesis, fair baseline comparisons, informative ablations, generalization evidence, and honest limitations. Audit data and split leakage; document data sources/usage conditions and credit reused frameworks/code.

Submission includes an English Springer LNCS report and a reproducible codebase with configurations, data/checkpoint access instructions, and implementation work. The PDF deadline is **13 December 2026**. Consult the PDF for full requirements; this README scopes the immediate baseline handoff.
