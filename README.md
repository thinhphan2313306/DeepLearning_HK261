# RDD2022 / YOLO26n: local GPU handoff

## Read these three files

- [Assignment PDF](HK252_NMLT_BTL.pdf): authoritative requirements and rubric.
- [Current notebook](RDD2022_YOLO26n_Colab_Drive.ipynb): Colab/Drive data preparation and baseline training. It has NOT yet been ported to local execution.
- This README: dataset access, current status, local adaptation brief, and expected deliverables.

The `report/` directory is an unfinished LNCS draft aligned with this notebook, not a completed report. `requirements.txt` lists direct dependencies for local adaptation; install CUDA-enabled PyTorch for the actual hardware first. Prioritize the three documents above for execution and scope.

## Dataset access

Google Drive folder supplied by the project owner:
https://drive.google.com/drive/folders/1IqqfllV3kFyLlD9DKcxUYTq3L71H5DYF?usp=sharing

The owner must grant the runner read/download access. Folder contents and access permissions were not verified during this handoff.

The owner confirms that the dataset is inside the linked folder's `data/` subfolder:

```text
<linked Google Drive folder>/
  data/
    RDD2022_released_through_CRDDC2022.zip
```

Open `data/` and download **`RDD2022_released_through_CRDDC2022.zip`**, not the entire project folder. No Drive mount or owner account credentials are needed for local execution. The notebook currently expects `/content/drive/MyDrive/RDD_Project/data/`; replace this with a configurable local path. The structure above is supplied by the owner, not independently checked through Drive.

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

## Notebook execution map

Cell numbers below are **1-based positions in the current notebook**, not saved execution counts. Run in order after adapting paths/environment. Keep the supplied Drive notebook as the source of truth; record local changes explicitly.

| Cell | Current behavior | Local execution notes |
| --- | --- | --- |
| 1 | Install `ultralytics==8.4.233` | Use a dedicated Python/Jupyter environment with CUDA-enabled PyTorch. Restart the kernel if required after installation. |
| 2 | Mount Drive; define `DRIVE`, `ZIP`, `RAW`, `DATA`, seed | Remove the Colab import/mount. Set local paths; create output directories. `ZIP` must point to the original ZIP inside downloaded `data/`. |
| 3 | Extract outer ZIP, then country ZIPs; delete extracted inner ZIPs | Start with a fresh extraction directory. Confirm paths before rerunning extraction. |
| 4 | Show extracted size and directory tree | Replace `du`, `find`, `head` on systems without these commands. |
| 5 | Count JPG/XML files and show sample paths | Saved output: 47,420 JPGs and 38,385 XMLs, including original unlabeled test images. |
| 6 | Split labeled data, convert XML boxes, hard-link images | Expects `RAW/<source>/train/annotations/xmls` and matching `train/images`. A nested extraction root can silently yield zero samples: check and fix layout before proceeding. Use copy when hard links are unsupported. |
| 7 | Write `DATA/data.yaml` | Verify absolute `path` and class order. Regenerate this file when moving prepared data to a new machine. |
| 8 | Count images/boxes per split and class | Compare against saved counts below; investigate differences. |
| 9 | Plot class distribution | Keep this figure and counts as dataset evidence. |
| 10 | Export prepared data as `DRIVE/data/RDD2022_YOLO.zip` | Optional for local training; creates a large archive. Create its parent directory if used, or skip this cell. |
| 11 | Define training arguments | Set `project` to a writable local results directory. Record any batch/workers/cache changes. |
| 12 | Inspect GPU, RAM, CPU, disk | Adapt Linux-only resource commands to the local OS. |
| 13 | Load pretrained YOLO26n and start baseline training | Requires access to pretrained weights/download, or a supplied local checkpoint path. No automatic resume. |
| 14 | Empty | No evaluation or further experiments are implemented here. |

Example replacement for cell 2 (edit paths before running):

```python
from pathlib import Path

DRIVE = Path('D:/RDD_Project')  # local project root; name retained for compatibility
ZIP = DRIVE / 'data/RDD2022_released_through_CRDDC2022.zip'
RAW = DRIVE / 'work/RDD2022'
DATA = DRIVE / 'work/RDD2022_YOLO'
SEED = 42
assert ZIP.is_file(), f'Missing dataset: {ZIP}'
for folder in (RAW, DATA, DRIVE / 'data', DRIVE / 'runs'):
    folder.mkdir(parents=True, exist_ok=True)
```

Choose a valid path on the actual OS. Keep raw and prepared data on the same volume if retaining `os.link`. Use clean `RAW`/`DATA` directories for a fresh preparation: rerunning into old directories can retain stale files. If reusing prepared data, explicitly load it, regenerate `data.yaml`, and initialize all variables needed by later cells instead of blindly skipping cells.

### Saved dataset evidence

These counts are from existing notebook output, not a new audit or training run:

| Split | Images | D00 boxes | D10 boxes | D20 boxes | D40 boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 30,704 | 20,734 | 9,508 | 8,444 | 5,218 |
| Validation | 3,839 | 2,621 | 1,198 | 1,057 | 649 |
| Test | 3,842 | 2,661 | 1,124 | 1,115 | 677 |

Sources in saved output: China_Drone, China_MotorBike, Czech, India, Japan, Norway, United_States. Images with no retained target boxes receive empty labels and remain in the split. The saved trainer log reports 11,720 background images in train; inspect examples before interpreting these as verified clean negatives.

## Assignment steps: implemented versus still required

This maps the PDF's six steps to the actual notebook. The `report/` draft describes this baseline and its incomplete state; it is not completed experimental evidence or a submission-ready paper.

| PDF step | Already present in this notebook | Work still needed for the report/project |
| --- | --- | --- |
| 1. Dataset and problem formulation | RDD2022 inputs, four target classes, image/XML counts, class distribution by split. Task is bounding-box detection of road damage from images. | Define use case, research question and testable hypothesis; justify dataset and compute budget. Document original source, usage conditions, collection process, class meanings and representative images. Audit duplicates, missing/noisy labels and biases. Review related work and state a distinct proposed contribution. |
| 2. Preprocessing and training design | XML-to-normalized-YOLO conversion, box clipping/filtering, per-source random split, seed, YAML, pretrained model and explicit training arguments. | Explain each choice. Record actual framework defaults for augmentation, normalization, loss and frozen/trainable parts from the installed version/run. Audit related-scene leakage and preserve split manifests. Use validation for choices and test only for final evaluation. |
| 3. Metrics and their meaning | Training output shows validation precision, recall, mAP50 and mAP50-95. | Choose a primary metric tied to the hypothesis; explain direction/limitations and report per-class performance. Add final test evaluation. For efficiency claims, measure parameters, latency/memory/throughput with stated hardware, input size, batch and protocol. |
| 4. Generalization experiments | A single baseline training call; no completed experiment matrix. | Implement a justified model-related contribution, compare with the unmodified base model and a credible existing method under fair budgets, add component ablations and predefined difficult/domain subsets. Repeat key seeds where feasible; report variability and failures. Randomly mixing all countries does not establish unseen-country generalization. |
| 5. Implementation and execution | Data preparation, statistics/plot, prepared ZIP export and baseline launch. Historical execution stopped during epoch 2. This README supplies handoff instructions. | Complete training; add test evaluation and reliable artifact collection. Verify data loading/loss/evaluation before expensive runs. Save exact environment, configuration, seeds, hardware, split manifests and checkpoints. Mark reused versus original code and update instructions after local adaptation. |
| 6. Research report | No completed report is produced by this notebook. | Write English Springer LNCS report: Abstract; Introduction/contributions; Related work; Proposed method; Experimental setup; Results/analysis; Limitations; Conclusion; References. Include justified comparisons, useful diagrams/tables, unsuccessful experiments and AI assistance disclosure as required by the PDF. |

For the report, use only measured results and verified metadata. Standard training or augmentation parameter changes alone do not automatically establish the required original model-related contribution. The runner's immediate baseline task and the remaining research/report work are separate deliverables; document any agreed scope expansion before implementing it.

## Prompt / implementation brief for the local runner

Read the assignment PDF, current notebook, and this README. Adapt the notebook to a local machine with an NVIDIA GPU. First establish the actual operating system, GPU/VRAM, and dataset paths.

1. Remove Google Drive mounting. Add configurable local paths for the source ZIP, extracted data, YOLO data, and results. Replace Colab/Linux shell commands with Python or OS-appropriate commands. Document installation and verify that PyTorch detects CUDA.
2. Preserve the four-class order, XML conversion, per-source 80/10/10 split, and seed 42 for reproducing the current baseline. Check extracted layout, image/label counts, and bounding boxes. `os.link` requires the same filesystem/drive; use copying when necessary. Handle dataloader workers/multiprocessing appropriately on Windows.
3. Preserve pretrained model, Ultralytics version, 30 epochs, image size, and learning settings. Batch/workers/cache may be adjusted to hardware, with every change recorded. Use the aligned `requirements.txt` for direct dependencies, and record the actual resolved environment. Do not let historical local scripts override this notebook's configuration.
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
