# RDD2022 / YOLO26n: local GPU handoff

## Read these three files

- [Assignment PDF](HK252_NMLT_BTL.pdf): authoritative requirements and rubric.
- [Current notebook](RDD2022_YOLO26n_Colab_Drive.ipynb): Colab/Drive data preparation and baseline training. It has NOT yet been ported to local execution.
- This README: dataset access, current status, local adaptation brief, and expected deliverables.

Report sources are intentionally excluded from this handoff repository. `requirements.txt` lists direct dependencies for local adaptation; install CUDA-enabled PyTorch for the actual hardware first. Prioritize the three documents above for execution and scope.

## Local run: status, reproduction and results (added after local execution)

Measured results, protocol, pre-registered claims and honest reading are in [RESULTS.md](RESULTS.md). Summary: the class-balanced / geometry-aware loss
(variants C, G, CG) did **not** change overall AP50-95 or reliably improve D40; an exploratory D10 gain for the geometry weight (about +0.01, smaller for class weights alone, offset by a similar
D00 loss) replicated over two seeds; YOLO26s gains about +0.026; unseen-country AP (leave-Japan-out) is about 3x lower than on seen countries.

Environment used: Windows 11, RTX 2000 Ada Laptop 8 GB, Python 3.13, PyTorch 2.11.0+cu128, `ultralytics==8.4.233`. Install CUDA PyTorch first, then `pip install -r requirements.txt`.

Reproduction order (all paths relative to the repo; `data/`, `work/`, `runs/` are git-ignored):
1. Put `RDD2022_released_through_CRDDC2022.zip` (a `-001` suffix is accepted) in the repo root or `data/`.
2. Run cells 2-9 of [RDD2022_YOLO26n_Local.ipynb](RDD2022_YOLO26n_Local.ipynb): extraction, per-source 80/10/10 split (seed 42), `data.yaml`, class statistics. Cell 1 installs packages; cells 10-14 are optional (training is done by scripts because Windows multiprocessing is more reliable outside Jupyter).
3. Baseline B: `python scripts/train_baseline.py --name baseline --workers 8 --cache ram` (about 1.9 h). Add `--seed 43 --name baseline_s43` for the second seed.
4. Loss variants: `python scripts/train_variant.py --variant C|G|CG [--seed 43]`; code in `scripts/loss_variants.py`, tests: `python scripts/test_loss_variants.py`.
5. Larger model: `python scripts/train_baseline.py --name yolo26s --model yolo26s.pt --workers 8 --cache ram`.
6. Leave-Japan-out: `python scripts/make_loco.py Japan`, then train with `--data work/loco_Japan/data.yaml` (names `loco_Japan_B`, `loco_Japan_CG`), evaluate with `python scripts/eval_heldout.py Japan loco_Japan_B loco_Japan_CG`.
7. Evaluation: `scripts/eval_test.py` (baseline val/test, latency, examples), `scripts/eval_variants.py <run names>`, `scripts/eval_per_source.py`, `scripts/measure_latency.py`.

Deviations from the Colab notebook: `workers=8` (was 1), `cache=ram` (was disk), `amp=True` made explicit, training launched from scripts. Reused: Ultralytics YOLO26 framework, pretrained `yolo26n.pt` / `yolo26s.pt`, the Ultralytics built-in `cls_pw` option (variant C). Own work: notebook adaptation, `scripts/`, the geometry weight and loss patch, tests, experiments and report. Checkpoints (`runs/*/weights/best.pt`) are not in Git.

**Checkpoints and results download:** [DeepLearning_HK261_results_for_drive.zip](https://drive.google.com/file/d/14Slql7bafBzYs9QCPq1a0iUXUFNbGmCc/view?usp=drive_link) (about 208 MB). Contents: `runs/` with 11 runs (`baseline`, `baseline_s43`, `C`, `C_s43`, `G`, `G_s43`, `CG`, `CG_s43`, `yolo26s`, `loco_Japan_B`, `loco_Japan_CG`; each with `weights/best.pt`, `last.pt`, `args.yaml`, `results.csv`, plots), the evaluation JSON files (`latency.json`, `heldout_Japan.json`, `per_source_test.json`, `variants_eval_*.json`), `report/` (PDF, LaTeX source, figures) and `RESULTS.md`. Unzip into the repository root so that `runs/` sits next to `scripts/`; the evaluation scripts load `runs/<name>/weights/best.pt`. The dataset itself is not included (see Dataset access).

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

This maps the PDF's six steps to the actual notebook. No report sources are included. The mapping below is a checklist for future report writing, not completed experimental evidence.

| PDF step | Already present in this notebook | Work still needed for the report/project |
| --- | --- | --- |
| 1. Dataset and problem formulation | RDD2022 inputs, four target classes, image/XML counts, class distribution by split. Task is bounding-box detection of road damage from images. | Define use case, research question and testable hypothesis; justify dataset and compute budget. Document original source, usage conditions, collection process, class meanings and representative images. Audit duplicates, missing/noisy labels and biases. Review related work and state a distinct proposed contribution. |
| 2. Preprocessing and training design | XML-to-normalized-YOLO conversion, box clipping/filtering, per-source random split, seed, YAML, pretrained model and explicit training arguments. | Explain each choice. Record actual framework defaults for augmentation, normalization, loss and frozen/trainable parts from the installed version/run. Audit related-scene leakage and preserve split manifests. Use validation for choices and test only for final evaluation. |
| 3. Metrics and their meaning | Training output shows validation precision, recall, mAP50 and mAP50-95. | Choose a primary metric tied to the hypothesis; explain direction/limitations and report per-class performance. Add final test evaluation. For efficiency claims, measure parameters, latency/memory/throughput with stated hardware, input size, batch and protocol. |
| 4. Generalization experiments | A single baseline training call; no completed experiment matrix. | Implement a justified model-related contribution, compare with the unmodified base model and a credible existing method under fair budgets, add component ablations and predefined difficult/domain subsets. Repeat key seeds where feasible; report variability and failures. Randomly mixing all countries does not establish unseen-country generalization. |
| 5. Implementation and execution | Data preparation, statistics/plot, prepared ZIP export and baseline launch. Historical execution stopped during epoch 2. This README supplies handoff instructions. | Complete training; add test evaluation and reliable artifact collection. Verify data loading/loss/evaluation before expensive runs. Save exact environment, configuration, seeds, hardware, split manifests and checkpoints. Mark reused versus original code and update instructions after local adaptation. |
| 6. Research report | No completed report is produced by this notebook. | Write English Springer LNCS report: Abstract; Introduction/contributions; Related work; Proposed method; Experimental setup; Results/analysis; Limitations; Conclusion; References. Include justified comparisons, useful diagrams/tables, unsuccessful experiments and AI assistance disclosure as required by the PDF. |

For the report, use only measured results and verified metadata. Standard training or augmentation parameter changes alone do not automatically establish the required original model-related contribution. The runner's immediate baseline task and the remaining research/report work are separate deliverables; document any agreed scope expansion before implementing it.

## Faster local hardware: profile before choosing settings

The partner's machine may be substantially faster than Colab T4. The saved T4 settings are a reproducibility reference, not a hardware optimum. First record GPU/VRAM, CPU cores, RAM, OS, CUDA/PyTorch versions and storage. Optimize the baseline on that machine, then freeze the execution configuration for all paired comparisons.

- Put extracted images and outputs on a local SSD/NVMe, not a mounted cloud folder. Skip the optional prepared ZIP export while benchmarking training.
- Start with `imgsz=416`, batch 64 and AMP enabled if supported. Benchmark feasible batches such as 64/128/256, backing off on out-of-memory errors. A larger batch is not automatically faster; report images/second, seconds/epoch and peak VRAM. Batch changes affect optimization, update counts and potentially framework loss scaling; record effective optimizer settings and use the same chosen batch for baseline and proposed method.
- Increase dataloader workers gradually, for example 1/2/4/8 within CPU/RAM capacity. On Windows/Jupyter, start at 0 if multiprocessing fails, then benchmark a supported script-based entry point if necessary. Watch CPU, disk and GPU utilization to identify bottlenecks.
- Compare `cache=False` with disk or RAM cache only if capacity permits. The saved disk-cache warning was about 178.4 GB for train, not the original ZIP size. Include cache construction time and memory/disk footprint when reporting end-to-end time.
- Keep a separate disposable benchmark run. Warm up before timing, time a fixed number of actual training batches, and repeat promising settings. Keep validation and artifact generation in full-run time; do not compare training-only time against end-to-end time.
- Keep explicit `amp=True` if validated on the pinned version/hardware. Treat compilation, alternate precision modes and multi-GPU as optional follow-ups requiring compatibility and correctness checks; current online docs may describe features newer than `8.4.233`. Prefer one GPU first. Do not silently upgrade Ultralytics to gain a tuning option.
- Keep resolution fixed for fair comparisons. If trying 640 on the stronger GPU, treat it as a separate accuracy/compute control and run both unmodified and modified models at 640. Changing resolution or GPU alone is not the proposed contribution.

There is no measured speedup yet. Keep original settings and tuned local settings separately in the experiment record. Official references: [training configuration](https://docs.ultralytics.com/usage/cfg/), [training tips](https://docs.ultralytics.com/guides/model-training-tips/). Verify options against the installed pinned version.

## Candidate improvements: practical research directions

### Research goal: one well-supported strength is enough

The report does not need to improve every metric or solve every failure mode. **A meaningful improvement in one clearly defined aspect is sufficient as the research target**, provided the method-related contribution is justified and the evidence supports that exact claim. This matches the assignment's emphasis on demonstrating a precise strength and reporting trade-offs; it does not guarantee a particular grade or waive the contribution requirement.

Examples of focused targets:

- Improve AP or recall for one difficult class, while disclosing changes in other classes and overall mAP.
- Improve reliability on a predefined elongated-crack or low-contrast subset, with a consistent evaluation protocol and an overall-quality check.
- Reduce inference latency or memory at a predefined acceptable loss of predictive quality, measured on the same hardware and settings.
- Improve performance on a predefined held-out domain, with the domain protocol fixed before final evaluation.

Choose **one primary claim and its metric** before running the selected improvement; define a practical success criterion and acceptable trade-offs using training/validation evidence, never final test results. Keep a small set of supporting metrics so a local gain cannot hide material regressions. For example, a claim about D40 AP does not require an increase in overall mAP, but it must disclose any overall decline and explain why the trade-off is useful. Do not switch the headline claim after looking at final test outcomes; label unexpected findings as exploratory.

Prefer one small, justified method with a matched baseline, informative ablation and honest error analysis over stacking components or chasing all metrics. Report negative findings if the chosen hypothesis is not supported. Hardware tuning speeds up experiments; it is not by itself evidence of a model improvement.


These are suggestions for the next agent to investigate, **not implemented code, proven improvements, or claims of novelty**. The goal is to select one small model-related intervention supported by baseline failures. Existing work already studies balanced loss and distillation for road defects; applying a known component alone is not automatically an original contribution. Read and cite the closest work, justify the task-specific difference, and check the PDF's contribution criterion before making a novelty claim.

### A. Class-balanced, geometry-aware loss (recommended first investigation)

**Motivation:** training box counts are imbalanced (D00 20,734 vs D40 5,218), and some crack instances may have elongated boxes. First audit train-only box aspect ratios, retained-label quality and validation errors: class frequency alone does not prove a class is difficult, and not every crack box is thin or small.

**Implement:** use a custom criterion/trainer for the pinned detector, preserving all original loss branches and assignments. Start with bounded class weights derived ONLY from training box counts (for example normalized inverse-square-root frequency). Add a separately bounded aspect-ratio factor for matched positive box-regression terms, motivated by measured elongated-crack errors. Define the exact formula, normalization, bounds and affected classes before comparisons; avoid amplifying noisy extreme boxes. Classification weighting must respect soft targets and background terms. Map matched positives back to ground-truth classes/geometry correctly. Inspect YOLO26's actual loss implementation and any one-to-one/one-to-many branches before coding; do not assume an older YOLO loss is compatible.

**Ablation:** B = original loss; C = class weights only; G = geometry weighting only; CG = both. Check unit weights reproduce the original loss on fixed synthetic inputs, losses/gradients stay finite, background-only batches work and checkpoint loading/export still works. This is a real implementation change, not just setting the global `cls` scalar, which does not rebalance individual classes.

**Hypothesis/evidence:** CG improves mean per-class AP50-95 and/or predefined elongated-crack AP over B at the same resolution/training budget, with overall mAP and D40 AP reported as trade-offs. Declare primary metric and subsets using train/validation before final testing. For subset AP, use ground-truth ignore handling consistently rather than treating detections on excluded objects as false positives; if unavailable, use per-class AP plus a clearly defined matched-instance recall analysis. Record inference latency: a training-only loss change should not alter the inference graph, but this still needs verification.

**Cost/risk:** low inference overhead expected; medium implementation effort because detector loss APIs are internal. Label noise and extreme weights can hurt precision. Simplify to C first if the geometry hypothesis is unsupported, and be honest that class reweighting alone is established prior art.

### B. One lightweight directional feature module

**Motivation:** only pursue if visual error analysis supports missed elongated structures. Insert one small residual feature block at a documented neck feature scale, using horizontal and vertical depthwise convolutions (for example 1xk and kx1), then lightweight fusion. Preserve tensor shapes and compatible pretrained weights; use near-identity initialization and log newly initialized/unmatched parameters. This is a candidate adaptation, not a new architecture claim by itself.

**Ablation:** original model vs a parameter-comparable ordinary depthwise block vs directional block; optionally remove each direction separately. Same loss, split, resolution, epochs and execution configuration. Measure overall/per-class AP, predefined crack recall, parameters, compute and actual latency on the same device. Publish a diagram and exact module code.

**Cost/risk:** medium effort and added inference cost. Closely related directional/attention modules may already exist; a generic attention insertion is weak originality without a specific rationale and rigorous evidence. Avoid stacking several modules before identifying what helps.

### C. Foreground-focused feature distillation into YOLO26n

**Motivation:** retain Nano deployment size while using stronger training supervision. A larger accessible YOLO26 teacher is an optional training-only model, not a replacement for the Nano baseline. Train the teacher on the training partition only, select with validation, freeze it, and match documented feature scales with trainable adapters used only during training. Weight distillation toward annotated foreground regions; compare against ordinary full-map feature distillation. Define region masks, feature normalization and loss coefficient explicitly.

**Ablation:** student baseline vs ordinary feature distillation vs foreground-focused distillation. Report teacher quality, all extra training resources, student parameters/latency and AP. Give all students matched training budgets; explain additional teacher compute. Distillation is not a built-in notebook capability and requires custom implementation.

**Cost/risk:** highest effort and compute of these options; teacher accuracy is not guaranteed and feature hooks/augmentations need careful alignment. Use only if the loss or single-block route is insufficient and time permits. It is not the default quick option.

### Suggested decision and experiment sequence

1. Audit labels/leakage and save split manifests before expensive runs. If split changes, rerun every compared method on the revised split.
2. Profile local hardware and freeze the common execution settings. Finish B and diagnose validation failures; do not inspect final test to choose a direction.
3. Prefer A if loss modification is feasible and validation evidence supports imbalance/geometry. Otherwise assess B. Keep C as a higher-cost alternative. Do not implement all three automatically; these are candidate choices, not authorization to launch an arbitrary experiment sweep.
4. For A, minimum causal matrix is B/C/G/CG at seed 42, each initialized independently from the same pretrained checkpoint, not trained sequentially from the baseline. Add the closest feasible existing method as required by the PDF, or explain any missing comparison. Freeze validation-selected settings before final test evaluation.
5. If budget permits, repeat B and the selected method with seeds 43 and 44, using the same fixed data split (separate split seed from training seed). Report all outcomes and variability. One seed is preliminary evidence, not a reliable improvement guarantee.
6. Store method, split ID, training seed, exact loss/module configuration, batch/resolution, software/hardware, epoch budget, training time, checkpoint, validation/test AP, per-class AP, latency and peak memory per run. If a gain disappears or compute increases, report it.

Prior-work starting points, not novelty endorsements: [YOLO-RD: context-aware attention and balanced loss](https://www.sciencedirect.com/science/article/pii/S0925231225026724), [domain adaptation and knowledge distillation for lightweight pavement crack detection](https://www.sciencedirect.com/science/article/pii/S0957417424026010). Review the full methods and verify applicability before implementation; these links do not establish that any proposed variant is new.

## Prompt / implementation brief for the local runner

Read the assignment PDF, current notebook, and this README. Adapt the notebook to a local machine with an NVIDIA GPU. First establish the actual operating system, GPU/VRAM, and dataset paths.

1. Remove Google Drive mounting. Add configurable local paths for the source ZIP, extracted data, YOLO data, and results. Replace Colab/Linux shell commands with Python or OS-appropriate commands. Document installation and verify that PyTorch detects CUDA.
2. Preserve the four-class order, XML conversion, per-source 80/10/10 split, and seed 42 for reproducing the current baseline. Check extracted layout, image/label counts, and bounding boxes. `os.link` requires the same filesystem/drive; use copying when necessary. Handle dataloader workers/multiprocessing appropriately on Windows.
3. Preserve pretrained model, Ultralytics version, 30 epochs, image size, and learning settings. Batch/workers/cache may be adjusted to hardware, with every change recorded. Use the aligned `requirements.txt` for direct dependencies, and record the actual resolved environment. Do not let historical local scripts override this notebook's configuration.
4. Check data/GPU and do a short smoke run before full training. Start from pretrained weights unless an existing checkpoint is explicitly supplied. If resuming from `last.pt`, implement and document resume; the supplied notebook does not already support it automatically. Use a separate output directory for smoke runs.
5. Use validation for checkpoint selection. After configuration is frozen, evaluate `best.pt` separately on the held-out test split. Report mAP50, mAP50-95, precision/recall overall and per class, plus representative successful and failed predictions. Never tune on test results.
6. Return the executed local notebook, environment/setup and execution instructions, actual configuration/hardware/software versions/training time, and the full run directory. Clearly distinguish newly measured results from saved historical output.

Immediate execution scope: complete and evaluate the baseline, with local speed tuning documented above. The improvement section supplies candidate directions for subsequent selection; none is implemented or validated. Do not claim unsupported gains. If the split is revised to address leakage, version the new split and rerun all compared methods on that same split.

## Required return package

- Executed local notebook and reproducible setup/run instructions.
- Full actual run directory: `best.pt`, `last.pt` if produced, `args.yaml`, `results.csv`, plots, and other generated artifacts.
- Final test metrics overall/per class, evaluation settings, and success/failure prediction examples.
- GPU, software versions, runtime, and all deviations from the original configuration.

Screenshots alone are insufficient. Share large checkpoints/results through Drive or another agreed storage location rather than Git.

## Assignment context

Baseline training alone does not fulfill the assignment. The PDF requires an original model-related contribution, a testable hypothesis, fair baseline comparisons, informative ablations, generalization evidence, and honest limitations. Audit data and split leakage; document data sources/usage conditions and credit reused frameworks/code.

Submission includes an English Springer LNCS report and a reproducible codebase with configurations, data/checkpoint access instructions, and implementation work. The PDF deadline is **13 December 2026**. Consult the PDF for full requirements; this README scopes the immediate baseline handoff.
