# Measured results (local RTX 2000 Ada Laptop 8 GB, torch 2.11.0+cu128, ultralytics 8.4.233, Windows 11)

All runs: pretrained `yolo26n.pt`, 30 epochs, imgsz 416, batch 64, AdamW lr0 0.001, lrf 0.01, cos_lr, seed 42,
same split (`work/RDD2022_YOLO`, per-source 80/10/10, seed 42), AMP on. Each run initialised independently from the
same pretrained checkpoint. Best checkpoint = `best.pt` (Ultralytics fitness). One seed per method.

Deviations from the Colab notebook: `workers=8` (was 1), `cache=ram` (was disk), `amp=True` explicit, runs launched by
`scripts/train_baseline.py` / `scripts/train_variant.py` instead of notebook cell 13. Baseline wall time 1.885 h.
Baseline epoch-1 metrics were identical across two launches (deterministic start).

## Variants (direction A, README)
- **B**: original loss.
- **C**: `cls_pw=0.5` (built-in, inverse-sqrt train box frequency, mean-normalised): D00 0.663, D10 0.978, D20 1.038, D40 1.321.
- **G**: box (CIoU+DFL) weight of positive anchors x `clamp(sqrt(AR)/1.6, 0.75, 1.5)`, AR = max(w/h, h/w) of the assigned GT
  box; normaliser unchanged (`scripts/loss_variants.py`, tests in `scripts/test_loss_variants.py`).
- **CG**: both.

## Validation (AP50-95 | AP50 | recall)
| | all | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| B | .235 / .473 / .454 | .223 / .431 / .412 | .235 / .482 / .488 | .325 / .611 / .570 | .156 / .367 / .344 |
| C | .233 / .472 / .455 | .217 / .421 / .405 | .236 / .488 / .490 | .329 / .617 / .577 | .151 / .361 / .348 |
| G | .230 / .469 / .452 | .221 / .437 / .417 | .238 / .487 / .502 | .319 / .605 / .565 | .143 / .346 / .324 |
| CG | .234 / .472 / .446 | .213 / .414 / .389 | .242 / .486 / .483 | .326 / .617 / .573 | .154 / .370 / .339 |

## Test (held-out, evaluated once per final checkpoint)
| | all | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| B | .235 / .483 / .456 | .232 / .454 / .431 | .216 / .464 / .489 | .330 / .620 / .568 | .162 / .393 / .334 |
| C | .237 / .483 / .445 | .225 / .443 / .413 | .219 / .459 / .460 | .329 / .616 / .541 | .177 / .414 / .366 |
| G | .234 / .477 / .447 | .228 / .445 / .420 | .225 / .478 / .498 | .320 / .605 / .541 | .162 / .379 / .328 |
| CG | .236 / .477 / .458 | .222 / .432 / .416 | .226 / .471 / .492 | .327 / .614 / .566 | .170 / .391 / .357 |

## Honest reading
- Overall AP50-95 is within 0.005 for all four variants on both splits: no overall gain, no material loss.
- D40 (the weakest class, the motivation for C): C shows +0.015 AP50-95 on test but -0.005 on validation, i.e. the sign
  is not consistent between two splits of the same size. With one seed and a 0.005 to 0.015 spread this is not evidence of an
  improvement. G (geometry only) did not help D40 on either split.
- D10 (most elongated, AR median about 5) rose slightly for G and CG on both splits (val +0.003/+0.007, test +0.009/+0.010 AP50-95),
  at the cost of D00/D20 AP50 in some cases. Small, single seed; would need seeds 43/44 to claim anything.
- The primary claim and success criterion were NOT fixed in advance in writing, so test numbers must not be used to pick a
  "winner". Report as exploratory: the class-balanced / geometry-aware loss hypothesis is **not supported** by these runs.
- Not done: seeds 43/44, closest external method comparison, leakage audit, domain/held-out-country experiment, latency per
  variant (loss-only change; inference graph unchanged, not separately measured).

Baseline latency (batch 1, 416, GPU fp32, end-to-end predict()): about 19 ms/image, 2.54 M parameters (`runs/baseline/final_eval.json`).

## Pre-registered follow-up (written 2026-12-12 BEFORE any seed-43 result exists)
Primary claim to test: **C (class weights, cls_pw=0.5) improves D40 AP50-95 over B**, same split, 30 epochs, evaluated on validation.
Success criterion: mean D40 AP50-95 over seeds 42 and 43 is higher for C than B on validation by at least 0.005, with the sign
agreeing in both seeds. Supporting metrics: overall AP50-95, per-class AP50-95. Test is reported afterwards, not used for the decision.
Secondary (exploratory, not a claim): D10 AP50-95 for G/CG. Seed-43 runs: B (`baseline_s43`) and C (`C_s43`).

## Seed-43 result (pre-registered criterion: mean val D40 AP50-95 gain of C over B >= 0.005, same sign in both seeds)
| AP50-95 val / test | seed 42 | seed 43 | mean gain C-B |
|---|---|---|---|
| all, B | .235 / .235 | .229 / .236 | |
| all, C | .233 / .237 | .232 / .235 | +.001 / +.001 |
| D40, B | .156 / .162 | .149 / .171 | |
| D40, C | .151 / .177 | .158 / .171 | +.002 / +.008 |
**Criterion NOT met** (val mean +0.0021; signs -0.0047 and +0.0089). Baseline seed-to-seed spread on D40 val is 0.007. The seed-42 test gain
(+0.015) is not reproduced with seed 43 (0.000). Conclusion: no evidence that class weighting improves D40; claim not supported.
Raw: `runs/variants_eval.json` (seed 42 C/G/CG), `runs/variants_eval_s43.json` (seed 43 B/C), `runs/baseline/final_eval.json`.

## Pre-registered experiment plan, written 2026-12-12 BEFORE any of these results exist
All: seed 42 unless stated, same recipe as above (30 ep, 416, batch 64, AdamW, ...), val used for checkpoint selection, test/held-out reported once.
1. **Per-source test subsets (in-distribution)**: AP50-95 per country for the existing checkpoints B, C, G, CG (seed 42). Subsets = the 7 sources, defined
   before evaluation. Descriptive only (no extra training).
2. **Unseen-country generalisation (leave-Japan-out)**: train on the 6 other sources (their train splits), select checkpoint on their val splits, evaluate
   on ALL Japan images (train+val+test of Japan, 10,506 images, never seen in training). Methods: B and CG.
   Primary claim: CG improves held-out-Japan overall AP50-95 over B by >= 0.005. Supporting: per-class AP50-95, recall. One seed (42): result is
   preliminary and a gain below the seed-noise level seen above (~0.006) would not count as evidence.
3. **Existing larger model (comparator)**: YOLO26s with the identical recipe on the standard split. Question: does the loss variant (or any variant) buy
   what a larger model buys? Reported with parameters, latency (same protocol as baseline), AP50-95. Budgets (compute) are unequal by construction and stated.
4. **If time permits**: seed 43 for G and CG (checks the small D10 signal; claim is exploratory).

**Amendment (2026-12-12, before any hold-out run was trained):** the held-out country was changed from Norway to Japan. Reason: the per-source test
subsets (item 1, in-distribution models) showed Norway AP50-95 of only ~0.06 for all variants even though Norway was in training, so a held-out Norway
experiment would sit near the noise floor; Japan (AP50-95 ~0.23, all four classes with >2,000 boxes) gives a measurable signal. The choice used
in-distribution test subsets only, not any held-out or variant-selection outcome. Per-source results (seed 42, AP50-95, B/C/G/CG):
China_Drone .371/.347/.349/.337; China_MotorBike .439/.472/.444/.456; Czech .130/.132/.124/.144; India .141/.143/.143/.144;
Japan .234/.237/.231/.233; Norway .066/.059/.060/.063; United_States .278/.296/.292/.295 (subsets of 198 to 1,051 images: descriptive, no claim).

## Leave-Japan-out result (seed 42; evaluated on all 10,506 Japan images, never seen in training or checkpoint selection)
| AP50-95 | B | CG | CG-B |
|---|---|---|---|
| held-out Japan, all | 0.0812 | 0.0861 | +0.0050 (exact +0.00497) |
| D00 / D10 / D20 / D40 | .071 / .043 / .192 / .019 | .084 / .056 / .182 / .023 | |
| held-out Japan AP50, P, R | .188, .273, .254 | .206, .313, .266 | |
| seen-domain val (6 sources), all | 0.2289 | 0.2249 | -0.0040 |
Pre-registered criterion (CG-B >= 0.005 on held-out AP50-95): **not met by 0.00003** (exact +0.00497) and, with one seed and the observed seed noise
of ~0.006, indistinguishable from zero in either direction. Held-out AP50-95 is ~3x lower than the seen-domain val (0.081 vs 0.229): the main
finding is the large domain gap, not a method effect. Raw: `runs/heldout_Japan.json`.

## Existing larger model: YOLO26s, identical recipe, seed 42 (standard split)
| | params | val AP50-95 | test AP50-95 | test D40 AP50-95 | test recall |
|---|---|---|---|---|---|
| YOLO26n (B) | 2.54 M | .235 | .235 | .162 | .456 |
| YOLO26s | 9.95 M | .261 | .260 | .191 | .487 |
Gain of the larger model: about +0.026 AP50-95 (val and test) and +0.029 on D40 (test): larger than every loss variant (all within ~0.005 overall) and
larger than the observed seed noise (~0.006). Cost: 3.9x parameters; latency to be measured on idle GPU (not yet), wall time in results.csv.
Raw: `runs/variants_eval_yolo26s.json`.

## Seed 43 for G and CG, latency (final)
Mean gain over B (seeds 42, 43), AP50-95 val / test:
| | C | G | CG |
|---|---|---|---|
| all | +.0014 / +.0011 | -.0009 / -.0031 | +.0013 / -.0012 |
| D00 | -.0056 / -.0067 | -.0000 / -.0038 | -.0078 / -.0112 |
| D10 | +.0049 / +.0024 | +.0084 / +.0067 | +.0102 / +.0096 |
| D20 | +.0040 / +.0013 | -.0051 / -.0082 | +.0010 / -.0038 |
| D40 | +.0021 / +.0075 | -.0068 / -.0070 | +.0019 / +.0004 |
D10 gain of G and CG is positive in all 4 seed x split comparisons (+.004 to +.013); CG D00 negative in all 4. Baseline seed spread on D10: .008 val, .001 test.
Exploratory (named as secondary before the seed-43 runs, no success criterion): hypothesis, not an established strength.
Latency/throughput (idle GPU, fp32, 416; `runs/latency.json`): batch-1 end-to-end predict median 20.6 ms (YOLO26n) vs 19.5 ms (YOLO26s);
forward throughput batch 32: 902 vs 424 img/s. Batch 1 is overhead-bound on this GPU.
