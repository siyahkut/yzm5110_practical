# Baseline and ablation protocol

## Questions

How much can the model learn from class frequency alone? Can the image or the
instruction predict decisions on its own? Does attention help compared with
simple fusion? What changes when one classifier replaces the two binary heads?
The last comparison also changes the loss. A score difference cannot isolate
the effect of head count. Parameter counts and architecture also differ across
the fusion methods.

## Models and objectives

The fixed class order is COMPLIANT, NON_COMPLIANT, INSUFFICIENT_EVIDENCE.

* EXP-01 rof_v1 uses the existing text query and visual patch attention.
* EXP-02 majority_class counts applicable training decisions. A tie goes to the
  first class in the fixed order. It predicts one label without using features.
  The majority.json file holds counts, label and provenance. No thresholds,
  optimizer, losses, binary scores or model selection are needed.
* EXP-03 image_only averages all 768-wide patches before a 256-wide linear
  projection, LayerNorm, GELU and zero dropout.
* EXP-04 text_only applies the same projection block to the 1024-wide text vector.
  The shared dataset reads both cached features. Only the selected input enters
  a single-modality network.
* EXP-05 mean_concat applies the two projection blocks, joins their outputs
  and maps 512 values to 256 with linear projection, LayerNorm, GELU and zero
  dropout. It has no attention.
* EXP-06 rof_single_head keeps the original ROF projections, attention and fusion.
  It uses three logits and mean unweighted cross entropy, -log p(true class).
  The largest logit decides the audit result. Derived diagnostic scores are
  p0 + p1 for observability and p0 / (p0 + p1) for conditional compliance.
  A softmax on the first two logits computes the ratio safely. Diagnostic
  threshold decisions may differ from the three-class decision.

The other neural models use independent observability and compliance heads.
The loss adds two mean binary cross entropies with logits. Observability uses
applicable rows. Compliance uses only truly observable rows. Each mean uses
its own valid count. Empty masks contribute zero. Below 0.5 observability,
the result is insufficient evidence. Otherwise compliance at least 0.5 means
compliant. A lower value means non-compliant.

## Controls and isolation

Use the same natural-language index, frozen features and train/val/test split.
The split checks reject shared scenes, semantic groups and image identities.
Only train updates weights. The training process checks test metadata for
leakage but never materializes test tensors. Keep test results hidden until
all model choices are fixed. Repeated use of test scores for decisions can
make estimates too optimistic.

Use seed 42, FP32, AdamW, learning rate 0.0003, weight decay 0.01, batch 16,
zero workers and up to 100 epochs. Select the highest validation audit macro F1.
Exact ties favor lower validation loss within a model. Stop after 15 epochs
without an increase above the patience reference plus 0.0001. Smaller gains
can still win the checkpoint. Do not rank different objectives by loss.
Keep the software and device fixed. A single seed cannot measure run variation.

## Metrics

Audit accuracy counts correct final decisions over all samples. For each class,
precision divides true positives by predicted positives. Recall divides them
by actual positives. F1 is twice true positives divided by the sum of predicted
and actual positives. Macro F1 averages defined class F1 values. Binary scores
use the positive class and report macro F1 too. Conditional compliance uses
ground-truth observable samples. Undefined or unavailable JSON values are null.
Confusion matrices use truth rows and predicted columns.

Insufficient recall and unsupported decision rate divide correct and incorrect
decisions on insufficient cases by their total count. Also inspect how many
of these cases received approval. False approval rate divides approved
non-compliant cases by all truly non-compliant cases.

Bilingual agreement compares final decisions across Turkish and English rows
in each semantic group. Joint accuracy requires both predictions to be correct.
Counterfactual pairs hold visual identity, language, workspace revision,
question, subject and predicate fixed. They change quantity, operator, both,
or required location and have different true decisions. Observability changes
are separate. Pair counts are denominators. Shared images and samples create
correlation. These comparisons do not prove causal reasoning.

## Windows CMD reproduction

Run each command separately from the project root. Check the software first.
Temporary synthetic fixtures include no real project samples.

```bat
cd /d D:\Codes\multimodel_homework_temp\5SAssist
.venv\Scripts\python.exe scripts\check_baselines.py
.venv\Scripts\python.exe scripts\train_baseline.py --config configs/training/baselines/majority_class.json
.venv\Scripts\python.exe scripts\train_baseline.py --config configs/training/baselines/image_only.json
.venv\Scripts\python.exe scripts\train_baseline.py --config configs/training/baselines/text_only.json
.venv\Scripts\python.exe scripts\train_baseline.py --config configs/training/baselines/mean_concat.json
.venv\Scripts\python.exe scripts\train_baseline.py --config configs/training/baselines/rof_single_head.json
```

The training CLI accepts --index, --epochs, --batch-size, --learning-rate,
--weight-decay, --seed, --device, --output-dir, --patience, --min-delta and
--overwrite. Use a fresh results directory when changing seeds. Overwrite
replaces matching files. Keep reference results separate.

Each results/experiments/<model>_natural_seed42 directory contains configuration,
model information, a summary, validation predictions, metrics and confusion
matrices. Neural runs also save history, curves and initial, best and final
safetensors with JSON sidecars under checkpoints/. The experiment uses cached
features. Total time includes initialization and initial scoring. Mean epoch
time includes training, scoring and best checkpoint writes. GPU peaks cover
training through selection. Encoder extraction is excluded. These times cannot
predict end-to-end production latency.

For independent validation reports run the following commands.

```bat
.venv\Scripts\python.exe scripts\evaluate_baseline.py --checkpoint results/experiments/majority_class_natural_seed42/majority.json --split val
.venv\Scripts\python.exe scripts\evaluate_baseline.py --checkpoint results/experiments/image_only_natural_seed42/checkpoints/best.safetensors --split val
.venv\Scripts\python.exe scripts\evaluate_baseline.py --checkpoint results/experiments/text_only_natural_seed42/checkpoints/best.safetensors --split val
.venv\Scripts\python.exe scripts\evaluate_baseline.py --checkpoint results/experiments/mean_concat_natural_seed42/checkpoints/best.safetensors --split val
.venv\Scripts\python.exe scripts\evaluate_baseline.py --checkpoint results/experiments/rof_single_head_natural_seed42/checkpoints/best.safetensors --split val
```

The evaluator also accepts --index, --device, --output-dir and --overwrite.
It uses the stored thresholds. Under results/evaluations/ each report includes
predictions, metrics, confusion matrices, subgroup support, bilingual results
and counterfactual results. Use --split test only after locking all choices.

Compare the original run and the new runs from saved validation predictions.

```bat
.venv\Scripts\python.exe scripts\compare_experiments.py --split val --experiments results/experiments/rof_v1_natural_seed42 results/experiments/majority_class_natural_seed42 results/experiments/image_only_natural_seed42 results/experiments/text_only_natural_seed42 results/experiments/mean_concat_natural_seed42 results/experiments/rof_single_head_natural_seed42 --output-dir results/comparisons/natural_seed42
```

The comparison writes CSV, JSON, Markdown and five charts. It reads best
validation outputs or, with explicit --split test, independent test report
directories. Keep the index, sidecar and domain files available for resolving
rules in older predictions. Missing resource measurements remain unavailable.
