# ROF-V1 supervised experiment protocol

## Windows CMD

Run from the repository root in the existing environment. CLI paths are repository-relative
and use forward slashes. The first command after changing directory checks the software
using temporary CPU fixtures. The subsequent commands start real training and scoring
and should be run separately when the experiment design has been fixed.

```bat
cd /d D:\Codes\multimodel_homework_temp\5SAssist
.venv\Scripts\python.exe scripts\check_rof_experiment.py
.venv\Scripts\python.exe scripts\train_rof_experiment.py --config configs/training/rof_experiment_v1.json --device cuda
.venv\Scripts\python.exe scripts\evaluate_rof_experiment.py --checkpoint results/experiments/rof_v1_natural_seed42/checkpoints/best.safetensors --split val --device cuda --output-dir results/evaluations/rof_v1_natural_seed42_best_val
.venv\Scripts\python.exe scripts\evaluate_rof_experiment.py --checkpoint results/experiments/rof_v1_natural_seed42/checkpoints/best.safetensors --split test --device cuda --output-dir results/evaluations/rof_v1_natural_seed42_best_test
```

Training accepts --config, --index, --epochs, --batch-size, --learning-rate,
--weight-decay, --seed, --device, --output-dir, --patience, --min-delta and --overwrite.
For another seed choose a matching new output directory. The default run name stays fixed.
Evaluation requires --checkpoint and --split (train, val or test). It also accepts
--index, --device, --output-dir and --overwrite. Device choices are auto, cpu and cuda.
Choose a dedicated directory under results/. Existing directories are refused by
default. Explicit --overwrite replaces matching files and may leave unrelated artifacts.
Keep the pilot script train_rof.py for the separate train-only sanity check.

## Split contract

The combined cache index, its JSON sidecar, referenced annotations, manifests and
domain bundles must be kept together. The dataset checks the index SHA256 and the
feature shapes. Before loading features the experiment verifies nonempty train, val
and test partitions, unique sample IDs, valid masks and agreement with referenced
annotations. Scene groups, semantic groups, visual cache keys, image paths, IDs and
hashes where available may not cross splits. Visual cache keys include the image
digest and visual settings. Counts describe applicable cache records and distinct
scene groups. This detects recorded identity overlaps. Related images with different
IDs and hashes still require careful dataset curation.

Only the shuffled train view updates parameters. Both train and val metrics are
recomputed in evaluation mode without gradients after every optimization epoch.
The next optimizer pass restores training mode. The training script reads test
metadata for integrity checks and never creates a test loader. Lock all modeling
decisions before independent test scoring. Repeated test-guided tuning compromises
the held-out estimate.

## Model and optimization

The existing ROF-V1 consumes only cached patch tensors and text vectors. Labels,
sample metadata, split, filenames and domain rules stay outside the network.
Defaults are AdamW, learning rate 0.0003, weight decay 0.01, batch size 16,
100 epochs, FP32, zero workers and seed 42. The seed controls initialization
and shuffling. Deterministic algorithms are requested. Hardware and library
changes can still affect results.

Observability BCE with logits uses applicable samples. Compliance BCE with logits
uses only truly observable, applicable samples, independently of predicted visibility.
Insufficient evidence contributes no compliance supervision. Each loss averages
over its own valid targets across the epoch, with zero for an empty mask.
Total loss is observability loss (fixed unit weight) plus lambda_compliance times
compliance loss (default 1). Fully masked batches skip the update. Invalid logits,
losses or gradients abort the run.

## Selection and reporting

Epoch zero is a baseline. Among completed epochs maximize validation audit macro
F1. On exact F1 ties prefer lower validation total loss. An exact tie on both
retains the earlier epoch. The patience counter uses a separate reference F1.
The first epoch sets it. A score strictly above the reference plus min_delta
(default 0.0001) updates the reference and resets patience. Smaller improvements
can win the checkpoint without resetting patience. After 15 consecutive epochs
without such a reset training stops, unless early_stopping is false.

Sigmoid probabilities use checkpoint thresholds (both default to 0.5).
Below the visibility threshold the decision is INSUFFICIENT_EVIDENCE.
Otherwise at or above the compliance threshold it is COMPLIANT, else NON_COMPLIANT.
Report positive-class precision, recall, F1 and accuracy for observability and
conditional compliance. The three-class audit uses those decision labels in
COMPLIANT, NON_COMPLIANT, INSUFFICIENT_EVIDENCE order. Rows of confusion matrices
are true classes. Columns are predictions. Undefined ratios serialize as null.
Macro F1 averages defined class F1 values. Review support and macro_classes,
particularly for small groups.

The training directory contains config.resolved.json, model_info.json, training_summary.json,
initial/best/final safetensors with JSON sidecars, metrics for both splits at all
three stages, best validation predictions and confusion matrices, history.csv,
history.json and learning_curves.png. History separates optimizer-pass losses from
fixed-weight train and val scores. JSON includes matrices. CSV contains scalar
columns. Six train/val plots mark the selected epoch and leave undefined scores blank.
The best checkpoint must reproduce the stored validation predictions exactly.
Peak CUDA memory is allocated tensor memory in bytes. Checkpoints omit optimizer state.

## Independent scoring

Use trusted checkpoint and sidecar pairs. The evaluator checks weight checksum,
strict state loading, label order, architecture, exact dataset index digest and
feature settings. It keeps the saved thresholds and creates no optimizer. Changing
the index path is supported only for an identical index. Domain bundles from
the cache sidecar supply structured rules after prediction.

Each run writes metrics.json, predictions.jsonl, confusion_matrices.json,
evaluation_summary.json and metrics_by_*.json for workspace, question, operator,
language and scene. Each group includes support and conditional target counts.
bilingual_consistency.json reports TR/EN agreement and joint correctness within
semantic groups. counterfactual_metrics.json separates observable compliance
contrasts from observability changes. Pairs hold visual identity, language,
workspace revision, question, subject and predicate fixed. Controlled quantity,
operator, combined quantity/operator and location changes require different true
outcomes. Joint correctness requires both predictions to be right. Pair counts
are correlated because samples and scenes can recur.
