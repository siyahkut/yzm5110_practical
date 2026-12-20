# ROF-V1 pilot

The 120 training annotations come from six images and **one independent scene family**.
The 60 semantic groups have Turkish and English examples. Fitting these records
checks optimization and conditioning on runtime instructions. Memorization is
possible. Even perfect training scores cannot establish generalization, industrial
accuracy or production readiness.

## Running in Windows CMD

```bat
cd /d D:\Codes\multimodel_homework_temp\5SAssist
.venv\Scripts\python.exe scripts\check_rof_training.py
.venv\Scripts\python.exe scripts\train_rof.py --config configs\training\rof_pilot.json --device cuda
```

Run verification first. It uses synthetic tensors and temporary files on CPU
and repeats the checks on CUDA when available. Training accepts --index,
--epochs, --batch-size, --learning-rate, --seed, --device auto|cpu|cuda and
--output-dir. Choose a new experiment directory for each run. Explicit
--overwrite replaces matching outputs and can leave unrelated files in place.

## Forward path

CachedFeatureDataset supplies frozen DINOv3 patches [B,N,768] (N=784 here)
and BGE-M3 vectors [B,1024]. The text represents the dynamic requirement.
Only these two tensors enter ROF. IDs, languages, masks and labels stay outside.
Linear projections produce [B,N,256] and [B,256]. In batch-first multi-head
attention, projected text is one query and projected patches provide keys
and values. Each of eight heads computes

    A = softmax(Q K^T / sqrt(32))    along the patch axis
    H = A V

The attention output projection combines the concatenated heads. Concatenating
the attended vector with projected text gives 512 features. A linear layer maps
these to 256, followed by LayerNorm, GELU and configurable dropout. Two linear
heads each yield [B] raw logits. In evaluation, return_attention=True also
returns per-head patch weights [B,8,N]. These are descriptive weights with
no demonstrated causal interpretation. Training avoids requesting them.

## Supervision and gradients

For each head h with binary target y, logit z and mask m, compute

    L_h = sum(m * BCEWithLogits(z, y, reduction="none")) / max(1, sum(m))
    L = L_observability + lambda_compliance * L_compliance

The observability mask selects applicable samples. The compliance mask selects
applicable samples with ground-truth observability. Insufficient evidence
supervises only observability. Masked placeholders have zero logit gradient.
An empty head contributes zero. A fully masked batch skips the optimizer step.
Gradients flow through both supervised heads into shared fusion, attention and
projections. Missing or nonfinite gradients and numerical failures stop the run.
Each epoch aggregates the two loss numerators and valid counts separately.
History records optimization losses across changing weights and accuracies
from a fixed post-epoch evaluation without gradients.

## Training-set evaluation

Apply sigmoid only for inference. Below 0.5 observability, predict
INSUFFICIENT_EVIDENCE. Otherwise compliance at least 0.5 gives COMPLIANT,
and lower scores give NON_COMPLIANT. Applicability is external.

* Evaluate observability on all applicable records and conditional compliance
  on all truly observable records, including missed observations. Use the
  independent compliance probability for the latter.
* Report binary accuracy, precision, recall, F1 and confusion matrices.
  Evaluate final decisions with accuracy, macro F1, class support, per-class
  precision, recall and F1. Matrix rows are truth and columns are predictions.
  Undefined ratios are null. Macro F1 averages defined class scores.
* Compare every Turkish-English pair within a semantic group. Agreement is
  a percentage. Inspect joint correctness separately because two errors can agree.
* Compare controlled requirement changes as described below.

## Saved-prediction counterfactual evaluation (Task 07C)

From the repository root in Windows CMD run
`.venv\Scripts\python.exe scripts\evaluate_counterfactual.py`.
The script creates only results/training/rof_v1_pilot/counterfactual_evaluation.json
and refuses to replace an existing report. The original metrics.final.json
retains the historical zero count. No checkpoint or encoder is loaded.

The former grouping key required identical instruction IDs and revisions.
In MNT-001, WI-01/R01 asks for two screwdrivers while WI-05/R05 asks for
three. Requiring the same instruction discarded the intended contrast.
The pilot resolver now checks each instruction revision against its own
annotation and validated domain snapshot. The standalone script also checks
the saved training index digest, sample coverage, visual keys and labels.
Structured fields are evaluation metadata only. For another dataset supply
resolved rules or extend the pilot resolver with the corresponding snapshots.

Hold visual cache key (image content and feature settings), workspace ID
and revision, language, question, subject and predicate fixed. Require
different true decisions. At fixed zone distinguish quantity, operator and
combined quantity_and_operator changes. Use the first two subgroups to study
isolated effects. Location rules may change zone alone. Identical rules,
translations across languages and unrelated subjects are excluded.

The counterfactual section requires two observable samples. The separate
observability_counterfactual section requires exactly one insufficient-evidence
label. Each unordered sample-ID pair contributes once. Transition direction
uses ascending sample ID and has no temporal meaning. Joint accuracy divides
pairs with both final decisions correct by eligible pairs. Prediction-change
rate divides pairs with unequal predictions by that same count, even when
wrong. Both rates are null for empty groups. Breakdowns by question,
intervention, language and ground-truth transition use their own denominators.
Pairs share samples and images, so they are correlated and cannot be treated
as independent statistical samples. These are descriptive training-set results.

## Reproduction and artifacts

The pilot uses train for optimization and evaluation. Host memory holds the
small cached dataset. Defaults are 150 epochs, batch 16, AdamW at 0.001,
zero weight decay and dropout, unit compliance weight, FP32 and zero workers.
Seed 42 controls initialization and shuffling. Deterministic algorithms may
raise on unsupported operations. Different hardware or library versions may
yield different results.

Under results/training/rof_v1_pilot/ inspect the resolved config, model info,
initial and final training metrics, confusion matrices, predictions, CSV and
JSON history, three loss curves and training summary. Compare initial and final
losses and joint correctness. SUCCESS indicates completed execution only.
Initial and final safetensors files contain weights only. JSON sidecars describe
the architecture, feature settings, index identity, training settings and epoch.
Use trusted sidecars and weights together. Hash checks detect corruption and
cannot authenticate a replaced pair. Strict loading and final prediction
comparison check the round trip. No pickle or optimizer state is needed.

Future work needs independent scene families for validation and held-out tests,
including unseen workspaces. Keep related views, translations and paraphrases
in one split. Tune thresholds on validation only. Measure each language,
cross-language transfer and paired consistency separately on held-out data.
