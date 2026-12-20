# 5SAssist

**Evidence-aware multimodal workstation auditing in Turkish and English.**

5SAssist evaluates one workstation photograph against a selected 5S requirement. It first asks whether the photograph provides enough evidence. Only then does it decide whether the requirement is satisfied. For example, a photo that hides the tool rack can lead to `INSUFFICIENT_EVIDENCE` even when the rule is clear.

This is an academic prototype for YZM5110. Its scores are uncalibrated. Human review is required before acting on an audit.

## What is included

- A bilingual domain model, editable work instructions and deterministic conflict checks for station audits. Counterfactual analysis can deliberately compare conflicting rules.
- A synthetic dataset covering maintenance, CNC, assembly and welding. The combined annotation file has 968 records across 24 scene groups.
- ROF-V1 training, independent evaluation, five baseline and ablation variants, and a local Streamlit demo.

| Split | Records | Scene groups | Purpose |
| --- | ---: | ---: | --- |
| Train | 684 | 16 | Fit parameters |
| Validation | 144 | 4 | Select checkpoints |
| Test | 140 | 4 | Final held-out evaluation |

**External assets:** pretrained weights, generated feature caches and trained checkpoints are excluded from Git. Steps 1–2 work without model downloads. For live predictions, complete steps 3–5 or supply compatible local models and a completed experiment directory.

## 1. Set up the environment

Run the following in **Windows CMD**. The reference system uses Python 3.10.11, PyTorch 2.6.0 with CUDA 12.4 and Transformers 4.56.2. Use a compatible NVIDIA driver for the CUDA commands.

```bat
git clone https://github.com/siyahkut/yzm5110_practical.git
cd yzm5110_practical
py -3.10 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.56.2 huggingface-hub==0.34.4 tokenizers==0.22.2 safetensors==0.6.2 numpy==2.2.6 Pillow==12.3.0 sentencepiece
python -m pip install -r requirements-demo.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python scripts\check_environment.py
```

Run all later commands from this repository root. In a new terminal, reactivate the environment with `call .venv\Scripts\activate.bat`. The editable package is named `five_s_assist`. The historical environment snapshots are for reference only. Use the commands above for a fresh installation.

## 2. Check the software and dataset

```bat
python scripts\check_domain.py
python scripts\check_dataset_schema.py
python scripts\check_feature_cache.py
python scripts\check_rof_training.py
python scripts\check_rof_experiment.py
python scripts\check_baselines.py
python scripts\check_demo.py
python scripts\check_requirement_conflicts.py
call maintenance_cnc_assembly_welding_validate.cmd
call maintenance_cnc_assembly_welding_statistics.cmd
```

The software checks use fixtures. The last two commands inspect the combined dataset and its domain definitions. Resolve any validation errors before extracting features. Keep translations and related scene views in their assigned splits.

## 3. Obtain the frozen encoders

Request access to [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) and accept the provider's license before downloading. Also review the [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3). Use your own authorized Hugging Face account. Never put a token in source control.

```bat
hf auth login
hf download facebook/dinov3-vitb16-pretrain-lvd1689m config.json preprocessor_config.json model.safetensors --revision 5931719e67bbdb9737e363e781fb0c67687896bc --local-dir models/pretrained/dinov3-vitb16
hf download BAAI/bge-m3 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --revision 038773d84178649586cfdf228df3e2a0838a5180 --local-dir models/pretrained/bge-m3
```

The cache builder checks weight hashes against [configs/feature_cache.json](configs/feature_cache.json). On a mismatch, check the revision and download integrity. The demo also verifies encoder code, preprocessing and package versions. Keep the same environment for extraction, training and inference.

## 4. Build the combined feature cache

```bat
call maintenance_cnc_assembly_welding_cache.cmd
```

This wrapper passes all domain bundles, annotations and the image manifest to the cache builder. The bare Python script defaults to a smaller pilot. The combined run should produce:

- `data/features/indexes/maintenance_cnc_assembly_welding_all_natural.jsonl`
- `data/features/indexes/maintenance_cnc_assembly_welding_all_natural.json`
- Content-addressed visual and text features under `data/features/`.

DINOv3 uses 448 × 448 inputs and returns 784 patch vectors of width 768. BGE-M3 produces a normalized 1024-dimensional CLS vector from the natural-language requirement. ROF-V1 uses the projected text as the query and visual patches as keys and values. Compliance loss is masked when the ground truth indicates insufficient evidence.

## 5. Train ROF-V1 and evaluate validation performance

```bat
python scripts\train_rof_experiment.py --config configs/training/rof_experiment_v1.json --device cuda
python scripts\evaluate_rof_experiment.py --checkpoint results/experiments/rof_v1_natural_seed42/checkpoints/best.safetensors --split val --device cuda
```

The [reference configuration](configs/training/rof_experiment_v1.json) uses seed 42, FP32, AdamW, a learning rate of 0.0003, batch size 16 and at most 100 epochs. Validation audit macro F1 selects the best checkpoint. Lower validation loss breaks ties. Early stopping uses patience 15 and a minimum improvement of 0.0001.

Inspect `training_summary.json`, `history.csv`, `learning_curves.png` and `metrics.best.val.json` in `results/experiments/rof_v1_natural_seed42/`. Preserve the checkpoint JSON sidecars. Choose a new `--output-dir` for repeat runs. Device and library changes may affect numerical results. CPU runs can use `--device cpu` where supported.

## 6. Reproduce the baseline comparison

```bat
for %M in (majority_class image_only text_only mean_concat rof_single_head) do python scripts\train_baseline.py --config configs/training/baselines/%M.json
python scripts\compare_experiments.py --split val --experiments ^
 results/experiments/rof_v1_natural_seed42 ^
 results/experiments/majority_class_natural_seed42 ^
 results/experiments/image_only_natural_seed42 ^
 results/experiments/text_only_natural_seed42 ^
 results/experiments/mean_concat_natural_seed42 ^
 results/experiments/rof_single_head_natural_seed42 ^
 --output-dir results/comparisons/natural_seed42
```

Use `%%M` instead of `%M` inside a batch file. The comparison reads saved validation predictions and writes CSV, JSON, Markdown and charts. It checks feature settings, index identity and evaluation population. Review class support, insufficient-evidence recall, false approvals, bilingual agreement and joint correctness alongside macro F1.

## 7. Run the local demo

```bat
python -m streamlit run app/streamlit_app.py
```

Open the local address printed by Streamlit. Select the interface and requirement languages, a completed model, a seed, a workspace and a permitted sample or upload. Select one or more requirements and run the audit. Resolve conflicting rules in Station Audit or compare them in Counterfactual Analysis. Changes remain in the current session. The live two-model comparison requires both ROF checkpoints for the same seed.

## 8. Evaluate the held-out test split once

Freeze model and threshold choices before this step. Test results must not guide tuning.

```bat
python scripts\evaluate_rof_experiment.py --checkpoint results/experiments/rof_v1_natural_seed42/checkpoints/best.safetensors --split test --device cuda --output-dir results/evaluations/rof_v1_natural_seed42_best_test
```

With only four held-out scene groups, related images and bilingual observations are correlated. Results on the synthetic corpus cannot establish production readiness.

## Further reading

[Dataset schema](docs/dataset_schema_v2.md) · [Feature cache](docs/feature_cache.md) · [Experiment protocol](docs/rof_experiment_protocol.md) · [Baseline protocol](docs/baseline_experiment_protocol.md) · [Demo guide](docs/demo_guide.md)

