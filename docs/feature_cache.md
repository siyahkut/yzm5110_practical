# Frozen feature cache

Run the commands from 5SAssist with the editable project environment.

```cmd
.venv\Scripts\python.exe scripts\check_feature_cache.py
.venv\Scripts\python.exe scripts\build_feature_cache.py
.venv\Scripts\python.exe scripts\build_feature_cache.py --serialization-mode structured --index-name mnt_001_structured
```

## Inputs and identity

The builder validates all v2 records and their image provenance before extraction. Supply all splits together. For a different corpus pass --annotations and --manifest and repeat --domain WORKSPACE INSTRUCTIONS RULES for every versioned snapshot. The defaults select the mnt_001 pilot. Domain validation and serialization supply the exact natural or structured Turkish or English text. Text over the configured maximum raises an error. Inactive records are excluded before extraction.

Cache reuse is valid only for frozen weights and matching extraction settings. SHA-256 keys cover canonical sorted UTF-8 JSON, schema version, model configuration, weights, encoder source, library versions, FP32 extraction policy and storage precision. Image identity uses file bytes, resolution, processor configuration and patch geometry. Text identity uses the exact UTF-8 input digest, tokenizer assets, pooling, normalization, maximum length, serialization mode and version. A revision alone does not invalidate unchanged serialized text. A changed location, quantity or operator changes the key when it changes the emitted text. Labels, notes, split and sample IDs are outside both identities.

The builder checks actual local weights once per encoder per run against configs/feature_cache.json. The older model manifest predates local BGE-M3 availability. A sharded fingerprint hashes the canonical weight map and the mapping from shard name to file digest. A changed model requires a separately verified digest and compatible local encoder configuration. Never edit a published snapshot in place.

## Storage and extraction

DINOv3 uses row-major patch tokens without CLS, registers, PCA, augmentation or extra normalization. For ViT-B/16 the 224, 448 and 512 inputs give 196, 784 and 1024 rows respectively with 768 columns. The grid and feature shape are recorded. BGE-M3 stores one L2-normalized 1024-element CLS vector. The visual phase runs first and releases the model before text extraction. Valid hits avoid loading the corresponding model. Default batches are one image and eight texts. Reduce the text batch for long sequences on limited VRAM.

Content-addressed .npy files under visual/MODEL/SIZE and text/MODEL have JSON sidecars with identity settings, shape, dtype and file checksum. Loading disables pickle. Storage defaults to float32. Optional float16 saves space at the cost of rounding. The dataset returns float32 tensors. Use distinct index names for precision and resolution experiments. A forced --rebuild regenerates features. Use --overwrite-index separately to replace a named index. Writes use temporary sibling files. Individual replacements are atomic. Checksums detect interrupted publication of a data/metadata pair. Rerun the builder with --overwrite-index to recover an incomplete index. Use one writer per cache at a time and keep source files stable during a build.

The index metadata records run options, settings, counts, phase timings including model loading and writes, and peak PyTorch CUDA allocations in bytes. A skipped phase reports zero peak and elapsed extraction time. Feature cache bytes include both feature trees and their sidecars across experiments, excluding indexes. Total time ends immediately before publishing metadata. Floating-point results can differ slightly across devices and batch shapes.

## Dataset use

```python
from five_s_assist.features.dataset import CachedFeatureDataset

dataset = CachedFeatureDataset("data/features/indexes/mnt_001.jsonl", split="train")
sample = dataset[0]
patches = sample["visual_features"]
text = sample["text_features"]
```

Each JSONL row links one applicable annotation to two repository-relative paths. Only the two feature tensors are model inputs. Keep metadata and supervision separate. Insufficient evidence keeps observable=false and compliance_target=null in the index. Its tensor placeholder is zero with compliance_loss_mask=0. Apply the mask before computing compliance loss. Observable samples use mask one. All indexed examples have observability_loss_mask=1.

Use a single resolution per batch or a custom collator with explicit padding masks. This offline dataset checks stored identity and file integrity against the index. Rebuild the index after encoder or dataset changes to check current sources. A production cache would also need runtime miss handling, lifecycle management, access controls and latency limits. Training indexes contain labels and should stay outside serving inputs.
