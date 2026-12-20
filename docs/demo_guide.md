# 5SAssist interactive audit guide

## Purpose

Use this local research demo to ask two separate questions. Is there enough visual
evidence? If there is, does the station meet the selected requirement? A model
score is not a calibrated probability. A human auditor must check the result.
The application cannot count objects or explain a decision in words.

## Prepare the environment

Wait for GPU training to finish before running any GPU demo. The app starts
with CPU selected. Run the following commands in Windows CMD from the 5SAssist
root. Use the existing Python 3.10 environment with the editable package,
PyTorch, Transformers, NumPy, Pillow, safetensors and the local frozen encoders.
No model download is part of setup.

```bat
call .venv\Scripts\activate.bat
python scripts\check_demo.py
python -m pip install --dry-run -r requirements-demo.txt
```

Review the proposed changes first. Do not replace existing ML packages.
Use the install below only after training has finished and you have approved
the dependency plan. If pip proposes replacing an ML package, stop and use
a separate demo environment with matching ML versions.

```bat
python -m pip install -r requirements-demo.txt
python -m pip check
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set STREAMLIT_SERVER_ADDRESS=127.0.0.1
set STREAMLIT_THEME_BASE=light
set STREAMLIT_THEME_PRIMARY_COLOR=#006c68
python -m streamlit run app/streamlit_app.py
```

Open the local address shown in CMD. Keep this academic tool on a trusted
machine. It has no user authentication. Stop the server with Ctrl+C.
The software tests use synthetic inputs only and do not require Streamlit.

## Architecture and model loading

The UI in app/streamlit_app.py uses a session-owned Service in
five_s_assist.demo.inference_service. The service can be used without Streamlit.
Give it validated checkpoint metadata, an AuditContext, one to 32 rule IDs,
a language and a corrected RGB PIL image. It returns a report and optional
attention weights. The UI and service do not write uploads or runtime features
to disk. Browser downloads are explicit. Reports may contain private rule text.

The registry looks for rof_v1 and rof_single_head runs under
results/experiments/<model>_natural_seed<seed>/ for seeds 42, 43 and 44.
It checks training_summary.json, checkpoints/best.json and the SHA-256 of
checkpoints/best.safetensors. The weights are deserialized only on demand.
Refresh the checkpoint list after a run completes. A missing or incompatible
checkpoint cannot be replaced with another model. The original dual-head
metadata format can omit model_id. Only trusted local files should be used.

The first applicable request verifies local encoder fingerprints, implementation
and package versions against training. It loads DINOv3 ViT-B/16 and BGE-M3
with the repository factory. EXIF orientation correction and RGB conversion
precede a bicubic resize to 448 by 448 without a center crop. The model uses
784 row-major patches of width 768. The text encoder uses normalized 1024-wide
CLS vectors. Text over the saved token limit is rejected. Inference uses
float32 and evaluation mode.

The dual head uses the saved visibility threshold first. A score below it gives
insufficient evidence. Otherwise the compliance threshold separates compliant
and non-compliant. The single head uses the largest of three logits. Its evidence
score adds the first two softmax scores. Its conditional score is a softmax
over the first two logits. These scores are diagnostic only. Non-applicable
rules bypass inference. An invalid configuration is an input error.

## Working with the demo

Choose interface and requirement languages separately. Turkish and English
are supported. Enable fallback under advanced settings to use an available
translation when a field is missing. Review the serialized input and fallback
fields. No external translation service is used.

The configured annotation inventory supplies only train and validation image
choices. The selector reads identity and split fields only. A path also marked
as test is excluded. No test images or labels are used. Do not upload held-out
test material. Local JPEG and PNG uploads must be at most 16 MiB and 20 million
pixels with no side above 8192 pixels.

Select a workspace and instruction or show all instructions. Use the editor to
add, edit or remove a rule. Question selection fixes the predicate and allowed
operators. Use a new equipment ID and localized name for a new object. The
name is also its initial description. For detailed equipment descriptions
edit the downloaded configuration and import it again. Only import authorized
JSON for the selected workspace. The fixed question catalog stays local.

Update each supplied translation when changing a condition. Check the
confirmation box before applying or importing. This is a human consistency
check. There is no semantic parser. Natural serialization includes workspace,
equipment when relevant, zone, question and requirement text. A revision alone
does not add words to the model input. Review saved changes in the input
preview and run a new audit. Changes are limited to the current workspace
in this session. Export before changing workspace or closing the session.
Reset restores the original definitions.

## Four presentation scenarios

1. Select a known workstation, one instruction and a complete photo. Select
   several rules and run an audit. Read the evidence decision before the
   conditional decision. For insufficient evidence request another photo.
   Download JSON or CSV if permitted.
2. Keep the image fixed. Select existing quantity rules across instructions
   or create separate rules for exactly two, at least three and at most one
   screwdriver. Confirm the translations and compare in Counterfactual Analysis.
   Report unchanged decisions too.
3. Select one rule. Compare the full photo and a second partial view. Discuss
   whether the evidence score and final decision changed. Avoid assuming a
   partial view must change the answer.
4. Select a seed with both completed checkpoints. In Model Comparison run
   the same image and rule through both models. Separate this live example
   from saved validation results for seed 42. Charts and numbers come from
   results/comparisons/natural_seed42 only. Missing reports stay unavailable.

For dual-head attention select one applicable rule. The normal prediction is
kept. A second pass requests weights and checks that logits agree within
absolute and relative tolerance 1e-5 and that the decision stays identical.
The 28 by 28 grid is scaled back to the original aspect ratio. Color intensity
is relative to each selected map. The single-head forward method does not
expose weights, so this view is disabled for that model.

Attention maps show model attention patterns and do not establish causal explanations or object detection accuracy.

## Resources and troubleshooting

Each browser session holds at most 32 cached feature entries, one encoder pair
and up to two fusion models. Image identity uses oriented RGB pixels and
dimensions. Text identity includes the exact input, language, workspace and
revision context. Encoder changes clear the feature cache. Compatible models
share encoder features and always run their own fusion step. Use Release
to drop references or switch devices. Concurrent sessions multiply RAM and
GPU use. A first request can take time to hash and load local weights.

The resource panel describes the latest request. Cold indicates a fusion model
load. Visual timing includes encoder preprocessing or cache lookup. File upload,
image decoding, UI rendering and downloads are outside service time. CUDA
timings synchronize the device. Memory counters cover the current process,
including a process peak since its last reset. They do not measure other jobs.

If a model is missing, check completion, seed, paths and file hashes. If
compatibility fails, compare the saved encoder settings and package versions.
Use a shorter requirement if the token limit is exceeded. Check translations,
zone, equipment, rule ID and instruction revision after a validation error.
For memory errors release resources and use CPU. For an unavailable attention
map use a dual-head model and verify the ordinary audit first. Unseen objects,
new descriptions and unusual camera views may give unreliable results.
