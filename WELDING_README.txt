5SAssist Welding expansion
Extract into existing repository root 5SAssist AFTER successfully installed Maintenance + CNC + Assembly (728 records).
Existing dataset files are NOT replaced. New combined annotations and provenance include original 728 records and all new 240 records.
Review WELDING_REVIEW.txt and all images; annotations are draft visual judgments, not worker-verified ground truth.
Run in activated .venv:
maintenance_cnc_assembly_welding_validate.cmd
maintenance_cnc_assembly_welding_statistics.cmd
maintenance_cnc_assembly_welding_cache.cmd
No training command is included. Cache index: data/features/indexes/maintenance_cnc_assembly_welding_all_natural.jsonl
The source image files are AI-generated photorealistic representations, not actual factory observations. Crops stay in the same scene group and split. Only S1/S2/S3 visual checks covered. No claims regarding safety compliance or actual operational condition.
Local integrity checks passed; the repository validator and GPU cache have not run here. Existing files are assumed to match CNC + Assembly package. The 6 base images were produced by the built-in OpenAI image-generation tool; exact model version not reported. Full prompts in WELDING_GENERATION_PROMPTS.json.
