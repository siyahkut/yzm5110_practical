5SAssist Assembly expansion
Extract into existing repository root 5SAssist, after Maintenance + CNC v2 (CNC003 addon).
Existing dataset files are NOT replaced. New combined annotations and provenance include original 488 records and all new 240 records.
Review ASSEMBLY_REVIEW.txt and all images; annotations are draft visual judgments, not worker-verified ground truth.
Run in activated .venv:
maintenance_cnc_assembly_validate.cmd
maintenance_cnc_assembly_statistics.cmd
maintenance_cnc_assembly_cache.cmd
No training command is included. Cache index: data/features/indexes/maintenance_cnc_assembly_all_natural.jsonl
The source image files are AI-generated photorealistic representations, not actual factory observations. Crops stay in the same scene group and split. Only S1/S2/S3 visual checks covered.
Local integrity checks passed; the repository validator and GPU cache have not run here. Existing files are assumed to match CNC v2 package.
