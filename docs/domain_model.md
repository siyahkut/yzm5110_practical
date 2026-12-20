# Dynamic 5S audit context

A single model can receive a different AuditContext at runtime. The fixed catalog defines the question, evidence standard and scope. A workspace declares a production setting, equipment and named zones. These declarations do not establish what an image shows. An instruction preserves its original text, operation, language and independent revision. Each snapshot selects one revision per instruction ID and may contain several instructions.

## Loading and checking rules

Call five_s_assist.domain.validation.load_context with the repository-relative paths configs/domain/workspace.v2.example.json, configs/domain/instruction.example.json and configs/domain/requirements.example.json, in that order. The catalog defaults to configs/questions.json. For in-memory JSON values call parse_context(workspace, instructions, requirements, questions). The last three inputs are arrays. Use requirements_for(context, question_id) to retrieve a question's rules.

Each atomic rule binds one instruction and question to a zone ID and an explicit boolean applicable. Subject references a declared equipment ID, including arbitrary runtime names for objects or markings. Declare new objects in the workspace. A rule's text expresses exactly one requirement. Inactive rules still need valid references. IDs must be unique within their collection. MissingConfiguration covers absent files, empty rule sets and unconfigured catalog questions. Other ConfigurationError instances indicate invalid declarations. Neither error produces a decision.

| Question | Predicate | Operators | Value |
|---|---|---|---|
| S1.01 | presence | not_exists | omitted |
| S1.02 | presence | exists | omitted |
| S1.03 | quantity | eq, neq, lt, lte, gt, gte, between | nonnegative integer or inclusive [min, max] |
| S2.01 | location | located_in | destination supplied by zone |
| S2.02 | passageway | is_clear | omitted |
| S3.01 | cleanliness | is_clean | omitted |
| S3.02 | waste | located_in | destination supplied by zone |
| S4.01 | marking | exists, is_legible | omitted |
| S4.02 | layout | matches | textual standard |
| S5.01 | history | matches | historical standard |

Presence, quantity, location and marking require a subject. Other predicates allow a zone-level rule. S5.01 requires dated observations. The caller must exclude it from single-image evaluation using single_image_supported.

## Localized declarations and canonical text

LocalizedText accepts {"tr": "Tezgâh"}, {"en": "Workbench"} or both keys in one object. Omitted and null variants are unavailable. At least one string is required. Blank strings and unknown keys are invalid. Original spelling, whitespace and Unicode are preserved. Workspace, equipment and zone names and descriptions, instruction operation and original_text, and requirement text all use this representation. Legacy v2 scalar strings require an explicit language on the owning workspace or instruction. A scalar requirement inherits its instruction language. Localized objects need no language flag.

The fixed catalog retains question_tr and question_en. Select either language explicitly on each call. A missing required variant raises ConfigurationError by default. With allow_fallback=True each missing field uses its available original variant. The question and all headings stay in the requested language. No translation service is involved.

```python
from five_s_assist.domain.serialization import serialize_requirement

result = serialize_requirement(context, "R01", "structured", language="en", allow_fallback=True)
model_text = result.text
fallbacks = result.metadata["fallbacks"]
```

The 5S-v2 interface returns a SerializedRequirement. Only text goes to the model. Metadata carries version, mode, requested language and the field-to-source-language fallback map, for example {"workspace.description": "tr"}. An empty map indicates full requested-language coverage of the emitted fields. The entire work instruction stays outside the atomic input to avoid unrelated rules.

Natural mode (natural) uses LF-separated lines for workspace name and description, referenced equipment when present, zone name and description, fixed question and exact rule text. Structured mode (structured) appends subject code, predicate, operator, JSON value and zone code. Technical values such as screwdriver, quantity, eq, 2 and workbench are shared across languages. The quantity predicate retains its original spelling. Missing optional values render as null. For matches use a stable standard reference in value and put its localized explanation in text.

The serializer excludes workspace, instruction and sample IDs, filenames, splits, labels and notes. Authors must keep free text free of metadata and unrelated requirements. Update the structured rule and both supplied variants together. Human review must check equivalent negation, bounds, location and quantity. The domain checks cover contracts and formatting only.

## Evidence and decisions

A confirmed violation can suffice despite partial coverage. Absence requires adequate coverage and visibility. The following catalog criteria were revised.

- S1.02 requires positive identification for presence and adequate coverage before declaring an item missing. A missed detection alone cannot prove absence.
- S1.03 distinguishes lower and upper bounds. Visible distinct items can prove a minimum or disprove a maximum. Establishing the reverse usually requires adequate coverage. Exact counts combine both tests.
- S4.01 distinguishes confirmed absence or physical illegibility from blur, obstruction or insufficient resolution.

Apply applicability first. Then assess evidence sufficiency and evaluate compliance only when observable. AuditDecision enforces these contracts.

| Status | applicable | observable | compliant |
|---|---|---|---|
| COMPLIANT | true | true | true |
| NON_COMPLIANT | true | true | false |
| INSUFFICIENT_EVIDENCE | true | false | null |
| NOT_APPLICABLE | false | null | null |

Call domain.aggregation.aggregate(context, question_id, decisions) with one AuditDecision per configured requirement ID, including explicit inapplicable entries. Applicability must agree. Ignore inapplicable entries, then prioritize any violation, then insufficient evidence, then unanimous compliance. An entirely inactive set yields NOT_APPLICABLE. Empty or incomplete sets raise configuration errors. This operation combines supplied decisions without running inference.

## Compatibility and research

The legacy workspace, JSONL template and dataset validator continue to use requirement_key and embedded requirements. Migration will need explicit revision links, atomic IDs, reviewed applicability and per-rule evidence labels, preserving scene groups and split isolation. The examples contain declarations only. Future work includes a reviewed natural-language instruction parser, a neural structured encoder and held-out evaluations across unseen workspaces, objects and requirements. Generalization remains unverified.

Run the standard-library checks from the project root with .venv\\Scripts\\python.exe scripts\\check_domain.py.

## Future multilingual dataset and evaluation requirements

Train one shared multilingual ROF model using both Turkish and English examples. Target balanced representation by language and audit condition. Assign equivalent bilingual requirements identical ground-truth labels for the same visual evidence. Keep translations and paraphrases together in the same dataset split and preserve scene grouping. Record language, source variant, translation origin and review provenance in dataset metadata. Exclude metadata and ground-truth labels from semantic model inputs.

Report evidence sufficiency and conditional compliance performance independently for Turkish and English. Evaluate cross-language transfer with held-out language conditions and measure prediction agreement on equivalent bilingual pairs with the same image. Cross-language generalization and consistency remain research questions.
