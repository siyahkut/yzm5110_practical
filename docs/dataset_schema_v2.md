# 5SAssist dataset schema 2.0

One JSONL object represents one image and one atomic rule. The bilingual template illustrates two annotations for a single fictional image. It supplies no training evidence. Keep every split in the same validation input.

## Required fields

| Fields | Contract |
|---|---|
| schema_version | String "2.0" |
| sample_id | Unique nonempty annotation identifier |
| scene_group | Physical scene family across edits and crops |
| semantic_group | One image and one structured requirement across languages and paraphrases |
| image | Repository-relative POSIX path under data/images |
| workspace_id, workspace_revision | Exact workspace snapshot, both strings |
| instruction_id, instruction_revision | Exact work instruction in this workspace |
| requirement_id, question_id | Atomic rule scoped to that instruction revision and its fixed question |
| language, split | tr or en and train, val or test |
| applicable, observable, compliant | Strict domain labels below |
| annotation_note | Nonempty reviewer rationale, private to annotation |

## Domain history

DomainRegistry.from_files accepts a list of triples of repository-relative workspace, instruction and requirement JSON paths. The default triple is the three configs/domain examples. Supply repeated --domain WORKSPACE INSTRUCTIONS RULES arguments to either CLI to replace the defaults. Each triple is a complete Task 04A snapshot. Keep separate bundles for multiple revisions of an instruction. Scope an instruction ID to the workspace and its rules to the instruction revision. Duplicate snapshot keys or conflicting declarations fail. Preserve immutable versioned files and the catalog with each dataset release. Never edit a published revision in place. The registry cannot recover an overwritten file from a prior run.

The existing domain contract requires unique requirement IDs within a single bundle. Separate bundles can reuse local rule IDs. Serialization requires the requested language with no fallback. Review translation equivalence manually. Use a new revision for updated instructions. Keep domain files and language provenance under version control.

## Evidence and targets

| Status | applicable | observable | compliant | observability mask | compliance mask |
|---|---|---|---|---|---|
| COMPLIANT | true | true | true | 1 | 1 |
| NON_COMPLIANT | true | true | false | 1 | 1 |
| INSUFFICIENT_EVIDENCE | true | false | null | 1 | 0 |
| NOT_APPLICABLE | false | null | null | 0 | 0 |

AuditDecision enforces the table. Applicability must agree with the referenced rule. Missing labels are errors. A visible violation can be decisive in a partial view. A visible count can establish a minimum or violate a maximum. A missing item or shortfall normally requires full relevant coverage. An unobserved region cannot establish visible absence. Reject S5.01 for single-image records.

Call dataset.validation.validate_dataset(path, registry, mode="natural") and use report.require_valid() before consuming items. The alternative mode is "structured". Pass validated items to dataset.loader.training_items to exclude inactive rules. Each item exposes the resolved workspace, question, requirement and image path for lookup. Only decoded pixels and item.text belong in semantic inputs. Keep targets and metadata separate. Never feed filenames, identifiers, split, provenance, notes or labels into the encoder.

## Grouping and provenance

Use a separate semantic group for each different rule on an image, such as eq 2, eq 3, lte 2 and gte 2. Their outcomes can differ. The validation key combines image content hash when available (otherwise canonical path), workspace ID and revision, question, subject, predicate, operator, value and zone. Equivalent structured rules share a group and labels even when wording changes. A shared semantic group cannot join differing rules. Reviewers must encode meaningful distinctions in structured fields. Arbitrary prose equivalence requires human review.

Use --manifest data/manifests/image_provenance.template.jsonl for the schema example. A supplied manifest must cover every referenced path. Required fields are image_path, scene_group, source_type and manual_review_status. Record generated imagery as generated. Record model, version, prompt, seed, transformation, parent, ISO creation date and SHA-256 when available. Unknown details can be null. Parents must be listed with matching scene groups. Full checks hash image bytes and compare declared hashes. Schema-only checks use supplied hashes and skip image access. File equality cannot catch all near duplicates. Review edited scenes and crops together before splitting.

## Commands and limitations

Run from 5SAssist using the project interpreter. Both validation and statistics accept --annotations, --schema-only, --domain and --manifest. The validator accepts --schema auto, legacy or 2.0. Existing legacy records retain the embedded requirements format and legacy validator. Migrate by reviewing each atomic rule and label, preserving scene families and assigning exact revisions and semantic groups. Do not copy a question-level outcome to every atomic rule without review.

Statistics count unique paths separately from rows. Counterfactual image groups count paths with multiple rule keys. Missing configurations count unresolved sample references. Invalid reports are partial and return a nonzero exit code. Use independent held-out workspace, rule and production-type partitions to study generalization. This schema provides no industrial performance estimates.
