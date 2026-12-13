# Data dictionary

## CRID source (workbook `Sheet2`) → release record
Source columns (kept exactly, including whitespace): `indicator_id`, `indicator_name`, `risk_category`, `definition`,
`audit_rationale`, `fraud_rationale`, `source_citation`, `notes`.

Release file `data/processed/crid_v0.1.json` top level: `crid_version`, `generated_at`, `source` (`file`, `sheet`,
`sha256`), `counts`, `source_stats`, `evidence_strength_scale`, `review_flags`, `records`.

Record fields: `domain` (`journal_entry` / `vendor_payment`), the 8 source fields above, `evidence_assessment`
(list of `source_row_name`, `evidence_strength`, `source_type`, `sheet_row`, `link_method`), `control_objective`,
`risk_increasing_context`, `risk_reducing_context`, `evidence_to_examine` (all **empty** in v0.1; no audit content is
invented), `status` (`ACTIVE`), `introduced_version`, `last_modified_version`, `deprecated_version`,
`source_sheet_row`.

Review flags (`severity`, `type`, `indicator_ids`, `sheet_rows`, `detail`): `MANUAL_EVIDENCE_LINK` (7),
`SHARED_EVIDENCE_ROW` (1: Super/Privileged Users → JE-06, JE-08), `MULTIPLE_EVIDENCE_ROWS` (1: JE-01, strengths
4 and 3). All remain **unresolved**.

## Mapping file `config/crid_mapping.csv`
`signal`, `crid_id`, `status` (`ACTIVE` | `PROPOSED`), `note`.

## Transaction (Phase 5 schema)
`transaction_id`, `transaction_type`, `amount`, `currency`, `posting_date`, `posting_time`, `user_id`,
`manual_entry` (true / false / `UNKNOWN`), `signals`, `rule_evidence` (`rule_id`, `rule_name`, `triggered`),
`ml_evidence` (`anomaly_score`), `shap_evidence` (`feature`, `importance`), `available_control_evidence`
(`approval_status`, `supporting_documentation`, `business_rationale`; default `UNKNOWN`).

## Assessment output (`AssessmentOutput`)
`transaction_id`, `classification` (`POTENTIALLY_CONTROL_RELEVANT` | `LIKELY_NON_CONTROL_RELEVANT` |
`INSUFFICIENT_EVIDENCE`), `relevant_crid`, `supporting_evidence`, `mitigating_evidence`, `missing_evidence`,
`control_objectives`, `evidence_to_examine`, `assessment_rationale`, `source_trace` (`claim`, `crid_id`).

## Run record (`logs/runs.jsonl`, one JSON object per line)
`run_id`, `timestamp`, `transaction_id`, `transaction_type`, `crid_version`, `prompt_version`,
`system_prompt_sha256`, `model_requested`, `model_name`, `model_version_if_available`, `fallback_used`,
`model_randomness_setting`, `knowledge_selection_method`, `retrieval_settings`, `supplied_crid_ids`,
`selection_trace`, `raw_input`, `raw_model_response`, `parsed_response`, `validation_status` (`VALID` | `INVALID`
| `LLM_ERROR`), `error_code_if_any`, `issues`, `llm_error`, `latency`, `token_usage`.

## Development, validation and final cases
Development case (`DevelopmentCase`): `case_id` (`DEV-A01`..), `split`, `case_type` (A–D), `case_purpose`,
`transaction`, `expected_crid_direct` (recomputed from active mappings), `candidate_crid_unconfirmed`
(`crid_id`, `indicator_name`, `status`, `basis`; assistant proposals, never ground truth), `expected_classification`
and `critical_evidence` (DRAFT), `ground_truth` (`status`, `label_basis`, `reviewer`, `review_date`,
`expected_crid_expert_confirmed`).

Validation/final case (`SplitCase`): `case_id` (`VAL-001` / `FIN-001`), `split`, `provenance`, `description`,
`transaction`. No labels inside case files.

## Expert labels (`ExpertLabel`, `data/expert_labels/expert_labels.json`)
`case_id`, `expert_id`, `reviewer_role`, `review_date`, `classification`, `relevant_crid`,
`clearly_irrelevant_crid`, `critical_evidence`, `notes`. Shipped empty.

## Formal configuration (`config/formal_evaluation.json`)
`schema_version`, `frozen`, `approved_by`, `approval_date`, `CRID_VERSION`, `PROMPT_VERSION`, `SYSTEM_VERSION`, `MODEL`,
`ALLOW_MODEL_FALLBACK`, `KNOWLEDGE_SELECTION` (`method`, `top_k`, `min_score`), `MODEL_RANDOMNESS` (`temperature`),
`metric_definitions` (`binary_positive_label`, `reliance_definition_approved`), `excluded_auditor_ids`,
`excluded_auditor_prefixes`, `fingerprints` (`crid_release_sha256`, `mapping_sha256`, `prompt_sha256`,
`output_schema_sha256`).

## Auditor response (`logs/auditor_responses.jsonl`)
`response_id`, `timestamp`, `auditor_id` (pseudonym), `transaction_id`, `transaction_type`, `transaction_sha256`,
`condition` (1–3), `condition_label`, `auditor_classification`, `confidence` (1–5), `review_time_seconds`,
`comments`, `ai_assessment_shown`, `ai_run_id`, `ai_validation_status`, `crid_version`. No AI text or classification.

## Release manifest (`data/processed/crid_release_manifest.json`)
`releases[]`: `version`, `file`, `sha256`, `date`, `counts`, `records_added`, `records_modified`,
`records_deprecated`, `reason`.

## Error codes (protocol Section 30)
E1 selection omission · E2 selection contamination · E3 grounding · E4 evidence invention (incl. UNKNOWN stated as
present/absent) · E5 evidence omission · E6 polarity · E7 classification · E8 overstatement · E9 source-trace ·
E10 format. Validator issue codes: `UNPARSEABLE_JSON`, `SCHEMA_ERROR`, `UNAPPROVED_LABEL`, `FORBIDDEN_LABEL`,
`TRANSACTION_ID_MISMATCH`, `CRID_NOT_SUPPLIED`, `NONEXISTENT_CRID`, `OVERSTATEMENT`, `UNKNOWN_EVIDENCE_ASSERTED`.
