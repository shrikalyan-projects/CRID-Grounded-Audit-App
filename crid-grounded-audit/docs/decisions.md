# Decisions

## Approved (Phase 0/1)
1. Evidence strength: source values preserved exactly. Flag for research-team review, do not resolve:
   JE-01 maps to two source rows (After-Hours = 4, Weekend/Holiday = 3); JE-06 and JE-08 share one row ("Super / Privileged Users").
2. v0.1: `control_objective`, `evidence_to_examine`, `risk_increasing_context`, `risk_reducing_context` left empty. No invented audit guidance.
3. Direct mappings active: after-hours -> JE-01, period-end -> JE-02, manual -> JE-12.
   Proposed, NOT active (need approval): SoD -> JE-10, missing documentation -> JE-16.
4. LLM: Groq Free plan only. Primary `openai/gpt-oss-120b`, backup `openai/gpt-oss-20b` if available in the free account.
   No paid APIs/billing. Model IDs configurable in `config/system_config.json`. Handle rate-limit errors clearly; allow retry after reset.
5. All tools and dependencies must be free for development and demonstration.
