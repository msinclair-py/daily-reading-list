---
status: accepted
---

# Zero-embedding, prompt-bounded Feedback conditioning in Personal Digest Triage

Reader Feedback on Shared Digest and Personal Digest Papers—reconciled across canonical `PaperIdentity` and persisted with server-resolved Paper snapshots tagged by origin Digest kind—conditions future Personal Digest curation strictly inside the batched `pydantic-ai` Triage stage rather than through embedding retrieval, pre-Triage keyword filtering, or post-Triage numerical score offsets. Each Personal Digest Triage batch selects at most 12 deterministic few-shot examples (`<= 6` thumbs-up and `<= 6` thumbs-down, matched to batch-eligible Profile Topics via personal Topic names or `Topic.matches_text` keyword matching and omitting `paper_id` to prevent ID-echo retries on `prompted` open-weight endpoints) under a bounded `±1..2` point rubric subordinated to current `Topic.intent` and `exclude_keywords`, while toggling Feedback leaves `topics.json`-fingerprinted `profile_seen_paper_identities` intact. This avoids local ML/vector dependencies and `/v1/embeddings` requirements unavailable on ALCF Globus chat endpoints, preserves cross-Profile Source discovery and `PaperSynthesis` caches (ADR-0004), prevents single negative Feedback judgments from suppressing entire Topics, and prevents interactive thumb toggles from triggering redundant 7-day lookback LLM Triage bursts.
