# Daily Reading List

Scheduled `pydantic-ai` harness that discovers newly published scholarly **Papers** across open **Sources** (OpenAlex, arXiv, Europe PMC, and configurable RSS/Atom **Sources**), performs semantic **Triage** against user-defined **Topics**, synthesizes concise **Briefs** and structured **Extended Summaries** from open-access full text (or public abstracts when closed-access), and renders immutable dated **Digests** as self-contained static HTML.

## Quickstart

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

1. **Install dependencies:**

   ```bash
   uv sync
   ```

2. **Authenticate your active model profile:**

   The default profile in [`models.json`](models.json) is `alcf-tara` (`openai/gpt-oss-120b` on the ALCF Inference Service via Globus tokens):

   ```bash
   uv tool install alcf-tokens
   alcf-tokens login inference
   alcf-tokens test-token inference
   ```

   To use a commercial or local OpenAI-compatible endpoint instead, update `active_profile` in [`models.json`](models.json) and export the corresponding API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_COMPATIBLE_API_KEY`).

3. **Run a dry-run preview (does not modify SQLite):**

   ```bash
   OPENALEX_MAILTO="you@example.com" uv run daily-reading-list run --dry-run
   ```

   Open `output/dry-run.html` in your browser to inspect the preview **Digest**.

4. **Publish a persisted Digest:**

   ```bash
   OPENALEX_MAILTO="you@example.com" uv run daily-reading-list run
   ```

   Persists seen **Paper** identities and **Digests** in `data/digests.sqlite3`, caches downloaded open-access PDFs under `output/pdfs/` (pruned after `pdf_retention_days`), and writes `output/index.html` plus `output/digests/YYYY-MM-DD.html`.

## CLI Commands

```text
daily-reading-list run [--days DAYS] [--dry-run]
daily-reading-list render
daily-reading-list schedule {install [--time HH:MM],status,uninstall}
```

- **`run`** — Query configured **Sources**, deduplicate against `data/digests.sqlite3`, run **Triage** and single-**Paper** summarization, prune expired cached PDFs, and render `output/`. Pass `--days` to override the lookback window or `--dry-run` to write `output/dry-run.html` without mutating SQLite.
- **`render`** — Rebuild `output/index.html` and all archived `output/digests/YYYY-MM-DD.html` pages directly from `data/digests.sqlite3` with zero network or model calls.
- **`schedule`** — Install, inspect, or remove the user-level macOS `launchd` daily job (defaults to `07:00` local time).

## Configuration

Configuration is split across two tracked, secret-free JSON files:

- **[`topics.json`](topics.json)** — Global curation `settings` (`max_papers_per_digest`, `min_relevance_score`, `per_source_candidate_limit`, `triage_batch_size`, `initial_lookback_days`, `max_lookback_days`, `pdf_retention_days`, `mailto`, `rss_feeds`) and research `topics` (`name`, natural-language `intent`, search `keywords`, and `exclude_keywords`).
- **[`models.json`](models.json)** — Named model endpoint `profiles` (`openai`, `anthropic`, `google-gla`, `openai_compatible`), `active_profile`, optional per-stage overrides (`triage_profile`, `summarizer_profile`), `structured_output_mode` (`auto`, `native`, `tool`, `prompted`), and runtime `auth` strategies (`alcf_globus` or `env`).

### Environment Variables

| Variable | Purpose |
| --- | --- |
| `OPENALEX_MAILTO` | Fallback polite-pool contact email for OpenAlex when `settings.mailto` in `topics.json` is `null`. |
| `DAILY_READING_LIST_ALERT_WEBHOOK_URL` | Optional failure alert webhook (`ntfy.sh`, Slack, Discord, or generic JSON) notified on total **Source**/model outages or expired ~30-day ALCF Globus High-Assurance sessions. |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` / `OPENAI_COMPATIBLE_API_KEY` | Runtime credentials for profiles using `"type": "env"`. |

## Deployment

- **Local macOS:** Run `uv run daily-reading-list schedule install --time 07:00` and bookmark `file:///.../output/index.html`.
- **AWS Lightsail (Ubuntu 24.04 + Caddy + `systemd` timer):** Follow the step-by-step runbook and unit templates in [`deploy/README.md`](deploy/README.md).

## Development

```bash
uv run pytest
uv run ruff check
uv run ty check
```

See [`GLOSSARY.md`](GLOSSARY.md) for canonical domain terms and [`docs/adr/`](docs/adr/) for architecture decision records.
