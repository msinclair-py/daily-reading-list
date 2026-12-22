# Daily Reading List

Scheduled `pydantic-ai` harness and FastAPI web reader that discovers newly published scholarly **Papers** across open **Sources** (OpenAlex, arXiv, Europe PMC, and configurable RSS/Atom **Sources**), performs semantic **Triage** against research **Topics** (conditioned on per-**Profile** **Feedback** for **Personal Digests**), synthesizes concise **Briefs** and structured **Extended Summaries** from open-access full text (or public abstracts when closed-access), and serves immutable dated **Shared Digests** and **Personal Digests** from WAL-mode SQLite in a dual-layout desert flip-card UI.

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

   Open the printed `output/dry-run.html` path in your browser to inspect the preview **Shared Digest** (`--dry-run --profile <handle>` writes `output/dry-run-<handle>.html`).

4. **Publish a persisted Digest and launch the web reader:**

   ```bash
   OPENALEX_MAILTO="you@example.com" uv run daily-reading-list run
   uv run daily-reading-list serve --host 127.0.0.1 --port 8000
   ```

   Persists seen **Paper** identities, **Shared Digests**, **Personal Digests**, **Profiles**, and **Feedback** in WAL-mode `data/digests.sqlite3`, caches downloaded open-access PDFs under `output/pdfs/` (pruned after `pdf_retention_days`), and serves the dual-layout desert flip-card UI (**Chihuahuan Split Workbench** and **Sonora Field Grid**) at `http://127.0.0.1:8000/`.

## CLI Commands

```text
daily-reading-list run [--days DAYS] [--dry-run] [--profile HANDLE]
daily-reading-list serve [--host 127.0.0.1] [--port 8000]
daily-reading-list profile {create,list,set-role,reset-password,disable,enable,delete} ...
daily-reading-list schedule {install [--time HH:MM],status,uninstall}
daily-reading-list sync-models [--dry-run]
```

- **`run`** — Curate the daily **Shared Digest** first, then curate **Personal Digests** (1–6 cards/day per **Profile**, default 3, using each **Profile**'s selected **Triage** and **Summarizer** models) for active **Profiles** with 1–8 Personal **Topics** (sharing a per-run **Source**, full-text, and model-scoped synthesis cache). Pass `--profile HANDLE` to curate or catch up a single active **Profile** without mutating the **Shared Digest** or sibling **Profiles**, `--days` to override the lookback window, or `--dry-run` to render a `file://`-safe preview under `output/dry-run*.html`.
- **`serve`** — Start the single-worker `uvicorn` FastAPI web application serving public **Shared Digests** (`/`, `/digests/{YYYY-MM-DD}`, `/pdfs/{filename}`), cookie-authenticated **Profile** routes (`/login`, `/logout`, `/profile/topics`, `/profile/topics.json`, `/profile/password`, `/profile/preferences`, `/profile/feedback`), and admin-only **Shared Digest** model controls (`/admin`, `/admin/shared-models`).
- **`profile`** — Operator-provisioned invite-only **Profile** management (`create <handle> [--display-name NAME] [--admin]`, `list`, `set-role <handle> {reader,admin}`, `reset-password <handle>`, `disable <handle>`, `enable <handle>`, `delete <handle>`). No self-signup route exists.
- **`schedule`** — Install, inspect, or remove the user-level macOS `launchd` daily curation job (defaults to `07:00` local time).
- **`sync-models`** — Query ALCF Inference Service `/models` endpoints (Tara, Minerva, Metis, Sophia) using `alcf-tokens` and atomically write the updated runtime catalog to gitignored `data/models.json` (which takes precedence over repo `models.json` when present). Pass `--dry-run` to preview changes without writing.

## Configuration

- **[`topics.json`](topics.json)** — Global curation `settings` (`max_papers_per_digest`, `min_relevance_score`, `per_source_candidate_limit`, `triage_batch_size`, `initial_lookback_days`, `max_lookback_days`, `pdf_retention_days`, `mailto`, `rss_feeds`) and **Shared Digest** `topics` (`name`, natural-language `intent`, search `keywords`, `exclude_keywords`, optional `max_papers`).
- **`data/profiles/<handle>/topics.json`** — Untracked, owner-only (`0700`) per-**Profile** Personal **Topics** (`0–8` **Topics**, editable in-browser via structured cards or raw JSON at `/profile/topics`, with optional cloning from **Shared Digest** **Topics**).
- **[`models.json`](models.json)** — Named model endpoint `profiles` (`openai`, `anthropic`, `google-gla`, `openai_compatible`), `active_profile`, optional per-stage overrides (`triage_profile`, `summarizer_profile`), optional `label` and `user_selectable` allowlist flags for per-**Profile** **Triage**/Summarizer selection, `structured_output_mode` (`auto`, `native`, `tool`, `prompted`), and runtime `auth` strategies (`alcf_globus` or `env`).

### Environment Variables

| Variable | Purpose |
| --- | --- |
| `OPENALEX_MAILTO` | Fallback polite-pool contact email for OpenAlex when `settings.mailto` in `topics.json` is `null`. |
| `DAILY_READING_LIST_ALERT_WEBHOOK_URL` | Optional failure alert webhook (`ntfy.sh`, Slack, Discord, or generic JSON) notified on total **Source**/model outages or expired ~30-day ALCF Globus High-Assurance sessions. |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` / `OPENAI_COMPATIBLE_API_KEY` | Runtime credentials for profiles using `"type": "env"`. |

## Deployment

- **Local macOS:** Run `uv run daily-reading-list schedule install --time 07:00` for daily curation and `uv run daily-reading-list serve` to browse `http://127.0.0.1:8000/`.
- **AWS Lightsail (Ubuntu 24.04 + Caddy + `daily-reading-list-web.service` + `daily-reading-list.timer`):** Follow the step-by-step runbook and unit templates in [`deploy/README.md`](deploy/README.md).

## Development

```bash
uv run pytest
uv run ruff check
uv run ty check
```

See [`GLOSSARY.md`](GLOSSARY.md) for canonical domain terms and [`docs/adr/`](docs/adr/) for architecture decision records.
