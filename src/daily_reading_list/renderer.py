"""Zero-server, file://-safe static HTML Digest renderer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
import html
import json
from pathlib import Path

from daily_reading_list.domain import Digest, DigestPaper
from daily_reading_list.pdf_cache import PdfCache


@dataclass(frozen=True)
class RenderedDigestSite:
    """File paths written when rendering a set of persisted Digests to static HTML."""

    index_path: Path | None
    dated_paths: tuple[Path, ...]

    def all_paths(self) -> list[Path]:
        if self.index_path is None:
            return []
        return [self.index_path, *self.dated_paths]


@dataclass(frozen=True)
class DiagnosticFailureBanner:
    """Prominent diagnostic error banner rendered on index.html after a total or auth failure."""

    failed_at: datetime
    heading: str
    summary: str
    remediation: str


def _format_utc_timestamp(moment: datetime) -> str:
    utc_moment = (
        moment.replace(tzinfo=UTC)
        if moment.tzinfo is None
        else moment.astimezone(UTC)
    )
    return utc_moment.strftime("%Y-%m-%d %H:%M UTC")


def _format_paper_count(count: int) -> str:
    return f"{count} Paper" if count == 1 else f"{count} Papers"

_TOPIC_FILTER_SCRIPT_HTML = """  <script>
    (function () {
      var buttons = Array.prototype.slice.call(document.querySelectorAll("[data-topic-filter]"));
      var cards = Array.prototype.slice.call(document.querySelectorAll(".brief-card[data-topics]"));
      var statusEl = document.querySelector("[data-topic-filter-status]");
      var defaultStatus = statusEl ? statusEl.textContent : "";
      if (!buttons.length) {
        return;
      }
      var activeTopic = "";
      function applyTopicFilter(selectedTopic) {
        activeTopic = selectedTopic;
        var visibleCount = 0;
        cards.forEach(function (item) {
          var matchedTopics = [];
          try {
            matchedTopics = JSON.parse(item.getAttribute("data-topics") || "[]");
          } catch (_err) {
            matchedTopics = [];
          }
          var isMatch = !selectedTopic || matchedTopics.indexOf(selectedTopic) !== -1;
          item.hidden = !isMatch;
          if (isMatch) {
            visibleCount += 1;
          }
        });
        buttons.forEach(function (button) {
          var buttonTopic = button.getAttribute("data-topic-filter") || "";
          var isSelected = buttonTopic === selectedTopic;
          button.classList.toggle("is-active", isSelected);
          button.setAttribute("aria-pressed", isSelected ? "true" : "false");
        });
        if (statusEl) {
          if (selectedTopic) {
            var noun = visibleCount === 1 ? "Paper" : "Papers";
            statusEl.textContent = "Showing " + visibleCount + " " + noun + " matching " + selectedTopic;
          } else {
            statusEl.textContent = defaultStatus;
          }
        }
      }
      buttons.forEach(function (button) {
        button.addEventListener("click", function () {
          var clickedTopic = button.getAttribute("data-topic-filter") || "";
          var nextTopic = clickedTopic && clickedTopic === activeTopic ? "" : clickedTopic;
          applyTopicFilter(nextTopic);
        });
      });
    })();
  </script>
"""


def format_abbreviated_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown Authors"
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]}, {authors[1]}"
    return f"{authors[0]} et al."


def format_full_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown Authors"
    return ", ".join(authors)


def _is_pdf_url(url: str) -> bool:
    lowered = url.lower().split("#", maxsplit=1)[0]
    path_part = lowered.split("?", maxsplit=1)[0]
    return (
        path_part.endswith(".pdf")
        or "/pdf/" in path_part
        or "blobtype=pdf" in lowered
        or "pdf=render" in lowered
    )


def _render_paper_card(
    entry: DigestPaper,
    *,
    local_pdf_href: str | None = None,
) -> str:
    paper = entry.paper
    ext = entry.extended_summary
    title = html.escape(paper.title, quote=True)
    short_authors = html.escape(format_abbreviated_authors(paper.authors), quote=True)
    full_authors = html.escape(format_full_authors(paper.authors), quote=True)
    published = html.escape(paper.published_date.isoformat(), quote=True)
    source = html.escape(paper.source, quote=True)
    badge = html.escape(entry.synthesis_basis, quote=True)
    escaped_topics = [html.escape(topic_name, quote=True) for topic_name in entry.matched_topics]
    topics_json_attr = html.escape(json.dumps(entry.matched_topics), quote=True)
    topic_pills_html = "\n            ".join(
        f'<span class="topic-pill">{topic_label}</span>' for topic_label in escaped_topics
    )
    topics_heading = ", ".join(escaped_topics)
    score = f"{entry.relevance_score}/10"
    takeaway = html.escape(entry.brief.takeaway, quote=True)
    canonical_url = html.escape(paper.canonical_url, quote=True)
    oa_action_html = ""
    distinct_oa_url = paper.distinct_open_access_url
    if distinct_oa_url:
        oa_url = html.escape(distinct_oa_url, quote=True)
        oa_label = "Open Access PDF" if _is_pdf_url(distinct_oa_url) else "Open Access"
        oa_action_html = (
            f'\n            <a class="open-access-button" href="{oa_url}" '
            f'target="_blank" rel="noopener noreferrer">{oa_label}</a>'
        )
    local_pdf_action_html = ""
    if local_pdf_href is not None:
        escaped_local_href = html.escape(local_pdf_href, quote=True)
        local_pdf_action_html = (
            f'\n            <a class="local-pdf-button" href="{escaped_local_href}" '
            'target="_blank" rel="noopener noreferrer">Local PDF</a>'
        )

    problem = html.escape(ext.problem_and_motivation, quote=True)
    methodology = html.escape(ext.methodology_and_approach, quote=True)
    findings = html.escape(ext.key_findings, quote=True)
    limitations = html.escape(ext.limitations_and_caveats, quote=True)
    relevance = html.escape(ext.topic_relevance, quote=True)

    return f"""      <details class="brief-card" data-topics="{topics_json_attr}">
        <summary class="brief-summary">
          <div class="brief-meta">
            {topic_pills_html}
            <span class="basis-badge">{badge}</span>
            <span class="score-badge">Triage {score}</span>
            <span class="source-meta">{source} &middot; {published}</span>
          </div>
          <h2 class="paper-title">{title}</h2>
          <p class="paper-authors-short">{short_authors}</p>
          <p class="brief-takeaway">{takeaway}</p>
          <span class="expand-hint" aria-hidden="true">Click to expand Extended Summary</span>
        </summary>
        <div class="extended-summary">
          <div class="extended-authors">
            <strong>Authors:</strong> {full_authors}
          </div>
          <section class="extended-section">
            <h3>Problem &amp; Motivation</h3>
            <p>{problem}</p>
          </section>
          <section class="extended-section">
            <h3>Methodology &amp; Approach</h3>
            <p>{methodology}</p>
          </section>
          <section class="extended-section">
            <h3>Key Findings</h3>
            <p>{findings}</p>
          </section>
          <section class="extended-section">
            <h3>Limitations &amp; Caveats</h3>
            <p>{limitations}</p>
          </section>
          <section class="extended-section">
            <h3>Relevance to {topics_heading}</h3>
            <p>{relevance}</p>
          </section>
          <div class="paper-actions">
            <a class="visit-paper-button" href="{canonical_url}" target="_blank" rel="noopener noreferrer">Visit Full Paper</a>{oa_action_html}{local_pdf_action_html}
          </div>
        </div>
      </details>"""


def _render_archive_nav(
    *,
    current_date: date,
    archive_dates: Sequence[date],
) -> str:
    ordered_dates = sorted(set(archive_dates), reverse=True)
    link_lines = ['        <a class="archive-link archive-latest-link" href="index.html">Latest</a>']
    for item_date in ordered_dates:
        iso_date = html.escape(item_date.isoformat(), quote=True)
        is_current = current_date == item_date
        active_class = " is-active" if is_current else ""
        aria_attr = ' aria-current="page"' if is_current else ""
        link_lines.append(
            f'        <a class="archive-link{active_class}" href="{iso_date}.html" '
            f'data-digest-date="{iso_date}"{aria_attr}>{iso_date}</a>'
        )
    links_html = "\n".join(link_lines)
    return f"""    <nav class="archive-nav" aria-label="Digest Archive">
      <span class="archive-label">Archive</span>
      <div class="archive-links">
{links_html}
      </div>
    </nav>
"""


def _render_topic_filter_bar(papers: Sequence[DigestPaper]) -> str:
    if not papers:
        return ""
    topic_counts: dict[str, int] = {}
    for entry in papers:
        for topic_name in dict.fromkeys(entry.matched_topics):
            topic_counts[topic_name] = topic_counts.get(topic_name, 0) + 1

    total_count = len(papers)
    total_label = _format_paper_count(total_count)
    button_lines = [
        '        <button type="button" class="topic-filter-button is-active" '
        f'data-topic-filter="" aria-pressed="true">All Topics ({total_count})</button>'
    ]
    for topic_name, count in topic_counts.items():
        escaped_topic = html.escape(topic_name, quote=True)
        button_lines.append(
            '        <button type="button" class="topic-filter-button" '
            f'data-topic-filter="{escaped_topic}" aria-pressed="false">'
            f"{escaped_topic} ({count})</button>"
        )
    buttons_html = "\n".join(button_lines)
    return f"""    <section class="topic-filter-bar" aria-label="Topic Filters">
      <div class="topic-filter-controls" role="toolbar" aria-label="Filter Briefs by Topic">
{buttons_html}
      </div>
      <p class="topic-filter-status" data-topic-filter-status aria-live="polite">Showing all {total_label}</p>
    </section>
"""


def _render_partial_run_banner(warnings: Sequence[str]) -> str:
    if not warnings:
        return ""
    items_html = "\n".join(
        f"        <li>{html.escape(warning, quote=True)}</li>" for warning in warnings
    )
    return (
        '    <div class="partial-run-banner" role="status">\n'
        "      <strong>Partial-Run Notice</strong> &mdash; "
        "Published from healthy Sources and Papers while transient Source or summarization errors occurred:\n"
        '      <ul class="partial-run-list">\n'
        f"{items_html}\n"
        "      </ul>\n"
        "    </div>\n"
    )


def _render_failure_banner(banner: DiagnosticFailureBanner | None) -> str:
    if banner is None:
        return ""
    heading = html.escape(banner.heading, quote=True)
    timestamp = html.escape(_format_utc_timestamp(banner.failed_at), quote=True)
    summary = html.escape(banner.summary, quote=True)
    remediation = html.escape(banner.remediation, quote=True)
    return (
        '    <div class="failure-banner" role="alert">\n'
        '      <div class="failure-banner-header">\n'
        f"        <strong>{heading}</strong>\n"
        f'        <span class="failure-banner-timestamp">{timestamp}</span>\n'
        "      </div>\n"
        f'      <p class="failure-banner-summary">{summary}</p>\n'
        f'      <p class="failure-banner-remediation"><strong>Action Required:</strong> {remediation}</p>\n'
        "    </div>\n"
    )


def render_digest_html(
    digest: Digest,
    *,
    archive_dates: Sequence[date] = (),
    dry_run: bool = False,
    local_pdf_href_for: Callable[[str], str | None] | None = None,
    failure_banner: DiagnosticFailureBanner | None = None,
) -> str:
    """Render a self-contained static HTML Digest safe for direct file:// browsing."""
    date_label = html.escape(digest.digest_date.isoformat(), quote=True)
    generated_label = html.escape(_format_utc_timestamp(digest.generated_at), quote=True)
    count_label = _format_paper_count(len(digest.papers))
    if dry_run:
        title_prefix = "Dry-Run Preview &mdash; "
        dry_run_banner_html = (
            '    <div class="dry-run-banner" role="status">'
            "<strong>Dry-Run Preview</strong> &mdash; Candidate Papers were not marked seen in SQLite "
            "and historical Digest records remain unchanged."
            "</div>\n"
        )
        archive_nav_html = ""
    else:
        title_prefix = ""
        dry_run_banner_html = ""
        archive_nav_html = _render_archive_nav(
            current_date=digest.digest_date,
            archive_dates=archive_dates or (digest.digest_date,),
        )
    topic_filter_html = _render_topic_filter_bar(digest.papers)
    failure_banner_html = _render_failure_banner(failure_banner)
    partial_run_banner_html = _render_partial_run_banner(digest.warnings)
    script_html = _TOPIC_FILTER_SCRIPT_HTML if digest.papers else ""

    if digest.papers:
        cards_html = "\n".join(
            _render_paper_card(
                entry,
                local_pdf_href=(
                    local_pdf_href_for(entry.paper.paper_id)
                    if local_pdf_href_for is not None
                    else None
                ),
            )
            for entry in digest.papers
        )
    else:
        cards_html = f"""      <div class="empty-digest">
        <h2>No Qualifying Papers Today</h2>
        <p>Scheduled curation run succeeded cleanly at {generated_label} for the {date_label} Digest edition with no qualifying Papers passing Triage thresholds today.</p>
      </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_prefix}Daily Reading List Digest &mdash; {date_label}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --accent-soft: #dbeafe;
      --badge-bg: #fef3c7;
      --badge-text: #92400e;
      --score-bg: #dcfce7;
      --score-text: #166534;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    .container {{
      max-width: 880px;
      margin: 0 auto;
      padding: 2.5rem 1.25rem 4rem;
    }}
    header.digest-header {{
      margin-bottom: 2rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.25rem;
    }}
    header.digest-header h1 {{
      margin: 0 0 0.35rem;
      font-size: 1.85rem;
    }}
    .digest-subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .digest-list {{
      display: flex;
      flex-direction: column;
      gap: 1.15rem;
    }}
    details.brief-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      overflow: hidden;
    }}
    details.brief-card[hidden] {{
      display: none;
    }}
    summary.brief-summary {{
      list-style: none;
      cursor: pointer;
      padding: 1.35rem 1.5rem;
    }}
    summary.brief-summary::-webkit-details-marker {{
      display: none;
    }}
    .brief-meta {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.65rem;
      font-size: 0.82rem;
    }}
    .topic-pill {{
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
      padding: 0.18rem 0.6rem;
      border-radius: 999px;
    }}
    .basis-badge {{
      background: var(--badge-bg);
      color: var(--badge-text);
      font-weight: 600;
      padding: 0.18rem 0.6rem;
      border-radius: 999px;
    }}
    .score-badge {{
      background: var(--score-bg);
      color: var(--score-text);
      font-weight: 600;
      padding: 0.18rem 0.6rem;
      border-radius: 999px;
    }}
    .source-meta {{
      color: var(--muted);
      margin-left: auto;
    }}
    .paper-title {{
      margin: 0 0 0.3rem;
      font-size: 1.22rem;
      line-height: 1.35;
    }}
    .paper-authors-short {{
      margin: 0 0 0.75rem;
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .brief-takeaway {{
      margin: 0 0 0.65rem;
      font-size: 0.98rem;
    }}
    .expand-hint {{
      display: inline-block;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--accent);
    }}
    details[open] .expand-hint {{
      display: none;
    }}
    .extended-summary {{
      border-top: 1px solid var(--border);
      padding: 1.25rem 1.5rem 1.5rem;
      background: #fcfdff;
    }}
    .extended-authors {{
      margin-bottom: 1rem;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .extended-section {{
      margin-bottom: 0.95rem;
    }}
    .extended-section h3 {{
      margin: 0 0 0.2rem;
      font-size: 0.92rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--muted);
    }}
    .extended-section p {{
      margin: 0;
      font-size: 0.95rem;
    }}
    .paper-actions {{
      margin-top: 1.2rem;
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}
    .visit-paper-button,
    .open-access-button,
    .local-pdf-button {{
      display: inline-block;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.9rem;
      padding: 0.5rem 1rem;
      border-radius: 8px;
    }}
    .visit-paper-button {{
      background: var(--accent);
      color: #ffffff;
    }}
    .open-access-button {{
      background: var(--accent-soft);
      color: var(--accent);
    }}
    .local-pdf-button {{
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
    }}
    .dry-run-banner,
    .partial-run-banner {{
      background: var(--badge-bg);
      color: var(--badge-text);
      border: 1px solid #fcd34d;
      border-radius: 10px;
      padding: 0.85rem 1.15rem;
      margin-bottom: 1.5rem;
      font-size: 0.92rem;
    }}
    .partial-run-list {{
      margin: 0.45rem 0 0;
      padding-left: 1.25rem;
    }}
    .failure-banner {{
      background: #fef2f2;
      color: #7f1d1d;
      border: 2px solid #ef4444;
      border-radius: 12px;
      padding: 1.05rem 1.25rem;
      margin-bottom: 1.5rem;
      font-size: 0.94rem;
    }}
    .failure-banner-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
      margin-bottom: 0.35rem;
      font-size: 1rem;
    }}
    .failure-banner-timestamp {{
      font-size: 0.84rem;
      font-weight: 600;
      color: #991b1b;
    }}
    .failure-banner-summary,
    .failure-banner-remediation {{
      margin: 0.3rem 0 0;
    }}
    nav.archive-nav {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.65rem;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.7rem 1rem;
      margin-bottom: 1.5rem;
      font-size: 0.86rem;
    }}
    .archive-label {{
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-size: 0.76rem;
      color: var(--muted);
    }}
    .archive-links {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.4rem;
    }}
    .archive-link {{
      display: inline-block;
      color: var(--muted);
      text-decoration: none;
      font-weight: 600;
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--bg);
    }}
    .archive-link.is-active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .topic-filter-bar {{
      margin-bottom: 1.35rem;
    }}
    .topic-filter-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }}
    .topic-filter-button {{
      appearance: none;
      cursor: pointer;
      font: inherit;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.32rem 0.8rem;
    }}
    .topic-filter-button.is-active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .topic-filter-status {{
      margin: 0.55rem 0 0;
      font-size: 0.84rem;
      color: var(--muted);
    }}
    .empty-digest {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 2.25rem 2rem;
      text-align: center;
      color: var(--muted);
    }}
    .empty-digest h2 {{
      margin: 0 0 0.5rem;
      font-size: 1.25rem;
      color: var(--text);
    }}
    .empty-digest p {{
      margin: 0;
      font-size: 0.96rem;
    }}
  </style>
</head>
<body>
  <main class="container">
{failure_banner_html}{dry_run_banner_html}{partial_run_banner_html}    <header class="digest-header">
      <h1>Daily Reading List Digest</h1>
      <p class="digest-subtitle">{date_label} &middot; {count_label}</p>
    </header>
{archive_nav_html}{topic_filter_html}    <div class="digest-list">
{cards_html}
    </div>
  </main>
{script_html}</body>
</html>
"""


def _build_local_pdf_lookup(
    pdf_cache: PdfCache | None,
    *,
    output_dir: Path,
) -> Callable[[str], str | None] | None:
    if pdf_cache is None:
        return None
    return lambda paper_id: pdf_cache.relative_href_from(paper_id, from_dir=output_dir)


def write_digest_site(
    *,
    output_dir: Path,
    digests: Sequence[Digest],
    pdf_cache: PdfCache | None = None,
) -> RenderedDigestSite:
    """Render all dated Digest HTML pages and update index.html to the latest dated Digest."""
    if not digests:
        return RenderedDigestSite(index_path=None, dated_paths=())
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered_digests = sorted(digests, key=lambda item: item.digest_date, reverse=True)
    archive_dates = [item.digest_date for item in ordered_digests]
    index_html_path = output_dir / "index.html"
    local_pdf_lookup = _build_local_pdf_lookup(pdf_cache, output_dir=output_dir)
    dated_paths: list[Path] = []
    for idx, item in enumerate(ordered_digests):
        html_content = render_digest_html(
            item,
            archive_dates=archive_dates,
            local_pdf_href_for=local_pdf_lookup,
        )
        dated_path = output_dir / f"{item.digest_date.isoformat()}.html"
        dated_path.write_text(html_content, encoding="utf-8")
        dated_paths.append(dated_path)
        if idx == 0:
            index_html_path.write_text(html_content, encoding="utf-8")
    return RenderedDigestSite(index_path=index_html_path, dated_paths=tuple(dated_paths))


def _render_standalone_failure_html(banner: DiagnosticFailureBanner) -> str:
    failure_banner_html = _render_failure_banner(banner)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Daily Reading List Digest &mdash; Run Failed</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    .container {{
      max-width: 880px;
      margin: 0 auto;
      padding: 2.5rem 1.25rem 4rem;
    }}
    header.digest-header {{
      margin-bottom: 2rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.25rem;
    }}
    header.digest-header h1 {{
      margin: 0 0 0.35rem;
      font-size: 1.85rem;
    }}
    .digest-subtitle {{
      margin: 0;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .failure-banner {{
      background: #fef2f2;
      color: #7f1d1d;
      border: 2px solid #ef4444;
      border-radius: 12px;
      padding: 1.05rem 1.25rem;
      margin-bottom: 1.5rem;
      font-size: 0.94rem;
    }}
    .failure-banner-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
      margin-bottom: 0.35rem;
      font-size: 1rem;
    }}
    .failure-banner-timestamp {{
      font-size: 0.84rem;
      font-weight: 600;
      color: #991b1b;
    }}
    .failure-banner-summary,
    .failure-banner-remediation {{
      margin: 0.3rem 0 0;
    }}
    .empty-digest {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 2.25rem 2rem;
      text-align: center;
      color: var(--muted);
    }}
    .empty-digest h2 {{
      margin: 0 0 0.5rem;
      font-size: 1.25rem;
      color: var(--text);
    }}
    .empty-digest p {{
      margin: 0;
      font-size: 0.96rem;
    }}
  </style>
</head>
<body>
  <main class="container">
{failure_banner_html}    <header class="digest-header">
      <h1>Daily Reading List Digest</h1>
      <p class="digest-subtitle">No Digest Published Yet</p>
    </header>
    <div class="empty-digest">
      <h2>Initial Curation Run Requires Attention</h2>
      <p>No previous Digest exists in SQLite yet. Follow the remediation instructions above and re-run curation.</p>
    </div>
  </main>
</body>
</html>
"""


def write_failure_entry_page(
    *,
    output_dir: Path,
    digests: Sequence[Digest],
    failure_banner: DiagnosticFailureBanner,
    pdf_cache: PdfCache | None = None,
) -> Path:
    """Inject a diagnostic failure banner onto index.html while leaving archived Digest pages intact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_html_path = output_dir / "index.html"
    if not digests:
        index_html_path.write_text(
            _render_standalone_failure_html(failure_banner),
            encoding="utf-8",
        )
        return index_html_path

    ordered_digests = sorted(digests, key=lambda item: item.digest_date, reverse=True)
    archive_dates = [item.digest_date for item in ordered_digests]
    local_pdf_lookup = _build_local_pdf_lookup(pdf_cache, output_dir=output_dir)
    index_html_path.write_text(
        render_digest_html(
            ordered_digests[0],
            archive_dates=archive_dates,
            local_pdf_href_for=local_pdf_lookup,
            failure_banner=failure_banner,
        ),
        encoding="utf-8",
    )
    return index_html_path


def write_dry_run_preview_html(
    *,
    output_dir: Path,
    digest: Digest,
    pdf_cache: PdfCache | None = None,
) -> Path:
    """Write an isolated dry-run.html preview without modifying published Digest HTML files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_html_path = output_dir / "dry-run.html"
    preview_html_path.write_text(
        render_digest_html(
            digest,
            dry_run=True,
            local_pdf_href_for=_build_local_pdf_lookup(pdf_cache, output_dir=output_dir),
        ),
        encoding="utf-8",
    )
    return preview_html_path
