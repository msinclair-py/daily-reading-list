"""Cross-Source and cross-version Paper identity normalization and deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from daily_reading_list.domain import Paper
from daily_reading_list.sources._common import (
    extract_arxiv_id,
    normalize_arxiv_base_id,
    normalize_doi,
)

_LATIN_CHAR_FOLDS = str.maketrans(
    {
        "ł": "l",
        "Ł": "L",
        "ø": "o",
        "Ø": "O",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "đ": "d",
        "Đ": "D",
    }
)
_EMAIL_OR_NOTE_RE = re.compile(r"<[^>]*>|\([^)]*\)")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9]+")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_GENERATIONAL_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})


def _strip_diacritics(text: str) -> str:
    folded = text.translate(_LATIN_CHAR_FOLDS)
    decomposed = unicodedata.normalize("NFKD", folded)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_title_for_fingerprint(title: str) -> str:
    lowered = _strip_diacritics(title).lower()
    return _NON_ALNUM_SPACE_RE.sub(" ", lowered).strip()


def normalize_primary_author_for_fingerprint(authors: Sequence[str]) -> str:
    if not authors:
        return ""
    raw = _EMAIL_OR_NOTE_RE.sub(" ", _strip_diacritics(authors[0])).strip()
    if not raw:
        return ""

    if "," in raw:
        surname_part = raw.split(",", maxsplit=1)[0]
        tokens = [
            _NON_ALNUM_RE.sub("", tok).lower()
            for tok in surname_part.split()
        ]
        tokens = [tok for tok in tokens if tok and tok not in _GENERATIONAL_SUFFIXES]
        return tokens[-1] if tokens else ""

    raw_tokens = [tok.strip(",;:") for tok in raw.split() if tok.strip(",;:")]
    while len(raw_tokens) > 1:
        cleaned_tail = _NON_ALNUM_RE.sub("", raw_tokens[-1]).lower()
        if cleaned_tail in _GENERATIONAL_SUFFIXES:
            raw_tokens.pop()
        else:
            break

    while len(raw_tokens) > 1:
        first_tok = raw_tokens[0]
        last_tok = raw_tokens[-1]
        first_letters = _NON_ALNUM_RE.sub("", first_tok)
        last_letters = _NON_ALNUM_RE.sub("", last_tok)
        is_dotted_initial = (
            last_tok.endswith(".")
            and 1 <= len(last_letters) <= 3
            and len(first_letters) > 1
            and not first_tok.endswith(".")
        )
        is_pubmed_initial = (
            last_letters.isalpha()
            and last_letters.isupper()
            and 1 <= len(last_letters) <= 3
            and any(ch.islower() for ch in first_letters)
        )
        if is_dotted_initial or is_pubmed_initial:
            raw_tokens.pop()
        else:
            break

    for tok in reversed(raw_tokens):
        cleaned = _NON_ALNUM_RE.sub("", tok).lower()
        if cleaned:
            return cleaned
    return ""


def compute_title_author_fingerprint(title: str, authors: Sequence[str]) -> str | None:
    norm_title = normalize_title_for_fingerprint(title)
    norm_author = normalize_primary_author_for_fingerprint(authors)
    if not norm_title or not norm_author:
        return None
    return f"{norm_title}|{norm_author}"


def paper_identity_keys(paper: Paper) -> set[str]:
    """Compute canonical deduplication keys (exact DOI, base arXiv ID, title+author fingerprint)."""
    keys: set[str] = {f"id:{paper.paper_id.strip().lower()}"}

    doi = normalize_doi(paper.doi)
    if doi:
        keys.add(f"doi:{doi}")

    arxiv_id = (
        normalize_arxiv_base_id(paper.arxiv_id)
        if paper.arxiv_id
        else extract_arxiv_id(paper.doi, paper.canonical_url, paper.open_access_url)
    )
    if arxiv_id:
        keys.add(f"arxiv:{arxiv_id}")

    fingerprint = compute_title_author_fingerprint(paper.title, paper.authors)
    if fingerprint:
        keys.add(f"fp:{fingerprint}")

    return keys


def _prefer_doi(first: str | None, second: str | None) -> str | None:
    norm_first = normalize_doi(first)
    norm_second = normalize_doi(second)
    if norm_first and norm_second:
        if norm_first.startswith("10.48550/arxiv.") and not norm_second.startswith(
            "10.48550/arxiv."
        ):
            return norm_second
        return norm_first
    return norm_first or norm_second


def merge_duplicate_papers(existing: Paper, incoming: Paper) -> Paper:
    merged_topics = list(existing.candidate_topics)
    for topic_name in incoming.candidate_topics:
        if topic_name not in merged_topics:
            merged_topics.append(topic_name)

    merged_doi = _prefer_doi(existing.doi, incoming.doi)
    merged_arxiv = existing.arxiv_id or incoming.arxiv_id
    merged_oa = existing.open_access_url or incoming.open_access_url
    merged_authors = existing.authors if existing.authors else incoming.authors

    return existing.model_copy(
        update={
            "candidate_topics": merged_topics,
            "doi": merged_doi,
            "arxiv_id": merged_arxiv,
            "open_access_url": merged_oa,
            "authors": merged_authors,
        }
    )


def deduplicate_discovered_papers(papers: Sequence[Paper]) -> list[Paper]:
    """Merge duplicate Papers across Sources within a single run while preserving order."""
    slots: list[Paper | None] = []
    key_to_slot: dict[str, int] = {}

    for paper in papers:
        keys = paper_identity_keys(paper)
        matched_slots = sorted({key_to_slot[k] for k in keys if k in key_to_slot})

        if not matched_slots:
            slot_idx = len(slots)
            slots.append(paper)
            for key in keys:
                key_to_slot[key] = slot_idx
            continue

        primary_idx = matched_slots[0]
        primary_paper = slots[primary_idx]
        assert primary_paper is not None

        for secondary_idx in matched_slots[1:]:
            secondary_paper = slots[secondary_idx]
            if secondary_paper is not None:
                primary_paper = merge_duplicate_papers(primary_paper, secondary_paper)
                slots[secondary_idx] = None
            for existing_key, mapped_idx in list(key_to_slot.items()):
                if mapped_idx == secondary_idx:
                    key_to_slot[existing_key] = primary_idx

        primary_paper = merge_duplicate_papers(primary_paper, paper)
        slots[primary_idx] = primary_paper

        for key in keys | paper_identity_keys(primary_paper):
            key_to_slot[key] = primary_idx

    return [item for item in slots if item is not None]
