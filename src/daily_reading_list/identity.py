"""Cross-Source and cross-version Paper identity normalization and deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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
_RSS_EMAIL_NAME_RE = re.compile(r"^\s*[^@\s]+@[^@\s]+\s*\(([^()]+)\)\s*$")
_EMAIL_OR_NOTE_RE = re.compile(r"<[^>]*>|\([^)]*\)|\b[^@\s]+@[^@\s]+\b")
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
    folded = _strip_diacritics(authors[0]).strip()
    rss_email_match = _RSS_EMAIL_NAME_RE.match(folded)
    if rss_email_match is not None:
        raw = rss_email_match.group(1).strip()
    else:
        raw = _EMAIL_OR_NOTE_RE.sub(" ", folded).strip()
    if not raw:
        return ""

    if "," in raw:
        surname_part = raw.split(",", maxsplit=1)[0]
        tokens = [_NON_ALNUM_RE.sub("", tok).lower() for tok in surname_part.split()]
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


@dataclass(frozen=True)
class PaperIdentity:
    """Canonical identity key set (DOI, base arXiv ID, and title+primary-author fingerprint)."""

    keys: frozenset[str] = frozenset()

    @staticmethod
    def _paper_id_key(paper_id: str) -> str:
        return f"id:{paper_id.strip().lower()}"

    @classmethod
    def from_raw_keys(
        cls,
        raw_keys: Iterable[str],
        *,
        paper_ids: Iterable[str] = (),
    ) -> PaperIdentity:
        combined = {key for key in raw_keys if key}
        combined.update(cls._paper_id_key(pid) for pid in paper_ids if pid.strip())
        return cls(frozenset(combined))

    @classmethod
    def from_paper(cls, paper: Paper) -> PaperIdentity:
        keys: set[str] = {cls._paper_id_key(paper.paper_id)}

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

        return cls(frozenset(keys))

    def union(self, other: PaperIdentity) -> PaperIdentity:
        return PaperIdentity(self.keys | other.keys)

    def overlaps(self, other: PaperIdentity) -> bool:
        return not self.keys.isdisjoint(other.keys)


@dataclass(frozen=True)
class DeduplicatedCandidate:
    """A merged candidate Paper paired with every identity key observed across Sources."""

    paper: Paper
    identity: PaperIdentity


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
    return existing.merge_duplicate(
        incoming,
        preferred_doi=_prefer_doi(existing.doi, incoming.doi),
    )


def deduplicate_discovered_papers(
    papers: Sequence[Paper],
) -> list[DeduplicatedCandidate]:
    """Merge duplicate Papers across Sources while retaining every observed identity key."""
    slots: list[DeduplicatedCandidate | None] = []
    key_to_slot: dict[str, int] = {}

    for paper in papers:
        incoming_identity = PaperIdentity.from_paper(paper)
        matched_slots = sorted(
            {key_to_slot[k] for k in incoming_identity.keys if k in key_to_slot}
        )

        if not matched_slots:
            slot_idx = len(slots)
            slots.append(DeduplicatedCandidate(paper=paper, identity=incoming_identity))
            for key in incoming_identity.keys:
                key_to_slot[key] = slot_idx
            continue

        primary_idx = matched_slots[0]
        primary_slot = slots[primary_idx]
        assert primary_slot is not None
        merged_paper = primary_slot.paper
        merged_identity = primary_slot.identity

        for secondary_idx in matched_slots[1:]:
            secondary_slot = slots[secondary_idx]
            if secondary_slot is not None:
                merged_paper = merge_duplicate_papers(merged_paper, secondary_slot.paper)
                merged_identity = merged_identity.union(secondary_slot.identity)
                slots[secondary_idx] = None
            for existing_key, mapped_idx in list(key_to_slot.items()):
                if mapped_idx == secondary_idx:
                    key_to_slot[existing_key] = primary_idx

        merged_paper = merge_duplicate_papers(merged_paper, paper)
        merged_identity = (
            merged_identity.union(incoming_identity).union(PaperIdentity.from_paper(merged_paper))
        )
        slots[primary_idx] = DeduplicatedCandidate(
            paper=merged_paper,
            identity=merged_identity,
        )

        for key in merged_identity.keys:
            key_to_slot[key] = primary_idx

    return [slot for slot in slots if slot is not None]
