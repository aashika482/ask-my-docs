"""Corpus selection logic. Works on plain dicts and makes no network calls.

A candidate is a Semantic Scholar paper: title, citationCount, externalIds.
Details are what arXiv says about an ID: version, title, primary_category,
published and comment, or None if arXiv doesn't have the ID.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

MANIFEST_COLUMNS = [
    "arxiv_id",
    "version",
    "title",
    "primary_category",
    "published",
    "year",
    "layer",
    "citation_count",
    "citations_counted_on",
]


@dataclass
class Selection:
    """The outcome of filling one year's quota."""

    chosen: list[dict] = field(default_factory=list)
    skips: Counter = field(default_factory=Counter)
    title_mismatches: list[dict] = field(default_factory=list)
    # IDs whose arXiv details are missing. If not empty, the result isn't final.
    needed: list[str] = field(default_factory=list)


def normalise_title(title: str) -> str:
    """Lowercase, turn hyphens into spaces and collapse whitespace."""
    return " ".join(re.sub(r"[-‐‑–]", " ", title.lower()).split())


def key_phrase_matches(key_phrase: str, title: str) -> bool:
    """Whether the key phrase appears in the title as whole words."""
    phrase = re.escape(normalise_title(key_phrase))
    return re.search(rf"\b{phrase}\b", normalise_title(title)) is not None


def title_matches(title: str, pattern: str) -> bool:
    """Whether the normalised title matches a layer's title_pattern."""
    return re.search(pattern, normalise_title(title), re.IGNORECASE) is not None


def check_foundations(foundations: list[dict], details: dict) -> list[str]:
    """Compare each foundations entry with arXiv's title; return every failure."""
    failures = []
    for entry in foundations:
        arxiv_id, key_phrase = entry["arxiv_id"], entry["key_phrase"]
        paper = details[arxiv_id]
        if paper is None:
            failures.append(f"{arxiv_id}: not found on arXiv (expected '{key_phrase}')")
        elif not key_phrase_matches(key_phrase, paper["title"]):
            failures.append(f"{arxiv_id}: '{key_phrase}' is not in '{paper['title']}'")
    return failures


def is_withdrawn(paper: dict) -> bool:
    """arXiv has no withdrawn flag; the reason is written in the comment."""
    return re.search(r"\bwithdrawn\b", paper["comment"], re.IGNORECASE) is not None


def arxiv_id_of(candidate: dict) -> str | None:
    return (candidate.get("externalIds") or {}).get("ArXiv")


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """Most cited first; ties broken by arXiv ID, ascending."""
    return sorted(
        candidates, key=lambda c: (-(c["citationCount"] or 0), arxiv_id_of(c) or "")
    )


def choose_for_year(
    candidates: list[dict],
    quota: int,
    title_pattern: str,
    excluded: set[str],
    taken: set[str],
    details: dict,
) -> Selection:
    """Walk down the ranking until the quota is filled, counting skips by reason.

    A paper whose arXiv details are missing holds its place in `needed`. The caller
    looks those IDs up and calls again, until `needed` is empty.
    """
    result = Selection()
    seen = set(taken)
    for candidate in rank_candidates(candidates):
        if len(result.chosen) + len(result.needed) == quota:
            break
        arxiv_id = arxiv_id_of(candidate)
        if arxiv_id is None:
            result.skips["no_arxiv_id"] += 1
        elif arxiv_id in excluded:
            result.skips["excluded"] += 1
        elif arxiv_id in seen:
            result.skips["already_chosen"] += 1
        elif not title_matches(candidate["title"], title_pattern):
            result.skips["title_mismatch"] += 1
            result.title_mismatches.append(candidate)
        elif arxiv_id not in details:
            seen.add(arxiv_id)
            result.needed.append(arxiv_id)
        elif details[arxiv_id] is None:
            result.skips["not_on_arxiv"] += 1
        elif not details[arxiv_id]["primary_category"].startswith("cs."):
            result.skips["not_cs"] += 1
        elif is_withdrawn(details[arxiv_id]):
            result.skips["withdrawn"] += 1
        else:
            seen.add(arxiv_id)
            result.chosen.append(candidate)
    return result


def build_row(
    arxiv_id: str, paper: dict, year: int, layer: str, citations: int, counted_on: str
) -> dict:
    """One manifest row, from arXiv details plus the citation snapshot."""
    return {
        "arxiv_id": arxiv_id,
        "version": paper["version"],
        "title": paper["title"],
        "primary_category": paper["primary_category"],
        "published": paper["published"],
        "year": year,
        "layer": layer,
        "citation_count": citations,
        "citations_counted_on": counted_on,
    }


def sort_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (row["layer"], row["arxiv_id"]))
