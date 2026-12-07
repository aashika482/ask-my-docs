"""Select the corpus and write data/corpus/manifest.csv.

    uv run python scripts/select_corpus.py            fetch whatever isn't cached
    uv run python scripts/select_corpus.py --cached   no network calls at all

Responses are cached in data/raw/metadata/. Delete that folder to start from
fresh citation counts.
"""

import argparse
import csv
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

import yaml
from dotenv import load_dotenv

from askdocs.config import load_settings
from askdocs.corpus import (
    MANIFEST_COLUMNS,
    Selection,
    arxiv_id_of,
    build_row,
    check_foundations,
    choose_for_year,
    normalise_title,
    sort_rows,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "metadata"
MANIFEST = ROOT / "data" / "corpus" / "manifest.csv"

S2_URL = "https://api.semanticscholar.org/graph/v1/paper"
ARXIV_URL = "https://export.arxiv.org/api/query"
S2_GAP = 1.1  # seconds between requests
ARXIV_GAP = 3.1
ARXIV_BATCH = 100
MAX_ATTEMPTS = 12
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


# --- network and cache -------------------------------------------------------


def fetch(url: str, gap: float, headers: dict | None = None, body: dict | None = None):
    """Make one request, retrying 429, 5xx and connection errors with backoff.

    Sleeping `gap` before every attempt keeps requests at least that far apart.
    """
    data = json.dumps(body).encode() if body else None
    headers = {"User-Agent": "corpus-selection-script", **(headers or {})}
    if data:
        headers["Content-Type"] = "application/json"
    host = urllib.parse.urlsplit(url).netloc
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(gap if attempt == 0 else max(gap, min(2**attempt, 60)))
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                sys.exit(f"{host} refused the request: HTTP {error.code}\n{url}")
            problem = f"HTTP {error.code}"
        except (OSError, http.client.HTTPException) as error:
            problem = type(error).__name__
        print(f"  {host}: {problem}, attempt {attempt + 1} of {MAX_ATTEMPTS}")
    sys.exit(f"{host} kept failing. Run the script again later; the cache is kept.")


def save_json(path: Path, data) -> None:
    """Write to a temporary file first, so a crash can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def semantic_scholar(name: str, path: str, params: dict, body: dict | None, cached: bool):
    """Return {request, fetched_on, response} from the cache or the API."""
    file = CACHE / f"s2_{name}.json"
    request = {"path": path, "params": params, "body": body}
    if file.exists():
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved["request"] == request:
            return saved
    if cached:
        sys.exit(f"--cached: no saved Semantic Scholar response for '{name}' that "
                 "matches the current config. Run once without --cached.")
    print(f"Semantic Scholar: {name}")
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    url = f"{S2_URL}/{path}?{urllib.parse.urlencode(params)}"
    raw = fetch(url, S2_GAP, {"x-api-key": key} if key else None, body)
    saved = {
        "request": request,
        "fetched_on": date.today().isoformat(),
        "response": json.loads(raw),
    }
    save_json(file, saved)
    return saved


def search_year(layer: str, query: str, year: int, field_of_study: str, cached: bool):
    """The 1,000 most cited matches for one layer and year."""
    params = {
        "query": query,
        "year": str(year),
        "fieldsOfStudy": field_of_study,
        "sort": "citationCount:desc",
        "fields": "title,year,citationCount,externalIds",
    }
    return semantic_scholar(f"{layer}_{year}", "search/bulk", params, None, cached)


def foundation_citations(ids: list[str], cached: bool) -> tuple[dict, str]:
    """Citation counts for the foundations papers, and the date they were fetched."""
    body = {"ids": [f"ARXIV:{arxiv_id}" for arxiv_id in ids]}
    params = {"fields": "citationCount"}
    saved = semantic_scholar("foundations", "batch", params, body, cached)
    papers = dict(zip(ids, saved["response"], strict=True))
    missing = [arxiv_id for arxiv_id, paper in papers.items() if paper is None]
    if missing:
        sys.exit(f"Semantic Scholar has no record of foundations papers: {missing}")
    counts = {arxiv_id: paper["citationCount"] for arxiv_id, paper in papers.items()}
    return counts, saved["fetched_on"]


def parse_arxiv(xml: bytes) -> dict:
    """Turn an arXiv feed into {arxiv_id: details}."""
    papers = {}
    for entry in ET.fromstring(xml).findall("a:entry", ATOM):
        match = re.search(r"/abs/(.+)v(\d+)$", entry.findtext("a:id", "", ATOM))
        if not match:
            sys.exit(f"Unexpected arXiv entry: {entry.findtext('a:summary', '', ATOM)}")
        papers[match[1]] = {
            "version": int(match[2]),
            "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
            "primary_category": entry.find("x:primary_category", ATOM).get("term"),
            "published": entry.findtext("a:published", "", ATOM)[:10],
            "comment": entry.findtext("x:comment", "", ATOM),
        }
    return papers


def look_up(ids: list[str], details: dict, cached: bool) -> None:
    """Add arXiv details for any of `ids` not in `details`, and save the cache."""
    missing = [arxiv_id for arxiv_id in ids if arxiv_id not in details]
    if missing and cached:
        sys.exit(f"--cached: no saved arXiv details for {len(missing)} needed IDs: "
                 f"{', '.join(missing)}. Run once without --cached.")
    for start in range(0, len(missing), ARXIV_BATCH):
        batch = missing[start : start + ARXIV_BATCH]
        found = {}
        # arXiv leaves unknown IDs out without an error, so ask a second time
        # before recording an ID as not on arXiv.
        for _ in range(2):
            rest = [arxiv_id for arxiv_id in batch if arxiv_id not in found]
            if rest:
                print(f"arXiv: {len(rest)} IDs")
                query = {"id_list": ",".join(rest), "max_results": len(rest)}
                url = f"{ARXIV_URL}?{urllib.parse.urlencode(query)}"
                found |= parse_arxiv(fetch(url, ARXIV_GAP))
        details.update({arxiv_id: found.get(arxiv_id) for arxiv_id in batch})
        save_json(CACHE / "arxiv.json", details)


# --- selection ---------------------------------------------------------------


def select_foundations(foundations: list[dict], details: dict, cached: bool):
    """Check every entry against arXiv and return the manifest rows."""
    ids = [entry["arxiv_id"] for entry in foundations]
    look_up(ids, details, cached)
    failures = check_foundations(foundations, details)
    if failures:
        sys.exit("Foundations check failed:\n  " + "\n  ".join(failures))
    print(f"Foundations check passed for all {len(ids)} IDs.")
    counts, counted_on = foundation_citations(ids, cached)
    return [
        build_row(arxiv_id, details[arxiv_id], int(details[arxiv_id]["published"][:4]),
                  "foundations", counts[arxiv_id], counted_on)
        for arxiv_id in ids
    ]


def select_layer(
    layer: str, corpus: dict, taken: set[str], details: dict, cached: bool
) -> tuple[list[dict], dict[int, Selection], dict[int, dict]]:
    """Fill each year's quota. Adds the chosen IDs to `taken`."""
    config = corpus["layers"][layer]
    excluded = {entry["id"] for entry in corpus["exclude"]}
    rows, selections, searches = [], {}, {}
    for year, quota in config["quotas"].items():
        search = search_year(
            layer, config["query"], year, corpus["field_of_study"], cached
        )
        while True:
            selection = choose_for_year(
                search["response"]["data"], quota, config["title_pattern"],
                excluded, taken, details,
            )
            if not selection.needed:
                break
            look_up(selection.needed, details, cached)
        for paper in selection.chosen:
            arxiv_id = arxiv_id_of(paper)
            taken.add(arxiv_id)
            rows.append(
                build_row(arxiv_id, details[arxiv_id], year, layer,
                          paper["citationCount"] or 0, search["fetched_on"])
            )
        selections[year], searches[year] = selection, search["response"]
    return rows, selections, searches


# --- report and output -------------------------------------------------------


def print_rows(heading: str, rows: list[dict]) -> None:
    """Report the parts that every layer has in common."""
    categories = Counter(row["primary_category"] for row in rows).most_common()
    print("By category:", ", ".join(f"{name} {count}" for name, count in categories))
    ranked = sorted(rows, key=lambda row: (-row["citation_count"], row["arxiv_id"]))
    for label, part in (("Most", ranked[:10]), ("Least", ranked[-10:])):
        print(f"{label} cited, {heading}:")
        for row in part:
            print(f"  {row['citation_count']:>6}  {row['arxiv_id']}  {row['title']}")
    words = ("survey", "review", "overview")
    surveys = sum(any(w in normalise_title(row["title"]) for w in words) for row in rows)
    print(f"Titles with survey, review or overview: {surveys} of {len(rows)}")


def print_layer(layer: str, quotas: dict, rows, selections, searches) -> list[str]:
    """Report one searched layer and return a line for each year's shortfall."""
    print(f"\n=== {layer}: {len(rows)} chosen ===")
    shortfalls = []
    skips, removed = Counter(), []
    print("Year  matches  fetched  chosen  quota")
    for year, quota in quotas.items():
        selection, response = selections[year], searches[year]
        chosen = len(selection.chosen)
        print(f"{year}  {response['total']:>7}  {len(response['data']):>7}  "
              f"{chosen:>6}  {quota:>5}")
        skips += selection.skips
        removed += selection.title_mismatches
        if chosen < quota:
            more = " (more search pages exist)" if response.get("token") else ""
            shortfalls.append(f"{layer} {year}: {chosen} of {quota}{more}")
    print("Skipped before the quotas were filled:",
          ", ".join(f"{reason} {count}" for reason, count in skips.most_common()))
    print("Shortfall:", "; ".join(shortfalls) or "none")
    print("Most cited papers removed by the title rule:")
    removed.sort(key=lambda p: (-(p["citationCount"] or 0), arxiv_id_of(p)))
    for paper in removed[:10]:
        print(f"  {paper['citationCount']:>6}  {arxiv_id_of(paper)}  {paper['title']}")
    print_rows(layer, rows)
    return shortfalls


def write_manifest(rows: list[dict]) -> None:
    """Fixed encoding and line endings, so the same rows give the same bytes."""
    with MANIFEST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sort_rows(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cached", action="store_true", help="make no network calls")
    cached = parser.parse_args().cached
    sys.stdout.reconfigure(errors="replace")  # titles may not fit the console encoding
    load_dotenv()

    corpus = load_settings()["corpus"]
    foundations = yaml.safe_load(
        (ROOT / "config" / "foundations.yaml").read_text(encoding="utf-8")
    )
    arxiv_cache = CACHE / "arxiv.json"
    details = {}
    if arxiv_cache.exists():
        details = json.loads(arxiv_cache.read_text(encoding="utf-8"))

    rows = select_foundations(foundations, details, cached)
    taken = {row["arxiv_id"] for row in rows}
    results = {
        layer: select_layer(layer, corpus, taken, details, cached)
        for layer in corpus["layers"]
    }

    print(f"\n=== foundations: {len(rows)} chosen from a list of {len(foundations)} ===")
    years = sorted(Counter(row["year"] for row in rows).items())
    print("By year:", ", ".join(f"{year} {count}" for year, count in years))
    print_rows("foundations", rows)
    shortfalls = []
    for layer, result in results.items():
        shortfalls += print_layer(layer, corpus["layers"][layer]["quotas"], *result)
        rows += result[0]

    if shortfalls:
        sys.exit("\nNo manifest written. Short of papers:\n  " + "\n  ".join(shortfalls))
    write_manifest(rows)
    print(f"\nWrote {len(rows)} rows to {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
