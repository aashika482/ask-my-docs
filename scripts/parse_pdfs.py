"""Convert the downloaded PDFs to clean Markdown without the back matter.

    uv run python scripts/parse_pdfs.py                       all papers
    uv run python scripts/parse_pdfs.py --ids 2005.11401 ...  only these
    uv run python scripts/parse_pdfs.py --force               parse again

Writes data/parsed/<id>v<version>.md and data/corpus/parse_report.csv. Papers
with both a Markdown file and a report row are skipped, so a stopped run can be
restarted. Failed papers are tried again. Every run ends with a quality summary
of all parsed papers.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf
import pymupdf4llm

from askdocs.parsing import clean_paper, count_style_tags, repeated_lines

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "corpus" / "manifest.csv"
REPORT = ROOT / "data" / "corpus" / "parse_report.csv"
PDF_DIR = ROOT / "data" / "raw" / "pdfs"
PARSED_DIR = ROOT / "data" / "parsed"
REPORT_COLUMNS = [
    "arxiv_id", "version", "pages", "chars_before", "chars_after", "removed_share",
    "bad_char_share", "n_headings", "heading_share", "furniture_lines_removed",
    "bad_lines_dropped", "bad_chars_removed", "numeric_lines_dropped", "numeric_share",
    "words_joined", "style_tags", "cut_heading", "flag", "seconds", "error",
]

# The default mode loads layout models and may run OCR. This turns both off.
pymupdf4llm.use_layout(False)

# The converter takes lines and boxes near text for underline, strikeout or
# highlighting, and the markup it adds splits words. It has no option for this, so
# the PyMuPDF flag it reads is set to 0 here. Bold and italic don't depend on it.
if not hasattr(pymupdf, "TEXT_COLLECT_STYLES"):
    sys.exit(
        "pymupdf.TEXT_COLLECT_STYLES no longer exists, so false underline and "
        "highlight markup can't be switched off. Check the pymupdf version."
    )
pymupdf.TEXT_COLLECT_STYLES = 0


def to_markdown(path: Path) -> list[str]:
    """Convert one PDF and return the Markdown of each page."""
    with pymupdf.open(path) as document:
        # Headings are found by font size. By default nothing up to 12 pt counts,
        # which is the size of many section headings; body_limit=0 makes anything
        # larger than the paper's most common size a heading. Only the first pages
        # are used, because a long appendix in small type would win otherwise.
        first_pages = range(min(5, document.page_count))
        headings = pymupdf4llm.IdentifyHeaders(document, pages=first_pages, body_limit=0)
        pages = pymupdf4llm.to_markdown(
            document, hdr_info=headings, ignore_images=True, ignore_graphics=True,
            page_chunks=True,
        )
        return [page["text"] for page in pages]


def write_text(path: Path, text: str) -> None:
    """Write to a temporary file first, so a crash can't leave half a file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def parse_paper(arxiv_id: str, version: str) -> dict:
    """Convert, clean and save one paper. Return its report row."""
    name = f"{arxiv_id}v{version}"
    row = {"arxiv_id": arxiv_id, "version": version}
    output = PARSED_DIR / f"{name}.md"
    start = time.perf_counter()
    try:
        pages = to_markdown(PDF_DIR / f"{name}.pdf")
        text, columns = clean_paper(pages)
        write_text(output, text)
        row |= {"pages": len(pages)} | columns
    except Exception as error:  # noqa: BLE001 - one bad PDF must not stop the run
        output.unlink(missing_ok=True)  # with --force, an old version may exist
        message = " ".join(str(error).split())
        row |= {"flag": "failed", "error": f"{type(error).__name__}: {message}"}
    row["seconds"] = round(time.perf_counter() - start, 1)
    return row


def read_report() -> dict[str, dict]:
    """Return the rows of earlier runs as {arxiv_id: row}."""
    if not REPORT.exists():
        return {}
    with REPORT.open(encoding="utf-8", newline="") as file:
        return {row["arxiv_id"]: row for row in csv.DictReader(file)}


def write_report(report: dict[str, dict]) -> None:
    """Write all rows sorted by arXiv ID, through a temporary file."""
    temporary = REPORT.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, REPORT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report[arxiv_id] for arxiv_id in sorted(report))
    temporary.replace(REPORT)


def print_quality(report: dict[str, dict]) -> None:
    """Print the outliers among all parsed papers. Reads one paper at a time."""
    rows = [row for row in report.values() if row["flag"] != "failed"]
    checks = [
        ("no_cut or unverified", "flag", lambda v: v in ("no_cut", "unverified")),
        ("heading_share above 10%", "heading_share", lambda v: float(v) > 0.10),
        ("fewer than 3 headings", "n_headings", lambda v: int(v) < 3),
        ("bad_char_share above 0.5%", "bad_char_share", lambda v: float(v) > 0.005),
        ("removed_share above 0.8", "removed_share", lambda v: float(v) > 0.8),
        ("more than 5% lost as lines without letters", "numeric_share",
         lambda v: float(v) > 0.05),
    ]
    print(f"\nQuality summary of {len(rows)} papers")
    for title, column, is_outlier in checks:
        found = [f"{r['arxiv_id']} ({r[column]})" for r in rows if is_outlier(r[column])]
        print(f"- {title}: {len(found)}  {', '.join(found)}")

    tags = papers = total = 0
    wordy = []
    for row in rows:
        path = PARSED_DIR / f"{row['arxiv_id']}v{row['version']}.md"
        text = path.read_text(encoding="utf-8")
        tags += count_style_tags(text)
        repeated = repeated_lines(text)
        papers += bool(repeated)
        total += len(repeated)
        wordy += [
            f"  {row['arxiv_id']} x{count}: {line[:100]}"
            for line, count in repeated.items() if len(line.split()) >= 4
        ]
    print(f"- <mark>, <u> or ~~ left (must be 0): {tags}")
    print(f"- lines repeated 3 or more times: {total} in {papers} papers; "
          f"{len(wordy)} have 4 or more words:")
    print("\n".join(wordy))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", nargs="+", help="only these arXiv IDs")
    parser.add_argument("--force", action="store_true", help="parse again")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # errors may not fit the log encoding

    with MANIFEST.open(encoding="utf-8", newline="") as file:
        papers = {row["arxiv_id"]: row["version"] for row in csv.DictReader(file)}
    if args.ids:
        unknown = set(args.ids) - set(papers)
        if unknown:
            sys.exit(f"Not in the manifest: {', '.join(sorted(unknown))}")
        papers = {arxiv_id: papers[arxiv_id] for arxiv_id in args.ids}

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    report = read_report()
    start = time.perf_counter()
    skipped = 0
    for number, (arxiv_id, version) in enumerate(papers.items(), start=1):
        name = f"{arxiv_id}v{version}"
        done = report.get(arxiv_id, {}).get("version") == version
        if done and (PARSED_DIR / f"{name}.md").exists() and not args.force:
            skipped += 1
            continue
        row = parse_paper(arxiv_id, version)
        report[arxiv_id] = row
        write_report(report)
        print(f"[{number}/{len(papers)}] {name}: {row['flag']}, {row['seconds']} s "
              f"{row.get('error', '')}", flush=True)

    print(f"Parsed {len(papers) - skipped}, skipped {skipped} "
          f"in {time.perf_counter() - start:.0f} s")
    flags = Counter(row["flag"] for row in report.values())
    print("Flags in the report:", ", ".join(f"{k} {v}" for k, v in flags.most_common()))
    print_quality(report)


if __name__ == "__main__":
    main()
