"""Download the pinned PDF of every paper in data/corpus/manifest.csv.

    uv run python scripts/download_pdfs.py                       all papers
    uv run python scripts/download_pdfs.py --ids 2005.11401 ...  only these

PDFs already in data/raw/pdfs/ are skipped, so a stopped run can be restarted.
"""

import argparse
import csv
import http.client
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "corpus" / "manifest.csv"
PDF_DIR = ROOT / "data" / "raw" / "pdfs"

GAP = 15  # seconds between requests: the Crawl-delay in arxiv.org/robots.txt
MAX_ATTEMPTS = 6
MAX_WAIT = 600  # longest wait before a retry, in seconds


def is_valid_pdf(path: Path) -> bool:
    """True if the file exists and starts with %PDF."""
    if not path.exists():
        return False
    with path.open("rb") as file:
        return file.read(4) == b"%PDF"


def fetch_pdf(url: str) -> bytes | None:
    """Download one PDF. Return None if it isn't there or keeps failing.

    Sleeping before every attempt keeps requests at least GAP seconds apart.
    A 403 ends the run, because arXiv asks refused clients to stop.
    """
    wait = GAP
    for attempt in range(1, MAX_ATTEMPTS + 1):
        time.sleep(wait)
        wait = min(GAP * 2**attempt, MAX_WAIT)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "corpus-download-script"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if data.startswith(b"%PDF"):
                return data
            problem = "the reply is not a PDF"
        except urllib.error.HTTPError as error:
            if error.code == 403:
                sys.exit(f"arXiv refused access (HTTP 403). Stopped at {url}")
            problem = f"HTTP {error.code}"
            if error.code != 429 and error.code < 500:
                print(f"  {problem}, not retried")
                return None
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
        except (OSError, http.client.HTTPException) as error:
            problem = type(error).__name__
        print(f"  {problem}, attempt {attempt} of {MAX_ATTEMPTS}", flush=True)
    return None


def save_pdf(path: Path, data: bytes) -> None:
    """Write to a temporary file first, so a crash can't leave half a PDF."""
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", nargs="+", help="only these arXiv IDs")
    ids = parser.parse_args().ids

    with MANIFEST.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if ids:
        unknown = set(ids) - {row["arxiv_id"] for row in rows}
        if unknown:
            sys.exit(f"Not in the manifest: {', '.join(sorted(unknown))}")
        rows = [row for row in rows if row["arxiv_id"] in ids]

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    downloaded, skipped, missing = 0, 0, []
    for number, row in enumerate(rows, start=1):
        name = f"{row['arxiv_id']}v{row['version']}"
        path = PDF_DIR / f"{name}.pdf"
        if is_valid_pdf(path):
            skipped += 1
            continue
        print(f"[{number}/{len(rows)}] {name}", flush=True)
        data = fetch_pdf(f"https://arxiv.org/pdf/{name}")
        if data is None:
            missing.append(name)
            continue
        save_pdf(path, data)
        downloaded += 1

    size = sum(path.stat().st_size for path in PDF_DIR.glob("*.pdf"))
    print(f"Downloaded {downloaded}, skipped {skipped}, missing {len(missing)} "
          f"in {time.perf_counter() - start:.0f} s")
    print(f"data/raw/pdfs: {size / 1e6:.1f} MB")
    if missing:
        sys.exit(f"Run again to retry: {', '.join(missing)}")


if __name__ == "__main__":
    main()
