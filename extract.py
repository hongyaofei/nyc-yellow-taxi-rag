"""Extract text and tables page by page from the source PDFs into JSON files.

Run with: python extract.py
"""

import hashlib
import json
import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed" / "extracted"

SOURCE_FILES = [
    "data_dictionary_trip_records_yellow.pdf",
    "TLC_Trip_Record_User_Guide.pdf",
    "TLC_Working_With_PARQUET.pdf",
]


def clean_rows(rows):
    """Drop empty cells, then drop rows that have no cells left."""
    cleaned = [[cell for cell in row if cell] for row in rows]
    return [row for row in cleaned if row]


def text_block(page, top, bottom):
    """Return the text between two heights as a list of zero or one block."""
    if bottom <= top:
        return []
    text = page.within_bbox((0, top, page.width, bottom)).extract_text()
    return [{"type": "text", "lines": text.split("\n")}] if text else []


def extract_page(page):
    """Return one page as a record. Page numbers are physical and one-based."""
    blocks = []
    top = 0
    for table in sorted(page.find_tables(), key=lambda table: table.bbox[1]):
        blocks += text_block(page, top, table.bbox[1])
        blocks.append({"type": "table", "rows": clean_rows(table.extract())})
        top = table.bbox[3]
    blocks += text_block(page, top, page.height)
    return {
        "page": page.page_number,
        "image_count": len(page.images),
        "blocks": blocks,
    }


def extract_document(path):
    """Return the whole PDF as a record. The file is only read."""
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with pdfplumber.open(path) as pdf:
        pages = [extract_page(page) for page in pdf.pages]
    return {
        "source_file": path.name,
        "sha256": sha256,
        "extractor": f"pdfplumber {pdfplumber.__version__}",
        "page_count": len(pages),
        "pages": pages,
    }


def report(document):
    """Print the counts for one document and warn about pages without text."""
    characters = 0
    images = 0
    tables = 0
    for page in document["pages"]:
        images += page["image_count"]
        if not page["blocks"]:
            print(f"  WARNING: page {page['page']} has no extractable text.")
        for block in page["blocks"]:
            if block["type"] == "table":
                tables += 1
                for row in block["rows"]:
                    for cell in row:
                        characters += len(cell)
            else:
                for line in block["lines"]:
                    characters += len(line)
    print(f"{document['source_file']}: {document['page_count']} pages, "
          f"{characters} characters, {tables} tables, {images} images")


def main():
    """Extract every source file. Write nothing if any of them fails."""
    documents = []
    failures = 0
    for name in SOURCE_FILES:
        try:
            documents.append(extract_document(RAW_DIR / name))
        except Exception as error:  # pdfplumber raises several error types
            failures += 1
            print(f"ERROR: cannot extract {name}: {error!r}", file=sys.stderr)

    if failures:
        print("No output was written. Any existing output is from an "
              "earlier run.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for document in documents:
        target = OUTPUT_DIR / f"{Path(document['source_file']).stem}.json"
        target.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        report(document)
    print(f"Output written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
