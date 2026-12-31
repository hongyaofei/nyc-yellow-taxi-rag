"""Tests for extract.py. Run with: python -m tests.test_extraction

Expected values were written by hand from viewing the PDF pages.
"""

import contextlib
import io
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import pdfplumber

import extract

PAGE_COUNTS = {
    "data_dictionary_trip_records_yellow.pdf": 2,
    "TLC_Trip_Record_User_Guide.pdf": 6,
    "TLC_Working_With_PARQUET.pdf": 1,
}

SHA256 = {
    "data_dictionary_trip_records_yellow.pdf":
        "b63d8cd2693c25b522f0da9b3544b47dd462ef8d5daf1ab96b95e1518ff37c62",
    "TLC_Trip_Record_User_Guide.pdf":
        "ef1c8a67c5b1398f0a9abf370793c8bd7e3dee80089ff8e6ce85b8a2ce319164",
    "TLC_Working_With_PARQUET.pdf":
        "5f4670b1b5f1fb24c10465ba0f9cacb900f8834e383bbd49d0af0f121bbca134",
}

# One entry per page: the number of images on it.
IMAGE_COUNTS = {
    "data_dictionary_trip_records_yellow.pdf": [0, 0],
    "TLC_Trip_Record_User_Guide.pdf": [0, 1, 1, 0, 0, 1],
    "TLC_Working_With_PARQUET.pdf": [0],
}

# (rows, columns) of each table, keyed by file and page. Header rows included.
TABLE_SHAPES = {
    ("data_dictionary_trip_records_yellow.pdf", 1): [(22, 2)],
    ("TLC_Trip_Record_User_Guide.pdf", 4): [(24, 4)],
    ("TLC_Trip_Record_User_Guide.pdf", 5): [(15, 4)],
}

FIELD_NAMES = [
    "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "passenger_count", "trip_distance", "RatecodeID", "store_and_fwd_flag",
    "PULocationID", "DOLocationID", "payment_type", "fare_amount", "extra",
    "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge",
    "total_amount", "congestion_surcharge", "airport_fee",
    "cbd_congestion_fee", "request_source",
]

FIELD_CODES = {
    "VendorID": [
        "1 = Creative Mobile Technologies, LLC", "2 = Curb Mobility, LLC",
        "6 = Myle Technologies Inc", "7 = Helix",
    ],
    "RatecodeID": [
        "1 = Standard rate", "2 = JFK", "3 = Newark",
        "4 = Nassau or Westchester", "5 = Negotiated fare", "6 = Group ride",
        "99 = Null/unknown",
    ],
    "payment_type": [
        "0 = Flex Fare trip", "1 = Credit card", "2 = Cash", "3 = No charge",
        "4 = Dispute", "5 = Unknown", "6 = Voided trip",
    ],
}


def check_pages(docs):
    for name, count in PAGE_COUNTS.items():
        numbers = [page["page"] for page in docs[name]["pages"]]
        assert numbers == list(range(1, count + 1)), f"{name}: {numbers}"


def check_sources(docs):
    for name, sha256 in SHA256.items():
        assert docs[name]["sha256"] == sha256, f"{name} is a different version"


def check_images(docs):
    for name, counts in IMAGE_COUNTS.items():
        actual = [page["image_count"] for page in docs[name]["pages"]]
        assert actual == counts, f"{name}: {actual}"


def page_blocks(docs, name, number):
    """Return the blocks of one page. Page numbers start at 1."""
    return docs[name]["pages"][number - 1]["blocks"]


def page_lines(docs, name, number):
    """Return the lines of the text blocks on one page."""
    return [line
            for block in page_blocks(docs, name, number)
            if block["type"] == "text"
            for line in block["lines"]]


def page_text(docs, name, number):
    """Return all text of one page, table cells included, as one string."""
    parts = []
    for block in page_blocks(docs, name, number):
        if block["type"] == "table":
            for row in block["rows"]:
                parts += row
        else:
            parts += block["lines"]
    return " ".join(" ".join(parts).split())


def page_tables(docs, name, number):
    """Return the rows of each table on one page."""
    return [block["rows"]
            for block in page_blocks(docs, name, number)
            if block["type"] == "table"]


def check_table_shapes(docs):
    for name, count in PAGE_COUNTS.items():
        for number in range(1, count + 1):
            actual = []
            for rows in page_tables(docs, name, number):
                widths = {len(row) for row in rows}
                assert len(widths) == 1, f"{name} p{number}: widths {widths}"
                actual.append((len(rows), widths.pop()))
            expected = TABLE_SHAPES.get((name, number), [])
            assert actual == expected, f"{name} p{number}: {actual}"


def check_dictionary_table(docs):
    name = "data_dictionary_trip_records_yellow.pdf"
    header, *rows = page_tables(docs, name, 1)[0]
    assert header == ["Field Name", "Description"], header
    names = [row[0] for row in rows]
    assert names == FIELD_NAMES, names

    definitions = dict(rows)
    for field, codes in FIELD_CODES.items():
        actual = [line for line in definitions[field].split("\n")
                  if " = " in line]
        assert actual == codes, f"{field}: {actual}"


def check_hvfhs_table(docs):
    name = "TLC_Trip_Record_User_Guide.pdf"
    header, *first_page = page_tables(docs, name, 4)[0]
    second_page = page_tables(docs, name, 5)[0]
    assert header[1:] == ["License Number", "Base Name",
                          "App Company Affiliation"], header
    assert first_page[0] == ["HV0002", "B02914", "VULCAN CARS LLC", "Juno"], \
        f"page 4 first row: {first_page[0]}"
    assert first_page[-1] == ["HV0003", "B02598", "HINTER LLC", "Uber"], \
        f"page 4 last row: {first_page[-1]}"
    assert ["HV0003", "B02765", "GRUN LLC", "Uber"] in second_page, \
        "page 5: the B02765 row is missing or wrong"

    bases = [row[1] for row in first_page + second_page]
    assert len(bases) == 38, f"{len(bases)} bases"
    assert len(set(bases)) == 38, "a base number is repeated"


def check_dictionary_text(docs):
    name = "data_dictionary_trip_records_yellow.pdf"
    text = page_text(docs, name, 1)
    for expected in ["November 05, 2026", "tpep_pickup_datetime",
                     "cbd_congestion_fee", "7 = Helix",
                     "aka “store and forward,”", "Tip amount – This field"]:
        assert expected in text, f"missing: {expected}"


def check_wrapped_text(docs):
    name = "TLC_Trip_Record_User_Guide.pdf"
    text = page_text(docs, name, 2)
    for expected in [
            "The portal allows users to customize the data they’d like to "
            "download before they download it,",
            "you can filter based upon those conditions (see left)."]:
        assert expected in text, f"missing: {expected}"


def check_code_lines(docs):
    lines = page_lines(docs, "TLC_Working_With_PARQUET.pdf", 1)
    for expected in ["import pyarrow.parquet as pq",
                     "trips = pq.read_table('trips.parquet')",
                     "trips = trips.to_pandas()",
                     "library(arrow)",
                     "trips <- read_parquet('trips.parquet')"]:
        assert expected in lines, f"missing line: {expected}"


def layout_of(docs, name, number, start):
    """Return the layout of the first line on a page that begins with start."""
    for block in page_blocks(docs, name, number):
        if block["type"] == "text":
            for line, layout in zip(block["lines"], block["layout"]):
                if line.startswith(start):
                    return layout
    raise AssertionError(f"{name} p{number}: no line begins {start!r}")


def check_layout(docs):
    for name in PAGE_COUNTS:
        for page in docs[name]["pages"]:
            for block in page["blocks"]:
                if block["type"] == "text":
                    assert len(block["layout"]) == len(block["lines"]), \
                        f"{name} p{page['page']}: counts differ"

    name = "TLC_Trip_Record_User_Guide.pdf"
    heading = layout_of(docs, name, 1, "Data timeline")
    assert heading["font"].endswith("Bold"), heading
    assert heading["size"] == 11.0 and heading["gap"] > 10, heading
    wrapped = layout_of(docs, name, 1, "for licensing")
    assert wrapped["size"] == 10.0 and wrapped["gap"] < 5, wrapped
    paragraph = layout_of(docs, name, 1, "In each trip record")
    assert paragraph["gap"] > 10, paragraph
    # The footnote starts with a small marker; the line's own size is larger.
    footnote = layout_of(docs, name, 1, "1 A single company")
    assert footnote["gap"] > 10, footnote


def run_main(output_dir, raw_dir=extract.RAW_DIR):
    """Run extract.main with other folders and capture what it prints."""
    originals = extract.RAW_DIR, extract.OUTPUT_DIR
    extract.RAW_DIR, extract.OUTPUT_DIR = raw_dir, output_dir
    errors = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(errors):
            return extract.main(), errors.getvalue()
    finally:
        extract.RAW_DIR, extract.OUTPUT_DIR = originals


def check_rerun_is_identical(docs):
    with tempfile.TemporaryDirectory() as first, \
            tempfile.TemporaryDirectory() as second:
        assert run_main(Path(first))[0] == 0
        assert run_main(Path(second))[0] == 0
        for name in extract.SOURCE_FILES:
            target = f"{Path(name).stem}.json"
            assert (Path(first, target).read_bytes()
                    == Path(second, target).read_bytes()), f"differs: {target}"


def check_failure_writes_nothing(docs):
    for damage in ["missing", "corrupt"]:
        with tempfile.TemporaryDirectory() as temp:
            raw, output = Path(temp, "raw"), Path(temp, "out")
            raw.mkdir()
            for name in extract.SOURCE_FILES:
                shutil.copyfile(extract.RAW_DIR / name, raw / name)
            broken = raw / extract.SOURCE_FILES[-1]
            if damage == "missing":
                broken.unlink()
            else:
                broken.write_bytes(b"not a pdf")

            code, errors = run_main(output, raw)
            assert code == 1, f"{damage}: returned {code}"
            assert broken.name in errors, f"{damage}: file not named"
            assert not output.exists(), f"{damage}: output was written"


def count_characters(text):
    """Count each character in the text, ignoring all whitespace."""
    return Counter("".join(text.split()))


def check_nothing_lost_or_repeated(docs):
    for name in extract.SOURCE_FILES:
        with pdfplumber.open(extract.RAW_DIR / name) as pdf:
            for page in pdf.pages:
                number = page.page_number
                whole = count_characters(page.extract_text())
                split = count_characters(page_text(docs, name, number))
                assert split == whole, (
                    f"{name} p{number}: lost {dict(whole - split)}, "
                    f"extra {dict(split - whole)}")


CHECKS = [check_pages, check_sources, check_images, check_dictionary_text,
          check_wrapped_text, check_code_lines, check_rerun_is_identical,
          check_failure_writes_nothing, check_table_shapes,
          check_dictionary_table, check_hvfhs_table,
          check_nothing_lost_or_repeated, check_layout]


def main():
    docs = {name: extract.extract_document(extract.RAW_DIR / name)
            for name in extract.SOURCE_FILES}

    failures = 0
    for check in CHECKS:
        try:
            check(docs)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")

    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
