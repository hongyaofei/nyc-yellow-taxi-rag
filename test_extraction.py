"""Tests for extract.py. Run with: python test_extraction.py

Expected values were written by hand from viewing the PDF pages.
"""

import contextlib
import io
import shutil
import tempfile
from pathlib import Path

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


def page_lines(docs, name, number):
    """Return the text lines of one page. Page numbers start at 1."""
    blocks = docs[name]["pages"][number - 1]["blocks"]
    return [line for block in blocks for line in block["lines"]]


def check_dictionary_text(docs):
    name = "data_dictionary_trip_records_yellow.pdf"
    text = " ".join(page_lines(docs, name, 1))
    for expected in ["November 05, 2026", "tpep_pickup_datetime",
                     "cbd_congestion_fee", "7 = Helix",
                     "aka “store and forward,”", "Tip amount – This field"]:
        assert expected in text, f"missing: {expected}"


def check_wrapped_text(docs):
    name = "TLC_Trip_Record_User_Guide.pdf"
    text = " ".join(page_lines(docs, name, 2))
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


CHECKS = [check_pages, check_sources, check_images, check_dictionary_text,
          check_wrapped_text, check_code_lines, check_rerun_is_identical,
          check_failure_writes_nothing]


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
