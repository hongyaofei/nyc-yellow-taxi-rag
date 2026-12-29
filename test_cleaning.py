"""Tests for clean.py. Run with: python test_cleaning.py

Expected values were written by hand from viewing the PDF pages.
"""

import contextlib
import io
import tempfile
from collections import Counter
from pathlib import Path

import clean
import extract

DATES = {
    clean.DICTIONARY: "2026-11-05",
    clean.USER_GUIDE: "2019-09-23",
    clean.PARQUET: None,
}

# (page, removed text) of every removal.
REMOVALS = {
    clean.DICTIONARY: [
        (1, "November 05, 2026 Page 1 of 2"),
        (2, "Data Dictionary – Yellow Taxi Trip Records November 05, 2026 "
            "Page 2 of 2"),
    ],
    clean.USER_GUIDE: [(number, str(number)) for number in range(1, 7)],
    clean.PARQUET: [],
}

HEADINGS = {
    clean.DICTIONARY: [],
    clean.USER_GUIDE: [
        "TLC Trip Records User Guide", "The TLC & Data", "Data timeline",
        "Downloading the data", "TLC WEBSITE", "NYC OPEN DATA", "Taxi Data",
        "YELLOW", "GREEN", "FHV Data",
        "Dispatching_base_num—MATCHING TO FHV BASES",
        "A NOTE ON SHARED TRIPS",
        "PULocationid & DOLocationID—matching zone numbers to the map",
        "ANY OTHER QUESTIONS? WANT MORE TLC INFO?",
    ],
    clean.PARQUET: ["Working With Parquet Format", "Python:", "R:"],
}


def page_strings(page):
    """Return every line and table cell of one page."""
    strings = []
    for block in page["blocks"]:
        if block["type"] == "table":
            strings += [cell for row in block["rows"] for cell in row]
        elif "lines" in block:  # extraction output
            strings += block["lines"]
        else:  # cleaned output
            strings.append(block["text"])
    return strings


def count_characters(strings):
    """Count each character, ignoring all whitespace."""
    return Counter("".join("".join(strings).split()))


def check_dates(raw, cleaned):
    for name, date in DATES.items():
        actual = cleaned[name]["document_date"]
        assert actual == date, f"{name}: {actual}"


def check_removals(raw, cleaned):
    for name, expected in REMOVALS.items():
        actual = [(item["page"], item["text"])
                  for item in cleaned[name]["excluded"]]
        assert actual == expected, f"{name}: {actual}"


def check_nothing_lost_or_repeated(raw, cleaned):
    for name in extract.SOURCE_FILES:
        for before, after in zip(raw[name]["pages"], cleaned[name]["pages"],
                                 strict=True):
            removed = [item["text"] for item in cleaned[name]["excluded"]
                       if item["page"] == after["page"]]
            whole = count_characters(page_strings(before))
            split = count_characters(page_strings(after) + removed)
            assert split == whole, (
                f"{name} p{after['page']}: lost {dict(whole - split)}, "
                f"extra {dict(split - whole)}")


def texts(cleaned, name, kind=None):
    """Return the text of every heading and paragraph, or of one kind."""
    return [block["text"]
            for page in cleaned[name]["pages"]
            for block in page["blocks"]
            if block["type"] != "table" and kind in (None, block["type"])]


def check_headings(raw, cleaned):
    for name, expected in HEADINGS.items():
        actual = texts(cleaned, name, "heading")
        assert actual == expected, f"{name}: {actual}"


def check_web_addresses(raw, cleaned):
    text = " ".join(texts(cleaned, clean.USER_GUIDE))
    for expected in [
            "https://www1.nyc.gov/site/tlc/about/tlc-trip-record-data.page,",
            "https://s3.amazonaws.com/nyc-tlc/misc/taxi_zones.zip",
            "https://s3.amazonaws.com/nyc-tlc/misc/taxi+_zone_lookup.csv"]:
        assert expected in text, f"missing: {expected}"


def check_paragraphs(raw, cleaned):
    """Check whole blocks, so both ends of each paragraph are tested."""
    guide = texts(cleaned, clean.USER_GUIDE)
    for expected in [
            "Last Updated September 23, 2019",
            "In each trip record dataset, one row represents a single trip "
            "made by a TLC-licensed vehicle.",
            "- 2009: TLC begins to receive taxi trip data from taxi "
            "technology providers (now called technology service providers, "
            "or TSPs)",
            "- 2016: TLC begins publishing FHV trip data from all bases, "
            "including app bases",
            "o Initial fields are dispatching base, pickup date/time, pickup "
            "location",
            "1 A single company may have multiple bases that they dispatch "
            "trips through. See a complete list of app company bases on "
            "page 5."]:
        assert expected in guide, f"not a block: {expected}"

    parquet = texts(cleaned, clean.PARQUET)
    for expected in ["import pyarrow.parquet as pq",
                     "trips = pq.read_table('trips.parquet')",
                     "trips = trips.to_pandas()",
                     "library(arrow)",
                     "trips <- read_parquet('trips.parquet')"]:
        assert expected in parquet, f"not a block: {expected}"


def check_paragraphs_not_split(raw, cleaned):
    """These sentences cross lines set in another subset of the same font."""
    guide = texts(cleaned, clean.USER_GUIDE)
    for expected in [
            "allows users to customize the data they’d like to download "
            "before they download it,",
            "page, you can opt to View Data, which shows you",
            "join the base number (field= “dispatching_base_num”) to the "
            "license number",
            "for each of the HVFHS companies’ bases.",
            "However, Lyft (hvfhs_license_num=’HV0005’) also flags rides for "
            "which a shared ride was requested but another passenger"]:
        assert any(expected in text for text in guide), f"split: {expected}"


def check_tables_unchanged(raw, cleaned):
    for name in extract.SOURCE_FILES:
        before, after = [
            [block for page in docs[name]["pages"]
             for block in page["blocks"] if block["type"] == "table"]
            for docs in (raw, cleaned)]
        assert before == after, name


def check_title_and_numbers_kept(raw, cleaned):
    first = cleaned[clean.DICTIONARY]["pages"][0]["blocks"][0]["text"]
    assert first == "Data Dictionary – Yellow Taxi Trip Records", first
    assert cleaned[clean.DICTIONARY]["pages"][1]["blocks"] == []

    text = " ".join(line
                    for page in cleaned[clean.USER_GUIDE]["pages"]
                    for line in page_strings(page))
    for expected in ["Last Updated September 23, 2019", "10,000", "1-263",
                     "of app company bases on page 5."]:
        assert expected in text, f"missing: {expected}"


def check_input_unchanged(raw, cleaned):
    for name in extract.SOURCE_FILES:
        assert raw[name] == clean.load_extracted(name), name
        before = clean.copy.deepcopy(raw[name])
        clean.clean_document(raw[name])
        assert raw[name] == before, f"{name}: the input was modified"


def check_wrong_input_is_rejected(raw, cleaned):
    changed = clean.copy.deepcopy(raw[clean.PARQUET])
    changed["sha256"] = "0" * 64

    missing = clean.copy.deepcopy(raw[clean.USER_GUIDE])
    last = missing["pages"][1]["blocks"][-1]
    del last["lines"][-1], last["layout"][-1]

    for label, document in [("changed file", changed),
                            ("missing page number", missing)]:
        try:
            clean.clean_document(document)
        except ValueError:
            continue
        raise AssertionError(f"{label}: accepted")


def check_failure_writes_nothing(raw, cleaned):
    originals = extract.OUTPUT_DIR, clean.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as temp:
        # The input folder is empty, so every document fails to load.
        extract.OUTPUT_DIR, clean.OUTPUT_DIR = Path(temp), Path(temp, "out")
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                assert clean.main() == 1
            assert not clean.OUTPUT_DIR.exists(), "output was written"
        finally:
            extract.OUTPUT_DIR, clean.OUTPUT_DIR = originals


CHECKS = [check_dates, check_removals, check_nothing_lost_or_repeated,
          check_headings, check_web_addresses, check_paragraphs,
          check_paragraphs_not_split, check_tables_unchanged,
          check_title_and_numbers_kept,
          check_input_unchanged, check_wrong_input_is_rejected,
          check_failure_writes_nothing]


def main():
    # Extract afresh, so the tests never read output from an older extract.py.
    raw = {name: extract.extract_document(extract.RAW_DIR / name)
           for name in extract.SOURCE_FILES}
    cleaned = {name: clean.clean_document(raw[name]) for name in raw}

    failures = 0
    for check in CHECKS:
        try:
            check(raw, cleaned)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")

    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
