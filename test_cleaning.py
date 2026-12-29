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


def page_strings(page):
    """Return every line and table cell of one page."""
    strings = []
    for block in page["blocks"]:
        if block["type"] == "table":
            strings += [cell for row in block["rows"] for cell in row]
        else:
            strings += block["lines"]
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


def check_layout_stays_aligned(raw, cleaned):
    for name in extract.SOURCE_FILES:
        for before, after in zip(raw[name]["pages"], cleaned[name]["pages"],
                                 strict=True):
            for block in after["blocks"]:
                if block["type"] == "text":
                    assert len(block["lines"]) == len(block["layout"]), \
                        f"{name} p{after['page']}: counts differ"


def check_title_and_numbers_kept(raw, cleaned):
    first = cleaned[clean.DICTIONARY]["pages"][0]["blocks"][0]["lines"][0]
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
          check_layout_stays_aligned, check_title_and_numbers_kept,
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
