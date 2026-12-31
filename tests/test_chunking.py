"""Tests for chunk.py. Run with: python -m tests.test_chunking

Expected values were written by hand from viewing the PDF pages.
"""

import contextlib
import io
import json
import tempfile
from pathlib import Path

import chunk
import clean
import extract
from tests.test_extraction import FIELD_NAMES

TITLES = {
    clean.DICTIONARY: "Data Dictionary – Yellow Taxi Trip Records",
    clean.USER_GUIDE: "TLC Trip Records User Guide",
    clean.PARQUET: "Working With Parquet Format",
}

CHUNK_IDS = {
    clean.DICTIONARY: ["data_dictionary:intro"]
    + [f"data_dictionary:{name}" for name in FIELD_NAMES],
    clean.USER_GUIDE: [f"user_guide:{number:02}" for number in range(1, 12)]
    + ["user_guide:table-p4", "user_guide:table-p5"],
    clean.PARQUET: ["parquet:01", "parquet:02", "parquet:03"],
}

# The pages of every chunk outside the dictionary.
PAGES = {
    "user_guide:01": [1], "user_guide:02": [1], "user_guide:03": [1],
    "user_guide:04": [1, 2], "user_guide:05": [2], "user_guide:06": [3],
    "user_guide:07": [3, 4], "user_guide:08": [4], "user_guide:09": [5],
    "user_guide:10": [5, 6], "user_guide:11": [6],
    "user_guide:table-p4": [4], "user_guide:table-p5": [5],
    "parquet:01": [1], "parquet:02": [1], "parquet:03": [1],
}

FIELD_TEXTS = {
    "VendorID": [
        "A code indicating the TPEP provider that provided the record.",
        "1 = Creative Mobile Technologies, LLC",
        "2 = Curb Mobility, LLC",
        "6 = Myle Technologies Inc",
        "7 = Helix"],
    "store_and_fwd_flag": [
        "This flag indicates whether the trip record was held in vehicle "
        "memory before sending to the vendor, aka “store and forward,” "
        "because the vehicle did not have a connection to the server.",
        "Y = store and forward trip",
        "N = not a store and forward trip"],
    "airport_fee": [
        "For pick up only at LaGuardia and John F. Kennedy Airports."],
}

TIMELINE = [
    "TLC Trip Records User Guide",
    "Data timeline",
    "- 2009: TLC begins to receive taxi trip data from taxi technology "
    "providers (now called technology service providers, or TSPs)",
    "- 2013: Green Taxis are added to the fleet. They may only pick up above "
    "W 110 St/E 96th St in Manhattan and in the boroughs",
    "- 2015: Taxi data for yellow and green trips is released online through "
    "the Open Data portal",
    "- 2015: TLC begins receiving FHV trip data from all bases, including app "
    "bases",
    "- 2016: TLC begins publishing FHV trip data from all bases, including "
    "app bases",
    "o Initial fields are dispatching base, pickup date/time, pickup location",
    "- 2017: TLC begins to receive and publish drop-off date/time and "
    "location from all FHV bases",
    "- 2019: TLC creates new license class, High Volume For Hire Services "
    "(HVFHS), for companies doing 10,000 + trips per day through their bases "
    "[1]. The license class has additional reporting requirements that create "
    "parity with the information received from taxi trips. As of Feb 2019, "
    "the companies doing 10k+ trips per day are Uber, Lyft, Via, and Juno",
    "[1] A single company may have multiple bases that they dispatch trips "
    "through. See a complete list of app company bases on page 5.",
]

CODE_EXAMPLES = {
    "parquet:02": [
        "Working With Parquet Format",
        "Python:",
        "import pyarrow.parquet as pq",
        "trips = pq.read_table('trips.parquet')",
        "trips = trips.to_pandas()",
        "Additional documentation: "
        "https://arrow.apache.org/docs/python/parquet.html"],
    "parquet:03": [
        "Working With Parquet Format",
        "R:",
        "library(arrow)",
        "trips <- read_parquet('trips.parquet')",
        "Additional documentation: "
        "https://arrow.apache.org/docs/r/reference/read_parquet.html"],
}

TABLE_HEADING = "Dispatching_base_num—MATCHING TO FHV BASES"
TABLE_HEADER = ("High Volume License Number | License Number | Base Name | "
                "App Company Affiliation")

KEYS = {"chunk_id", "chunk_type", "text", "pages", "section", "field_name",
        "group_id", "source_file", "document_date"}
DATES = {clean.DICTIONARY: "2026-11-05", clean.USER_GUIDE: "2019-09-23",
         clean.PARQUET: None}


def by_id(output):
    """Return all chunks of all documents by their ID."""
    return {item["chunk_id"]: item
            for document in output.values() for item in document["chunks"]}


def check_counts_and_ids(cleaned, output):
    for name, expected in CHUNK_IDS.items():
        actual = [item["chunk_id"] for item in output[name]["chunks"]]
        assert actual == expected, f"{name}: {actual}"
    assert len(by_id(output)) == 38, f"{len(by_id(output))} different IDs"
    empty = [key for key, item in by_id(output).items()
             if not item["text"].strip()]
    assert not empty, f"empty: {empty}"


def check_nothing_lost_or_repeated(cleaned, output):
    """Without the added lines, the chunks spell out the cleaned blocks."""
    for name in extract.SOURCE_FILES:
        blocks = cleaned[name]["blocks"]
        chunks = output[name]["chunks"]
        texts = [block["text"] for block in blocks if block["type"] != "table"]
        rows = [row for block in blocks if block["type"] == "table"
                for row in block["rows"]]

        if name == clean.DICTIONARY:
            assert chunks[0]["text"] == "\n".join(texts), "intro differs"
            actual = [item["text"] for item in chunks[1:]]
            expected = [f"{TITLES[name]}\n{field}\n{description}"
                        for field, description in rows]
            assert actual == expected, "field chunks differ from the rows"
            continue

        sections = [item["text"] for item in chunks
                    if item["chunk_type"] == "section"]
        # Every section after the first has the document title added.
        for text in sections[1:]:
            assert text.startswith(TITLES[name] + "\n"), text[:50]
        body = [sections[0]] + [text.split("\n", 1)[1]
                                for text in sections[1:]]
        assert "\n".join(body) == "\n".join(texts), f"{name}: text differs"

        actual = [line for item in chunks if item["chunk_type"] == "table"
                  for line in item["text"].split("\n")[3:]]
        assert actual == [" | ".join(row) for row in rows], \
            f"{name}: table rows differ"


def check_dictionary_fields(cleaned, output):
    fields = [item for item in output[clean.DICTIONARY]["chunks"]
              if item["chunk_type"] == "field"]
    names = [item["field_name"] for item in fields]
    assert names == FIELD_NAMES, names
    for item in fields:
        lines = item["text"].split("\n")
        others = set(FIELD_NAMES) - {item["field_name"]}
        assert not others & set(lines), f"{item['field_name']}: {lines}"

    chunks = by_id(output)
    for field, description in FIELD_TEXTS.items():
        actual = chunks[f"data_dictionary:{field}"]["text"].split("\n")
        expected = [TITLES[clean.DICTIONARY], field, *description]
        assert actual == expected, f"{field}: {actual}"


def check_timeline(cleaned, output):
    actual = by_id(output)["user_guide:02"]["text"].split("\n")
    assert actual == TIMELINE, actual


def check_code_examples(cleaned, output):
    for chunk_id, expected in CODE_EXAMPLES.items():
        actual = by_id(output)[chunk_id]["text"].split("\n")
        assert actual == expected, f"{chunk_id}: {actual}"


def check_opening_and_empty_heading(cleaned, output):
    chunks = by_id(output)
    opening = chunks["user_guide:01"]["text"].split("\n")
    assert opening[:3] == [TITLES[clean.USER_GUIDE],
                           "Last Updated September 23, 2019",
                           "The TLC & Data"], opening[:3]
    yellow = chunks["user_guide:06"]
    assert yellow["text"].split("\n")[1:3] == ["Taxi Data", "YELLOW"]
    assert yellow["section"] == "YELLOW", yellow["section"]


def check_pages(cleaned, output):
    for chunk_id, item in by_id(output).items():
        expected = PAGES.get(chunk_id, [1])
        assert item["pages"] == expected, f"{chunk_id}: {item['pages']}"


def check_company_tables(cleaned, output):
    chunks = by_id(output)
    first = chunks["user_guide:table-p4"]["text"].split("\n")
    second = chunks["user_guide:table-p5"]["text"].split("\n")
    head = [TITLES[clean.USER_GUIDE], TABLE_HEADING, TABLE_HEADER]
    assert first[:3] == head == second[:3], second[:3]
    assert (len(first[3:]), len(second[3:])) == (23, 15)
    assert first[3] == "HV0002 | B02914 | VULCAN CARS LLC | Juno", first[3]
    assert first[-1] == "HV0003 | B02598 | HINTER LLC | Uber", first[-1]
    assert second[3] == "HV0003 | B02765 | GRUN LLC | Uber", second[3]
    assert second[-1] == "HV0004 | B02800 | FLATIRON TRANSIT LLC | Via"
    bases = {line.split(" | ")[1] for line in first[3:] + second[3:]}
    assert len(bases) == 38, f"{len(bases)} different bases"

    grouped = {key: item["group_id"] for key, item in chunks.items()
               if item["group_id"] is not None}
    assert grouped == {"user_guide:table-p4": "user_guide:table-1",
                       "user_guide:table-p5": "user_guide:table-1"}, grouped


def check_metadata(cleaned, output):
    for name, document in output.items():
        assert document["sha256"] == clean.SOURCE_SHA256[name], name
        assert document["document_date"] == DATES[name], name
        for item in document["chunks"]:
            label = item["chunk_id"]
            assert set(item) == KEYS, f"{label}: {sorted(item)}"
            assert item["source_file"] == name, label
            assert item["document_date"] == DATES[name], label
            is_field = item["chunk_type"] == "field"
            assert (item["field_name"] is not None) == is_field, label
            assert item["section"], label

    types = [item["chunk_type"] for item in by_id(output).values()]
    counts = {kind: types.count(kind) for kind in set(types)}
    assert counts == {"field": 21, "section": 15, "table": 2}, counts


def run_main():
    """Run chunk.main quietly. Return its exit code and error messages."""
    errors = io.StringIO()
    with (contextlib.redirect_stdout(io.StringIO()),
          contextlib.redirect_stderr(errors)):
        status = chunk.main()
    return status, errors.getvalue()


def snapshot():
    """Return the bytes of every file in the chunk output folder."""
    return {path.name: path.read_bytes()
            for path in chunk.OUTPUT_DIR.iterdir()}


def check_rerun_is_identical(cleaned, output):
    before = snapshot()
    assert run_main()[0] == 0
    assert snapshot() == before, "the two runs differ"


def check_missing_input_keeps_old_output(cleaned, output):
    before = snapshot()
    original = clean.OUTPUT_DIR
    clean.OUTPUT_DIR = original / "missing"
    try:
        status, errors = run_main()
    finally:
        clean.OUTPUT_DIR = original
    assert status == 1, status
    assert "NOT updated" in errors, errors
    assert snapshot() == before, "the old output changed"


def check_bad_chunks_keep_old_output(cleaned, output):
    """Two documents given one ID prefix produce duplicate IDs."""
    before = snapshot()
    original = chunk.ID_PREFIXES
    chunk.ID_PREFIXES = dict.fromkeys(original, "same")
    try:
        status, errors = run_main()
    finally:
        chunk.ID_PREFIXES = original
    assert status == 1, status
    assert "duplicate chunk ID" in errors and "NOT updated" in errors, errors
    assert snapshot() == before, "the old output changed"

    try:
        chunk.check_chunks([{"chunk_id": "a", "text": " \n"}])
    except ValueError:
        return
    raise AssertionError("empty chunk: accepted")


def check_write_failure_is_reported(cleaned, output):
    """A folder cannot be made inside a file, so writing fails."""
    original = chunk.OUTPUT_DIR
    chunk.OUTPUT_DIR = next(original.iterdir()) / "chunks"
    try:
        status, errors = run_main()
    finally:
        chunk.OUTPUT_DIR = original
    assert status == 1, status
    assert "Do not use them" in errors, errors


CHECKS = [check_counts_and_ids, check_nothing_lost_or_repeated,
          check_dictionary_fields, check_timeline, check_code_examples,
          check_opening_and_empty_heading, check_pages, check_company_tables,
          check_metadata, check_rerun_is_identical,
          check_missing_input_keeps_old_output,
          check_bad_chunks_keep_old_output, check_write_failure_is_reported]


def run_checks():
    """Build fresh chunks, run every check and return the number failed."""
    for step in [extract, clean, chunk]:
        with contextlib.redirect_stdout(io.StringIO()):
            assert step.main() == 0, f"{step.__name__} failed"
    cleaned = {name: chunk.load_cleaned(name) for name in extract.SOURCE_FILES}
    output = {
        name: json.loads((chunk.OUTPUT_DIR / f"{Path(name).stem}.json")
                         .read_text(encoding="utf-8"))
        for name in extract.SOURCE_FILES}

    failures = 0
    for check in CHECKS:
        try:
            check(cleaned, output)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")
    return failures


def main():
    # Work in a temporary folder, so the tests neither read nor change the
    # output of earlier runs.
    originals = extract.OUTPUT_DIR, clean.OUTPUT_DIR, chunk.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as temp:
        extract.OUTPUT_DIR = Path(temp, "extracted")
        clean.OUTPUT_DIR = Path(temp, "cleaned")
        chunk.OUTPUT_DIR = Path(temp, "chunks")
        try:
            failures = run_checks()
        finally:
            extract.OUTPUT_DIR, clean.OUTPUT_DIR, chunk.OUTPUT_DIR = originals

    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
