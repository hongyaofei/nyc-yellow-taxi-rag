"""Tests for clean.py. Run with: python -m tests.test_cleaning

Expected values were written by hand from viewing the PDF pages.
"""

import contextlib
import io
import tempfile
from collections import Counter
from pathlib import Path

import clean
import extract
from tests.test_extraction import FIELD_CODES, FIELD_NAMES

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
    clean.USER_GUIDE: [(number, str(number)) for number in range(1, 7)] + [
        (3, "GREEN"),
        (3, "Green taxis, also known as boro taxis and street-hail liveries, "
            "were introduced in August of 2013 to improve taxi service and "
            "availability in the boroughs. Green taxis may respond to street "
            "hails, but only in the areas indicated in green on the map (i.e. "
            "above W 110 St/E 96th St in Manhattan and in the boroughs)."),
        (3, "Records include fields capturing pick-up and drop-off "
            "dates/times, pick-up and drop-off locations, trip distances, "
            "itemized fares, rate types, payment types, and driver-reported "
            "passenger counts. As with the yellow taxi data, these records "
            "were collected and provided to the NYC Taxi and Limousine "
            "Commission (TLC) by technology service providers. The trip data "
            "was not created by the TLC, and TLC cannot guarantee their "
            "accuracy."),
        (3, "Data dictionary is here, in PDF format."),
    ],
    clean.PARQUET: [],
}

HEADINGS = {
    clean.DICTIONARY: [],
    clean.USER_GUIDE: [
        "TLC Trip Records User Guide", "The TLC & Data", "Data timeline",
        "Downloading the data", "TLC WEBSITE", "NYC OPEN DATA", "Taxi Data",
        "YELLOW", "FHV Data",
        "Dispatching_base_num—MATCHING TO FHV BASES",
        "A NOTE ON SHARED TRIPS",
        "PULocationid & DOLocationID—matching zone numbers to the map",
        "ANY OTHER QUESTIONS? WANT MORE TLC INFO?",
    ],
    clean.PARQUET: ["Working With Parquet Format", "Python:", "R:"],
}


def raw_strings(document):
    """Return every line and table cell of the extraction output."""
    strings = []
    for page in document["pages"]:
        for block in page["blocks"]:
            if block["type"] == "table":
                strings += [cell for row in block["rows"] for cell in row]
            else:
                strings += block["lines"]
    return strings


def cleaned_strings(document):
    """Return every text and table cell of the cleaned output."""
    strings = []
    for block in document["blocks"]:
        if block["type"] == "table":
            # A continued table's header is a copy, not text from the page.
            rows = block["rows"]
            if not block["continued"]:
                rows = [block["header"]] + rows
            strings += [cell for row in rows for cell in row]
        else:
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
    """Cleaned text, plus removals, with edits undone, equals the input."""
    for name in extract.SOURCE_FILES:
        document = cleaned[name]
        rebuilt = count_characters(
            cleaned_strings(document)
            + [item["text"] for item in document["excluded"]])
        for item in document["edits"]:
            rebuilt -= count_characters([item["after"]])
            rebuilt += count_characters([item["before"]])
        whole = count_characters(raw_strings(raw[name]))
        assert rebuilt == whole, (
            f"{name}: lost {dict(whole - rebuilt)}, "
            f"extra {dict(rebuilt - whole)}")


def squash(strings):
    """Join strings and drop all whitespace."""
    return "".join("".join(strings).split())


def page_streams(extracted, document):
    """Return the text each page should still hold, in reading order."""
    streams = {}
    for page in extracted["pages"]:
        text = squash(raw_strings({"pages": [page]}))
        for item in document["excluded"]:
            if item["page"] != page["page"]:
                continue
            removed = squash([item["text"]])
            assert removed in text, f"p{page['page']}: not there: {removed}"
            if item["rule"] == "page_number":  # the last thing on the page
                text = text.removesuffix(removed)
            else:
                text = text.replace(removed, "", 1)
        streams[page["page"]] = text
    return streams


def check_order_and_pages_of(extracted, document):
    """Check reading order and page labels of one cleaned document.

    The blocks must spell out the pages' text in the same order, and each
    block must be labelled with the pages its text actually comes from.
    """
    name = document["source_file"]
    streams = page_streams(extracted, document)
    before = {item["after"]: item["before"] for item in document["edits"]}
    blocks = []
    for block in document["blocks"]:
        if block["type"] == "table":
            text = squash(cleaned_strings({"blocks": [block]}))
        else:
            text = squash([before.get(block["text"], block["text"])])
        # The footnote was moved on purpose, from the end of page 1.
        # check_footnote covers where it is now.
        if block.get("text", "").startswith("[1] "):
            assert streams[1].endswith(text), f"{name}: footnote not at end"
            streams[1] = streams[1].removesuffix(text)
        else:
            blocks.append((block["pages"], text))

    spans = {}  # page -> where its text starts and ends in the whole
    whole = ""
    for number, text in sorted(streams.items()):
        spans[number] = (len(whole), len(whole) + len(text))
        whole += text

    position = 0
    for labelled, text in blocks:
        end = position + len(text)
        assert whole[position:end] == text, f"{name}: out of order: {text[:50]}"
        actual = [number for number, (first, last) in spans.items()
                  if first < end and position < last]
        assert labelled == actual, \
            f"{name}: labelled {labelled}, from {actual}: {text[:50]}"
        position = end
    assert position == len(whole), f"{name}: text missing at the end"


def check_order_and_pages(raw, cleaned):
    for name in extract.SOURCE_FILES:
        check_order_and_pages_of(raw[name], cleaned[name])


def check_order_errors_are_caught(raw, cleaned):
    """The check above must reject swapped blocks and a wrong page number."""
    original = cleaned[clean.USER_GUIDE]
    swapped = clean.copy.deepcopy(original)
    swapped["blocks"][2:4] = swapped["blocks"][3:1:-1]
    mislabelled = clean.copy.deepcopy(original)
    mislabelled["blocks"][-1]["pages"] = [5]

    for label, document in [("swapped blocks", swapped),
                            ("wrong page", mislabelled)]:
        try:
            check_order_and_pages_of(raw[clean.USER_GUIDE], document)
        except AssertionError:
            continue
        raise AssertionError(f"{label}: accepted")


def check_page_joins(raw, cleaned):
    joined = [block for name in extract.SOURCE_FILES
              for block in cleaned[name]["blocks"] if len(block["pages"]) > 1]
    assert [block["pages"] for block in joined] == [[1, 2], [3, 4]], \
        [block["pages"] for block in joined]
    for block, sentence in zip(joined, [
            "corresponding to a dataset, the download should start "
            "automatically.",
            "(see section on matching zone IDs below) were provided to the "
            "TLC."], strict=True):
        assert sentence in block["text"], f"missing: {sentence}"


def check_footnote(raw, cleaned):
    blocks = cleaned[clean.USER_GUIDE]["blocks"]
    index = next(number for number, block in enumerate(blocks)
                 if block.get("text", "").startswith("- 2019:"))
    assert "through their bases [1]. The license" in blocks[index]["text"]
    note = blocks[index + 1]
    assert note["text"] == (
        "[1] A single company may have multiple bases that they dispatch "
        "trips through. See a complete list of app company bases on page 5."
    ), note["text"]
    assert note["pages"] == [1], note["pages"]
    rules = [item["rule"] for item in cleaned[clean.USER_GUIDE]["edits"]]
    assert rules == ["footnote_marker", "footnote_text"], rules


def texts(cleaned, name, kind=None):
    """Return the text of every heading and paragraph, or of one kind."""
    return [block["text"]
            for block in cleaned[name]["blocks"]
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
            "[1] A single company may have multiple bases that they dispatch "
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


def tables(cleaned, name):
    return [block for block in cleaned[name]["blocks"]
            if block["type"] == "table"]


def check_dictionary_cells(raw, cleaned):
    table, = tables(cleaned, clean.DICTIONARY)
    assert table["header"] == ["Field Name", "Description"], table["header"]
    names = [row[0] for row in table["rows"]]
    assert names == FIELD_NAMES, names

    definitions = dict(table["rows"])
    for field, codes in FIELD_CODES.items():
        lines = definitions[field].split("\n")
        assert lines[1:] == codes, f"{field}: {lines}"

    assert definitions["store_and_fwd_flag"].split("\n") == [
        "This flag indicates whether the trip record was held in vehicle "
        "memory before sending to the vendor, aka “store and forward,” "
        "because the vehicle did not have a connection to the server.",
        "Y = store and forward trip",
        "N = not a store and forward trip"]
    assert definitions["fare_amount"] == (
        "The time-and-distance fare calculated by the meter. For additional "
        "information on the following columns, see "
        "https://www.nyc.gov/site/tlc/passengers/taxi-fare.page")
    assert definitions["request_source"].split("\n")[1:] == [
        "CC = Call center (required for accessible dispatch)",
        "A = Company's own app", "HVXXXX = High volume ID",
        "EHXXXX = Ehail ID"]


def check_continued_table(raw, cleaned):
    first, second = tables(cleaned, clean.USER_GUIDE)
    header = ["High Volume License Number", "License Number", "Base Name",
              "App Company Affiliation"]
    assert first["header"] == header == second["header"], second["header"]
    assert (first["pages"], first["continued"], len(first["rows"])) \
        == ([4], False, 23)
    assert (second["pages"], second["continued"], len(second["rows"])) \
        == ([5], True, 15)
    assert second["rows"][0] == ["HV0003", "B02765", "GRUN LLC", "Uber"]
    bases = [row[1] for row in first["rows"] + second["rows"]]
    assert len(set(bases)) == 38, f"{len(set(bases))} different bases"


def check_title_and_numbers_kept(raw, cleaned):
    blocks = cleaned[clean.DICTIONARY]["blocks"]
    first = blocks[0]["text"]
    assert first == "Data Dictionary – Yellow Taxi Trip Records", first
    assert all(block["pages"] == [1] for block in blocks), "page 2 has text"

    text = " ".join(cleaned_strings(cleaned[clean.USER_GUIDE]))
    for expected in ["Last Updated September 23, 2019", "10,000", "1-263",
                     "of app company bases on page 5."]:
        assert expected in text, f"missing: {expected}"


def check_shared_text_kept(raw, cleaned):
    text = " ".join(texts(cleaned, clean.USER_GUIDE))
    for expected in [
            "street hail livery (green) taxis",
            "- 2013: Green Taxis are added to the fleet.",
            "(yellow/green/FHV)",
            "Yellow taxis are the only vehicles permitted to respond",
            "The trip data was not created by the TLC"]:
        assert expected in text, f"missing: {expected}"


def check_rerun_is_identical(raw, cleaned):
    originals = clean.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as temp:
        outputs = []
        try:
            for run in ["first", "second"]:
                clean.OUTPUT_DIR = Path(temp, run)
                with contextlib.redirect_stdout(io.StringIO()):
                    assert clean.main() == 0
                outputs.append({path.name: path.read_bytes()
                                for path in clean.OUTPUT_DIR.iterdir()})
        finally:
            clean.OUTPUT_DIR = originals
    assert len(outputs[0]) == 3, sorted(outputs[0])
    assert outputs[0] == outputs[1], "the two runs differ"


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

    moved = clean.copy.deepcopy(raw[clean.USER_GUIDE])
    lines = moved["pages"][0]["blocks"][0]["lines"]
    index = next(number for number, line in enumerate(lines)
                 if line.startswith("1 A single company"))
    lines[index] = "A footnote with other wording"

    renamed = clean.copy.deepcopy(raw[clean.USER_GUIDE])
    for block in renamed["pages"][2]["blocks"]:
        block["lines"] = ["Green" if line == "GREEN" else line
                          for line in block["lines"]]

    for label, document in [("changed file", changed),
                            ("missing green heading", renamed),
                            ("missing page number", missing),
                            ("missing footnote", moved)]:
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
          check_order_and_pages, check_order_errors_are_caught,
          check_headings, check_web_addresses, check_paragraphs,
          check_paragraphs_not_split, check_page_joins, check_footnote,
          check_dictionary_cells, check_continued_table,
          check_title_and_numbers_kept,
          check_shared_text_kept, check_rerun_is_identical,
          check_input_unchanged, check_wrong_input_is_rejected,
          check_failure_writes_nothing]


def run_checks():
    """Run every check and return the number that failed."""
    raw = {name: clean.load_extracted(name) for name in extract.SOURCE_FILES}
    cleaned = {name: clean.clean_document(raw[name]) for name in raw}

    failures = 0
    for check in CHECKS:
        try:
            check(raw, cleaned)
        except Exception as error:
            failures += 1
            print(f"FAIL [{check.__name__}]\n  {error!r}")
    return failures


def main():
    # Extract into a temporary folder, so the tests neither need an earlier
    # run of extract.py nor read output from an older version of it.
    original = extract.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as temp:
        extract.OUTPUT_DIR = Path(temp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                assert extract.main() == 0, "extraction failed"
            failures = run_checks()
        finally:
            extract.OUTPUT_DIR = original

    print(f"{len(CHECKS) - failures} of {len(CHECKS)} checks passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
