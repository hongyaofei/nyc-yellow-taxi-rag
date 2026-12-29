"""Clean the extracted JSON into headings, paragraphs and tables.

Page headers and page numbers are removed, wrapped lines are joined, the
footnote is moved out of the running text, and sentences split by a page
break are joined. Wrapped table cells are joined, and a table continued on
the next page gets the header row repeated. The User Guide section about
green taxis only is left out.

Run with: python clean.py (after python extract.py)

The rules are written for the three source documents. Their versions are
pinned by SHA-256, so a changed PDF stops the run.
"""

import copy
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import extract

OUTPUT_DIR = extract.ROOT / "data" / "processed" / "cleaned"

DICTIONARY = "data_dictionary_trip_records_yellow.pdf"
USER_GUIDE = "TLC_Trip_Record_User_Guide.pdf"
PARQUET = "TLC_Working_With_PARQUET.pdf"

SOURCE_SHA256 = {
    DICTIONARY:
        "b63d8cd2693c25b522f0da9b3544b47dd462ef8d5daf1ab96b95e1518ff37c62",
    USER_GUIDE:
        "ef1c8a67c5b1398f0a9abf370793c8bd7e3dee80089ff8e6ce85b8a2ce319164",
    PARQUET:
        "5f4670b1b5f1fb24c10465ba0f9cacb900f8834e383bbd49d0af0f121bbca134",
}

# How many headers or page numbers each document must lose.
EXPECTED_REMOVALS = {DICTIONARY: 2, USER_GUIDE: 6, PARQUET: 0}

# Group 1 is the title, group 2 the date.
DICTIONARY_HEADER = re.compile(
    r"(Data Dictionary – Yellow Taxi Trip Records) "
    r"(\w+ \d{2}, \d{4}) Page \d+ of \d+")
LAST_UPDATED = re.compile(r"Last Updated (\w+ \d{1,2}, \d{4})")

# A gap of at least this many points starts a new paragraph. In the source
# files the gaps inside a paragraph are at most 4.4, between paragraphs at
# least 10.8.
PARAGRAPH_GAP = 8
# Markers of the items in the User Guide timeline.
LIST_MARKERS = ("- ", "o ")

# The only numbered footnote: the User Guide's marker and the note's opening.
FOOTNOTE_MARKER = "their bases1."
FOOTNOTE_START = "1 A single company"
# A paragraph ending in one of these is complete.
SENTENCE_ENDS = (".", "!", "?", ":")
# How many paragraphs continue onto the next page in each document.
EXPECTED_JOINS = {DICTIONARY: 0, USER_GUIDE: 2, PARQUET: 0}

# A cell line such as "1 = Credit card" or "CC = Call center" stays on its own.
CODE_LINE = re.compile(r"\S+ = ")
# How many tables continue from the page before in each document.
EXPECTED_CONTINUATIONS = {DICTIONARY: 0, USER_GUIDE: 1, PARQUET: 0}

# The User Guide section about green taxis only: from its heading up to the
# next one. Mentions of green taxis elsewhere are shared text and are kept.
GREEN_START = "GREEN"
GREEN_END = "FHV Data"
GREEN_BLOCKS = 4


def iso_date(text):
    """Turn a date such as 'November 05, 2026' into '2026-11-05'."""
    return datetime.strptime(text, "%B %d, %Y").date().isoformat()


def exclusion(page, rule, text):
    """Return the record of one piece of removed text."""
    return {"page": page["page"], "rule": rule, "text": text}


def remove_dictionary_header(page):
    """Remove the running header. Page 1 keeps the title part.

    Return the removal record and the date printed in the header.
    """
    block = page["blocks"][0]
    line = block["lines"][0]
    match = DICTIONARY_HEADER.fullmatch(line)
    if not match:
        raise ValueError(f"page {page['page']}: header not found: {line!r}")
    title, date = match.groups()

    if page["page"] == 1:
        block["lines"][0] = title
        removed = line[len(title):].strip()
    else:
        del block["lines"][0], block["layout"][0]
        removed = line
    return exclusion(page, "running_header", removed), iso_date(date)


def remove_page_number(page):
    """Remove the last line of the page if it is the page's own number."""
    block = page["blocks"][-1]
    if block["type"] != "text" or block["lines"][-1] != str(page["page"]):
        return []
    line = block["lines"].pop()
    block["layout"].pop()
    return [exclusion(page, "page_number", line)]


def guide_date(pages):
    """Return the date of the User Guide's only 'Last Updated' line."""
    dates = [match.group(1)
             for page in pages
             for block in page["blocks"] if block["type"] == "text"
             for line in block["lines"]
             if (match := LAST_UPDATED.fullmatch(line))]
    if len(dates) != 1:
        raise ValueError(f"expected one 'Last Updated' line, found {dates}")
    return iso_date(dates[0])


def style(layout):
    """Return the size and font name of a line.

    A PDF can embed one font as several subsets, each with its own prefix
    ("BCDEEE+CenturyGothic"), so the prefix is dropped.
    """
    return layout["size"], layout["font"].split("+")[-1]


def starts_paragraph(line, layout, previous):
    """Say whether a line begins a new paragraph.

    previous is the layout of the line above, or None for a block's first line.
    """
    return (previous is None
            or layout["gap"] >= PARAGRAPH_GAP
            or style(layout) != style(previous)
            or line.startswith(LIST_MARKERS))


def join_lines(lines):
    """Join wrapped lines into one string.

    A hyphen at the end of a line belongs to the text (in these files it is
    always part of a web address), so it is kept and no space is added.
    """
    text = lines[0]
    for line in lines[1:]:
        text += line if text.endswith("-") else " " + line
    return text


def paragraphs(block):
    """Turn one text block into heading and paragraph blocks.

    A heading is a single line set in a bold or italic font.
    """
    groups = []
    previous = None
    for line, layout in zip(block["lines"], block["layout"], strict=True):
        if starts_paragraph(line, layout, previous):
            groups.append({"lines": [], "font": layout["font"]})
        groups[-1]["lines"].append(line)
        previous = layout

    result = []
    for group in groups:
        styled = "Bold" in group["font"] or "Italic" in group["font"]
        kind = ("heading" if styled and len(group["lines"]) == 1
                else "paragraph")
        result.append({"type": kind, "text": join_lines(group["lines"])})
    return result


def join_cell(cell):
    """Join the wrapped lines of a table cell, one line for each code."""
    text, *others = cell.split("\n")
    for line in others:
        if CODE_LINE.match(line):
            text += "\n" + line
        else:
            text = join_lines([text, line])
    return text


def table_block(page, rows, previous):
    """Return one table with its header row separated from the data rows.

    previous is the block before it. A table that directly follows a table on
    the page before, with as many columns, continues it: all of its rows are
    data and the header is copied.
    """
    rows = [[join_cell(cell) for cell in row] for row in rows]
    if (previous is not None
            and previous["type"] == "table"
            and previous["pages"][-1] + 1 == page
            and len(previous["header"]) == len(rows[0])):
        continued = True
        header = list(previous["header"])
    else:
        continued = False
        header, *rows = rows
    return {"type": "table", "pages": [page], "continued": continued,
            "header": header, "rows": rows}


def document_blocks(pages):
    """Return the blocks of all pages in one list, each with its page."""
    blocks = []
    for page in pages:
        for block in page["blocks"]:
            if block["type"] == "table":
                previous = blocks[-1] if blocks else None
                blocks.append(
                    table_block(page["page"], block["rows"], previous))
            else:
                blocks += [{"type": item["type"], "pages": [page["page"]],
                            "text": item["text"]}
                           for item in paragraphs(block)]
    return blocks


def only_index(blocks, label, matches):
    """Return the position of the single text block that matches."""
    found = [index for index, block in enumerate(blocks)
             if block["type"] != "table" and matches(block["text"])]
    if len(found) != 1:
        raise ValueError(f"expected one {label}, found {len(found)}")
    return found[0]


def edit(block, rule, after):
    """Change the text of a block and return the record of the change."""
    record = {"page": block["pages"][0], "rule": rule,
              "before": block["text"], "after": after}
    block["text"] = after
    return record


def move_footnote(blocks):
    """Put the footnote right after the paragraph that refers to it.

    The marker and the note are both written as [1]. Return the edits.
    """
    note = blocks.pop(only_index(
        blocks, "footnote", lambda text: text.startswith(FOOTNOTE_START)))
    index = only_index(
        blocks, "footnote marker", lambda text: FOOTNOTE_MARKER in text)
    reference = blocks[index]

    edits = [
        edit(reference, "footnote_marker", reference["text"].replace(
            FOOTNOTE_MARKER, "their bases [1].")),
        edit(note, "footnote_text", "[1] " + note["text"].removeprefix("1 ")),
    ]
    blocks.insert(index + 1, note)
    return edits


def remove_green_section(blocks):
    """Take the green taxi section out. Return the removal records."""
    start = only_index(
        blocks, "green heading", lambda text: text == GREEN_START)
    end = only_index(
        blocks, "heading after the green section",
        lambda text: text == GREEN_END)
    if end - start != GREEN_BLOCKS:
        raise ValueError(f"green section: {end - start} blocks, "
                         f"expected {GREEN_BLOCKS}")

    records = [{"page": block["pages"][0], "rule": "green_taxi_section",
                "text": block["text"]}
               for block in blocks[start:end]]
    del blocks[start:end]
    return records


def continues(previous, block):
    """Say whether a block finishes a paragraph begun on the page before."""
    return (previous["type"] == block["type"] == "paragraph"
            and block["pages"][0] == previous["pages"][-1] + 1
            and not previous["text"].endswith(SENTENCE_ENDS)
            and block["text"][0].islower())


def join_across_pages(blocks):
    """Join paragraphs split by a page break. Return the blocks and count."""
    result = []
    joins = 0
    for block in blocks:
        if result and continues(result[-1], block):
            result[-1]["text"] = join_lines(
                [result[-1]["text"], block["text"]])
            result[-1]["pages"] += block["pages"]
            joins += 1
        else:
            result.append(block)
    return result, joins


def clean_document(document):
    """Return a cleaned copy of one extracted document."""
    name = document["source_file"]
    if document["sha256"] != SOURCE_SHA256[name]:
        raise ValueError(f"{name}: not the version the rules were written for")

    pages = copy.deepcopy(document["pages"])
    excluded = []
    document_date = None

    if name == DICTIONARY:
        dates = set()
        for page in pages:
            record, date = remove_dictionary_header(page)
            excluded.append(record)
            dates.add(date)
        if len(dates) != 1:
            raise ValueError(f"{name}: headers disagree on the date: {dates}")
        document_date = dates.pop()
    elif name == USER_GUIDE:
        document_date = guide_date(pages)
        for page in pages:
            excluded += remove_page_number(page)

    if len(excluded) != EXPECTED_REMOVALS[name]:
        raise ValueError(f"{name}: removed {len(excluded)} lines, "
                         f"expected {EXPECTED_REMOVALS[name]}")

    blocks = document_blocks(pages)
    edits = []
    if name == USER_GUIDE:
        excluded += remove_green_section(blocks)
        edits = move_footnote(blocks)
    # The footnote goes first: it sits between the two halves of a sentence.
    blocks, joins = join_across_pages(blocks)
    if joins != EXPECTED_JOINS[name]:
        raise ValueError(f"{name}: joined {joins} paragraphs across pages, "
                         f"expected {EXPECTED_JOINS[name]}")

    continuations = sum(block.get("continued", False) for block in blocks)
    if continuations != EXPECTED_CONTINUATIONS[name]:
        raise ValueError(f"{name}: {continuations} continued tables, "
                         f"expected {EXPECTED_CONTINUATIONS[name]}")

    return {
        "source_file": name,
        "sha256": document["sha256"],
        "extractor": document["extractor"],
        "document_date": document_date,
        "page_count": document["page_count"],
        "blocks": blocks,
        "excluded": excluded,
        "edits": edits,
    }


def load_extracted(name):
    """Read the extraction output of one source file."""
    path = extract.OUTPUT_DIR / f"{Path(name).stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    """Clean every document. Write nothing if any of them fails."""
    documents = []
    failures = 0
    for name in extract.SOURCE_FILES:
        try:
            documents.append(clean_document(load_extracted(name)))
        except Exception as error:  # bad input shows up as several types
            failures += 1
            print(f"ERROR: cannot clean {name}: {error!r}", file=sys.stderr)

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
        print(f"{document['source_file']}: date {document['document_date']}, "
              f"{len(document['excluded'])} removals, "
              f"{len(document['edits'])} edits")
    print(f"Output written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
