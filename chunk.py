"""Cut the cleaned documents into chunks for retrieval.

The data dictionary gives one chunk for each field and one for the text above
the table. The other two documents give one chunk for each section, and each
User Guide table gives a chunk of its own. A table continued onto the next
page shares a group_id with its first part.

One JSON file is written for each document. Every chunk carries its own source
file, pages and document date.

Run with: python chunk.py (after python clean.py)
"""

import json
import sys
from pathlib import Path

import clean
import extract

OUTPUT_DIR = extract.ROOT / "data" / "processed" / "chunks"

# The first part of the chunk IDs of the documents that are cut into sections.
ID_PREFIXES = {clean.USER_GUIDE: "user_guide", clean.PARQUET: "parquet"}

DICTIONARY_COLUMNS = ["Field Name", "Description"]


def load_cleaned(name):
    """Read the cleaning output of one source file."""
    path = clean.OUTPUT_DIR / f"{Path(name).stem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_chunk(chunk_id, chunk_type, text, pages, section, field_name=None,
               group_id=None):
    """Return one chunk.

    Only dictionary fields have a field_name and only tables a group_id.
    """
    return {"chunk_id": chunk_id, "chunk_type": chunk_type, "text": text,
            "pages": list(pages), "section": section,
            "field_name": field_name, "group_id": group_id}


def dictionary_chunks(document):
    """Return the chunks of the data dictionary.

    The document is a title and introduction followed by one table. Each row
    of the table is one field with its whole description and codes.
    """
    *intro, table = document["blocks"]
    if table["type"] != "table" or table["header"] != DICTIONARY_COLUMNS:
        raise ValueError("data dictionary: the last block is not the field "
                         "table")
    title = intro[0]["text"]

    pages = sorted({page for block in intro for page in block["pages"]})
    chunks = [make_chunk(
        "data_dictionary:intro", "section",
        "\n".join(block["text"] for block in intro), pages, title)]

    for field_name, description in table["rows"]:
        chunks.append(make_chunk(
            f"data_dictionary:{field_name}", "field",
            f"{title}\n{field_name}\n{description}",
            table["pages"], title, field_name))
    return chunks


def is_complete(section):
    """Say whether a run of blocks can stand as a section of its own.

    Headings without text cannot, and neither can the User Guide's opening,
    which holds only the title and the 'Last Updated' line.
    """
    return any(block["type"] == "paragraph"
               and not clean.LAST_UPDATED.fullmatch(block["text"])
               for block in section)


def split_sections(blocks):
    """Group headings and paragraphs into sections. Tables are left out.

    A heading starts a new section once the one before it is complete.
    """
    sections = [[]]
    for block in blocks:
        if block["type"] == "table":
            continue
        if block["type"] == "heading" and is_complete(sections[-1]):
            sections.append([])
        sections[-1].append(block)
    if not is_complete(sections[-1]):
        raise ValueError("the last section has no text")
    return sections


def section_chunks(document, prefix):
    """Return one chunk for each section of a document.

    Every chunk begins with the document title. section is the heading nearest
    to the section's text.
    """
    title = document["blocks"][0]["text"]
    chunks = []
    for number, blocks in enumerate(split_sections(document["blocks"]), 1):
        lines = [block["text"] for block in blocks]
        if lines[0] != title:
            lines.insert(0, title)
        heading = [block["text"] for block in blocks
                   if block["type"] == "heading"][-1]
        pages = sorted({page for block in blocks for page in block["pages"]})
        chunks.append(make_chunk(
            f"{prefix}:{number:02}", "section", "\n".join(lines), pages,
            heading))
    return chunks


def table_chunks(document, prefix):
    """Return one chunk for each table, with its header row.

    section is the heading above the table. A continued table belongs to the
    group of the table before it.
    """
    title = document["blocks"][0]["text"]
    heading = title
    group = 0
    chunks = []
    for block in document["blocks"]:
        if block["type"] == "heading":
            heading = block["text"]
        if block["type"] != "table":
            continue
        if not block["continued"]:
            group += 1
        rows = [block["header"], *block["rows"]]
        lines = [title, heading, *(" | ".join(row) for row in rows)]
        chunks.append(make_chunk(
            f"{prefix}:table-p{block['pages'][0]}", "table",
            "\n".join(lines), block["pages"], heading,
            group_id=f"{prefix}:table-{group}"))
    return chunks


def build_document(name):
    """Return the chunk output of one source file."""
    document = load_cleaned(name)
    if name == clean.DICTIONARY:
        chunks = dictionary_chunks(document)
    else:
        prefix = ID_PREFIXES[name]
        chunks = (section_chunks(document, prefix)
                  + table_chunks(document, prefix))

    for chunk in chunks:
        chunk["source_file"] = name
        chunk["document_date"] = document["document_date"]

    return {"source_file": name, "sha256": document["sha256"],
            "document_date": document["document_date"], "chunks": chunks}


def check_chunks(chunks):
    """Stop on an empty chunk or a chunk ID used twice."""
    seen = set()
    for chunk in chunks:
        if not chunk["text"].strip():
            raise ValueError(f"empty chunk: {chunk['chunk_id']}")
        if chunk["chunk_id"] in seen:
            raise ValueError(f"duplicate chunk ID: {chunk['chunk_id']}")
        seen.add(chunk["chunk_id"])


def main():
    """Chunk every document. Write nothing if any of them fails."""
    documents = []
    failures = 0
    for name in extract.SOURCE_FILES:
        try:
            documents.append(build_document(name))
        except Exception as error:  # bad input shows up as several types
            failures += 1
            print(f"ERROR: cannot chunk {name}: {error!r}", file=sys.stderr)

    if not failures:
        try:
            check_chunks([chunk for document in documents
                          for chunk in document["chunks"]])
        except ValueError as error:
            failures += 1
            print(f"ERROR: {error}", file=sys.stderr)

    if failures:
        print(f"No output was written. Any files in {OUTPUT_DIR} were NOT "
              "updated: they are from an earlier run.", file=sys.stderr)
        return 1

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for document in documents:
            target = OUTPUT_DIR / f"{Path(document['source_file']).stem}.json"
            target.write_text(
                json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
    except OSError as error:
        print(f"ERROR: writing failed: {error!r}\nThe files in {OUTPUT_DIR} "
              "are incomplete or out of date. Do not use them.",
              file=sys.stderr)
        return 1

    for document in documents:
        longest = max(document["chunks"], key=lambda c: len(c["text"]))
        print(f"{document['source_file']}: {len(document['chunks'])} chunks, "
              f"longest {longest['chunk_id']} "
              f"({len(longest['text'])} characters)")
    print(f"Output written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
