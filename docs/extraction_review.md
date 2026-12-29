# PDF Extraction, Cleaning and Chunking Review

## Extraction

All 9 pages of the three source PDFs were compared visually with the output of `extract.py` (pdfplumber 0.11.11, AI-assisted). No missing text or misplaced table cells were found. The owner also checked three places against the PDFs and found them consistent: three data dictionary fields, the HVFHS table where it continues from User Guide page 4 to page 5, and the reading order beside the map on page 3.

The exact file versions are pinned by SHA-256 in `clean.py` and `test_extraction.py`.

### Content That Exists Only in Images

Image content is not extracted and no OCR is used. `image_count` in the JSON records where images are.

| User Guide page | Image | Not covered by the text | Why it is left out |
|---|---|---|---|
| 2 | Screenshot of the NYC Open Data filter panel | The example filter values | It only illustrates how to filter. |
| 3 | Map of the green taxi street-hail area | The airport areas shaded grey, which the text does not explain | It concerns green taxis only. |
| 6 | Screenshot of the Taxi Zone download list | The per-borough map images | The project uses the lookup table, which the text covers. |

If an evaluation question depends on any of these, this decision needs to be revisited.

### Known Limitations

- Link targets are not extracted. For example, "Data dictionary is here" keeps the words but not the address.
- Only the most common font and size of each line are recorded, so bold words or superscripts inside a line are not marked.
- The footnote marker on User Guide page 1 is joined to a word (`bases1.`).
- Tables are found from their drawn borders. A table without borders would be read as ordinary text.
- Text beside a table (left or right of it) would be missed. None of the current tables has any.
- Empty table cells are dropped. A table with a really empty cell would have the later cells shift left. None of the current tables has one, and the tests check the column counts.

## Cleaning

`clean.py` reads only the extraction output. The cleaned output of all three documents was compared with the PDF pages (AI-assisted), and `test_cleaning.py` checks that the kept text, the removed text and the recorded edits add up to the extracted text, that the text is in the original order, and that each block is labelled with the pages it comes from. Whitespace is ignored by these checks, so word and paragraph breaks are covered only by the tests on selected passages.

### Rules

| Topic | Rule |
|---|---|
| Page furniture | Remove the data dictionary's running header (its title is kept once) and the User Guide's page numbers. |
| Document date | Data dictionary 2026-11-05 (header), User Guide 2019-09-23 ("Last Updated" line), Parquet note undated. |
| Paragraphs | A new one starts at a line gap of 8 pt or more, a change of font or size, or a timeline marker. |
| Wrapped lines | Joined with a space. A line ending in a hyphen is joined directly; in these files that is always part of a web address. |
| Headings | A single line in bold or italic. |
| Footnote | The User Guide's footnote is written as [1] and moved after the paragraph that refers to it. |
| Page breaks | Two paragraphs are joined when the first has no closing punctuation and the next starts in lower case. The result lists both pages. |
| Table cells | Wrapped lines are joined. Each "code = meaning" line stays on its own line. |
| Continued table | Kept as one table per page so that citations stay exact. The header is copied and the table is marked `continued`. |

### Excluded Content

- 2 running headers in the data dictionary. Page 2 holds nothing else, so it has no blocks.
- 6 page numbers in the User Guide.
- The green taxi section on User Guide page 3 (4 blocks). Its statements on recorded fields and accuracy also appear in the yellow taxi section. Mentions of green taxis elsewhere are kept.

The removed text is listed under `excluded` in each output file, and the rewritten footnote under `edits`.

### Limitations

- The rules fit these three document versions only.
- Text is kept as printed, including `FHS` and `trips records` in the shared trips note.
- The timeline sub-item marked `o` is a separate block; nothing records that it belongs to the 2016 item.
- "See below" and "see left" refer to images that are not in the text.
- The User Guide footnote says the list of app company bases is on page 5. The table starts on page 4. The text is kept as printed; citations use the table's own page numbers.

## Chunking

`chunk.py` reads only the cleaning output. `test_chunking.py` checks that every heading, paragraph and table row is in a chunk once and in its original order, apart from the added title and header lines.

### Rules

| Topic | Rule |
|---|---|
| Data dictionary | One chunk for each field, with its whole description and codes, and one for the text above the table. |
| Other documents | One chunk for each section. A heading with no text of its own (`Taxi Data`) stays with the next one, and the User Guide's title and date stay with the first section. |
| Added lines | Every chunk begins with the document title. A table chunk also has the section heading and the header row. |
| Tables | One chunk for each page of the HVFHS base list. Both have the same `group_id`. |
| Pages | The pages the chunk's own text comes from. Added lines are not counted: the document title is on page 1, and the section heading and header row of the page 5 table chunk are on page 4. Paragraphs are never split. |
| Length | No limit is applied here and nothing is cut off. |

Each chunk has `chunk_id`, `chunk_type` (`field`, `section` or `table`), `text`, `pages`, `section`, `field_name` (dictionary fields only), `group_id` (tables only), `source_file` and `document_date`. There is no source URL: citations use the file name, pages and date. The README lists the source of each file; no link was recorded for the User Guide and the Parquet note.

### Limitations

- Token lengths have not been measured. They must be checked against the embedding model's limit before embedding, without silent truncation.
- A question about the whole HVFHS base list needs both table chunks. `group_id` records this, but fetching the other chunk is not implemented yet.
- The `fare_amount` description links to information on "the following columns". The link is only in that field's chunk.
- The timeline sub-item keeps its printed `o` marker.
- Where the green taxis may pick up is only in the 2013 timeline item.
