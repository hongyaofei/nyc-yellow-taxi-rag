# PDF Extraction Review

All 9 pages of the three source PDFs were compared visually with the output of `extract.py` (pdfplumber 0.11.11, AI-assisted). No missing text or misplaced table cells were found. The owner also checked three places against the PDFs and found them consistent: three data dictionary fields, the HVFHS table where it continues from User Guide page 4 to page 5, and the reading order beside the map on page 3.

The exact file versions are pinned by SHA-256 in `test_extraction.py`.

## Content That Exists Only in Images

Image content is not extracted and no OCR is used. `image_count` in the JSON records where images are.

| User Guide page | Image | Not covered by the text | Why it is left out |
|---|---|---|---|
| 2 | Screenshot of the NYC Open Data filter panel | The example filter values | It only illustrates how to filter. |
| 3 | Map of the green taxi street-hail area | The airport areas shaded grey, which the text does not explain | It concerns green taxis only. |
| 6 | Screenshot of the Taxi Zone download list | The per-borough map images | The project uses the lookup table, which the text covers. |

If an evaluation question depends on any of these, this decision needs to be revisited.

## Known Limitations

- Link targets are not extracted. For example, "Data dictionary is here" keeps the words but not the address.
- Font size, bold and italics are not recorded, so headings look like ordinary lines.
- The footnote marker on User Guide page 1 is joined to a word (`bases1.`).
- Tables are found from their drawn borders. A table without borders would be read as ordinary text.
- Text beside a table (left or right of it) would be missed. None of the current tables has any.
- Empty table cells are dropped. A table with a really empty cell would have the later cells shift left. None of the current tables has one, and the tests check the column counts.

## Notes for Cleaning and Chunking

- A line is a layout line, not a sentence. Wrapped lines need to be joined.
- Some URLs wrap after a hyphen that is part of the address (User Guide pages 5 and 6). The hyphen must be kept when joining.
- Sentences continue across pages (User Guide pages 1 to 2 and 3 to 4), with page numbers and a footnote in between.
- Page headers and page numbers are still in the text.
- The HVFHS table on page 5 has no header row of its own. Cleaning copies the header but keeps one table per page so that citations stay exact. Chunking or retrieval must make sure that a question about the whole list gets both parts.
- Cells keep their internal line breaks, including the `High Volume` / `License Number` header cell.
- The source spells the lookup table address `taxi+_zone_lookup.csv`. It is kept as printed.
