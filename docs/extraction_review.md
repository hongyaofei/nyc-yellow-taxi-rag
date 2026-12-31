# Document Processing Review

## Extraction

All 9 pages of the three source PDFs were compared visually with the output of `extract.py` (pdfplumber 0.11.11, AI-assisted). No missing text or misplaced table cells were found. The owner also checked three places against the PDFs and found them consistent: three data dictionary fields, the HVFHS table where it continues from User Guide page 4 to page 5, and the reading order beside the map on page 3.

The exact file versions are pinned by SHA-256 in `clean.py` and `tests/test_extraction.py`.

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

`clean.py` reads only the extraction output. The cleaned output of all three documents was compared with the PDF pages (AI-assisted), and `tests/test_cleaning.py` checks that the kept text, the removed text and the recorded edits add up to the extracted text, that the text is in the original order, and that each block is labelled with the pages it comes from. Whitespace is ignored by these checks, so word and paragraph breaks are covered only by the tests on selected passages.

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

`chunk.py` reads only the cleaning output. `tests/test_chunking.py` checks that every heading, paragraph and table row is in a chunk once and in its original order, apart from the added title and header lines.

### Rules

| Topic | Rule |
|---|---|
| Data dictionary | One chunk for each field, with its whole description and codes, and one for the text above the table. |
| Other documents | One chunk for each section. A heading with no text of its own (`Taxi Data`) stays with the next one, and the User Guide's title and date stay with the first section. |
| Added lines | Every chunk begins with the document title. A table chunk also has the section heading and the header row. |
| Tables | One chunk for each page of the HVFHS base list. Both have the same `group_id`. |
| Pages | The pages the chunk's own text comes from. Added lines are not counted: the document title is on page 1, and the section heading and header row of the page 5 table chunk are on page 4. Paragraphs are never split. |
| Length | No limit is applied here and nothing is cut off. `embed.py` checks the token count of every chunk. |

Each chunk has `chunk_id`, `chunk_type` (`field`, `section` or `table`), `text`, `pages`, `section`, `field_name` (dictionary fields only), `group_id` (tables only), `source_file` and `document_date`. There is no source URL: citations use the file name, pages and date. The README lists the source of each file; no link was recorded for the User Guide and the Parquet note.

### Limitations

- A question about the whole HVFHS base list needs both table chunks. `group_id` records this, and retrieval returns both.
- The `fare_amount` description links to information on "the following columns". The link is only in that field's chunk.
- The timeline sub-item keeps its printed `o` marker.
- Where the green taxis may pick up is only in the 2013 timeline item.

## Embedding and Storage

`embed.py` reads only the chunk output. `tests/test_embedding.py` builds a fresh knowledge base and checks its records, vectors, metadata, rebuilding and failures.

### Model and Length

| Topic | Rule |
|---|---|
| Model | `BAAI/bge-small-en-v1.5` as the quantized ONNX files FastEmbed 0.10.0 downloads. The SHA-256 of the model and tokenizer files is checked on every load. |
| Token limit | The model reads 512 tokens, `[CLS]` and `[SEP]` included, and FastEmbed cuts off the rest without a warning. Every chunk is counted with truncation off before embedding, and any chunk over the limit stops the build. |
| Current lengths | The longest chunk is `user_guide:table-p4` with 479 tokens, then `user_guide:05` with 402. No chunk has to be split. |
| Vectors | 384 dimensions, length 1, stored as little-endian 32-bit floats (1,536 bytes). Each text is embedded alone, because in a batch its vector depends slightly on the other texts. |

### Database

`data/processed/knowledge_base.sqlite` has two tables:

- `chunks`: one row for each chunk, with `chunk_id` as primary key, the chunk metadata (`pages` as a JSON array), `token_count` and `embedding`.
- `index_meta`: key and value pairs naming the model, its revision and file hashes, the FastEmbed version, the vector format, the chunk count and one SHA-256 over the three chunk files.

A build stops if a chunk file holds no chunks. It writes a new database in a temporary folder, reads it back, and only then moves it to its place, so a build that fails leaves the earlier database as it was. There is no flag for a complete index.

### Limitations

- The recorded file hashes come from the first download. They show that a file has changed, not that the first one was authentic.
- The model revision is not fixed when downloading. If the files are updated upstream, a new download fails the hash check and needs a review.
- The model directory and tokenizer are read through FastEmbed attributes that are not public. They must be checked again when FastEmbed is upgraded.
- `embed.py` does not tell whether an existing database is out of date. `retrieve.py` does when it loads it.
- A chunk file that has lost only some of its chunks is not detected by `embed.py`. `tests/test_embedding.py` checks that the current documents give 38 chunks.
- Vectors were identical across rebuilds on one machine. Other hardware may differ slightly.

## Retrieval

`retrieve.py` reads the knowledge base and the chunk files. `tests/test_retrieval.py` checks the index check, ranking, field matching, keyword search, merging, table groups, statuses and log.

### Rules

| Topic | Rule |
|---|---|
| Index check | Once at load, `index_meta` is compared as a whole with the values rebuilt from the current model and chunk files, and the row count with the chunk count. The database is opened read-only. |
| Semantic search | Cosine similarity of the query to all 38 vectors, best 3. No score threshold. |
| Keyword search | BM25 (k1 1.5, b 0.75) of the query words against all chunk texts, best 2, in pure Python. A chunk that shares no word with the query is never added. |
| Field names | A named data dictionary field is returned whatever its rank. Whole words, case ignored. `extra` counts only in quotes or next to "field" or "column". |
| Merging | Named fields first, then the best 3 semantic results that are not among them, then the best 2 keyword results that are in neither. |
| Tables | A hit on one part of a table returns all parts in page order. The added parts do not use up a place among the semantic or keyword results. |
| Query | An empty query, or one over 512 tokens, is rejected. |
| Log | One line for each request: ID, status, and the chunk IDs, match types and scores or the reason for failing. The query is left out. |

### Query Prefix

The model card of `bge-small-en-v1.5` suggests, as an option, the query prefix "Represent this sentence for searching relevant passages: ". `compare_prefix.py` compares semantic search with and without it on 14 English questions whose expected chunks were chosen before the first run.

| | Without | With |
|---|---|---|
| Expected chunk in the top 3 | 14 | 14 |
| Expected chunk ranked first | 13 | 13 |

No rank changed, so no prefix is added. The questions were too easy to show a gain: this does not show that the prefix has no effect.

### Verification

- The pages and content of sample results were compared with the PDFs: `payment_type` (data dictionary page 1), the base table (User Guide pages 4 and 5), the FHV section (pages 3 and 4), the data timeline (page 1) and the R example (Parquet note page 1).
- Two unrelated questions had best scores of about 0.5. A chunk that does answer a question scored as low as 0.585 in the samples, so no threshold was set.

### Limitations

- Results are candidates. A high rank does not show that a passage answers the question, and there is no "no results" status.
- "Is there an extra field for tolls?" matches the field `extra`. "fare amount", written with a space, is not an exact match and depends on semantic and keyword search.
- Common words are not removed from keyword search, so it often adds unrelated passages.
- An unrelated table chunk among the results brings the whole table with it. "What does payment_type 4 mean?" does so.
- "When did app companies get their own license category?" ranks the expected chunk third, so 3 results leave little margin.
- The knowledge base is checked when loaded. A rebuild while a program is running is not seen. The stored text of each row is not compared with the chunk files.
- Retrieval can still miss one side of a conflict. Semantic search alone missed the Parquet note for "In what file format does the TLC website provide trip records?" (ranked 13th), which is why keyword search was added. It depends on shared words: "Does the TLC publish its trip records as CSV?" ranks that note 6th by keywords, outside the best 2.
- Counting tokens switches truncation off on the model's tokenizer for a moment, so one loaded index should not serve two queries at the same time. This has not been tested.

## Generation

`answer.py` answers a question from the passages that retrieval returns. `tests/test_answer.py` checks the request, the reply check, the citations, the statuses and the log without calling a model.

### Rules

| Topic | Rule |
|---|---|
| Model | `claude-opus-5-6` through the `anthropic` SDK, effort `medium`, `max_tokens` 16,000. No server-side fallback to another model. |
| Evidence | Chunk ID, source file, document date (`undated` if none) and text of each passage, as JSON in its own block of the user message, followed by the question in a second block. No scores or match types. The instructions are only in the system prompt, which says that passages are reference material. |
| Reply | Structured output: `status`, `answer`, `evidence_ids`. |
| Reply check | Only a reply that ended normally is read. `answered` needs at least one ID, `insufficient_evidence` none, and every ID must be of this request. Otherwise `invalid_response`, and the project does not ask again. |
| Citations | Built from the retrieval metadata, never from the model. |
| Insufficient evidence | Judged by the model. Unless the passages answer the whole question, it is refused without a partial answer, and the refusal is asked to state no fact. |
| Version conflicts | Both sides are given with their dates. The prompt notes only that the trip data is January 2024, not how its columns differ from the data dictionary. A conflict or doubt about a date never replaces missing evidence. |
| Log | One line for each request: ID, status, model, cited chunk IDs, tokens and the reason for failing. No question, answer or key. |

### Model Comparison

`compare_models.py` asks both models ten development questions, kept apart from the evaluation questions, with the same evidence, prompt and settings. The expected status and passages were written from the documents before any model was run. The script scores status and citations; every answer was then read against the documents (AI-assisted).

| | Opus 5.6 | Sonnet 5.6 |
|---|---|---|
| Status correct | 10 of 10 | 10 of 10 |
| Citations correct | 10 of 10 | 10 of 10 |
| Correct refusals | 2 of 2 | 2 of 2 |
| Mean response time | 1.77 s | 1.91 s |
| Cost of the ten questions | $0.099 | $0.056 |
| Refusals of the airport fee question that added an uncited fact | 0 of 3 | 3 of 3 |

The one difference found was on "How much is the airport_fee?": Sonnet 5.6 said the amount is missing and then, without a citation, where the fee applies. Before that question was run twice more, the rule was set to keep Opus 5.6 if Sonnet 5.6 did it again. It did, so Opus 5.6 is used.

The comparison was run before keyword search and the rule on refusals were added.

This is a small sample: one run for each question except that one. It does not show that the models are otherwise equal. Costs are token counts at list prices, not a bill. The file format question was reworded before the run, after retrieval showed the limitation above.

### Verification

- The tests use the real SDK client with the network replaced, for every stop reason, API errors, a missing key and the log.
- "What does payment_type 4 mean?" was answered "Dispute" and cited data dictionary page 1.
- No factual error was found in the answers of the comparison.

### Limitations

- A valid ID does not show that the passage supports the statement.
- The text of a refusal is free and can carry facts without a citation. The prompt asks it not to, but the code cannot detect it.
- Answers often add that a document is dated after the trip data, also to simple questions.
- Both models gave the HVFHS license numbers with the guide's date, but not its remark that the companies had a license "or have started the application process".
- A missing API key is recognized by the text of the SDK's error, which an SDK upgrade can change. A test checks it.
- The project sets no time limit of its own. The SDK's default is 10 minutes for each attempt, with up to 2 retries.
- Debug logging of the SDK writes the request, question included.
