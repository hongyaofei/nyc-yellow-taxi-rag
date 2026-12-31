# NYC Yellow Taxi RAG

## Goal

A RAG project built on NYC yellow taxi trip data. The current plan:

1. Understand the data.
2. Write a data dictionary.
3. Build a query tool in Python that an LLM can later call. (First tool done: single-trip lookup.)
4. Answer questions about the TLC documents with cited sources. (Done: PDF text extraction, cleaning, chunking, embedding into a SQLite knowledge base, retrieval, answers from Claude that cite the passages used, and an [evaluation on ten questions](docs/evaluation.md).)
5. Let one question reach the right tool. (Done: an [agent](#agent) that looks up a trip or answers from the documents.)
6. Put both on a simple page. (Done: a local [web page](#web-page). It passed an [end-to-end check](docs/acceptance.md) in a browser with the real model.)

## Data Scope

January 2024 yellow taxi trip records. More data may be added later.

## Data Sources

All files come from the NYC Taxi and Limousine Commission (TLC). They are not committed to this repository. Download them into `data/raw/` and keep the original file names.

| File | Content | Source |
|---|---|---|
| `yellow_tripdata_2024-01.parquet` | Trip records, January 2024 | [Direct download](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet) |
| `taxi_zone_lookup.csv` | Location ID to borough and zone | [Direct download](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv) |
| `data_dictionary_trip_records_yellow.pdf` | Official data dictionary, dated November 5, 2026 | [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| `TLC_Trip_Record_User_Guide.pdf` | TLC Trip Records User Guide, dated September 23, 2019 | TLC (link not recorded) |
| `TLC_Working_With_PARQUET.pdf` | Note on opening Parquet files, undated | TLC (link not recorded) |

## Setup

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Trip lookup queries the files in `data/raw/` directly with DuckDB. No database server is needed. PDF text is extracted with pdfplumber. Embeddings are computed locally with FastEmbed and stored in SQLite. Answers are written by Claude through the Anthropic API, which needs a key and costs money. The web page uses Streamlit.

## Trip Lookup

`get_trip` in `trip_lookup.py` returns the details of one trip record. The [agent](#agent) calls it as a tool.

```python
from trip_lookup import get_trip

get_trip("2024-01:0")
```

```python
{
    "trip_id": "2024-01:0",
    "vendor_id": 2,
    "vendor": "Curb Mobility, LLC",
    "pickup_time": "2024-01-01 00:57:55",
    "dropoff_time": "2024-01-01 01:17:43",
    "pickup_borough": "Manhattan",
    "pickup_zone": "Penn Station/Madison Sq West",
    "dropoff_borough": "Manhattan",
    "dropoff_zone": "East Village",
    "trip_distance": 1.72,  # miles
    "total_amount": 22.7,  # assumed USD
    "payment_type": "Cash",
    "duration_seconds": 1188,
    "duration_formatted": "0h 19m 48s",
    "notes": [],
}
```

A trip ID has the form `YYYY-MM:row`: the month of the data file and the 0-based position of the record in that file.

The duration is the dropoff time minus the pickup time, computed in Python. `duration_formatted` counts in hours, minutes and seconds, and hours are not rolled over into days. A duration of zero is returned as zero. If the dropoff time is before the pickup time, or a time is missing, both duration fields are `None` and `notes` says why.

`notes` also warns about a negative total or a dropoff time that is not after the pickup time. The recorded values are not corrected, and a very long duration is not flagged.

Invalid input does not raise an exception. The result is a dict with a single `error` key.

## PDF Extraction

`extract.py` reads three TLC documents from `data/raw/`:

- `data_dictionary_trip_records_yellow.pdf`
- `TLC_Trip_Record_User_Guide.pdf`
- `TLC_Working_With_PARQUET.pdf`

```bash
python extract.py
```

It writes one JSON file per document to `data/processed/extracted/`, which is not committed. Each page keeps its page number and lists its content in reading order: text blocks as lines with the spacing and font of each line, tables as rows of cells. Images are counted but not read.

If a document is missing or unreadable, the script reports it and writes nothing.

What was checked by hand and what is not extracted is recorded in the [document processing review](docs/extraction_review.md).

## Text Cleaning

`clean.py` turns the extracted JSON into headings, paragraphs and tables:

```bash
python clean.py
```

It writes one JSON file per document to `data/processed/cleaned/`, which is not committed. Each block keeps its page numbers, each document keeps its stated date, and all removed text is listed in the output. The rules are written for these three document versions; a changed file stops the run.

The rules and what they leave out are described in the [document processing review](docs/extraction_review.md#cleaning).

## Chunking

`chunk.py` cuts the cleaned documents into chunks for retrieval:

```bash
python chunk.py
```

It writes one JSON file per document to `data/processed/chunks/`, which is not committed: 38 chunks in total. The data dictionary gives one chunk for each field, the other two documents one for each section, and the User Guide's table of company bases one for each of its two pages. Every chunk keeps its source file, page numbers and document date, so an answer can cite them. If a document cannot be chunked, no file is written and any earlier output stays as it was. If writing itself fails, the output is incomplete and the script says not to use it.

The rules and limitations are described in the [document processing review](docs/extraction_review.md#chunking).

## Knowledge Base

`embed.py` turns the chunks into vectors and stores them with their text and citation metadata:

```bash
python embed.py
```

The model is `BAAI/bge-small-en-v1.5`, in the quantized ONNX form FastEmbed provides (384 dimensions). The first run downloads about 64 MB into `data/models/`, which is not committed; its files are checked against recorded SHA-256 values.

`embed.py` reads the existing chunk files and does not check that they are up to date. To rebuild everything from the PDFs, run the steps in order, so that a failed step stops the rest:

```bash
python extract.py && python clean.py && python chunk.py && python embed.py
```

The result is `data/processed/knowledge_base.sqlite`, which is not committed. Every build starts from nothing, and the file is replaced only after all chunks have been embedded, stored and read back. If a build fails, an earlier file stays as it was and may no longer match the chunks.

The schema, checks and limitations are described in the [document processing review](docs/extraction_review.md#embedding-and-storage).

## Retrieval

`get_passages` in `retrieve.py` returns the passages that may answer a question in English. It needs the knowledge base.

```python
import logging

import retrieve

logging.basicConfig(level=logging.INFO)  # shows the request log
index = retrieve.load_index()  # once: loads the model, checks the knowledge base
retrieve.get_passages("What does payment_type 4 mean?", index)
```

The result has `request_id`, `status`, `message` and `results`. Each result is a chunk with its text, source file, pages, document date, section and other metadata, plus:

- `match_type`: `exact_field` (the query names the data dictionary field), `semantic` (one of the 3 chunks closest in meaning), `keyword` (one of the 2 chunks that best match the words of the query, by BM25) or `group_expansion` (another part of a table that was found).
- `similarity`: the cosine similarity to the query, or `None` for `group_expansion`.

| `status` | Meaning |
|---|---|
| `ok` | `results` holds candidate passages. |
| `invalid_query` | The query is not a text, or is empty. |
| `query_too_long` | The query is over the model's 512 tokens. It is rejected, not cut off. |
| `index_missing` | There is no knowledge base. Run `python embed.py`. |
| `index_mismatch` | The knowledge base does not match the current chunks or model. Run `python embed.py`. |
| `failed` | Anything else, such as an unreadable database. |

Problems are reported as a status, not raised. `load_index` itself raises on failure; calling `get_passages` without an index reports the same failures as a status, but loads the model on every call.

The passages are candidates. There is no score threshold, so an unrelated question also gets results. Each request is logged with its ID, status and hits, but without the query.

The rules, test results and limitations are described in the [document processing review](docs/extraction_review.md#retrieval).

## Answering

`answer_question` in `answer.py` retrieves passages, sends them with the question to Claude (`claude-opus-5-6`) and returns an answer that cites the passages it used. It needs the knowledge base and an Anthropic API key. The question and the retrieved passages are sent to Anthropic, and each question costs money (about 1 US cent in the comparison runs).

The SDK reads the key from `ANTHROPIC_API_KEY`. Do not put it in the project files. On macOS it can be kept in the Keychain and passed to one command at a time:

```bash
# Once. Prompts for the key.
security add-generic-password -a "$USER" -s nyc-taxi-rag-anthropic -T "" -w
# For each command that needs it.
ANTHROPIC_API_KEY=$(security find-generic-password -a "$USER" -s nyc-taxi-rag-anthropic -w) python your_script.py
```

`-T ""` makes macOS ask before the key is read. Choose "Allow", not "Always Allow".

```python
import logging

import anthropic

import answer
import retrieve

logging.basicConfig(level=logging.INFO)  # shows the request logs
index = retrieve.load_index()
client = anthropic.Anthropic()
answer.answer_question("What does payment_type 4 mean?", index, client)
```

The result has:

- `request_id`, `status` and `message` (why there is no answer, otherwise `None`).
- `answer`: the text, or `None`.
- `citations`: for each passage used, `chunk_id`, `source_file`, `pages`, `document_date` (`undated` if the document states none) and `text`. They come from the knowledge base, not from the model.
- `usage`: input and output tokens, or `None` if no reply came back.

| `status` | Meaning |
|---|---|
| `answered` | `answer` holds the answer and `citations` the passages the model relied on. |
| `insufficient_evidence` | The passages do not answer the whole question. `answer` says what is missing. No partial answer is given. |
| `model_refused` | The model declined to answer. |
| `invalid_response` | The reply was cut off, had the wrong structure or cited a passage that was not retrieved. |
| `model_unavailable` | No key, or an error of the API, such as a bad key, no credit, a rate limit or no network. |
| `failed` | Anything else. |

The statuses of retrieval (`invalid_query`, `query_too_long`, `index_missing`, `index_mismatch`, `failed`) are passed on, and the model is then not called. Problems are reported as a status, not raised.

Each request is logged with its ID, status, model, cited chunk IDs and tokens, but without the question or the answer. The retrieval log has the same ID. Debug logging of the SDK (`ANTHROPIC_LOG=debug`, or a `DEBUG` log level) does write the question.

`compare_models.py` compares Opus 5.6 and Sonnet 5.6 on ten development questions. Without `--run` it only checks retrieval. With `--run` it makes 20 API calls (about $0.2) and saves the answers to `data/processed/model_comparison/`.

`evaluate.py` asks the ten questions of the [evaluation](docs/evaluation.md). Without `--run` it only checks retrieval. With `--run` it makes 10 API calls (about $0.11) and saves the raw results to `data/processed/evaluation/`.

The rules, comparison results and limitations are described in the [document processing review](docs/extraction_review.md#generation).

## Agent

`ask` in `agent.py` takes one question, lets Claude (`claude-opus-5-6`) pick a tool and runs it. It needs an Anthropic API key, and document questions also need the knowledge base. Each question costs money: usually two model calls.

```python
import logging

import anthropic

import agent
import retrieve

logging.basicConfig(level=logging.INFO)  # shows the trace
index = retrieve.load_index()
client = anthropic.Anthropic()
agent.ask("Show me the fifth trip in January 2024.", client, index)
```

| Tool | Used for | What happens |
|---|---|---|
| `get_trip_by_id` | A trip ID, such as `2024-01:4` | `get_trip` gets the ID as written, and the model words the result. |
| `get_trip_by_position` | "The fifth trip in January 2024" | Python turns position 5 into row 4, then the same. |
| `search_documents` | Questions about the TLC data and documents | `answer_question` gets the question as typed. Its answer and citations are returned unchanged. |
| `cannot_answer` | No trip named, several requests, anything else | Python returns a fixed reply. |

A position counts from 1 and the row in a trip ID counts from 0, so "the fifth trip" is `2024-01:4`, while `2024-01:5` is the sixth record. A position needs a month and year; without them the reply asks for them. Each question stands on its own, so the whole question has to be sent again.

Text that the model writes without a tool result is never shown. At most one tool runs for each question, and if the model asks for several at once, none runs.

The result has `request_id`, `status`, `message`, `route` (the tool), `answer`, `citations`, `trip` (the record from `get_trip`, to check the wording against) and `usage` (the tokens of all model calls).

| `status` | Meaning |
|---|---|
| `answered` | From a trip record, or from the documents with `citations`. |
| `insufficient_evidence` | The documents do not answer the question. |
| `trip_error` | The lookup gave an error, such as a row out of range or a missing month. `answer` explains it. |
| `missing_trip_reference`, `multiple_requests`, `out_of_scope` | A fixed reply. |
| `routing_failed` | The model called no tool. A fixed reply. |
| `model_refused`, `invalid_response`, `model_unavailable`, `failed` | No answer; `message` says why. |

`invalid_query` and the retrieval statuses of [Answering](#answering) can appear too. Problems are reported as a status, not raised.

The log traces each question under one request ID: the routing reply, the tool and its arguments, retrieval and generation for a document question, and the final status. Questions, answers and record values are not logged, and an argument that is not a well-formed ID or month is replaced by `<invalid>`.

## Web Page

`app.py` is a local page for asking the [agent](#agent) one question at a time. It needs the files in `data/raw/`, the knowledge base and an API key, and each question costs money. With the key in the Keychain (see [Answering](#answering)):

```bash
ANTHROPIC_API_KEY=$(security find-generic-password -a "$USER" -s nyc-taxi-rag-anthropic -w) streamlit run app.py
```

Open <http://localhost:8501> and stop the server with Ctrl+C. The server holds the key until then. The page takes no key and shows none.

| Outcome | What the page shows |
|---|---|
| Trip answer | The answer, and the raw record of `get_trip` to check it against. |
| Document answer | The answer, and each cited passage with its file, pages and document date. |
| Insufficient evidence | What is missing, without citations. |
| Unsupported or incomplete question | The fixed reply or the lookup error. |
| Empty question | A prompt to type one. Nothing is sent. |
| Failure | A fixed message. The reason is only in the terminal. |

Each result has a request ID that is also in the terminal log. The log has no question or answer text, and the page keeps the SDK's debug logging off even if `ANTHROPIC_LOG` is set.

The settings in `.streamlit/config.toml` serve the page to this machine only, send no usage statistics to Streamlit and keep error details out of the browser.

Questions run one at a time, on one thread shared by all browser tabs, because the retrieval code changes a setting of the shared tokenizer while it counts tokens. While a question is running, Ask is disabled and a second press is ignored.

- A slow call makes the questions of other tabs wait.
- Reloading or closing the tab does not cancel a question already sent. It still runs and is billed.
- The knowledge base is loaded at the first question, which is therefore slower. Restart the server after rebuilding it.
- Only the last result is shown. There is no history.

## Known Limitations

- Only January 2024 is available.
- Retrieval returns passages for any question, related or not. The model judges whether they answer it, and it can be wrong. A citation shows which passage was used, not that the passage supports the statement.
- Retrieval can miss one side of a conflict between documents, so an answer can repeat an outdated statement.
- A trip can be looked up only by ID or by its position in the file. There is no search by time, location or amount yet, and no totals or averages.
- The agent's choice of tool and its wording of a trip come from the model and can be wrong. The tests replace the model, so they do not measure either.
- IDs are computed at query time, so replacing a data file can make an old ID point to a different record without any error.
- If a data file is missing, `get_trip` raises an exception instead of returning an `error` result.

For data quality issues, see the [data dictionary](docs/data_dictionary.md).

## Tests

With the data files and the three documents in `data/raw/`, run these from the project root:

```bash
python -m tests.test_trip_lookup
python -m tests.test_extraction
python -m tests.test_cleaning
python -m tests.test_chunking
python -m tests.test_embedding
python -m tests.test_retrieval
python -m tests.test_answer
python -m tests.test_compare_models
python -m tests.test_evaluate
python -m tests.test_agent
python -m tests.test_app
```

The expected values for trip lookup apply to the January 2024 files listed above. Those for extraction, cleaning, chunking, embedding and retrieval apply to the exact document versions whose SHA-256 is recorded in `clean.py` and `tests/test_extraction.py`. `tests/test_embedding.py` and `tests/test_retrieval.py` download the model if it is not there yet. `tests/test_compare_models.py` and `tests/test_evaluate.py` read the chunk files, so run `chunk.py` first. `tests/test_answer.py`, `tests/test_compare_models.py`, `tests/test_evaluate.py` and `tests/test_agent.py` need no API key and send nothing. `tests/test_agent.py` reads the January 2024 files. `tests/test_app.py` needs those files and the knowledge base, and also sends nothing; it does not check how the page looks in a browser.
