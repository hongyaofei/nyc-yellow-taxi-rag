# NYC Yellow Taxi RAG

Ask questions about NYC yellow taxi data in plain English, on a local web page or from Python:

- **Look up a trip** in the January 2024 trip records.
- **Ask about the data** and get an answer from three TLC documents, with the file, page and date of each passage it relies on. If the documents do not answer the question, it says so.

| You ask | You get |
|---|---|
| Show me the fifth trip in January 2024. | Trip `2024-01:4`: SoHo to Lower East Side, 0.8 miles, 0h 6m 6s, credit card, with the raw record to check against. |
| What do VendorID codes 6 and 7 stand for? | 6 is Myle Technologies Inc and 7 is Helix, citing page 1 of the data dictionary. |
| What is the base fare per mile for a yellow taxi? | Not enough evidence in the documents. |

## How It Works

```mermaid
flowchart LR
    Q[Question] --> A{Claude picks<br>one tool}
    A -->|trip ID or position| T[DuckDB query on<br>the Parquet file]
    A -->|data question| R[Semantic and keyword<br>search in SQLite]
    A -->|anything else| F[Fixed reply]
    R --> G[Claude answers<br>with citations]
```

- The trip record, row numbers and durations come from Python. The model words the result, and the page shows the raw record next to it.
- The documents are extracted with pdfplumber, cleaned, cut into 38 chunks by field or section, and embedded locally with FastEmbed (`BAAI/bge-small-en-v1.5`).
- The answering and tool choice use `claude-opus-5-6` through the Anthropic API.

## Quick Start

You need Python 3.13 and an Anthropic API key. Each question costs money, usually two model calls. Your question and the retrieved passages are sent to Anthropic.

**1. Install**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Download the data** into `data/raw/`, saving each under the name in the first column.

| File | Content | Source |
|---|---|---|
| `yellow_tripdata_2024-01.parquet` | Trip records, January 2024 | [Direct download](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet) |
| `taxi_zone_lookup.csv` | Location ID to borough and zone | [Direct download](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv) |
| `data_dictionary_trip_records_yellow.pdf` | Data dictionary, dated November 5, 2026 | [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| `TLC_Trip_Record_User_Guide.pdf` | User Guide, dated September 23, 2019 | [Direct download](https://www.nyc.gov/assets/tlc/downloads/pdf/trip_record_user_guide.pdf) |
| `TLC_Working_With_PARQUET.pdf` | Note on opening Parquet files, undated | [Direct download](https://www.nyc.gov/assets/tlc/downloads/pdf/working_parquet_format.pdf) |

The cleaning rules are written for these versions of the three PDFs. A changed file stops the build.

**3. Build the knowledge base** (the first run downloads the embedding model, about 64 MB)

```bash
python extract.py && python clean.py && python chunk.py && python embed.py
```

**4. Start the web page**

```bash
ANTHROPIC_API_KEY=your-key streamlit run app.py
```

Open <http://localhost:8501>. On macOS the key can be [kept in the Keychain](docs/reference.md#api-key) so that it does not end up in your shell history.

## Evaluation

Ten fixed questions, with expected results written from the PDFs before any run, scored on retrieval, accuracy, citations and abstention.

| Run | Questions passed |
|---|---|
| First | 8 of 10 |
| After two fixes (keyword search, stricter refusals) | 10 of 10 |

The fixes were chosen after seeing the two failures, so the second run shows that those failures are fixed, not how the pipeline does on new questions. See the [full evaluation](docs/evaluation.md) and the [end-to-end check](docs/acceptance.md) of the web page.

## Limitations

- Only January 2024 trip records are supported.
- A trip can be found only by ID or by its position in the file. There is no search by time, location or amount, and no totals or averages.
- Each question stands on its own. There is no conversation history.
- The model's choice of tool, its wording of a trip and its judgement of the passages can be wrong. A citation shows which passage was used, not that the passage supports the statement.
- Retrieval can miss one side of a conflict between documents, so an answer can repeat an outdated statement.
- A trip ID is a position in the data file, so replacing the file can make an old ID point to a different record without any error.
- If a data file is missing, `get_trip` raises an exception instead of returning an `error` result.

For data quality issues, see the [data dictionary](docs/data_dictionary.md).

## Documentation

| Document | Content |
|---|---|
| [Reference](docs/reference.md) | Each module: how to call it, result fields, statuses, logging |
| [Data dictionary](docs/data_dictionary.md) | Fields and data quality issues |
| [Document processing](docs/extraction_review.md) | Extraction, cleaning, chunking, embedding, retrieval and generation rules |
| [Evaluation](docs/evaluation.md) | Questions, scoring and results |
| [Acceptance](docs/acceptance.md) | End-to-end check of the web page |

## Tests

With the five data files in `data/raw/` and the knowledge base built:

```bash
for t in tests/test_*.py; do python -m "tests.$(basename "$t" .py)" || break; done
```

The tests need no API key and send nothing to Anthropic.
