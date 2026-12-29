# NYC Yellow Taxi RAG

## Goal

A RAG project built on NYC yellow taxi trip data. The current plan:

1. Understand the data.
2. Write a data dictionary.
3. Build a query tool in Python that an LLM can later call. (First tool done: single-trip lookup.)
4. Answer questions about the TLC documents with cited sources. (Done so far: PDF text extraction, cleaning and chunking.)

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

Trip lookup queries the files in `data/raw/` directly with DuckDB. No database server is needed. PDF text is extracted with pdfplumber.

## Trip Lookup

`get_trip` in `trip_lookup.py` returns the details of one trip record. It is the first tool intended for an LLM to call.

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
    "notes": [],
}
```

A trip ID has the form `YYYY-MM:row`: the month of the data file and the 0-based position of the record in that file.

`notes` warns about a negative total or a dropoff time that is not after the pickup time. The values are returned as recorded.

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

What was checked by hand and what is not extracted is recorded in the [extraction and cleaning review](docs/extraction_review.md).

## Text Cleaning

`clean.py` turns the extracted JSON into headings, paragraphs and tables:

```bash
python clean.py
```

It writes one JSON file per document to `data/processed/cleaned/`, which is not committed. Each block keeps its page numbers, each document keeps its stated date, and all removed text is listed in the output. The rules are written for these three document versions; a changed file stops the run.

The rules and what they leave out are described in the [extraction and cleaning review](docs/extraction_review.md#cleaning).

## Chunking

`chunk.py` cuts the cleaned documents into chunks for retrieval:

```bash
python chunk.py
```

It writes one JSON file per document to `data/processed/chunks/`, which is not committed: 38 chunks in total. The data dictionary gives one chunk for each field, the other two documents one for each section, and the User Guide's table of company bases one for each of its two pages. Every chunk keeps its source file, page numbers and document date, so an answer can cite them. If a document cannot be chunked, no file is written and any earlier output stays as it was. If writing itself fails, the output is incomplete and the script says not to use it.

The rules and limitations are described in the [extraction and cleaning review](docs/extraction_review.md#chunking).

## Known Limitations

- Only January 2024 is available.
- A trip can be looked up only by ID. There is no search by time, location or amount yet.
- IDs are computed at query time, so replacing a data file can make an old ID point to a different record without any error.
- If a data file is missing, `get_trip` raises an exception instead of returning an `error` result.

For data quality issues, see the [data dictionary](docs/data_dictionary.md).

## Tests

With the data files and the three documents in `data/raw/`, run:

```bash
python test_trip_lookup.py
python test_extraction.py
python test_cleaning.py
python test_chunking.py
```

The expected values for trip lookup apply to the January 2024 files listed above. Those for extraction, cleaning and chunking apply to the exact document versions whose SHA-256 is recorded in `clean.py` and `test_extraction.py`.
