# NYC Yellow Taxi RAG

## Goal

A RAG project built on NYC yellow taxi trip data. The current plan:

1. Understand the data.
2. Write a data dictionary.
3. Build a query tool in Python that an LLM can later call.

## Data Scope

January 2024 yellow taxi trip records. More data may be added later.

## Data Sources

All files come from the NYC Taxi and Limousine Commission (TLC). They are not committed to this repository. Download them into `data/raw/` and keep the original file names.

| File | Content | Source |
|---|---|---|
| `yellow_tripdata_2024-01.parquet` | Trip records, January 2024 | [Direct download](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet) |
| `taxi_zone_lookup.csv` | Location ID to borough and zone | [Direct download](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv) |
| `data_dictionary_trip_records_yellow.pdf` | Official data dictionary, dated November 5, 2026 | [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |

## Setup

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The project queries the files in `data/raw/` directly with DuckDB. No database server is needed.
