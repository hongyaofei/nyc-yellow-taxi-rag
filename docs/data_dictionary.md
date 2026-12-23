# Data Dictionary: NYC Yellow Taxi Trip Records

This dictionary is written for people and for LLMs that write queries against the data.

Contents:

1. [Data Overview](#1-data-overview)
2. [Table Relationships](#2-table-relationships)
3. [Field Descriptions](#3-field-descriptions)
4. [Data Quality Issues](#4-data-quality-issues)
5. [References](#5-references)

## 1. Data Overview

This dataset is the January 2024 file of yellow taxi trip records, published by the NYC Taxi and Limousine Commission (TLC). It also contains 18 records with a pickup time outside January 2024.

| Table | File | Rows | Columns | Purpose |
|---|---|---|---|---|
| Trip records | `data/raw/yellow_tripdata_2024-01.parquet` | 2,964,624 | 19 | Times, locations, distance, payment and charges of each record |
| Taxi zone lookup | `data/raw/taxi_zone_lookup.csv` | 265 | 4 | Borough and zone names for location IDs |

Each row of the trip table is one trip record. A record does not necessarily correspond to one real trip.

### How to read this document

- **Definition (official)**: taken from the TLC data dictionary for yellow taxi trip records, dated November 5, 2026.
- **Definition (project)**: written for this project where the official document gives no description.
- **Observed**: measured in the January 2024 file, using all rows with no filtering. It may not hold for other months.
- **Query notes**: suggestions for using a column. They are not data cleaning rules.
- **Unknown**: questions that neither the official document nor the data answers.

This project does not currently exclude or modify any rows.

## 2. Table Relationships

The trip table refers to the zone lookup table twice:

| Trip column | Lookup column | Meaning |
|---|---|---|
| `PULocationID` | `LocationID` | Pickup zone |
| `DOLocationID` | `LocationID` | Dropoff zone |

To get both pickup and dropoff names, join the lookup table twice. Run this example from the project root directory:

```sql
SELECT t.*, pu.Zone AS pickup_zone, dz.Zone AS dropoff_zone
FROM 'data/raw/yellow_tripdata_2024-01.parquet' AS t
LEFT JOIN 'data/raw/taxi_zone_lookup.csv' AS pu ON t.PULocationID = pu.LocationID
LEFT JOIN 'data/raw/taxi_zone_lookup.csv' AS dz ON t.DOLocationID = dz.LocationID
LIMIT 5;
```

Zone names are not unique: there are 265 IDs but 262 distinct names. `Corona` covers IDs 56 and 57, and `Governor's Island/Ellis Island/Liberty Island` covers IDs 103, 104 and 105. Group by `LocationID` unless combining same-named zones is intended.

## 3. Field Descriptions

### 3.1 Trip records

| Column | Type | Definition (official) |
|---|---|---|
| `VendorID` | INTEGER | Code of the TPEP provider that provided the record |
| `tpep_pickup_datetime` | TIMESTAMP | Date and time when the meter was engaged |
| `tpep_dropoff_datetime` | TIMESTAMP | Date and time when the meter was disengaged |
| `passenger_count` | BIGINT | Number of passengers in the vehicle |
| `trip_distance` | DOUBLE | Elapsed trip distance in miles reported by the taximeter |
| `RatecodeID` | BIGINT | Final rate code in effect at the end of the trip |
| `store_and_fwd_flag` | VARCHAR | Whether the record was held in vehicle memory before being sent to the vendor |
| `PULocationID` | INTEGER | TLC Taxi Zone in which the taximeter was engaged |
| `DOLocationID` | INTEGER | TLC Taxi Zone in which the taximeter was disengaged |
| `payment_type` | BIGINT | How the passenger paid for the trip |
| `fare_amount` | DOUBLE | Time-and-distance fare calculated by the meter |
| `extra` | DOUBLE | Miscellaneous extras and surcharges |
| `mta_tax` | DOUBLE | Tax triggered automatically by the metered rate in use |
| `tip_amount` | DOUBLE | Tip; filled automatically for credit card tips, cash tips not included |
| `tolls_amount` | DOUBLE | Total amount of all tolls paid in the trip |
| `improvement_surcharge` | DOUBLE | Surcharge assessed at the flag drop, levied since 2015 |
| `total_amount` | DOUBLE | Total amount charged to passengers; does not include cash tips |
| `congestion_surcharge` | DOUBLE | Total amount collected in the trip for the NYS congestion surcharge |
| `Airport_fee` | DOUBLE | Fee for pickups at LaGuardia and John F. Kennedy airports only |

The official document states miles for `trip_distance`. It states no currency for money columns; US dollars are assumed. It states no time zone for the two time columns.

### 3.2 Code values

**`VendorID`**

| Code | Meaning |
|---|---|
| 1 | Creative Mobile Technologies, LLC |
| 2 | Curb Mobility, LLC |
| 6 | Myle Technologies Inc |
| 7 | Helix |

**`RatecodeID`**

| Code | Meaning |
|---|---|
| 1 | Standard rate |
| 2 | JFK |
| 3 | Newark |
| 4 | Nassau or Westchester |
| 5 | Negotiated fare |
| 6 | Group ride |
| 99 | Null/unknown |
| `NULL` | Not recorded |

**`store_and_fwd_flag`**

| Value | Meaning |
|---|---|
| `Y` | Store and forward trip |
| `N` | Not a store and forward trip |
| `NULL` | Not recorded |

**`payment_type`**

| Code | Meaning |
|---|---|
| 0 | Flex Fare trip |
| 1 | Credit card |
| 2 | Cash |
| 3 | No charge |
| 4 | Dispute |
| 5 | Unknown |
| 6 | Voided trip |

In the January 2024 file, `VendorID` 7 and `payment_type` 5 and 6 do not appear.

### 3.3 Notes on key columns

#### `tpep_pickup_datetime`, `tpep_dropoff_datetime`

- **Observed:** 870 rows have a dropoff time at or before the pickup time, 56 of them before it.
- **Query notes:** For a question about January 2024, filter on the date range instead of relying on the file name. Check for zero or negative durations when computing duration or speed.

#### `passenger_count`

- **Observed:** 31,465 rows are `0`. The maximum is 9. For `NULL` values, see [Data Quality Issues](#4-data-quality-issues).
- **Query notes:** `AVG` skips `NULL` but includes `0`.
- **Unknown:** What a count of `0` means.

#### `trip_distance`

- **Observed:** The median is 1.68 miles. 60,371 rows are `0`. 59 rows exceed 100 miles, and the maximum is 312,722.3.
- **Query notes:** Extreme values strongly affect averages. Consider the median, or state how large values were handled.

#### `RatecodeID`

- **Query notes:** Unknown values appear as both `99` and `NULL`. Include both when counting unknown rate codes.

#### `PULocationID`, `DOLocationID`

- **Observed:** IDs `264` (unknown) and `265` (outside NYC) are used in 12,018 pickup rows and 28,083 dropoff rows.

#### `fare_amount`

- **Observed:** The range is -899 to 5,000, and 893 rows are `0`. For negative values, see [Data Quality Issues](#4-data-quality-issues).
- **Query notes:** Sums and averages include negative rows unless they are filtered out. State which choice was made.
- **Unknown:** What negative rows represent.

#### `tip_amount`

- **Observed:** There are no `NULL` values. 439,063 of 439,191 cash rows (`payment_type = 2`) are `0`.
- **Data limitations by payment type:**

| `payment_type` | Limitation |
|---|---|
| 1 (Credit card) | The official document says credit card tips are filled in automatically |
| 2 (Cash) | Cash tips are not included |
| 0 (Flex Fare) | Whether tips are recorded completely is unknown |
| 3 (No charge), 4 (Dispute) | The official document does not describe how tips are recorded |

- **Query notes:** A `0` does not show that no tip was paid. A tip statistic depends on which payment types are included, so state them with the result.

#### `total_amount`

- **Observed:** The columns that add up to it differ by vendor. See [Data Quality Issues](#4-data-quality-issues).
- **Query notes:** Use the column as recorded. Do not rebuild it by adding the same component columns for every vendor.

#### `Airport_fee`

- **Observed:** The values are `0`, `1.75`, `-1.75` and `NULL`. The official document spells the name `airport_fee`.

### 3.4 Taxi zone lookup

| Column | Type | Definition (project) |
|---|---|---|
| `LocationID` | BIGINT | Zone ID referred to by `PULocationID` and `DOLocationID` |
| `Borough` | VARCHAR | Borough of the zone |
| `Zone` | VARCHAR | Zone name |
| `service_zone` | VARCHAR | Service area category of the zone |

## 4. Data Quality Issues

These are observations in the January 2024 file. Not every item is necessarily an error. Other observations about single columns are in [section 3.3](#33-notes-on-key-columns).

### 4.1 Missing values linked to Flex Fare

`passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge` and `Airport_fee` are `NULL` in the same 140,162 rows. These are exactly the rows with `payment_type = 0`. No other column has `NULL` values.

### 4.2 Negative amounts

All nine money columns contain negative values, not only `fare_amount`.

- All 37,448 rows with a negative `fare_amount` have `VendorID = 2`.
- 30,552 of them have a matching row with a positive `total_amount` of the same size, and the same vendor, pickup time, dropoff time, pickup zone and dropoff zone. The other 6,896 have no match.
- A matched pair may be a charge and its reversal. This is not confirmed.

### 4.3 `total_amount` differs by vendor

For rows with `payment_type` other than `0`, compared to the cent, let `base = fare_amount + extra + mta_tax + tip_amount + tolls_amount + improvement_surcharge`.

| `VendorID` | Formula | Matching rows |
|---|---|---|
| 1 | `total_amount = base` | 681,276 of 681,277 |
| 2 | `total_amount = base + congestion_surcharge + Airport_fee` | 2,138,750 of 2,143,185 |

`VendorID = 1` may include the two fees inside `extra`. This is an inference that the official document does not confirm.

### 4.4 Pickup times outside January 2024

| Pickup time | Rows |
|---|---|
| December 31, 2023, within 30 minutes before January | 10 |
| February 1, 2024, within 2 minutes after January | 3 |
| 2002 and 2009 | 5 |

### 4.5 Differences from the official document

The official document is newer than the data. It lists `cbd_congestion_fee` and `request_source`, and neither column exists in the January 2024 file.

## 5. References

| Source | Link |
|---|---|
| TLC Trip Record Data page, including the official data dictionary | <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page> |
| Trip records, January 2024 | <https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet> |
| Taxi zone lookup | <https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv> |