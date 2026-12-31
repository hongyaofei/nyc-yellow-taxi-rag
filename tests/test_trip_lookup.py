"""Tests for get_trip. Run with: python -m tests.test_trip_lookup

Expected values are written out by hand. They were read from the raw files
without using get_trip's query, and code names come from the data dictionary.
They are valid only for the January 2024 files. Durations were worked out by
hand from the two times. No record in the data lacks a time, so that case uses
a temporary file.
"""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest import mock

import duckdb

import trip_lookup
from trip_lookup import compute_duration, get_trip

CMT = (1, "Creative Mobile Technologies, LLC")
CURB = (2, "Curb Mobility, LLC")

NEGATIVE = "Total amount is negative."
BAD_TIME = "Dropoff time is not after pickup time."
NEGATIVE_DURATION = (
    "Duration not calculated: dropoff time is before pickup time."
)
MISSING_TIME = "Duration not calculated: pickup or dropoff time is missing."
NO_DURATION = (None, None)

FORMAT_ERROR = (
    "Invalid trip ID format. Expected YYYY-MM:row, for example 2024-01:12345."
)


def trip(row, vendor, pickup_time, dropoff_time, duration, pickup, dropoff,
         distance, amount, payment, notes=()):
    """Build the full result expected for one row."""
    return {
        "trip_id": f"2024-01:{row}",
        "vendor_id": vendor[0],
        "vendor": vendor[1],
        "pickup_time": pickup_time,
        "dropoff_time": dropoff_time,
        "pickup_borough": pickup[0],
        "pickup_zone": pickup[1],
        "dropoff_borough": dropoff[0],
        "dropoff_zone": dropoff[1],
        "trip_distance": distance,
        "total_amount": amount,
        "payment_type": payment,
        "duration_seconds": duration[0],
        "duration_formatted": duration[1],
        "notes": list(notes),
    }


FIRST_ROW = trip(
    0, CURB, "2024-01-01 00:57:55", "2024-01-01 01:17:43",
         (1188, "0h 19m 48s"),
    ("Manhattan", "Penn Station/Madison Sq West"),
    ("Manhattan", "East Village"),
    1.72, 22.7, "Cash")

NORMAL = [
    FIRST_ROW,
    trip(6, CURB, "2024-01-01 00:49:44", "2024-01-01 01:15:47",
         (1563, "0h 26m 3s"),
         ("Queens", "LaGuardia Airport"), ("Brooklyn", "Park Slope"),
         10.82, 64.95, "Credit card"),
    trip(7, CMT, "2024-01-01 00:30:40", "2024-01-01 00:58:40",
         (1680, "0h 28m 0s"),
         ("Manhattan", "West Chelsea/Hudson Yards"),
         ("Manhattan", "TriBeCa/Civic Center"),
         3.0, 30.4, "Cash"),
]

LAST_ROW = trip(
    2964623, CMT, "2024-01-31 23:58:25", "2024-02-01 00:13:30",
         (905, "0h 15m 5s"),
    ("Queens", "LaGuardia Airport"), ("Manhattan", "East Harlem South"),
    8.1, 55.88, "Flex Fare trip")

UNUSUAL = [
    # Negative total.
    trip(99, CURB, "2024-01-01 00:18:24", "2024-01-01 00:30:39",
         (735, "0h 12m 15s"),
         ("Manhattan", "West Village"),
         ("Manhattan", "Two Bridges/Seward Park"),
         2.16, -18.5, "Dispute", [NEGATIVE]),
    # Dropoff equals pickup; unknown dropoff zone.
    trip(23, CMT, "2024-01-01 00:14:29", "2024-01-01 00:14:29",
         (0, "0h 0m 0s"),
         ("Manhattan", "Upper East Side North"), ("Unknown", "N/A"),
         0.0, 8.0, "Cash", [BAD_TIME]),
    # Dropoff before pickup.
    trip(87994, CMT, "2024-01-02 10:00:00", "2024-01-02 09:53:56",
         NO_DURATION,
         ("Manhattan", "East Harlem South"), ("Queens", "Forest Hills"),
         7.2, 46.94, "Credit card", [BAD_TIME, NEGATIVE_DURATION]),
    # Both warnings.
    trip(66875, CURB, "2024-01-01 21:49:48", "2024-01-01 21:49:48",
         (0, "0h 0m 0s"),
         ("Queens", "JFK Airport"), ("Unknown", "N/A"),
         0.0, -5.5, "No charge", [NEGATIVE, BAD_TIME]),
    # Flex Fare row, where several source columns are NULL.
    trip(2824462, CURB, "2024-01-01 00:34:19", "2024-01-01 00:51:22",
         (1023, "0h 17m 3s"),
         ("Manhattan", "Lincoln Square West"),
         ("Manhattan", "Lenox Hill West"),
         2.04, 16.72, "Flex Fare trip"),
    # Dropoff outside NYC.
    trip(24, CMT, "2024-01-01 00:42:05", "2024-01-01 01:16:49",
         (2084, "0h 34m 44s"),
         ("Manhattan", "Yorkville West"), ("N/A", "Outside of NYC"),
         23.9, 127.94, "Credit card"),
    # Pickup time far outside the file's month.
    trip(10915, CURB, "2009-01-01 23:58:40", "2009-01-02 00:01:40",
         (180, "0h 3m 0s"),
         ("Manhattan", "Kips Bay"), ("Unknown", "N/A"),
         0.46, 9.4, "Cash"),
    # Longest trip in the file, almost a week.
    trip(2111505, CURB, "2024-01-24 17:03:14", "2024-01-31 06:38:38",
         (567324, "157h 35m 24s"),
         ("Manhattan", "Upper East Side South"), ("Manhattan", "Murray Hill"),
         2.26, 36.8, "Cash"),
]


def at(text):
    return datetime.fromisoformat(text)


# (label, pickup, dropoff, expected result of compute_duration)
DURATION_CASES = [
    ("under a minute", at("2024-01-01 10:00:00"), at("2024-01-01 10:00:59"),
     (59, "0h 0m 59s", None)),
    ("exactly one hour", at("2024-01-01 10:00:00"), at("2024-01-01 11:00:00"),
     (3600, "1h 0m 0s", None)),
    ("hours, minutes, seconds",
     at("2024-01-01 10:00:00"), at("2024-01-01 12:03:04"),
     (7384, "2h 3m 4s", None)),
    ("across midnight", at("2024-01-01 23:50:00"), at("2024-01-02 00:10:30"),
     (1230, "0h 20m 30s", None)),
    ("over a day", at("2024-01-01 00:00:00"), at("2024-01-02 01:00:00"),
     (90000, "25h 0m 0s", None)),
    ("zero", at("2024-01-01 10:00:00"), at("2024-01-01 10:00:00"),
     (0, "0h 0m 0s", None)),
    ("negative", at("2024-01-01 10:00:00"), at("2024-01-01 09:59:59"),
     (None, None, NEGATIVE_DURATION)),
    ("no pickup", None, at("2024-01-01 10:00:00"), (None, None, MISSING_TIME)),
    ("no dropoff", at("2024-01-01 10:00:00"), None, (None, None, MISSING_TIME)),
    ("no times", None, None, (None, None, MISSING_TIME)),
]

# (pickup, dropoff) of the rows of the temporary file. None is a missing time.
MISSING_ROWS = [
    (None, "2024-01-01 10:00:00"),
    ("2024-01-01 10:00:00", None),
    (None, None),
]


def missing_time_results():
    """Return get_trip's results for records that lack a time."""
    values = ", ".join(["(?, ?::TIMESTAMP, ?::TIMESTAMP)"] * len(MISSING_ROWS))
    parameters = []
    for number, (pickup, dropoff) in enumerate(MISSING_ROWS):
        parameters += [number, pickup, dropoff]

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trips.parquet"
        with duckdb.connect() as connection:
            connection.execute(f"""
                CREATE TABLE trips AS
                SELECT 2 AS VendorID, pickup AS tpep_pickup_datetime,
                    dropoff AS tpep_dropoff_datetime, 1 AS PULocationID,
                    1 AS DOLocationID, 1.0 AS trip_distance,
                    10.0 AS total_amount, 1 AS payment_type
                FROM (VALUES {values}) AS v(number, pickup, dropoff)
                ORDER BY number
            """, parameters)
            connection.execute("COPY trips TO ? (FORMAT parquet)", [str(path)])

        with mock.patch.dict(trip_lookup.TRIP_FILES, {"2024-01": path}):
            return [get_trip(f"2024-01:{n}") for n in range(len(MISSING_ROWS))]


def out_of_range(row):
    return f"Row {row} is out of range. 2024-01 has rows 0 to 2964623."


def no_month(month):
    return f"No data for month {month}. Available months: 2024-01."


def build_cases():
    """Return (group, input, expected result) for every test case."""
    cases = [("normal", e["trip_id"], e) for e in NORMAL]

    cases += [
        ("boundary", "2024-01:2964623", LAST_ROW),
        ("boundary", "2024-01:2964624", {"error": out_of_range(2964624)}),
        ("boundary", "2024-01:9999999999",
         {"error": out_of_range(9999999999)}),
        ("boundary", "2024-01:99999999999", {"error": FORMAT_ERROR}),
        ("boundary", "2024-01:000", {**FIRST_ROW, "trip_id": "2024-01:000"}),
    ]

    bad_inputs = [
        "", "abc", "2024-1:5", "2024-01:-1", "2024-01:1.5",
        " 2024-01:5", "2024-01:5 ", "2024-01:5\n", "2024-01:1 OR 1=1",
        5, None,
    ]
    cases += [("invalid", i, {"error": FORMAT_ERROR}) for i in bad_inputs]
    cases += [
        ("invalid", "2023-12:5", {"error": no_month("2023-12")}),
        ("invalid", "2024-13:5", {"error": no_month("2024-13")}),
    ]

    cases += [("unusual data", e["trip_id"], e) for e in UNUSUAL]
    return cases


def main():
    cases = build_cases()
    failures = 0
    for group, trip_id, expected in cases:
        try:
            actual = get_trip(trip_id)
            assert actual == expected, f"expected {expected}\n  got      {actual}"
        except Exception as error:
            failures += 1
            print(f"FAIL [{group}] {trip_id!r}\n  {error}")

    for label, pickup, dropoff, expected in DURATION_CASES:
        actual = compute_duration(pickup, dropoff)
        if actual != expected:
            failures += 1
            print(f"FAIL [duration] {label}\n  expected {expected}\n"
                  f"  got      {actual}")

    for (pickup, dropoff), result in zip(MISSING_ROWS, missing_time_results()):
        fields = ["pickup_time", "dropoff_time", "duration_seconds",
                  "duration_formatted", "notes"]
        expected = [pickup, dropoff, None, None, [MISSING_TIME]]
        actual = [result.get(field) for field in fields]
        if actual != expected:
            failures += 1
            print(f"FAIL [missing time] {pickup!r}, {dropoff!r}\n"
                  f"  expected {expected}\n  got      {actual}")

    total = len(cases) + len(DURATION_CASES) + len(MISSING_ROWS)
    print(f"{total - failures} of {total} cases passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
