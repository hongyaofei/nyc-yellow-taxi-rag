"""Tests for get_trip. Run with: python test_trip_lookup.py

Expected values are written out by hand. They were read from the raw files
without using get_trip's query, and code names come from the data dictionary.
They are valid only for the January 2024 files.
"""

from trip_lookup import get_trip

CMT = (1, "Creative Mobile Technologies, LLC")
CURB = (2, "Curb Mobility, LLC")

NEGATIVE = "Total amount is negative."
BAD_TIME = "Dropoff time is not after pickup time."

FORMAT_ERROR = (
    "Invalid trip ID format. Expected YYYY-MM:row, for example 2024-01:12345."
)


def trip(row, vendor, pickup_time, dropoff_time, pickup, dropoff,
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
        "notes": list(notes),
    }


FIRST_ROW = trip(
    0, CURB, "2024-01-01 00:57:55", "2024-01-01 01:17:43",
    ("Manhattan", "Penn Station/Madison Sq West"),
    ("Manhattan", "East Village"),
    1.72, 22.7, "Cash")

NORMAL = [
    FIRST_ROW,
    trip(6, CURB, "2024-01-01 00:49:44", "2024-01-01 01:15:47",
         ("Queens", "LaGuardia Airport"), ("Brooklyn", "Park Slope"),
         10.82, 64.95, "Credit card"),
    trip(7, CMT, "2024-01-01 00:30:40", "2024-01-01 00:58:40",
         ("Manhattan", "West Chelsea/Hudson Yards"),
         ("Manhattan", "TriBeCa/Civic Center"),
         3.0, 30.4, "Cash"),
]

LAST_ROW = trip(
    2964623, CMT, "2024-01-31 23:58:25", "2024-02-01 00:13:30",
    ("Queens", "LaGuardia Airport"), ("Manhattan", "East Harlem South"),
    8.1, 55.88, "Flex Fare trip")

UNUSUAL = [
    # Negative total.
    trip(99, CURB, "2024-01-01 00:18:24", "2024-01-01 00:30:39",
         ("Manhattan", "West Village"),
         ("Manhattan", "Two Bridges/Seward Park"),
         2.16, -18.5, "Dispute", [NEGATIVE]),
    # Dropoff equals pickup; unknown dropoff zone.
    trip(23, CMT, "2024-01-01 00:14:29", "2024-01-01 00:14:29",
         ("Manhattan", "Upper East Side North"), ("Unknown", "N/A"),
         0.0, 8.0, "Cash", [BAD_TIME]),
    # Dropoff before pickup.
    trip(87994, CMT, "2024-01-02 10:00:00", "2024-01-02 09:53:56",
         ("Manhattan", "East Harlem South"), ("Queens", "Forest Hills"),
         7.2, 46.94, "Credit card", [BAD_TIME]),
    # Both warnings.
    trip(66875, CURB, "2024-01-01 21:49:48", "2024-01-01 21:49:48",
         ("Queens", "JFK Airport"), ("Unknown", "N/A"),
         0.0, -5.5, "No charge", [NEGATIVE, BAD_TIME]),
    # Flex Fare row, where several source columns are NULL.
    trip(2824462, CURB, "2024-01-01 00:34:19", "2024-01-01 00:51:22",
         ("Manhattan", "Lincoln Square West"),
         ("Manhattan", "Lenox Hill West"),
         2.04, 16.72, "Flex Fare trip"),
    # Dropoff outside NYC.
    trip(24, CMT, "2024-01-01 00:42:05", "2024-01-01 01:16:49",
         ("Manhattan", "Yorkville West"), ("N/A", "Outside of NYC"),
         23.9, 127.94, "Credit card"),
    # Pickup time far outside the file's month.
    trip(10915, CURB, "2009-01-01 23:58:40", "2009-01-02 00:01:40",
         ("Manhattan", "Kips Bay"), ("Unknown", "N/A"),
         0.46, 9.4, "Cash"),
]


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

    print(f"{len(cases) - failures} of {len(cases)} cases passed.")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
