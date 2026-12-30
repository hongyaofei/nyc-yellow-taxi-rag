"""Look up a single NYC yellow taxi trip record by its ID."""

import re
from pathlib import Path

import duckdb

DATA_DIR = Path(__file__).parent / "data" / "raw"

# Allowlist of available months. File paths come only from here.
TRIP_FILES = {
    "2024-01": DATA_DIR / "yellow_tripdata_2024-01.parquet",
}

ZONES_FILE = DATA_DIR / "taxi_zone_lookup.csv"

# Month and row number, for example "2024-01:12345".
TRIP_ID_PATTERN = re.compile(r"([0-9]{4}-[0-9]{2}):([0-9]{1,10})")

# Codes from the data dictionary.
VENDORS = {
    1: "Creative Mobile Technologies, LLC",
    2: "Curb Mobility, LLC",
    6: "Myle Technologies Inc",
    7: "Helix",
}

PAYMENT_TYPES = {
    0: "Flex Fare trip",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}

TRIP_QUERY = """
    SELECT
        t.VendorID,
        t.tpep_pickup_datetime, t.tpep_dropoff_datetime,
        pu.Borough AS pickup_borough, pu.Zone AS pickup_zone,
        dz.Borough AS dropoff_borough, dz.Zone AS dropoff_zone,
        t.trip_distance, t.total_amount, t.payment_type
    FROM read_parquet(?, file_row_number = true) AS t
    LEFT JOIN read_csv(?) AS pu ON t.PULocationID = pu.LocationID
    LEFT JOIN read_csv(?) AS dz ON t.DOLocationID = dz.LocationID
    WHERE t.file_row_number = ?
"""


def get_trip(trip_id: str) -> dict:
    """Return the details of one trip record.

    Args:
        trip_id: ID in the form "YYYY-MM:row", for example "2024-01:12345".
            YYYY-MM is the month of the data file and row is the 0-based
            position of the record in that file.

    Returns:
        On success, a dict with these keys:
            trip_id, vendor_id, vendor, pickup_time, dropoff_time,
            pickup_borough, pickup_zone, dropoff_borough, dropoff_zone,
            trip_distance (miles), total_amount (assumed USD), payment_type,
            notes (list of warnings, empty if there are none).
        On failure, a dict with a single "error" key describing the problem.
    """
    match = None
    if isinstance(trip_id, str):
        match = TRIP_ID_PATTERN.fullmatch(trip_id)
    if match is None:
        return {
            "error": "Invalid trip ID format. "
            "Expected YYYY-MM:row, for example 2024-01:12345."
        }

    month, row_text = match.groups()
    if month not in TRIP_FILES:
        available = ", ".join(TRIP_FILES)
        return {"error": f"No data for month {month}. Available months: {available}."}

    path = str(TRIP_FILES[month])
    zones_path = str(ZONES_FILE)
    row = int(row_text)

    with duckdb.connect() as connection:
        cursor = connection.execute(TRIP_QUERY, [path, zones_path, zones_path, row])
        columns = [column[0] for column in cursor.description]
        record = cursor.fetchone()

        if record is None:
            count_query = "SELECT count(*) FROM read_parquet(?)"
            # A count query always returns exactly one row.
            [(total,)] = connection.execute(count_query, [path]).fetchall()
            return {
                "error": f"Row {row} is out of range. "
                f"{month} has rows 0 to {total - 1}."
            }

    trip = dict(zip(columns, record))
    pickup = trip["tpep_pickup_datetime"]
    dropoff = trip["tpep_dropoff_datetime"]
    code = trip["payment_type"]
    vendor_id = trip["VendorID"]

    notes = []
    if trip["total_amount"] < 0:
        notes.append("Total amount is negative.")
    if dropoff <= pickup:
        notes.append("Dropoff time is not after pickup time.")

    return {
        "trip_id": trip_id,
        "vendor_id": vendor_id,
        "vendor": VENDORS.get(vendor_id, f"Unrecognized code {vendor_id}"),
        "pickup_time": str(pickup),
        "dropoff_time": str(dropoff),
        "pickup_borough": trip["pickup_borough"],
        "pickup_zone": trip["pickup_zone"],
        "dropoff_borough": trip["dropoff_borough"],
        "dropoff_zone": trip["dropoff_zone"],
        "trip_distance": trip["trip_distance"],
        "total_amount": trip["total_amount"],
        "payment_type": PAYMENT_TYPES.get(code, f"Unrecognized code {code}"),
        "notes": notes,
    }
