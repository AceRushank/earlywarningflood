"""Fetch observed hourly stage series from the public NWDP CKAN catalog."""

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests

from evaluate_m08_vs_m07 import ROOT, STATIONS, parse_time

API = "https://nwdp.nwic.gov.in/api/3/action/"
PACKAGE = "river-water-level-telemetry-hourly-maharashtra-surface-water-department"
QUERY = "Maharashtra Surface Water Department River Water Level"
TARGETS = {
    "Ankali Bridge": ("Ankali", "Ankali Bridge"),
    "Shigaon": ("Shigaon",),
    "Shivade": ("Shivade",),
    "Suki Dam": ("Suki", "Suki Dam", "Suki_1"),
    "Gosekhurd Dam": (
        "Gosekhurd", "Gosekhurd Dam", "Gosikhurd", "Gosikhurd Dam", "Gosekhurd_1",
    ),
    "Pauni Bridge": ("Pauni", "Pauni Bridge"),
}
STAGE_FIELD = "River Water Level Telemetry Hourly (meter)"
TIME_FIELD = "Data Acquisition Time"
OUTPUT_FIELDS = ("timestamp", "stage_m", "station", "basin")


def normalize(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


ALIASES = {normalize(alias): name for name, aliases in TARGETS.items() for alias in aliases}


def ckan(session, action, **params):
    response = session.get(API + action, params=params, timeout=(15, 60))
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise ValueError(f"CKAN {action} failed: {payload.get('error')}")
    return payload["result"]


def resources(session):
    try:
        matches = ckan(session, "package_search", q=QUERY, rows=25)["results"]
    except (requests.RequestException, ValueError) as exc:
        print(f"Catalog search failed; trying the known package identifier: {exc}", file=sys.stderr)
        matches = []
    package_id = next((p["id"] for p in matches if p["name"] == PACKAGE), PACKAGE)
    package = ckan(session, "package_show", id=package_id)
    for resource in package["resources"]:
        filename = urlsplit(resource.get("url", "")).path.rsplit("/", 1)[-1]
        # NWDP puts the Wainganga tributary in the Godavari or unclassified files.
        if re.search(r"_(006|007|010|999)_\d{4}_\d{4}\.csv$", filename, re.I):
            yield resource


def csv_rows(session, url):
    address = urlsplit(url)
    if address.scheme != "https" or address.hostname != "nwdp.nwic.gov.in":
        raise ValueError(f"Unexpected NWDP download URL: {url}")
    with session.get(url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        response.encoding = "utf-8-sig"
        reader = csv.DictReader(response.iter_lines(decode_unicode=True))
        reader.fieldnames = [field.strip() for field in (reader.fieldnames or [])]
        required = {"Station", TIME_FIELD, STAGE_FIELD}
        if not required.issubset(reader.fieldnames):
            raise ValueError("NWDP response does not have the expected hourly CSV headers")
        yield from reader


def datastore_rows(session, resource_id):
    offset = 0
    while True:
        result = ckan(
            session, "datastore_search", resource_id=resource_id,
            filters=json.dumps({"Station": sorted({a for aliases in TARGETS.values() for a in aliases})}),
            fields=",".join(("Station", "Agency", TIME_FIELD, STAGE_FIELD)), sort="_id asc",
            offset=offset, limit=10000, include_total=False,
        )
        records = result["records"]
        if not records:
            break
        yield from records
        offset += len(records)
        if result.get("total") is not None and result.get("total_was_estimated") is False and offset >= result["total"]:
            break


def collect(rows):
    observed = defaultdict(set)
    for row in rows:
        name = ALIASES.get(normalize(row.get("Station", "")))
        if name is None:
            continue
        agency = normalize(row.get("Agency") or "")
        if agency and agency != "maharashtra sw":
            continue
        timestamp = parse_time(str(row.get(TIME_FIELD) or "").strip())
        try:
            stage = Decimal(str(row.get(STAGE_FIELD)).strip())
        except InvalidOperation:
            continue
        # Some hourly resources also contain quarter-hour samples. Keep
        # observations at the clock hour without rounding or averaging.
        if (
            timestamp is not None and timestamp == timestamp.replace(minute=0, second=0, microsecond=0)
            and stage.is_finite()
        ):
            observed[name].add((timestamp, stage))
    return observed


def save_station(directory: Path, name: str, observations: set[tuple[datetime, Decimal]]):
    destination = directory / ("_".join(normalize(name).split()) + ".csv")
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=directory, delete=False,
    ) as stream:
        pending = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(OUTPUT_FIELDS)
            writer.writerows(
                (timestamp.isoformat(sep=" "), format(stage, "f"), name, STATIONS[name][0])
                for timestamp, stage in sorted(observations)
            )
            stream.close()
            pending.replace(destination)
        finally:
            stream.close()
            pending.unlink(missing_ok=True)
    return destination


def fetch_resource(resource):
    label = resource["name"].strip()
    with requests.Session() as session:
        readers = (
            ("datastore", lambda: datastore_rows(session, resource["id"])),
            ("CSV", lambda: csv_rows(session, resource["url"])),
        )
        # Filter large datasets on the server; small files are cheaper to scan.
        if not resource.get("datastore_active") or (resource.get("size") or 0) < 1_000_000:
            readers = readers[::-1]
        for method, read in readers:
            try:
                return label, collect(read())
            except (requests.RequestException, csv.Error, ValueError) as exc:
                print(f"{label}: {method} unavailable ({exc})", file=sys.stderr, flush=True)
    return label, None


def main():
    archive = defaultdict(set)
    unavailable = []
    try:
        with requests.Session() as session:
            selected = list(resources(session))
    except (requests.RequestException, ValueError) as exc:
        print(f"Could not read the NWDP catalog: {exc}", file=sys.stderr)
        return 1
    if not selected:
        raise RuntimeError("No relevant hourly Maharashtra telemetry resources found")
    with ThreadPoolExecutor(max_workers=4) as executor:
        for label, rows in executor.map(fetch_resource, selected):
            if rows is None:
                unavailable.append(label)
                continue
            for station, records in rows.items():
                archive[station].update(records)
            print(f"{label}: " + (", ".join(f"{s} {len(v):,}" for s, v in sorted(rows.items()))
                                  or "no matching observations"), flush=True)

    directory = ROOT / "data/telemetry"
    directory.mkdir(parents=True, exist_ok=True)
    if unavailable:
        print("Download incomplete; existing station CSVs were preserved.", file=sys.stderr)
        return 1
    for name in TARGETS:
        observations = archive[name]
        if observations:
            path = save_station(directory, name, observations)
            print(f"{path.relative_to(ROOT)}: {len(observations):,} observations "
                  f"({min(observations)[0]} to {max(observations)[0]} IST)")
        else:
            print(f"{name}: no matching observations returned", file=sys.stderr)
    return 1 if any(not archive[name] for name in TARGETS) else 0


if __name__ == "__main__":
    sys.exit(main())
