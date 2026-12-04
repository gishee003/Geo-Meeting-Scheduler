"""Import a schedule from an Excel workbook (template: data/templates/schedule_template.xlsx).

Sheets
    Meeting    Field / Value rows: title, duration, dates, time zone, venues
    People     one row per person: city, office, time zone, working hours
    Calendar   existing events (times in the person's own time zone)
    Rules      must-follow rules and preferences, in readable form
    Notes      plain-English requests (translated by the AI in the hybrid)
    Locations  optional: offices or places with exact coordinates
    Flights    optional: real timetables between airports

New cities are found offline: city coordinates and time zones from GeoNames
(geonamescache), airports from airportsdata. Routes without a known timetable
get ESTIMATED daily flights derived from the distance, and every new place and
estimated route is reported so it can be checked.

    python -m scheduler.importer my_schedule.xlsx            # check a workbook
    python -m scheduler.importer my_schedule.xlsx --save     # also save it as a scenario
    python -m scheduler.importer --make-templates            # rebuild the template files
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path

from .geo import Location, haversine_km
from .models import DAY_NAMES, Scenario, scenario_from_dict
from .solver import MeetingSolver

ROOT = Path(__file__).resolve().parent.parent
WORLD = ROOT / "data" / "geo" / "world.json"
IMPORTED_DIR = ROOT / "data" / "imported"
TEMPLATE_DIR = ROOT / "data" / "templates"

AIRPORT_RADIUS_KM = 150
EST_SPEED_KMH = 780          # typical cruise-and-climb average
EST_OVERHEAD_MIN = 30        # taxi, take-off and landing
EST_DEPARTURES = ["06:00", "09:00", "12:00", "15:00", "18:00", "21:00"]

# Readable rule name -> (must-follow type, preference type). None = not available in that strength.
RULES = {
    "Only available between": ("only_between", "prefer_time_window"),
    "Not available between": ("blocked_window", "avoid_window"),
    "No meetings on days": ("no_meetings_on_days", "avoid_days"),
    "Meetings on these days": (None, "prefer_days"),
    "Away (date range)": ("unavailable", None),
    "Attend in person": ("in_person_only", "prefer_in_person"),
    "Do not fly": ("no_flying", "avoid_flying"),
    "Maximum travel (minutes each way)": ("max_travel_minutes", "prefer_max_travel_minutes"),
    "Only at these venues": ("allowed_venues", "prefer_venues"),
    "Gap around other meetings (minutes)": (None, "buffer_around_events"),
}
GEO_RULES = {"in_person_only", "prefer_in_person", "no_flying", "avoid_flying", "max_travel_minutes",
             "prefer_max_travel_minutes", "allowed_venues", "prefer_venues"}

SHEETS = {
    "Meeting": ["Field", "Value"],
    "People": ["Name", "City", "Country", "Office", "Time zone", "Work start", "Work end", "Work days",
               "Earliest departure", "Back home by"],
    "Calendar": ["Person", "Event", "Start", "End", "Location"],
    "Rules": ["Person", "Rule", "Must or Prefer", "From", "To", "Days", "Value", "Importance (1-3)"],
    "Notes": ["Person", "Note"],
    "Locations": ["Name", "City", "Country", "Latitude", "Longitude", "Time zone", "Airport code"],
    "Flights": ["From airport", "To airport", "Departures", "Duration (minutes)"],
}
MEETING_FIELDS = ["Title", "Duration (minutes)", "First day", "Number of days", "Main time zone",
                  "Slot length (minutes)", "Venues"]


class ImportProblem(ValueError):
    pass


@dataclass
class ImportResult:
    data: dict | None = None            # scenario dict with geography inline
    scenario: Scenario | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)
    new_places: list[dict] = field(default_factory=list)
    estimated_flights: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.scenario is not None


# --- reading cells -------------------------------------------------------------------------

def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def _hhmm(v, where: str) -> str:
    """A time of day from a cell: 09:00, 9:00, 0900, a datetime/time, or an Excel day fraction."""
    if isinstance(v, datetime):
        return v.strftime("%H:%M")
    if isinstance(v, time):
        return v.strftime("%H:%M")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1:
        minutes = round(v * 24 * 60)
        return f"{minutes // 60:02d}:{minutes % 60:02d}"
    s = _text(v).replace(".", ":")
    m = re.fullmatch(r"(\d{1,2}):?(\d{2})", s)
    if not m or int(m[1]) > 23 or int(m[2]) > 59:
        raise ImportProblem(f"{where}: '{s}' is not a time (use HH:MM, e.g. 09:30)")
    return f"{int(m[1]):02d}:{m[2]}"


def _datetime(v, where: str) -> str:
    """A date and time from a cell: a datetime or 'YYYY-MM-DD HH:MM'."""
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%dT%H:%M")
    s = _text(v).replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M")
        except ValueError:
            pass
    raise ImportProblem(f"{where}: '{s}' is not a date and time (use YYYY-MM-DD HH:MM)")


def _date(v, where: str) -> str:
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    s = _text(v)
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    raise ImportProblem(f"{where}: '{s}' is not a date (use YYYY-MM-DD)")


def _int(v, where: str, low: int = 1) -> int:
    try:
        n = int(float(_text(v)))
    except ValueError:
        raise ImportProblem(f"{where}: '{_text(v)}' is not a whole number") from None
    if n < low:
        raise ImportProblem(f"{where}: must be at least {low}")
    return n


def _days(v, where: str) -> list[str]:
    """'Mon, Wed', 'Mon-Fri', 'weekdays', 'every day' -> day names."""
    s = _text(v).lower()
    if not s:
        return []
    if s in ("weekdays", "working days"):
        return DAY_NAMES[:5]
    if s in ("every day", "daily", "all"):
        return list(DAY_NAMES)
    out = []
    for part in re.split(r"[,;/ ]+(?:and\s+)?", s):
        part = part.strip()
        if not part or part == "and":
            continue
        if "-" in part:
            a, b = (_day(x, where) for x in part.split("-", 1))
            i, j = DAY_NAMES.index(a), DAY_NAMES.index(b)
            out += DAY_NAMES[i:j + 1] if i <= j else DAY_NAMES[i:] + DAY_NAMES[:j + 1]
        else:
            out.append(_day(part, where))
    return list(dict.fromkeys(out))


def _day(s: str, where: str) -> str:
    for d in DAY_NAMES:
        if s.strip().lower().startswith(d.lower()):
            return d
    raise ImportProblem(f"{where}: '{s}' is not a day of the week")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "x"


def read_sheets(source) -> dict[str, list[dict]]:
    """Workbook -> {sheet: [row dict]} using the header row; blank rows skipped."""
    from openpyxl import load_workbook

    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    wb = load_workbook(source, data_only=True)
    names = {ws.title.strip().lower(): ws for ws in wb.worksheets}
    out = {}
    for sheet, headers in SHEETS.items():
        ws = names.get(sheet.lower())
        rows = []
        if ws is not None:
            it = ws.iter_rows(values_only=True)
            header = [(_text(h)).lower() for h in next(it, [])]
            for n, values in enumerate(it, start=2):
                if not any(_text(v) for v in values):
                    continue
                row = {h: values[i] if i < len(values) else None for i, h in enumerate(header) if h}
                row["_row"] = n
                rows.append(row)
        out[sheet] = rows
    return out


# --- places: known offices, offline city lookup, nearest airport, estimated flights -------------

@lru_cache(maxsize=1)
def _cities() -> list[dict]:
    import geonamescache

    return list(geonamescache.GeonamesCache().get_cities().values())


@lru_cache(maxsize=1)
def _airports() -> dict:
    import airportsdata

    return airportsdata.load("IATA")


def lookup_city(name: str, country: str = "") -> tuple[dict | None, list[dict]]:
    """Largest city whose name (or alternate name) matches exactly; also returns the other candidates."""
    q, cc = name.strip().lower(), country.strip().upper()
    hits = [c for c in _cities()
            if (c["name"].lower() == q or q in (a.lower() for a in c["alternatenames"]))
            and (not cc or c["countrycode"] == cc)]
    hits.sort(key=lambda c: -c["population"])
    return (hits[0] if hits else None), hits[1:]


class Places:
    """Resolves place names to location ids, adding new cities, airports and estimated flights."""

    def __init__(self, world: dict, result: ImportResult):
        self.geo = copy.deepcopy(world)
        self.result = result
        self.loc = {l["id"]: l for l in self.geo["locations"]}
        self.airport_ids = {a["id"] for a in self.geo["airports"]}
        self.index: dict[str, str] = {}
        for l in self.geo["locations"]:
            self.index.setdefault(l["id"].lower(), l["id"])
            self.index.setdefault(l["name"].lower(), l["id"])
            if l.get("city"):
                self.index.setdefault(l["city"].lower(), l["id"])   # first office in that city

    def _add_location(self, name: str, city: str, country: str, lat: float, lon: float, tz: str,
                      airport: str | None, note: str, claim_city: bool = True) -> str:
        base = slug(name)
        lid, n = base, 2
        while lid in self.loc or lid in self.airport_ids:
            lid, n = f"{base}_{n}", n + 1
        entry = {"id": lid, "name": name, "kind": "office", "city": city, "country": country,
                 "timezone": tz, "lat": lat, "lon": lon}
        if airport is None:
            airport = self.nearest_airport(lat, lon, country, city)
        entry["airport"] = airport
        self.geo["locations"].append(entry)
        self.loc[lid] = entry
        self.index[name.lower()] = lid
        if claim_city:   # a named place from the Locations sheet must not stand in for its whole city
            self.index.setdefault(city.lower(), lid)
        self.result.new_places.append({"Place": name, "City": city, "Country": country, "Latitude": round(lat, 4),
                                       "Longitude": round(lon, 4), "Time zone": tz, "Airport": airport,
                                       "Source": note})
        return lid

    def add_explicit(self, row: dict, where: str) -> None:
        """A row from the Locations sheet."""
        name = _text(row.get("name"))
        if not name:
            raise ImportProblem(f"{where}: a location needs a name")
        city, country = _text(row.get("city")) or name, _text(row.get("country")).upper()
        lat_v, lon_v = _text(row.get("latitude")), _text(row.get("longitude"))
        found, _ = lookup_city(city, country) if not (lat_v and lon_v) or not _text(row.get("time zone")) else (None, [])
        if lat_v and lon_v:
            try:
                lat, lon = float(lat_v), float(lon_v)
            except ValueError:
                raise ImportProblem(f"{where}: latitude/longitude must be numbers") from None
            source = "coordinates given in the workbook"
        elif found:
            lat, lon = found["latitude"], found["longitude"]
            source = f"city centre of {found['name']}, {found['countrycode']} (GeoNames)"
        else:
            raise ImportProblem(f"{where}: could not find '{city}'; add its latitude and longitude")
        tz = _text(row.get("time zone")) or (found["timezone"] if found else self._nearest_city_tz(lat, lon))
        country = country or (found["countrycode"] if found else "")
        airport = _text(row.get("airport code")).upper() or None
        if airport:
            self.ensure_airport(airport, where)
        self._add_location(name, city, country, lat, lon, tz, airport, source, claim_city=False)

    def _nearest_city_tz(self, lat: float, lon: float) -> str:
        probe = Location("p", "p", "office", lat=lat, lon=lon)
        best = min(_cities(), key=lambda c: haversine_km(probe, Location("c", "c", "office", lat=c["latitude"],
                                                                          lon=c["longitude"])))
        return best["timezone"]

    def resolve(self, text: str, where: str, country: str = "") -> str:
        """Location id for a name: online, a known office/place/city, or a newly looked-up city."""
        key = text.strip().lower()
        if not key:
            raise ImportProblem(f"{where}: place is empty")
        if key in ("online", "video call", "remote"):
            return "online"
        if key in self.index:
            return self.index[key]
        found, others = lookup_city(text, country)
        if not found:
            hint = f" in country '{country}'" if country else ""
            raise ImportProblem(f"{where}: could not find a place called '{text}'{hint}. Add it to the "
                                f"Locations sheet with its latitude and longitude")
        if others and others[0]["countrycode"] != found["countrycode"] and not country:
            self.result.warnings.append(
                f"{where}: '{text}' matches places in several countries; used {found['name']}, "
                f"{found['countrycode']}. Fill in the Country column to choose another.")
        existing = self.index.get(found["name"].lower())
        if existing:
            self.index[key] = existing
            return existing
        lid = self._add_location(f"{found['name']} office", found["name"], found["countrycode"], found["latitude"],
                                 found["longitude"], found["timezone"], None,
                                 f"city centre of {found['name']}, {found['countrycode']} (GeoNames)")
        self.index[key] = lid
        return lid

    def ensure_airport(self, code: str, where: str) -> str:
        if code in self.airport_ids:
            return code
        a = _airports().get(code)
        if not a:
            raise ImportProblem(f"{where}: unknown airport code '{code}'")
        self.geo["airports"].append({"id": code, "name": f"{a['name']} ({code})", "city": a["city"],
                                     "country": a["country"], "timezone": a["tz"], "lat": a["lat"], "lon": a["lon"]})
        self.airport_ids.add(code)
        self.result.info.append(f"Added airport {code}: {a['name']}, {a['city']} ({a['country']}).")
        return code

    def nearest_airport(self, lat: float, lon: float, country: str, city: str) -> str:
        """Prefer an airport we already have flights for, then an international one, nearby."""
        probe = Location("p", "p", "office", lat=lat, lon=lon)

        def dist(a_lat, a_lon):
            return haversine_km(probe, Location("a", "a", "airport", lat=a_lat, lon=a_lon))

        known = [(dist(a["lat"], a["lon"]), a["id"]) for a in self.geo["airports"]]
        known = [k for k in known if k[0] <= AIRPORT_RADIUS_KM]
        if known:
            return min(known)[1]
        cands = []
        for code, a in _airports().items():
            d = dist(a["lat"], a["lon"])
            if d <= AIRPORT_RADIUS_KM:
                rank = (0 if "international" in a["name"].lower() else 1, 0 if a["city"].lower() == city.lower() else 1, d)
                cands.append((rank, code))
        if not cands:
            code = min(_airports(), key=lambda c: dist(_airports()[c]["lat"], _airports()[c]["lon"]))
            self.result.warnings.append(f"No airport within {AIRPORT_RADIUS_KM} km of {city}; using {code}.")
        else:
            code = min(cands)[1]
        return self.ensure_airport(code, city)

    def add_flights(self, used: set[str], explicit: list[dict]) -> None:
        """Estimated daily flights for every needed airport pair that has no timetable."""
        self.geo["flights"] += explicit
        have = {(f["from"], f["to"]) for f in self.geo["flights"]}
        airports = sorted({self.loc[l]["airport"] for l in used if l in self.loc and self.loc[l].get("airport")}
                          | {l for l in used if l in self.airport_ids})
        params = self.geo["travel"]
        apt = {a["id"]: a for a in self.geo["airports"]}
        for a in airports:
            for b in airports:
                if a == b or (a, b) in have:
                    continue
                A = Location(a, a, "airport", lat=apt[a]["lat"], lon=apt[a]["lon"])
                B = Location(b, b, "airport", lat=apt[b]["lat"], lon=apt[b]["lon"])
                km = haversine_km(A, B)
                if km * params["road_factor"] <= params["max_drive_km"]:
                    continue
                minutes = int(math.ceil((km / EST_SPEED_KMH * 60 + EST_OVERHEAD_MIN) / 5) * 5)
                self.geo["flights"].append({"number": f"EST-{a}{b}", "from": a, "to": b,
                                            "duration_minutes": minutes, "departures": EST_DEPARTURES,
                                            "estimated": True})
                self.result.estimated_flights.append({"From": a, "To": b, "Distance (km)": round(km),
                                                      "Duration (min)": minutes,
                                                      "Departures": ", ".join(EST_DEPARTURES)})


# --- building the scenario ---------------------------------------------------------------------

def _rule(row: dict, where: str, geo_enabled: bool, places: Places | None, result: ImportResult):
    """Rules-sheet row -> (person name, json rule dict, is_hard)."""
    person = _text(row.get("person"))
    name = _text(row.get("rule"))
    match = next((k for k in RULES if k.lower() == name.lower()), None)
    if not match:
        raise ImportProblem(f"{where}: unknown rule '{name}'. Use one of: {', '.join(RULES)}")
    strength = _text(row.get("must or prefer")).lower() or "must"
    hard = strength.startswith("m")
    hard_type, soft_type = RULES[match]
    if hard and hard_type is None:
        result.warnings.append(f"{where}: '{match}' can only be a preference; treated as Prefer.")
        hard = False
    if not hard and soft_type is None:
        result.warnings.append(f"{where}: '{match}' can only be a must-follow rule; treated as Must.")
        hard = True
    rtype = hard_type if hard else soft_type
    if rtype in GEO_RULES and not geo_enabled:
        raise ImportProblem(f"{where}: '{match}' needs venues; list them in the Meeting sheet")
    rule: dict = {"type": rtype}
    days = _days(row.get("days"), where)
    if rtype in ("only_between", "prefer_time_window", "blocked_window", "avoid_window"):
        rule["start"], rule["end"] = _hhmm(row.get("from"), where), _hhmm(row.get("to"), where)
        if rule["start"] >= rule["end"]:
            raise ImportProblem(f"{where}: 'From' must be before 'To'")
        if days:
            rule["days"] = days
    elif rtype in ("no_meetings_on_days", "avoid_days", "prefer_days"):
        if not days:
            raise ImportProblem(f"{where}: list the days, e.g. 'Mon, Fri'")
        rule["days"] = days
    elif rtype == "unavailable":
        rule["start"], rule["end"] = _datetime(row.get("from"), where), _datetime(row.get("to"), where)
        rule["label"] = "Away"
    elif rtype in ("max_travel_minutes", "prefer_max_travel_minutes", "buffer_around_events"):
        rule["minutes"] = _int(row.get("value"), where)
    elif rtype in ("allowed_venues", "prefer_venues"):
        names = [v for v in re.split(r"[,;]", _text(row.get("value"))) if v.strip()]
        if not names:
            raise ImportProblem(f"{where}: list the venues in the Value column")
        rule["venues"] = [places.resolve(v, where) for v in names]
    if not hard:
        rule["weight"] = max(1, min(3, _int(row.get("importance (1-3)") or 1, where)))
    return person, rule, hard


def import_workbook(source, world_path: Path = WORLD) -> ImportResult:
    """Read and check a filled-in template. Never raises for bad input: see result.errors."""
    result = ImportResult()
    try:
        sheets = read_sheets(source)
    except Exception as e:  # not an Excel file, or unreadable
        result.errors.append(f"Could not read the workbook: {e}")
        return result

    def guard(where, fn):
        try:
            return fn()
        except ImportProblem as e:
            result.errors.append(str(e))
        except Exception as e:  # unexpected cell content
            result.errors.append(f"{where}: {e}")
        return None

    # Meeting
    fields = {_text(r.get("field")).lower(): r.get("value") for r in sheets["Meeting"]}
    missing = [f for f in MEETING_FIELDS[:5] if not _text(fields.get(f.lower()))]
    if missing:
        result.errors.append(f"Meeting sheet: missing {', '.join(missing)}")
        return result
    tz_main = _text(fields["main time zone"])
    venues_text = [v.strip() for v in re.split(r"[,;]", _text(fields.get("venues"))) if v.strip()]
    geo_enabled = bool(venues_text)
    meeting = {
        "title": _text(fields["title"]),
        "duration_minutes": guard("Meeting: Duration", lambda: _int(fields["duration (minutes)"], "Meeting: Duration")),
        "participants": [],
    }
    first_day = guard("Meeting: First day", lambda: _date(fields["first day"], "Meeting: First day"))
    days = guard("Meeting: Number of days", lambda: _int(fields["number of days"], "Meeting: Number of days"))
    slot = guard("Meeting: Slot length", lambda: _int(fields.get("slot length (minutes)") or 15, "Meeting: Slot length"))

    world = json.loads(Path(world_path).read_text(encoding="utf-8"))
    places = Places(world, result)
    for r in sheets["Locations"]:
        guard(f"Locations row {r['_row']}", lambda r=r: places.add_explicit(r, f"Locations row {r['_row']}"))

    # People
    people, ids = [], {}
    for r in sheets["People"]:
        where = f"People row {r['_row']}"
        name = _text(r.get("name"))
        if not name:
            result.errors.append(f"{where}: a person needs a name")
            continue
        if name.lower() in ids:
            result.errors.append(f"{where}: '{name}' appears twice")
            continue
        pid = slug(name)
        ids[name.lower()] = pid
        person = {"id": pid, "name": name}

        def build(r=r, person=person, where=where, name=name):
            city, country = _text(r.get("city")), _text(r.get("country")).upper()
            office = _text(r.get("office"))
            tz = _text(r.get("time zone"))
            if geo_enabled:
                if not (office or city):
                    raise ImportProblem(f"{where}: give a City or Office for {name} (needed for travel)")
                person["base"] = places.resolve(office or city, where, country)
                tz = tz or places.loc[person["base"]].get("timezone", "")
            elif city and not tz:
                found, _ = lookup_city(city, country)
                if found:
                    tz = found["timezone"]
            person["timezone"] = tz or tz_main
            person["working_hours"] = {
                "start": _hhmm(r.get("work start") or "09:00", where),
                "end": _hhmm(r.get("work end") or "17:00", where),
                "days": _days(r.get("work days"), where) or DAY_NAMES[:5],
            }
            if _text(r.get("earliest departure")):
                person["earliest_departure"] = _hhmm(r.get("earliest departure"), where)
            if _text(r.get("back home by")):
                person["return_by"] = _hhmm(r.get("back home by"), where)
            person.update(calendar=[], hard_constraints=[], preferences=[], notes=[])

        guard(where, build)
        people.append(person)
    if not people:
        result.errors.append("People sheet: no people listed")
    by_name = {p["name"].lower(): p for p in people}

    def owner(r, where):
        who = _text(r.get("person")).lower()
        if who not in by_name:
            raise ImportProblem(f"{where}: unknown person '{_text(r.get('person'))}' (not in the People sheet)")
        return by_name[who]

    for r in sheets["Calendar"]:
        where = f"Calendar row {r['_row']}"

        def add_event(r=r, where=where):
            p = owner(r, where)
            ev = {"title": _text(r.get("event")) or "Busy",
                  "start": _datetime(r.get("start"), where), "end": _datetime(r.get("end"), where)}
            if ev["start"] >= ev["end"]:
                raise ImportProblem(f"{where}: the event ends before it starts")
            if geo_enabled and _text(r.get("location")):
                ev["location"] = places.resolve(_text(r.get("location")), where)
            p["calendar"].append(ev)

        guard(where, add_event)

    for r in sheets["Rules"]:
        where = f"Rules row {r['_row']}"

        def add_rule(r=r, where=where):
            p = owner(r, where)
            _, rule, hard = _rule(r, where, geo_enabled, places, result)
            (p["hard_constraints"] if hard else p["preferences"]).append(rule)

        guard(where, add_rule)

    for r in sheets["Notes"]:
        where = f"Notes row {r['_row']}"
        guard(where, lambda r=r, where=where: owner(r, where)["notes"].append(_text(r.get("note"))))

    venues = [v for v in (guard("Meeting: Venues", lambda v=v: places.resolve(v, "Meeting: Venues"))
                          for v in venues_text) if v]
    if result.errors:
        return result

    meeting["participants"] = [p["id"] for p in people]
    if geo_enabled:
        meeting["venues"] = list(dict.fromkeys(venues))   # the same place named twice counts once
        explicit = []
        for r in sheets["Flights"]:
            where = f"Flights row {r['_row']}"

            def flight(r=r, where=where):
                a = places.ensure_airport(_text(r.get("from airport")).upper(), where)
                b = places.ensure_airport(_text(r.get("to airport")).upper(), where)
                deps = [_hhmm(t, where) for t in re.split(r"[,;]", _text(r.get("departures"))) if t.strip()]
                if not deps:
                    raise ImportProblem(f"{where}: list departure times, e.g. 07:00, 13:30")
                return {"number": f"{a}{b}", "from": a, "to": b, "departures": deps,
                        "duration_minutes": _int(r.get("duration (minutes)"), where)}

            f = guard(where, flight)
            if f:
                explicit.append(f)
        used = set(venues) | {p["base"] for p in people} | {e["location"] for p in people for e in p["calendar"]
                                                             if e.get("location")}
        places.add_flights(used - {"online"}, explicit)
        if result.errors:
            return result

    data = {
        "name": meeting["title"],
        "description": f"Imported schedule: {len(people)} people, {days} days from {first_day}.",
        "timezone": tz_main,
        "horizon": {"start": first_day, "days": days},
        "slot_minutes": slot,
        "meeting": meeting,
        "people": [{k: v for k, v in p.items() if v not in ([], None)} for p in people],
    }
    if geo_enabled:
        data["geo"] = places.geo
    try:
        sc = scenario_from_dict(data)
        diag = MeetingSolver(sc).diagnose()
    except Exception as e:
        result.errors.append(f"The schedule could not be loaded: {e}")
        return result
    result.data, result.scenario = data, sc
    if diag.feasible:
        result.info.append("The solver found at least one valid slot.")
    else:
        result.warnings.append("No valid slot exists for these rules. Clashing rules: "
                               + "; ".join(c.text for c in diag.conflict))
    if any(p.get("notes") for p in people):
        result.info.append("Plain-English notes found: the hybrid translates them into rules. They cannot be "
                           "checked automatically, so read the translated rules shown in the conversation.")
    return result


def save(result: ImportResult, name: str, folder: Path = IMPORTED_DIR) -> Path:
    """Save an imported schedule as a scenario file (geography included)."""
    if not result.ok:
        raise ValueError("Only a successfully imported schedule can be saved")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{slug(name)}.json"
    path.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
    return path


# --- template files ----------------------------------------------------------------------------

INSTRUCTIONS = [
    "How to fill in this schedule",
    "",
    "Fill in the Meeting, People and Calendar sheets. Rules, Notes, Locations and Flights are optional.",
    "Times are 24-hour HH:MM. Dates are YYYY-MM-DD. Calendar times are in each person's own time zone.",
    "",
    "Meeting: the meeting to schedule. 'Venues' lists where it may happen, e.g. 'Chennai, Singapore office, "
    "online'. Leave Venues empty to ignore travel and only schedule a time.",
    "People: one row per person. City is enough: coordinates, time zone and nearest airport are looked up. "
    "Use Country when a city name exists in several countries (e.g. Hyderabad IN / PK).",
    "Office: optional, a specific place (a name from the Locations sheet, or a known office).",
    "Calendar: existing events that cannot move. Location is optional (default: the person's city).",
    "Rules: choose the rule from the list. 'Must' = never break it; 'Prefer' = nice to have, Importance 1-3.",
    "   Only available between / Not available between: From and To are times; Days is optional.",
    "   No meetings on days / Meetings on these days: Days, e.g. 'Mon, Fri' or 'Mon-Wed'.",
    "   Away (date range): From and To are date-times.",
    "   Maximum travel / Gap around other meetings: Value = minutes.",
    "   Only at these venues: Value = venue names separated by commas.",
    "Notes: requests in plain English, e.g. 'I pick up my kids at 15:00 on Tuesdays'. The AI turns them into "
    "rules in the hybrid system.",
    "Locations (optional): places with exact coordinates or a chosen airport code.",
    "Flights (optional): real timetables. Routes without one get ESTIMATED daily flights from the distance.",
]


def build_template(path: Path, example: bool = False) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    for i, line in enumerate(INSTRUCTIONS, 1):
        ws.cell(i, 1, line).font = Font(bold=(i == 1), size=13 if i == 1 else 11)
    ws.column_dimensions["A"].width = 120

    head = PatternFill("solid", fgColor="DCE8F8")
    rows = EXAMPLE if example else {"Meeting": [[f, ""] for f in MEETING_FIELDS]}
    for sheet, headers in SHEETS.items():
        s = wb.create_sheet(sheet)
        s.append(headers)
        for c in s[1]:
            c.font, c.fill = Font(bold=True), head
        for i, h in enumerate(headers, 1):
            s.column_dimensions[s.cell(1, i).column_letter].width = max(14, len(h) + 4) if h != "Note" else 90
        for row in rows.get(sheet, []):
            s.append(row)
        s.freeze_panes = "A2"
        if sheet == "Meeting":
            s.column_dimensions["B"].width = 40
        if sheet == "Rules":
            dv = DataValidation(type="list", formula1='"' + ",".join(RULES) + '"', allow_blank=True)
            dv2 = DataValidation(type="list", formula1='"Must,Prefer"', allow_blank=True)
            s.add_data_validation(dv)
            s.add_data_validation(dv2)
            dv.add("B2:B500")
            dv2.add("C2:C500")
        for row in s.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(vertical="top", wrap_text=sheet == "Notes")
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# A filled example with new cities (Chennai, Singapore) next to a known one (Bengaluru).
EXAMPLE = {
    "Meeting": [["Title", "APAC partner review"], ["Duration (minutes)", 60], ["First day", "2026-11-02"],
                ["Number of days", 3], ["Main time zone", "Asia/Kolkata"], ["Slot length (minutes)", 15],
                ["Venues", "Chennai, Chennai client site (Guindy), Bengaluru office (Electronic City), online"]],
    "People": [["Asha", "Bengaluru", "IN", "", "", "09:00", "18:00", "Mon-Fri", "", ""],
               ["Meera", "Chennai", "IN", "", "", "09:30", "18:30", "Mon-Fri", "", ""],
               ["Wei", "Singapore", "SG", "", "", "09:00", "17:00", "Mon-Fri", "", ""]],
    "Calendar": [["Asha", "Board prep", "2026-11-02 09:00", "2026-11-02 12:00", ""],
                 ["Meera", "Plant visit", "2026-11-03 09:30", "2026-11-03 13:00", ""],
                 ["Wei", "Customer call", "2026-11-04 09:00", "2026-11-04 11:00", ""]],
    "Rules": [["Meera", "Attend in person", "Prefer", "", "", "", "", 2],
              ["Wei", "Do not fly", "Prefer", "", "", "", "", 2],
              ["Asha", "Only available between", "Prefer", "13:00", "17:00", "", "", 1]],
    "Notes": [["Asha", "I'm at my daughter's school event on Wednesday afternoon, so keep Wednesday after 2 pm free."]],
    # A place given by exact coordinates (not looked up) with a chosen airport.
    "Locations": [["Chennai client site (Guindy)", "Chennai", "IN", 13.0067, 80.2206, "Asia/Kolkata", "MAA"]],
    # A real-style timetable for Bengaluru <-> Chennai; routes to Singapore stay estimated.
    "Flights": [["BLR", "MAA", "07:00, 10:30, 14:00, 18:30, 21:00", 60],
                ["MAA", "BLR", "06:30, 09:45, 13:30, 17:45, 20:45", 60]],
}


def make_templates() -> list[Path]:
    return [build_template(TEMPLATE_DIR / "schedule_template.xlsx"),
            build_template(TEMPLATE_DIR / "example_schedule.xlsx", example=True)]


def report(result: ImportResult) -> str:
    lines = []
    lines += [f"ERROR    {e}" for e in result.errors]
    lines += [f"WARNING  {w}" for w in result.warnings]
    lines += [f"INFO     {i}" for i in result.info]
    for p in result.new_places:
        lines.append(f"NEW      {p['Place']}: {p['Latitude']}, {p['Longitude']} ({p['Time zone']}), "
                     f"airport {p['Airport']} - {p['Source']}")
    for f in result.estimated_flights:
        lines.append(f"FLIGHT   estimated {f['From']}->{f['To']}: {f['Duration (min)']} min, {f['Departures']}")
    if result.ok:
        sc = result.scenario
        lines.append(f"OK       '{sc.name}': {len(sc.participants())} people, {sc.horizon_days} days")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import a schedule workbook.")
    ap.add_argument("workbook", nargs="?")
    ap.add_argument("--save", metavar="NAME", nargs="?", const="", help="save as data/imported/<NAME>.json")
    ap.add_argument("--make-templates", action="store_true", help="rebuild the template workbooks")
    args = ap.parse_args(argv)
    if args.make_templates:
        for p in make_templates():
            print(f"Wrote {p}")
        return 0
    if not args.workbook:
        ap.error("give a workbook, or --make-templates")
    result = import_workbook(Path(args.workbook))
    print(report(result))
    if result.ok and args.save is not None:
        print(f"Saved to {save(result, args.save or result.scenario.name)}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
