import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from scheduler import importer
from scheduler.importer import SHEETS, import_workbook, save
from scheduler.models import load_scenario
from scheduler.solver import MeetingSolver

MEETING = [["Title", "Test sync"], ["Duration (minutes)", 60], ["First day", "2026-11-02"],
           ["Number of days", 3], ["Main time zone", "Asia/Kolkata"], ["Slot length (minutes)", 15]]


def book(tmp_path, venues="", **sheets) -> Path:
    """Write a workbook with the template's headers and the given rows."""
    wb = Workbook()
    wb.remove(wb.active)
    sheets.setdefault("Meeting", MEETING + ([["Venues", venues]] if venues else []))
    for name, headers in SHEETS.items():
        ws = wb.create_sheet(name)
        ws.append(headers)
        for row in sheets.get(name, []):
            ws.append(row)
    path = tmp_path / "schedule.xlsx"
    wb.save(path)
    return path


def person(name, city, country="", work=("09:00", "17:00")):
    return [name, city, country, "", "", work[0], work[1], "Mon-Fri", "", ""]


def test_example_workbook_imports_with_new_cities():
    res = import_workbook(importer.TEMPLATE_DIR / "example_schedule.xlsx")
    assert res.ok and not res.errors
    places = {p["Place"]: p for p in res.new_places}
    assert places["Chennai office"]["Airport"] == "MAA" and places["Chennai office"]["Time zone"] == "Asia/Kolkata"
    assert places["Singapore office"]["Time zone"] == "Asia/Singapore" and places["Singapore office"]["Airport"] == "SIN"
    assert {(f["From"], f["To"]) for f in res.estimated_flights} == {("BLR", "SIN"), ("MAA", "SIN"),
                                                                       ("SIN", "BLR"), ("SIN", "MAA")}
    nums = {f["number"] for f in res.data["geo"]["flights"]}
    assert {"BLRMAA", "MAABLR"} <= nums                     # real timetable from the Flights sheet
    assert places["Chennai client site (Guindy)"]["Source"] == "coordinates given in the workbook"
    assert MeetingSolver(res.scenario).suggest(1)


def test_named_location_does_not_take_over_its_city():
    # Regression: a Locations-sheet place in Chennai once became "Chennai" for everyone.
    res = import_workbook(importer.TEMPLATE_DIR / "example_schedule.xlsx")
    sc = res.scenario
    assert sc.people["meera"].base == "chennai_office"
    assert sc.meeting.venues == ["chennai_office", "chennai_client_site_guindy", "blr_ec_office", "online"]


def test_blank_template_reports_missing_meeting_fields():
    res = import_workbook(importer.TEMPLATE_DIR / "schedule_template.xlsx")
    assert not res.ok and "Meeting sheet: missing" in res.errors[0]


def test_known_city_reuses_existing_office_and_flights(tmp_path):
    path = book(tmp_path, venues="Mumbai, online",
                People=[person("Asha", "Bengaluru"), person("Rahul", "Mumbai")])
    res = import_workbook(path)
    assert res.ok, res.errors
    bases = {p.name: p.base for p in res.scenario.participants()}
    assert bases == {"Asha": "blr_ec_office", "Rahul": "bom_office"}
    assert res.new_places == [] and res.estimated_flights == []   # real timetable already known


def test_time_zone_comes_from_the_city(tmp_path):
    res = import_workbook(book(tmp_path, People=[person("Asha", "Bengaluru"), person("Ana", "Berlin", "DE")]))
    assert res.ok and res.scenario.people["ana"].tz.key == "Europe/Berlin"
    assert not res.scenario.geo_enabled      # no venues: time only


def test_ambiguous_city_warns_and_country_decides(tmp_path):
    res = import_workbook(book(tmp_path, People=[person("Asha", "Hyderabad")]))
    assert res.scenario.people["asha"].tz.key == "Asia/Kolkata"
    res = import_workbook(book(tmp_path, venues="online", People=[person("Asha", "Hyderabad")]))
    assert any("several countries" in w for w in res.warnings)
    res = import_workbook(book(tmp_path, venues="online", People=[person("Asha", "Hyderabad", "PK")]))
    assert res.scenario.people["asha"].tz.key == "Asia/Karachi"


def test_unknown_city_asks_for_coordinates(tmp_path):
    res = import_workbook(book(tmp_path, venues="online", People=[person("Asha", "Xqzzyville")]))
    assert not res.ok and "Locations sheet" in res.errors[0]


def test_locations_sheet_coordinates_are_used(tmp_path):
    res = import_workbook(book(
        tmp_path, venues="Client site, online",
        People=[person("Asha", "Bengaluru")],
        Locations=[["Client site", "Mysuru", "IN", 12.3, 76.65, "", ""]]))
    assert res.ok, res.errors
    site = next(p for p in res.new_places if p["Place"] == "Client site")
    assert (site["Latitude"], site["Longitude"]) == (12.3, 76.65) and site["Source"].startswith("coordinates")


def test_real_flights_replace_estimates(tmp_path):
    res = import_workbook(book(
        tmp_path, venues="Chennai, online",
        People=[person("Asha", "Bengaluru"), person("Meera", "Chennai")],
        Flights=[["BLR", "MAA", "07:00, 18:00", 60], ["MAA", "BLR", "08:00, 19:00", 60]]))
    assert res.ok, res.errors
    assert not any({f["From"], f["To"]} == {"BLR", "MAA"} for f in res.estimated_flights)
    nums = {f["number"] for f in res.data["geo"]["flights"]}
    assert {"BLRMAA", "MAABLR"} <= nums


def test_rows_with_mistakes_are_reported_by_row(tmp_path):
    res = import_workbook(book(
        tmp_path, People=[person("Asha", "Bengaluru")],
        Calendar=[["Asha", "Call", "2026-11-02 10:00", "2026-11-02 09:00", ""],
                  ["Ghost", "Call", "2026-11-02 10:00", "2026-11-02 11:00", ""]],
        Rules=[["Asha", "Only available between", "Must", "nine", "17:00", "", "", ""],
               ["Asha", "Fly to the moon", "Must", "", "", "", "", ""]]))
    text = " | ".join(res.errors)
    assert "Calendar row 2: the event ends before it starts" in text
    assert "Calendar row 3: unknown person 'Ghost'" in text
    assert "Rules row 2: 'nine' is not a time" in text
    assert "Rules row 3: unknown rule" in text


def test_rules_and_notes_become_scenario_rules(tmp_path):
    res = import_workbook(book(
        tmp_path, venues="Mumbai, online",
        People=[person("Asha", "Bengaluru"), person("Rahul", "Mumbai")],
        Rules=[["Asha", "No meetings on days", "Must", "", "", "Mon", "", ""],
               ["Asha", "Only available between", "Must", "10:00", "15:00", "Tue-Wed", "", ""],
               ["Rahul", "Do not fly", "Prefer", "", "", "", "", 3],
               ["Rahul", "Meetings on these days", "Must", "", "", "Wed", "", ""]],
        Notes=[["Asha", "Keep Thursday mornings free"]]))
    assert res.ok, res.errors
    asha, rahul = res.scenario.people["asha"], res.scenario.people["rahul"]
    assert [r.type for r in asha.hard_constraints] == ["no_meetings_on_days", "only_between"]
    assert asha.hard_constraints[1].params["days"] == ["Tue", "Wed"]
    assert [(r.type, r.weight) for r in rahul.preferences] == [("avoid_flying", 3), ("prefer_days", 1)]
    assert any("can only be a preference" in w for w in res.warnings)
    assert asha.notes == ["Keep Thursday mornings free"]


def test_impossible_schedule_is_a_warning_not_an_error(tmp_path):
    res = import_workbook(book(tmp_path, People=[person("Asha", "Bengaluru", work=("09:00", "12:00")),
                                                 person("Rahul", "Mumbai", work=("14:00", "18:00"))]))
    assert res.ok and any("No valid slot" in w for w in res.warnings)


def test_saved_import_loads_as_a_scenario(tmp_path):
    res = import_workbook(importer.TEMPLATE_DIR / "example_schedule.xlsx")
    path = save(res, "APAC review", folder=tmp_path)
    assert path.name == "apac_review.json"
    sc = load_scenario(path)
    assert sc.geo_enabled and "chennai_office" in sc.meeting.venues
    assert json.loads(path.read_text(encoding="utf-8"))["geo"]["flights"]


@pytest.mark.parametrize("text,days", [("Mon-Wed", ["Mon", "Tue", "Wed"]), ("weekdays", ["Mon", "Tue", "Wed", "Thu", "Fri"]),
                                       ("Fri-Mon", ["Fri", "Sat", "Sun", "Mon"]), ("Tuesday and Thursday", ["Tue", "Thu"])])
def test_day_parsing(text, days):
    assert importer._days(text, "x") == days
