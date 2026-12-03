from pathlib import Path

import pytest

from scheduler import solvers as S
from scheduler.models import load_scenario, scenario_from_dict
from scheduler.solver import MeetingSolver
from scheduler.solver_bench import VERDICT, Referees, generate

SCENARIOS = Path(__file__).resolve().parent.parent / "data" / "scenarios"
ALL = sorted(p.stem for p in SCENARIOS.glob("*.json"))


def problem(stem):
    ms = MeetingSolver(load_scenario(SCENARIOS / f"{stem}.json"))
    return ms, S.compile_problem(ms, stem)


@pytest.mark.parametrize("stem", ["01_simple_team_sync", "05_multi_city_flights", "10_notes_and_time_zones"])
def test_compiled_rules_match_z3_on_every_option(stem):
    ms, p = problem(stem)
    for v, venue in enumerate(p.venues):
        for k in range(p.K):
            native = ms.verify(k * p.grid, venue)
            ok_native = not [c for c in native.violations if c.id != "slot_grid"]
            assert ok_native == all(p.holds(r, k, v) for r in p.hard), (k, venue)


@pytest.mark.parametrize("stem", ALL)
@pytest.mark.parametrize("backend", S.BACKENDS)
def test_every_solver_finds_the_best_slot(stem, backend):
    ms, p = problem(stem)
    assert S.solve(backend, ms, p).rank == S.brute_solve(p).rank


@pytest.mark.parametrize("backend", S.BACKENDS)
def test_every_solver_explains_impossibility_minimally(backend):
    ms, p = problem("03_impossible")
    core = S.diagnose(backend, ms, p)
    assert sorted(core.rules) == ["priya:hard:0", "rahul:hard:0"]
    assert S.is_minimal_core(p, core.rules)


def test_feasible_scenario_has_empty_core():
    ms, p = problem("01_simple_team_sync")
    assert S.diagnose("cpsat", ms, p).rules == [] and S.diagnose("maxsat", ms, p).rules == []


def test_referees_agree_on_proposals():
    ms, _ = problem("05_multi_city_flights")
    refs = Referees(ms)
    sc = ms.sc
    for when, venue, expected in [("2026-11-03T14:00", "bom_office", True),     # the best slot
                                  ("2026-11-03T10:00", "bom_office", False),    # nobody can fly in by 10:00
                                  ("2026-11-03T14:05", "bom_office", False)]:   # off the 15-minute grid
        start = sc.parse_local(when, sc.display_tz)
        assert {b: refs.verify(b, start, venue)[0] for b in S.BACKENDS} == dict.fromkeys(S.BACKENDS, expected)


def test_verdict_lines_are_parsed():
    m = VERDICT.match("INVALID: Tue 03 Nov 10:00-11:30 (Asia/Kolkata) at Mumbai office (BKC) breaks 2 hard constraint(s):")
    assert m and (m[1], m[2], m[3]) == ("INVALID", "Tue 03 Nov 10:00", "Mumbai office (BKC)")
    m = VERDICT.match("VALID: Wed 04 Nov 11:00-12:00 (Asia/Kolkata) satisfies every hard constraint.")
    assert m and m[3] is None


def test_generated_schedule_solves_identically():
    ms = MeetingSolver(scenario_from_dict(generate(6, 5, 15, seed=7)))
    p = S.compile_problem(ms)
    truth = S.brute_solve(p).rank
    assert {b: S.solve(b, ms, p).rank for b in S.BACKENDS} == dict.fromkeys(S.BACKENDS, truth)
