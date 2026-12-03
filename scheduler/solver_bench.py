"""Compare the three referee solvers (Z3, OR-Tools CP-SAT, PySAT MaxSAT).

    python -m scheduler.solver_bench            # all three parts
    python -m scheduler.solver_bench --quick    # smaller scaling sizes

Part 1  solver only: every scenario solved and (if impossible) diagnosed by each
        solver; answers checked against brute force; median of several timings.
Part 2  replay: every proposal the hybrid's referee judged in results/logs is
        re-checked by each solver; verdicts must match the logged ones.
Part 3  scaling: generated schedules of growing size (people, days, grid).

Writes results/solvers/{scenarios,replay,scaling}.csv, summary.md and charts.
Everything is offline and deterministic (no AI calls).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from . import solvers as S
from .models import load_scenario, scenario_from_dict, with_truth
from .solver import MeetingSolver

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "solvers"
COLORS = {"z3": "#6d2e46", "cpsat": "#c9873a", "maxsat": "#1baf7a"}
# Shape and pattern too, so the solvers stay distinguishable without colour.
MARKERS = {"z3": "o", "cpsat": "s", "maxsat": "^"}
HATCHES = {"z3": "", "cpsat": "///", "maxsat": "..."}
SURFACE, INK, MUTED, GRID = "#ffffff", "#1a1a1a", "#595959", "#e6e5e0"


def timed(fn, repeats: int):
    """Median seconds over repeats, and the last result."""
    secs, out = [], None
    for _ in range(repeats):
        out = fn()
        secs.append(out.seconds)
    return statistics.median(secs), out


# --- part 1: the ten scenarios ------------------------------------------------------------------

def part_scenarios(repeats: int) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(ROOT / "data" / "scenarios" / "*.json"))):
        stem = Path(path).stem
        ms = MeetingSolver(load_scenario(path))
        p = S.compile_problem(ms, stem)
        truth = S.brute_solve(p)
        for b in S.BACKENDS:
            secs, ans = timed(lambda: S.solve(b, ms, p), repeats)
            row = {"scenario": stem, "solver": b, "options": p.options, "hard_rules": len(p.hard),
                   "feasible": truth.rank is not None, "best_ok": ans.rank == truth.rank,
                   "solve_ms": round(secs * 1000, 2), "compile_ms": round(p.compile_s * 1000, 1) if b != "z3" else 0,
                   "diagnose_ms": "", "core_size": "", "core_minimal": ""}
            if truth.rank is None:
                dsecs, core = timed(lambda: S.diagnose(b, ms, p), repeats)
                row.update(diagnose_ms=round(dsecs * 1000, 2), core_size=len(core.rules),
                           core_minimal=S.is_minimal_core(p, core.rules))
            rows.append(row)
            print(f"  {stem:26} {b:6} {row['solve_ms']:8.2f} ms  best_ok={row['best_ok']}", flush=True)
    return rows


# --- part 2: replaying the hybrid's referee decisions ------------------------------------------

VERDICT = re.compile(r"^(VALID|INVALID): (\w{3} \d{2} \w{3} \d{2}:\d{2})-\d{2}:\d{2} \([^)]+\)(?: at (.+?))? "
                     r"(?:satisfies|breaks)")


class Referees:
    """Each solver as a verifier on one scenario, built once and reused for every proposal."""

    def __init__(self, ms: MeetingSolver):
        from ortools.sat.python import cp_model
        from pysat.card import CardEnc, EncType
        from pysat.solvers import Solver

        self.ms, self.p = ms, S.compile_problem(ms)
        p = self.p
        self.cp, self.cp_k, self.cp_at, sel = S._cp_model(p, objective=False)
        for lit in sel.values():
            self.cp.Add(lit == 1)
        self.cp_solver = S._cp_solver()
        self.cp_status = cp_model
        n = p.options
        card = CardEnc.equals(lits=list(range(1, n + 1)), bound=1, top_id=n, encoding=EncType.seqcounter)
        self.sat = Solver(name="cadical153", bootstrap_with=card.clauses)
        for v, ivs in enumerate(p.feasible()):
            k = 0
            for a, b in ivs + [(p.K, p.K)]:
                for kk in range(k, a):
                    self.sat.add_clause([-S._var(p, kk, v)])
                k = b + 1

    def verify(self, solver: str, start: int, venue: str | None) -> tuple[bool, float]:
        began = time.perf_counter()
        p, ms = self.p, self.ms
        if solver == "z3":
            ok = ms.verify(start, venue).valid
        elif start % p.grid or not 0 <= start // p.grid < p.K:
            ok = False                                      # off the slot grid or outside the window
        else:
            k, v = start // p.grid, (ms.venues.index(venue) if ms.geo else 0)
            if solver == "cpsat":
                lit = self.cp.NewBoolVar("")
                self.cp.Add(self.cp_k == k).OnlyEnforceIf(lit)
                self.cp.ClearAssumptions()
                self.cp.AddAssumptions([lit, self.cp_at[v]])
                ok = self.cp_solver.Solve(self.cp) in (self.cp_status.OPTIMAL, self.cp_status.FEASIBLE)
            else:
                ok = self.sat.solve(assumptions=[S._var(p, k, v)])
        return ok, time.perf_counter() - began


def part_replay() -> list[dict]:
    rows = []
    for log in sorted(glob.glob(str(ROOT / "results" / "logs" / "*__hybrid__*.json"))):
        name = Path(log).name
        stem = name.split("__")[0]
        sc = with_truth(load_scenario(ROOT / "data" / "scenarios" / f"{stem}.json"))
        refs = Referees(MeetingSolver(sc))
        by_name = {sc.location_name(v): v for v in sc.meeting.venues}
        for e in json.loads(Path(log).read_text(encoding="utf-8"))["transcript"]:
            m = VERDICT.match(e["text"]) if e["speaker"] == "Referee" else None
            if not m:
                continue
            when = datetime.strptime(f"{m[2]} {sc.to_datetime(0).year}", "%a %d %b %H:%M %Y")
            start = sc.to_minutes(when.replace(tzinfo=sc.display_tz))
            venue = by_name.get(m[3]) if m[3] else None
            logged = m[1] == "VALID"
            row = {"run": name[:-5], "start": start, "venue": venue, "logged": logged}
            for b in S.BACKENDS:
                ok, secs = refs.verify(b, start, venue)
                row[f"{b}_agrees"] = ok == logged
                row[f"{b}_ms"] = round(secs * 1000, 3)
            rows.append(row)
        refs.sat.delete()
    agree = {b: sum(r[f"{b}_agrees"] for r in rows) for b in S.BACKENDS}
    print(f"  replayed {len(rows)} referee verdicts; agreement {agree}", flush=True)
    return rows


# --- part 3: scaling on generated schedules -----------------------------------------------------

OFFICES = [("blr_ec_office", "Asia/Kolkata"), ("blr_kor_office", "Asia/Kolkata"), ("bom_office", "Asia/Kolkata"),
           ("del_office", "Asia/Kolkata"), ("lon_office", "Europe/London")]


def generate(people: int, days: int, grid: int, seed: int) -> dict:
    """A random but realistic schedule: busy calendars across five offices and online."""
    rnd = random.Random(seed)
    persons = []
    for i in range(people):
        base, tz = OFFICES[i % len(OFFICES)]
        cal = []
        for d in range(days):
            if d % 7 >= 5:
                continue
            day = f"2026-11-{2 + d:02d}" if 2 + d <= 30 else f"2026-12-{2 + d - 30:02d}"
            for _ in range(rnd.randint(1, 3)):
                h = rnd.randint(9, 16)
                m = rnd.choice([0, 30])
                length = rnd.choice([30, 60, 90])
                end_h, end_m = divmod(h * 60 + m + length, 60)
                loc = base if rnd.random() < 0.8 else rnd.choice(OFFICES)[0]
                cal.append({"title": "Busy", "start": f"{day}T{h:02d}:{m:02d}", "end": f"{day}T{end_h:02d}:{end_m:02d}",
                            "location": loc})
        prefs = [{"type": "prefer_time_window", "start": rnd.choice(["09:00", "13:00"]),
                  "end": rnd.choice(["12:00", "17:00"]), "weight": rnd.randint(1, 3)}]
        if rnd.random() < 0.3:
            prefs.append({"type": "avoid_days", "days": [rnd.choice(["Mon", "Fri"])], "weight": 1})
        persons.append({"id": f"p{i}", "name": f"Person {i}", "timezone": tz, "base": base,
                        "working_hours": {"start": "09:00", "end": "17:00"}, "calendar": cal, "preferences": prefs})
    return {"name": f"generated {people}p x {days}d @ {grid}min", "timezone": "Asia/Kolkata",
            "geo": str(ROOT / "data" / "geo" / "world.json"),
            "horizon": {"start": "2026-11-02", "days": days}, "slot_minutes": grid,
            "meeting": {"title": "Generated", "duration_minutes": 30, "participants": [p["id"] for p in persons],
                        "venues": ["bom_office", "del_office", "blr_ec_office", "online"]},
            "people": persons}


SIZES = [(5, 5, 15), (10, 10, 15), (20, 10, 15), (20, 20, 15), (40, 20, 15), (40, 20, 10), (60, 30, 5)]
QUICK = [(5, 5, 15), (10, 10, 15), (20, 20, 15)]


def part_scaling(sizes, repeats: int) -> list[dict]:
    rows = []
    for people, days, grid in sizes:
        built = time.perf_counter()
        ms = MeetingSolver(scenario_from_dict(generate(people, days, grid, seed=people * 100 + days)))
        build_s = time.perf_counter() - built
        p = S.compile_problem(ms)
        truth = S.brute_solve(p)
        for b in S.BACKENDS:
            secs, ans = timed(lambda: S.solve(b, ms, p), repeats)
            row = {"people": people, "days": days, "grid": grid, "options": p.options, "hard_rules": len(p.hard),
                   "solver": b, "solve_ms": round(secs * 1000, 2), "best_ok": ans.rank == truth.rank,
                   "z3_build_ms": round(build_s * 1000, 1), "compile_ms": round(p.compile_s * 1000, 1),
                   "brute_ms": round(truth.seconds * 1000, 2)}
            row.update({k: v for k, v in ans.detail.items() if k in ("variables", "hard_clauses", "soft_clauses")})
            rows.append(row)
            print(f"  {people:3}p {days:3}d {grid:2}min {p.options:7} options  {b:6} {row['solve_ms']:9.1f} ms  "
                  f"best_ok={row['best_ok']}", flush=True)
    return rows


# --- writing results -----------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Rows back from a results CSV, with numbers and booleans restored."""
    def conv(x):
        if x in ("True", "False"):
            return x == "True"
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x
    with path.open(encoding="utf-8") as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(scen: list[dict], scale: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted({r["scenario"] for r in scen})
    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=SURFACE)
    width = 0.26
    for i, b in enumerate(S.BACKENDS):
        vals = [next(r["solve_ms"] for r in scen if r["scenario"] == n and r["solver"] == b) for n in names]
        ax.bar([x + (i - 1) * width for x in range(len(names))], vals, width, color=COLORS[b], label=S.LABELS[b],
               edgecolor=SURFACE, linewidth=1.5, hatch=HATCHES[b])
    ax.set_xticks(range(len(names)), [n[:2] for n in names], color=INK)
    ax.set_xlabel("Scenario", color=MUTED)
    ax.set_ylabel("Time to find the best slot (ms)", color=MUTED)
    ax.set_title("Our ten scenarios: every solver answers in milliseconds", loc="left", color=INK, fontsize=12,
                 fontweight="bold")
    _style(ax)
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "scenario_times.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=SURFACE)
    sizes = sorted({(r["people"], r["days"], r["grid"], r["options"]) for r in scale},
                   key=lambda t: (t[3], t[0], t[1]))
    for b in S.BACKENDS:
        ys = [next(r["solve_ms"] for r in scale if r["solver"] == b and (r["people"], r["days"], r["grid"]) == t[:3])
              for t in sizes]
        ax.plot(range(len(sizes)), ys, color=COLORS[b], linewidth=2, marker=MARKERS[b], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=S.LABELS[b])
    ax.set_xticks(range(len(sizes)), [f"{p}p, {d}d, {g}min\n{o:,} options" for p, d, g, o in sizes],
                  fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("Generated schedule: people, days, time grid (growing size)", color=MUTED)
    ax.set_ylabel("Time to find the best slot (ms, log)", color=MUTED)
    ax.set_title("Generated schedules: all solvers stay under one second", loc="left", color=INK,
                 fontsize=12, fontweight="bold")
    _style(ax)
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(scen, replay, scale) -> str:
    L = ["# Solver comparison", "", "Z3 (SMT), OR-Tools CP-SAT and PySAT RC2 (MaxSAT) as the referee, on the same "
         "compiled rules. Single-threaded; times are medians.", ""]
    L += ["## Our ten scenarios", "", "| Solver | Best slot correct | Median solve (ms) | Max solve (ms) | "
          "Impossible case: core size, minimal | Diagnose (ms) |", "|---|---|---|---|---|---|"]
    for b in S.BACKENDS:
        rs = [r for r in scen if r["solver"] == b]
        inf = [r for r in rs if not r["feasible"]]
        core = ", ".join(f"{r['core_size']} rules, {'minimal' if r['core_minimal'] else 'not minimal'}" for r in inf)
        diag = ", ".join(str(r["diagnose_ms"]) for r in inf)
        L.append(f"| {S.LABELS[b]} | {sum(r['best_ok'] for r in rs)}/{len(rs)} | "
                 f"{statistics.median(r['solve_ms'] for r in rs):.1f} | {max(r['solve_ms'] for r in rs):.1f} | "
                 f"{core} | {diag} |")
    L += ["", "## Replaying the hybrid's referee decisions", "",
          f"{len(replay)} verdicts from the 30 saved hybrid runs (proposals by the AI agents) re-checked.", "",
          "| Solver | Verdicts matching the log | Median check (ms) |", "|---|---|---|"]
    for b in S.BACKENDS:
        L.append(f"| {S.LABELS[b]} | {sum(r[f'{b}_agrees'] for r in replay)}/{len(replay)} | "
                 f"{statistics.median(r[f'{b}_ms'] for r in replay):.2f} |")
    L += ["", "## Scaling on generated schedules", "",
          "| People | Days | Grid (min) | Options | Hard rules | " + " | ".join(S.LABELS[b] + " (ms)" for b in S.BACKENDS)
          + " | All correct |", "|---" * (6 + len(S.BACKENDS)) + "|"]
    for size in sorted({(r["people"], r["days"], r["grid"]) for r in scale}, key=lambda s: (s[0] * s[1], -s[2])):
        rs = {r["solver"]: r for r in scale if (r["people"], r["days"], r["grid"]) == size}
        any_r = next(iter(rs.values()))
        L.append(f"| {size[0]} | {size[1]} | {size[2]} | {any_r['options']:,} | {any_r['hard_rules']} | "
                 + " | ".join(f"{rs[b]['solve_ms']:,.1f}" for b in S.BACKENDS)
                 + f" | {'yes' if all(r['best_ok'] for r in rs.values()) else 'NO'} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare Z3, CP-SAT and MaxSAT as the referee.")
    ap.add_argument("--quick", action="store_true", help="small scaling sizes only")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--charts-only", action="store_true", help="redraw charts and summary from the saved CSVs")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.charts_only:
        scen, replay, scale = (read_csv(OUT / f"{n}.csv") for n in ("scenarios", "replay", "scaling"))
        (OUT / "summary.md").write_text(summary(scen, replay, scale), encoding="utf-8")
        charts(scen, scale)
        print(f"Redrew charts in {OUT}")
        return 0
    print("Part 1: our scenarios", flush=True)
    scen = part_scenarios(args.repeats)
    print("Part 2: replaying the hybrid's referee decisions", flush=True)
    replay = part_replay()
    print("Part 3: scaling", flush=True)
    scale = part_scaling(QUICK if args.quick else SIZES, max(1, args.repeats // 2))
    write_csv(OUT / "scenarios.csv", scen)
    write_csv(OUT / "replay.csv", replay)
    write_csv(OUT / "scaling.csv", scale)
    (OUT / "summary.md").write_text(summary(scen, replay, scale), encoding="utf-8")
    charts(scen, scale)
    print(f"Wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
