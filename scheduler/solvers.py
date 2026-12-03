"""Three interchangeable referee solvers, compared on the same problems.

  z3        SMT (our original referee): MeetingSolver's own formulas, Optimize + unsat cores
  cpsat     Google OR-Tools CP-SAT: integer start and venue, allowed domains per rule
  maxsat    PySAT RC2 (weighted MaxSAT) over one boolean per (time slot, venue);
            impossibility explained with a SAT solver's assumption cores (CaDiCaL)

Every backend answers the referee's two search questions:
  solve()     the best slot: fewest missed preference weight, then least total travel,
              then earliest (the same order MeetingSolver.suggest uses)
  diagnose()  if no slot exists, a minimal set of clashing hard rules

The problem is first compiled into a solver-neutral form: for every rule, the set
of (slot index, venue) options it allows, stored as integer intervals. The
compiler reads each rule's Z3 formula, finds the points where it can change
truth value, and evaluates it once per segment - so CP-SAT and MaxSAT receive
exactly the rules Z3 enforces. A brute-force search over the same form gives the
ground truth.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass, field

import z3

from .solver import MeetingSolver

BACKENDS = ("z3", "cpsat", "maxsat")
LABELS = {"z3": "Z3 (SMT)", "cpsat": "OR-Tools CP-SAT", "maxsat": "PySAT RC2 (MaxSAT)", "brute": "Brute force"}

Intervals = list[tuple[int, int]]   # inclusive slot-index ranges, sorted, disjoint


# --- compiling a Z3 rule into allowed slot intervals -------------------------------------------

class _Compiler:
    """Turns a formula over S (start minute) and V (venue index) into Python and finds its breakpoints."""

    def __init__(self, S, V, duration: int):
        self.S, self.V = S, V
        self.thresholds: list[int] = []

    def linear(self, e):
        """(coefficient of S, coefficient of V, constant) for a linear integer term."""
        if z3.is_int_value(e):
            return 0, 0, e.as_long()
        if z3.eq(e, self.S):
            return 1, 0, 0
        if self.V is not None and z3.eq(e, self.V):
            return 0, 1, 0
        if z3.is_add(e):
            parts = [self.linear(c) for c in e.children()]
            return tuple(sum(p[i] for p in parts) for i in range(3))
        if z3.is_sub(e):
            a, b = (self.linear(c) for c in e.children())
            return a[0] - b[0], a[1] - b[1], a[2] - b[2]
        if z3.is_mul(e):
            a, b = (self.linear(c) for c in e.children())
            if a[0] == a[1] == 0:
                return a[2] * b[0], a[2] * b[1], a[2] * b[2]
            if b[0] == b[1] == 0:
                return b[2] * a[0], b[2] * a[1], b[2] * a[2]
        if z3.is_app_of(e, z3.Z3_OP_UMINUS):
            a = self.linear(e.children()[0])
            return -a[0], -a[1], -a[2]
        raise ValueError(f"unsupported term: {e}")

    def build(self, e):
        """Python function (s, v) -> bool for a formula, recording S thresholds."""
        if z3.is_true(e):
            return lambda s, v: True
        if z3.is_false(e):
            return lambda s, v: False
        kids = e.children()
        if z3.is_and(e):
            fs = [self.build(k) for k in kids]
            return lambda s, v: all(f(s, v) for f in fs)
        if z3.is_or(e):
            fs = [self.build(k) for k in kids]
            return lambda s, v: any(f(s, v) for f in fs)
        if z3.is_not(e):
            f = self.build(kids[0])
            return lambda s, v: not f(s, v)
        if z3.is_implies(e):
            a, b = self.build(kids[0]), self.build(kids[1])
            return lambda s, v: (not a(s, v)) or b(s, v)
        ops = {z3.Z3_OP_LE: lambda x: x <= 0, z3.Z3_OP_LT: lambda x: x < 0, z3.Z3_OP_GE: lambda x: x >= 0,
               z3.Z3_OP_GT: lambda x: x > 0, z3.Z3_OP_EQ: lambda x: x == 0, z3.Z3_OP_DISTINCT: lambda x: x != 0}
        kind = e.decl().kind()
        if kind in ops:
            a, b = (self.linear(k) for k in kids)
            cs, cv, c0 = a[0] - b[0], a[1] - b[1], a[2] - b[2]       # cs*S + cv*V + c0  op  0
            if cs:
                self.thresholds.append(-c0 // cs)
            test = ops[kind]
            return lambda s, v: test(cs * s + cv * (v or 0) + c0)
        raise ValueError(f"unsupported formula: {e.decl()}")


def _to_intervals(flags: list[bool], starts: list[int], K: int) -> Intervals:
    out = []
    for i, ok in enumerate(flags):
        if not ok:
            continue
        a, b = starts[i], (starts[i + 1] - 1 if i + 1 < len(starts) else K - 1)
        if out and out[-1][1] == a - 1:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _contains(iv: Intervals, k: int) -> bool:
    i = bisect.bisect_right(iv, (k, float("inf"))) - 1
    return i >= 0 and iv[i][0] <= k <= iv[i][1]


def _intersect(a: Intervals, b: Intervals) -> Intervals:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


@dataclass
class Rule:
    id: str
    text: str
    weight: int
    allowed: list[Intervals]   # per venue


@dataclass
class Problem:
    name: str
    K: int                     # number of slot indices (start = k * grid)
    grid: int
    venues: list[str | None]
    hard: list[Rule]
    soft: list[Rule]
    travel: list[int]          # total one-way travel per venue (objective's second level)
    compile_s: float = 0.0

    @property
    def options(self) -> int:
        return self.K * len(self.venues)

    def holds(self, rule: Rule, k: int, v: int) -> bool:
        return _contains(rule.allowed[v], k)

    def rank(self, k: int, v: int) -> tuple[int, int, int]:
        missed = sum(r.weight for r in self.soft if not self.holds(r, k, v))
        return missed, self.travel[v], k

    def feasible(self, rules: list[Rule] | None = None) -> list[Intervals]:
        """Per venue, the slots allowed by every given hard rule."""
        rules = self.hard if rules is None else rules
        out = []
        for v in range(len(self.venues)):
            cur = [(0, self.K - 1)]
            for r in rules:
                cur = _intersect(cur, r.allowed[v])
                if not cur:
                    break
            out.append(cur)
        return out


def compile_problem(ms: MeetingSolver, name: str = "") -> Problem:
    """Solver-neutral form of a MeetingSolver's rules (slot grid enforced by indexing)."""
    began = time.perf_counter()
    sc = ms.sc
    grid, D = sc.slot_minutes, ms.D
    K = sc.horizon_end // grid
    nV = len(ms.venues) if ms.geo else 1

    def compile_rule(c) -> Rule:
        comp = _Compiler(ms.S, ms.V, D)
        f = comp.build(c.expr)
        cand = {0}
        for t in comp.thresholds:
            for p in (t - 1, t, t + 1):
                for kk in (p // grid, p // grid + 1):
                    if 0 <= kk < K:
                        cand.add(kk)
        starts = sorted(cand)
        allowed = [_to_intervals([f(k * grid, v if ms.geo else None) for k in starts], starts, K) for v in range(nV)]
        return Rule(c.id, c.text, c.weight, allowed)

    hard = [compile_rule(c) for c in ms.hard if c.id != "slot_grid"]
    soft = [compile_rule(c) for c in ms.soft]
    if ms.geo:
        if sc.meeting.travel_objective != "total":
            raise ValueError("solver comparison supports the 'total' travel objective")
        travel = [sum(costs[i] for costs in ms.cost.values()) for i in range(nV)]
    else:
        travel = [0]
    venues = list(ms.venues) if ms.geo else [None]
    return Problem(name or sc.name, K, grid, venues, hard, soft, travel, time.perf_counter() - began)


# --- answers ---------------------------------------------------------------------------------

@dataclass
class Answer:
    backend: str
    option: tuple[int, int] | None       # (slot index, venue index), None if no slot
    rank: tuple[int, int, int] | None
    seconds: float
    detail: dict = field(default_factory=dict)


@dataclass
class Core:
    backend: str
    rules: list[str]                     # ids of a minimal set of clashing hard rules
    seconds: float


def _weights(p: Problem) -> tuple[int, int]:
    """Big-M weights so (missed preference weight, travel, slot) is minimised lexicographically."""
    m2 = p.K                                  # slot index < K
    m1 = m2 * (max(p.travel) + 1)             # travel * m2 + slot < m1
    return m1, m2


# --- brute force (ground truth) ----------------------------------------------------------------

def brute_solve(p: Problem) -> Answer:
    began = time.perf_counter()
    best = None
    for v, ivs in enumerate(p.feasible()):
        for a, b in ivs:
            for k in range(a, b + 1):
                r = p.rank(k, v)
                if best is None or r < best[0]:
                    best = (r, (k, v))
    if best is None:
        return Answer("brute", None, None, time.perf_counter() - began)
    return Answer("brute", best[1], best[0], time.perf_counter() - began)


def brute_feasible(p: Problem, rule_ids: set[str]) -> bool:
    return any(p.feasible([r for r in p.hard if r.id in rule_ids]))


def is_minimal_core(p: Problem, ids: list[str]) -> bool:
    """Infeasible together, feasible once any single rule is removed."""
    s = set(ids)
    return not brute_feasible(p, s) and all(brute_feasible(p, s - {i}) for i in s)


# --- Z3 (our referee) --------------------------------------------------------------------------

def z3_solve(ms: MeetingSolver, p: Problem) -> Answer:
    began = time.perf_counter()
    best = ms.suggest(1)
    secs = time.perf_counter() - began
    if not best:
        return Answer("z3", None, None, secs)
    o = best[0]
    k, v = o.start // p.grid, (ms.venues.index(o.venue) if ms.geo else 0)
    return Answer("z3", (k, v), p.rank(k, v), secs)


def z3_diagnose(ms: MeetingSolver) -> Core:
    began = time.perf_counter()
    d = ms.diagnose()
    return Core("z3", [c.id for c in d.conflict], time.perf_counter() - began)


# --- OR-Tools CP-SAT -----------------------------------------------------------------------------

def _cp_model(p: Problem, objective: bool):
    from ortools.sat.python import cp_model
    from ortools.util.python.sorted_interval_list import Domain

    m = cp_model.CpModel()
    k = m.NewIntVar(0, p.K - 1, "k")
    at = [m.NewBoolVar(f"venue{i}") for i in range(len(p.venues))]
    m.AddExactlyOne(at)

    def require(rule: Rule, lit):
        for i, ivs in enumerate(rule.allowed):
            if ivs:
                m.AddLinearExpressionInDomain(k, Domain.FromIntervals([list(x) for x in ivs])).OnlyEnforceIf([at[i], lit])
            else:
                m.AddBoolOr([at[i].Not(), lit.Not()])

    sel = {}
    for r in p.hard:
        sel[r.id] = m.NewBoolVar(r.id)
        require(r, sel[r.id])
    if objective:
        for lit in sel.values():
            m.Add(lit == 1)
        m1, m2 = _weights(p)
        sat = []
        for r in p.soft:
            lit = m.NewBoolVar(r.id)
            require(r, lit)
            sat.append((r.weight, lit))
        m.Minimize(sum(m1 * w * (1 - lit) for w, lit in sat)
                   + sum(m2 * p.travel[i] * at[i] for i in range(len(at))) + k)
    return m, k, at, sel


def _cp_solver():
    from ortools.sat.python import cp_model

    s = cp_model.CpSolver()
    s.parameters.num_workers = 1          # single-threaded, like the other two
    return s


def cpsat_solve(p: Problem) -> Answer:
    from ortools.sat.python import cp_model

    began = time.perf_counter()
    m, k, at, _ = _cp_model(p, objective=True)
    s = _cp_solver()
    status = s.Solve(m)
    secs = time.perf_counter() - began
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Answer("cpsat", None, None, secs)
    kk, vv = s.Value(k), next(i for i, b in enumerate(at) if s.Value(b))
    return Answer("cpsat", (kk, vv), p.rank(kk, vv), secs, {"status": s.StatusName(status)})


def cpsat_diagnose(p: Problem) -> Core:
    """Assumption core from CP-SAT, then deletion-minimised (CP-SAT's core is not minimal)."""
    from ortools.sat.python import cp_model

    began = time.perf_counter()
    m, _, _, sel = _cp_model(p, objective=False)
    s = _cp_solver()

    def infeasible(ids):
        m.ClearAssumptions()
        m.AddAssumptions([sel[i] for i in ids])
        return s.Solve(m) == cp_model.INFEASIBLE

    if not infeasible(list(sel)):
        return Core("cpsat", [], time.perf_counter() - began)
    by_index = {sel[i].Index(): i for i in sel}
    core = [by_index[i] for i in s.SufficientAssumptionsForInfeasibility()]
    for rid in list(core):
        trial = [c for c in core if c != rid]
        if infeasible(trial):
            core = trial
    return Core("cpsat", core, time.perf_counter() - began)


# --- PySAT MaxSAT --------------------------------------------------------------------------------

def _var(p: Problem, k: int, v: int) -> int:
    return 1 + v * p.K + k


def maxsat_solve(p: Problem) -> Answer:
    """Weighted MaxSAT: one boolean per (slot, venue); exactly one is chosen."""
    from pysat.card import CardEnc, EncType
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF

    began = time.perf_counter()
    n = p.options
    w = WCNF()
    card = CardEnc.equals(lits=list(range(1, n + 1)), bound=1, top_id=n, encoding=EncType.seqcounter)
    w.extend(card.clauses)
    feasible = p.feasible()
    forbidden = 0
    for v, ivs in enumerate(feasible):                       # hard rules: block every disallowed option
        k = 0
        for a, b in ivs + [(p.K, p.K)]:
            for kk in range(k, a):
                w.append([-_var(p, kk, v)])
                forbidden += 1
            k = b + 1
    m1, m2 = _weights(p)
    for r in p.soft:                                          # preference: chosen option lies in its set
        lits = [_var(p, k, v) for v, ivs in enumerate(r.allowed) for a, b in ivs for k in range(a, b + 1)]
        if lits:
            w.append(lits, weight=m1 * r.weight)
    for v, ivs in enumerate(feasible):                        # travel and time: paid by the chosen option
        for a, b in ivs:
            for k in range(a, b + 1):
                cost = m2 * p.travel[v] + k
                if cost:
                    w.append([-_var(p, k, v)], weight=cost)
    with RC2(w, solver="cadical153") as rc2:
        model = rc2.compute()
    secs = time.perf_counter() - began
    detail = {"variables": max(card.nv, n), "hard_clauses": len(w.hard), "soft_clauses": len(w.soft),
              "blocked_options": forbidden}
    if model is None:
        return Answer("maxsat", None, None, secs, detail)
    chosen = next(x for x in model if 0 < x <= n)
    kk, vv = (chosen - 1) % p.K, (chosen - 1) // p.K
    return Answer("maxsat", (kk, vv), p.rank(kk, vv), secs, detail)


def maxsat_diagnose(p: Problem) -> Core:
    """One selector per hard rule; assumption cores from CaDiCaL, deletion-minimised."""
    from pysat.card import CardEnc, EncType
    from pysat.solvers import Solver

    began = time.perf_counter()
    n = p.options
    card = CardEnc.atleast(lits=list(range(1, n + 1)), bound=1, top_id=n, encoding=EncType.seqcounter)
    clauses = list(card.clauses)
    top = max(card.nv, n)
    sel = {}
    for r in p.hard:
        top += 1
        sel[r.id] = top
        for v, ivs in enumerate(r.allowed):
            k = 0
            for a, b in ivs + [(p.K, p.K)]:
                for kk in range(k, a):
                    clauses.append([-top, -_var(p, kk, v)])
                k = b + 1
    by_lit = {lit: rid for rid, lit in sel.items()}
    with Solver(name="cadical153", bootstrap_with=clauses) as s:
        if s.solve(assumptions=list(sel.values())):
            return Core("maxsat", [], time.perf_counter() - began)
        core = [by_lit[l] for l in s.get_core()]
        for rid in list(core):
            trial = [c for c in core if c != rid]
            if not s.solve(assumptions=[sel[c] for c in trial]):
                core = trial
    return Core("maxsat", core, time.perf_counter() - began)


# --- one entry point -----------------------------------------------------------------------------

def solve(backend: str, ms: MeetingSolver, p: Problem) -> Answer:
    return {"z3": lambda: z3_solve(ms, p), "cpsat": lambda: cpsat_solve(p),
            "maxsat": lambda: maxsat_solve(p)}[backend]()


def diagnose(backend: str, ms: MeetingSolver, p: Problem) -> Core:
    return {"z3": lambda: z3_diagnose(ms), "cpsat": lambda: cpsat_diagnose(p),
            "maxsat": lambda: maxsat_diagnose(p)}[backend]()
