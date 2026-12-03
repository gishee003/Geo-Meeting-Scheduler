"""Demo app for the viva.

    .venv\\Scripts\\streamlit run app.py

Pick a scenario and a system, then replay a saved run (works offline) or run a
negotiation live. The Showcase tab compares AI alone, solver alone and AI +
solver; the Import tab loads a new schedule from an Excel workbook.
"""

import hashlib

import matplotlib.pyplot as plt
import streamlit as st

from scheduler import importer, solvers, ui
from scheduler.env import load_dotenv
from scheduler.llm import LLMError

st.set_page_config(page_title="Geo-Aware Meeting Scheduler", page_icon="📅", layout="wide")
load_dotenv(ui.ROOT / ".env")

AVATARS = {"Mediator": "🧭", "Referee": "⚖️"}
SHOWCASE_DEFAULT = "10_notes_and_time_zones"


@st.cache_resource
def all_scenarios():
    return ui.list_scenarios()


@st.cache_resource
def scenario(stem):
    return ui.load(stem)


def show_entry(e):
    with st.chat_message(e.speaker, avatar=AVATARS.get(e.speaker, "🧑‍💼")):
        if e.kind == "referee":
            if e.text.startswith(("INVALID", "NO VALID")):
                st.error(f"**Referee:** {e.text}")
            elif e.text.startswith("VALID"):
                st.success(f"**Referee:** {e.text}")
            else:
                st.info(f"**Referee:** {e.text}")
        else:
            st.markdown(f"**{e.speaker}:** {e.text}")


def show_figure(fig):
    if fig is not None:
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def show_verdict(sc, status, start, venue, compact=False):
    """The solver's final word on a result, checked against what people really need."""
    check = ui.final_check(sc, start, venue)
    if check.verdict is not None:
        slot = ui.slot_text(sc, start, venue)
        if check.verdict.valid:
            st.success(f"✅ **Valid meeting:** {slot}")
        else:
            st.error(f"❌ **Invalid meeting:** {slot}. It cannot actually happen.")
        if not compact:
            st.code(check.explanation, language=None)
    elif status == "impossible":
        st.warning("⚖️ **Proved impossible:** no slot satisfies everyone's must-follow rules.")
    else:
        msg = f"⏹️ **No meeting** (status: {status})."
        if check.best:
            msg += f" Yet a valid slot exists: {ui.slot_text(sc, check.best.start, check.best.venue)}."
        st.warning(msg)
    if check.best and not compact:
        st.info(f"Solver's best slot for comparison: {ui.slot_text(sc, check.best.start, check.best.venue)} "
                f"(preference score {check.best.verdict.score}/{check.max_score})")
    return check


# --- sidebar --------------------------------------------------------------------------

scenarios = all_scenarios()
labels = {stem: f"{stem[:2]} · {name} ({tier})" for stem, name, tier in scenarios}

st.sidebar.title("📅 Meeting scheduler")
stem = st.sidebar.selectbox("Scenario", [s for s, _, _ in scenarios], format_func=labels.get)
mode = st.sidebar.radio("System", list(ui.MODES), format_func=ui.MODES.get)
source = st.sidebar.radio("Source", ["Replay a saved run (works offline)", "Run live now"])

run_path, specs, max_rounds = None, [], 8
if source.startswith("Replay"):
    paths = ui.saved_runs(stem, mode)
    if paths:
        run_path = st.sidebar.selectbox("Saved run", paths, format_func=lambda p: p.stem.split("__")[-1].replace("r", "Run "))
    else:
        st.sidebar.info("No saved run for this choice. Switch to 'Run live now'.")
else:
    if mode in ui.LLM_MODES:
        chosen = st.sidebar.multiselect("AI providers (in fallback order)", list(ui.PROVIDERS),
                                        default=list(ui.PROVIDERS))
        specs = [ui.PROVIDERS[c] for c in chosen]
        st.sidebar.caption("Gemini needs GEMINI_API_KEY in .env. Ollama runs on this laptop.")
    max_rounds = st.sidebar.slider("Maximum rounds", 2, 12, 8)
start_clicked = st.sidebar.button("▶ Start", type="primary", width="stretch",
                                  disabled=source.startswith("Replay") and run_path is None)

sc = scenario(stem)
key = (stem, mode, source, str(run_path))
if st.session_state.get("run", {}).get("key") != key:
    st.session_state.run = {"key": key}
run = st.session_state.run

st.title(sc.name)
st.caption(sc.description)

tab_scn, tab_neg, tab_res, tab_show, tab_p4, tab_imp, tab_solv = st.tabs(
    ["1 · Scenario", "2 · Negotiation", "3 · Result", "4 · Showcase: AI alone vs AI + solver", "5 · Phase 4 results",
     "6 · Import a schedule", "7 · Compare solvers"])

# --- 1. scenario ------------------------------------------------------------------------

with tab_scn:
    m = sc.meeting
    st.markdown(f"**Meeting:** {m.title}, {m.duration} min, over {sc.horizon_days} days from "
                f"{sc.to_datetime(0):%a %d %b %Y}")
    if sc.geo_enabled:
        st.markdown("**Candidate venues:** " + ", ".join(sc.location_name(v) for v in m.venues))
    st.dataframe(ui.people_rows(sc), width="stretch", hide_index=True)
    st.subheader("Calendars")
    show_figure(ui.calendar_figure(sc))
    if sc.geo_enabled:
        st.subheader("Where everyone is based")
        show_figure(ui.map_figure(sc))

# --- 2. negotiation ---------------------------------------------------------------------

with tab_neg:
    if start_clicked:
        run.update(entries=[], done=False)
        if source.startswith("Replay"):
            row, entries = ui.load_saved(run_path)
            for e in entries:
                show_entry(e)
            start = int(row["start"]) if row["start"] not in (None, "") else None
            run.update(entries=entries, status=row["status"], start=start, venue=row["venue"],
                       rounds=row["rounds"], caught=row["invalid_caught"], calls=row["llm_calls"], done=True)
        else:
            def on_post(e):
                run["entries"].append(e)
                show_entry(e)

            try:
                with st.spinner("Negotiating..."):
                    out, llm = ui.run_live(sc, mode, specs, max_rounds, on_post)
                run.update(status=out.status, start=out.start, venue=out.venue, rounds=out.rounds,
                           caught=out.invalid_caught, calls=llm.usage.calls if llm else 0, done=True,
                           error=out.error)
                if out.error:
                    st.error(out.error)
            except (LLMError, ValueError) as e:
                st.error(str(e))
    elif run.get("done"):
        for e in run["entries"]:
            show_entry(e)
    else:
        st.info("Choose a scenario and system in the sidebar, then press ▶ Start.")
    if run.get("done") and mode == "solver_only":
        st.info("Solver only: there is no conversation. The solver computed the answer directly; see the Result tab.")

# --- 3. result ----------------------------------------------------------------------------

with tab_res:
    if not run.get("done"):
        st.info("Run or replay a negotiation first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Outcome", run["status"])
        c2.metric("Rounds", run["rounds"])
        c3.metric("Invalid proposals caught", run["caught"])
        c4.metric("AI calls", run["calls"])
        check = show_verdict(sc, run["status"], run["start"], run["venue"])
        st.subheader("Calendar with the meeting")
        valid = check.verdict.valid if check.verdict else True
        show_figure(ui.calendar_figure(sc, run["start"], run["venue"], valid))
        if sc.geo_enabled and run["venue"]:
            st.subheader("Travel")
            show_figure(ui.map_figure(sc, run["venue"]))

# --- 4. showcase ----------------------------------------------------------------------------

with tab_show:
    st.markdown("The same scenario solved three ways, all saved runs from the Phase 4 experiment with the same AI "
                "model (Gemini Flash-Lite). **AI alone:** agents negotiate with nobody checking. **Solver alone:** "
                "computes the answer but cannot read plain English. **AI + solver:** the AI understands people, "
                "the solver checks every proposal.")
    stems = [s for s, _, _ in scenarios]
    show_stem = st.selectbox("Showcase scenario", stems, index=stems.index(SHOWCASE_DEFAULT),
                             format_func=labels.get, key="showcase")
    ssc = scenario(show_stem)
    columns = st.columns(3)
    panels = (("llm_only", "🤖 AI alone"), ("solver_only", "⚖️ Solver alone"), ("hybrid", "🤖 + ⚖️ AI + solver (ours)"))
    for col, (system, title) in zip(columns, panels):
        with col:
            st.subheader(title)
            paths = ui.saved_runs(show_stem, system)
            if not paths:
                st.info("No saved run.")
                continue
            # Prefer a run that shows each single approach's typical failure.
            chosen = paths[0]
            if system != "hybrid":
                chosen = next((p for p in paths if ui.load_saved(p)[0]["unsafe"]), paths[0])
            row, entries = ui.load_saved(chosen)
            start = int(row["start"]) if row["start"] not in (None, "") else None
            show_verdict(ssc, row["status"], start, row["venue"], compact=True)
            if system == "solver_only":
                st.caption("No conversation: the solver computed this slot directly from the formal rules. "
                           "It never saw anything written only in plain English.")
                notes = [f"{p.name}: \"{n}\"" for p in ssc.participants() for n in p.notes]
                if notes:
                    st.markdown("**Notes the solver could not read:**\n\n" + "\n\n".join(f"- {n}" for n in notes))
                continue
            with st.container(height=520):
                for e in entries:
                    show_entry(e)

# --- 5. phase 4 results --------------------------------------------------------------------

with tab_p4:
    summary = ui.phase4_summary(stem)
    if summary:
        st.markdown(f"**This scenario** across all Phase 4 runs:")
        st.dataframe(summary, width="stretch", hide_index=True)
    st.markdown("**All scenarios** (72 runs; details in `results/summary.md`):")
    charts = ui.RESULTS_DIR / "charts"
    for name in ("outcomes.png", "llm_calls.png", "preferences.png"):
        if (charts / name).exists():
            st.image(str(charts / name), width="stretch")

# --- 6. import a schedule ---------------------------------------------------------------------

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
IMPORT_PANELS = (("llm_only", "🤖 AI alone"), ("solver_only", "⚖️ Solver alone"),
                 ("hybrid", "🤖 + ⚖️ AI + solver (ours)"))


def show_import_run(isc, mode, run):
    show_verdict(isc, run["status"], run["start"], run["venue"], compact=True)
    if mode == "solver_only":
        st.caption("No conversation: computed directly from the formal rules (plain-English notes are not read).")
        return
    with st.container(height=420):
        for e in run["entries"]:
            show_entry(e)


with tab_imp:
    st.markdown(
        "Load a new schedule from Excel. Download the template, fill it in (one sheet each for the meeting, the "
        "people, their calendars, rules and plain-English notes), and upload it here. Cities are looked up "
        "offline: coordinates, time zone and nearest airport. Routes with no timetable get **estimated** flights.")
    d1, d2 = st.columns(2)
    d1.download_button("⬇ Blank template", (importer.TEMPLATE_DIR / "schedule_template.xlsx").read_bytes(),
                       "schedule_template.xlsx", mime=XLSX, width="stretch")
    d2.download_button("⬇ Filled example (Chennai, Bengaluru, Singapore)",
                       (importer.TEMPLATE_DIR / "example_schedule.xlsx").read_bytes(),
                       "example_schedule.xlsx", mime=XLSX, width="stretch")
    upload = st.file_uploader("Upload a filled schedule (.xlsx)", type=["xlsx"], key="upload")

    if upload is not None:
        raw = upload.getvalue()
        digest = hashlib.sha1(raw).hexdigest()
        if st.session_state.get("imp_digest") != digest:
            st.session_state.update(imp_digest=digest, imp=importer.import_workbook(raw), imp_runs={})
        res = st.session_state.imp

        for msg in res.errors:
            st.error(msg)
        for msg in res.warnings:
            st.warning(msg)
        for msg in res.info:
            st.info(msg)
        if res.new_places:
            st.markdown("**New places looked up** (check these are right)")
            st.dataframe(res.new_places, width="stretch", hide_index=True)
        if res.estimated_flights:
            st.markdown("**Estimated flights**: no timetable was given for these routes, so daily flights were "
                        "estimated from the distance. Add real ones in the Flights sheet if needed.")
            st.dataframe(res.estimated_flights, width="stretch", hide_index=True)

        if res.ok:
            isc = res.scenario
            st.subheader(isc.name)
            st.dataframe(ui.people_rows(isc), width="stretch", hide_index=True)
            show_figure(ui.calendar_figure(isc))
            if isc.geo_enabled:
                show_figure(ui.map_figure(isc))

            st.subheader("Compare the three approaches on this schedule")
            chosen = st.multiselect("AI providers (in fallback order)", list(ui.PROVIDERS),
                                    default=list(ui.PROVIDERS), key="imp_providers")
            imp_specs = [ui.PROVIDERS[c] for c in chosen]
            runs = st.session_state.imp_runs
            cols = st.columns(3)
            if st.button("▶ Run all three", type="primary", key="imp_run"):
                runs.clear()
                for col, (mode, title) in zip(cols, IMPORT_PANELS):
                    with col:
                        st.subheader(title)
                        entries = []
                        box = st.container(height=420)

                        def on_post(e, entries=entries, box=box):
                            entries.append(e)
                            with box:
                                show_entry(e)

                        try:
                            with st.spinner("Working..."):
                                out, _ = ui.run_live(isc, mode, imp_specs, 8, on_post)
                        except (LLMError, ValueError) as e:
                            st.error(str(e))
                            continue
                        runs[mode] = {"status": out.status, "start": out.start, "venue": out.venue,
                                      "entries": entries}
                        show_verdict(isc, out.status, out.start, out.venue, compact=True)
            elif runs:
                for col, (mode, title) in zip(cols, IMPORT_PANELS):
                    with col:
                        st.subheader(title)
                        if mode in runs:
                            show_import_run(isc, mode, runs[mode])
            if any(p.notes for p in isc.participants()):
                st.caption("Plain-English notes cannot be checked automatically: verdicts above check the formal "
                           "rules. Read the hybrid's translated rules in its conversation.")

            st.subheader("Keep this schedule")
            name = st.text_input("Save as", value=importer.slug(isc.name), key="imp_name")
            if st.button("💾 Save as a scenario", key="imp_save"):
                path = importer.save(res, name)
                all_scenarios.clear()
                st.success(f"Saved to {path.relative_to(ui.ROOT)}. Reload the page to pick it in the sidebar; "
                           f"it can also be used by the experiment runner.")


# --- 7. compare solvers ------------------------------------------------------------------------

with tab_solv:
    st.markdown(
        "The referee can be any exact solver. Here three different families solve the **same rules** for the "
        "scenario in the sidebar: **Z3** (SMT, our referee), **OR-Tools CP-SAT** (constraint programming) and "
        "**PySAT RC2** (MaxSAT, pure SAT). A brute-force search checks that each answer is the best one. "
        "Plain-English notes are not read here: this is the solver-only role.")
    if st.button("▶ Run all three solvers on this scenario", type="primary", key="solv_run"):
        ms = ui.MeetingSolver(sc)
        prob = solvers.compile_problem(ms, sc.name)
        truth = solvers.brute_solve(prob)
        rows = []
        for b in solvers.BACKENDS:
            ans = solvers.solve(b, ms, prob)
            row = {"Solver": solvers.LABELS[b], "Time (ms)": round(ans.seconds * 1000, 2),
                   "Same best answer as brute force": "yes" if ans.rank == truth.rank else "NO"}
            if ans.option is not None:
                k, v = ans.option
                row["Best slot"] = ui.slot_text(sc, k * prob.grid, prob.venues[v])
            else:
                core = solvers.diagnose(b, ms, prob)
                row["Best slot"] = "none: proved impossible"
                row["Clashing rules"] = "; ".join(next(r.text for r in prob.hard if r.id == i) for i in core.rules)
                row["Minimal"] = "yes" if solvers.is_minimal_core(prob, core.rules) else "no"
            rows.append(row)
        st.caption(f"{prob.options:,} time-slot x venue options, {len(prob.hard)} hard rules, "
                   f"{len(prob.soft)} preferences. Rules compiled for CP-SAT and MaxSAT in "
                   f"{prob.compile_s * 1000:.0f} ms.")
        st.dataframe(rows, width="stretch", hide_index=True)

    bench = ui.RESULTS_DIR / "solvers"
    if (bench / "summary.md").exists():
        st.subheader("Benchmark results (all scenarios, replayed referee verdicts, scaling)")
        st.markdown((bench / "summary.md").read_text(encoding="utf-8").split("\n", 2)[2])
        for name in ("scenario_times.png", "scaling.png"):
            if (bench / name).exists():
                st.image(str(bench / name), width="stretch")
