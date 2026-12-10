"""
Mutagym GA lab - experiment with the genetic algorithm and KNN directly (no LLM).

Run with:   streamlit run ga_lab.py
"""

import altair as alt
import pandas as pd
import streamlit as st

from exercises import EQUIPMENT, MUSCLE_GROUPS
from knn import nearest_neighbours
from planner_ga import GOALS, LEVELS, WEIGHTS, UserProfile, WorkoutGA, day_label

st.set_page_config(page_title="Mutagym GA lab", page_icon="🏋️", layout="wide")

st.title("🧬 Mutagym GA lab")
st.caption("Your AI workout planner. A genetic algorithm evolves a weekly training plan that fits your goal, "
           "level, time and equipment.")

# --------------------------------------------------------------------------- inputs
with st.sidebar:
    st.header("Your profile")
    goal = st.selectbox("Goal", list(GOALS), index=1)
    level = st.selectbox("Experience level", list(LEVELS))
    days = st.slider("Training days per week", 2, 6, 3)
    minutes = st.slider("Minutes per session", 30, 120, 60, step=5)
    equipment = st.multiselect("Equipment you have", EQUIPMENT,
                               default=["bodyweight", "dumbbells"])
    focus = st.multiselect("Muscles to focus on (optional)", MUSCLE_GROUPS)

    with st.expander("Genetic algorithm settings"):
        population = st.slider("Population size", 20, 300, 120, step=10)
        generations = st.slider("Generations", 10, 400, 150, step=10)
        mutation = st.slider("Mutation rate", 0.0, 0.5, 0.08, step=0.01)
        seed_text = st.text_input("Random seed (empty = different every run)", "")

    run = st.button("Generate my plan", type="primary", width="stretch")

# --------------------------------------------------------------------------- run GA
if run:
    if not equipment:
        st.error("Pick at least one type of equipment (bodyweight counts!).")
        st.stop()
    profile = UserProfile(goal=goal, level=level, days=days, minutes=minutes,
                          equipment=tuple(equipment), focus=tuple(focus))
    seed = int(seed_text) if seed_text.strip().isdigit() else None
    try:
        ga = WorkoutGA(profile, population_size=population, generations=generations,
                       mutation_rate=mutation, seed=seed)
    except ValueError as err:
        st.error(str(err))
        st.stop()

    bar = st.progress(0, text="Evolving plans...")
    result = ga.run(on_generation=lambda g, n: bar.progress(g / n, text=f"Generation {g}/{n}"))
    bar.empty()
    with st.spinner("Running random search for comparison..."):
        rs_best, rs_history = ga.random_search()
    st.session_state["result"] = result
    st.session_state["ga"] = ga
    st.session_state["random_search"] = (rs_best, rs_history)
    st.session_state["original_fitness"] = result.fitness
    st.session_state.pop("swap_msg", None)
    st.session_state["ga_info"] = (len(ga.pool), ga.slots, ga.genome_length)

# --------------------------------------------------------------------------- output
if "result" not in st.session_state:
    st.info("Fill in your profile on the left and press **Generate my plan**.")
else:
    result = st.session_state["result"]
    pool_size, slots, genome_length = st.session_state["ga_info"]

    for w in result.warnings:
        st.warning(w)

    c1, c2, c3 = st.columns(3)
    c1.metric("Plan fitness", f"{result.fitness} / 100",
              f"{result.fitness - result.random_baseline:+.1f} vs random plans")
    c2.metric("Average random plan", f"{result.random_baseline} / 100")
    c3.metric("Possible plans", f"{float(pool_size) ** genome_length:.1e}",
              help=f"{pool_size} exercises available to you, to the power of {genome_length} slots in the week: far too many to try them all.")

    tab_plan, tab_ai, tab_how = st.tabs(["📅 Weekly plan", "📈 How the AI did", "🧬 How it works"])

    with tab_plan:
        cols = st.columns(min(len(result.plan), 3))
        for i, day in enumerate(result.plan):
            with cols[i % len(cols)]:
                st.subheader(f"Day {i + 1}: {day_label(day)}")
                df = pd.DataFrame({
                    "Exercise": [d["exercise"] for d in day],
                    "Sets × reps": [f'{d["sets"]} × {d["reps"]}' for d in day],
                })
                st.dataframe(df, hide_index=True, width="stretch")
                st.caption(f"Rest between sets: {day[0]['rest']}")
        st.caption("Start every session with 5-10 minutes of warm-up. Leave at least one rest "
                   "day between sessions when you can. Increase weight or reps a little each "
                   "week once all sets feel controlled.")

        # ----- KNN swap ------------------------------------------------------
        st.divider()
        st.subheader("🔁 Swap an exercise")
        st.caption("Don't like an exercise, or does it hurt? K-Nearest Neighbours finds the "
                   "3 most similar exercises you can do: closest in muscle, movement pattern, "
                   "compound or isolation, difficulty and equipment.")
        ga = st.session_state["ga"]
        if "swap_msg" in st.session_state:
            st.success(st.session_state["swap_msg"])
        s1, s2 = st.columns(2)
        day_idx = s1.selectbox("Day", range(len(result.plan)),
                               format_func=lambda i: f"Day {i + 1}: {day_label(result.plan[i])}")
        day = result.plan[day_idx]
        old_name = s2.selectbox("Exercise to replace", [d["exercise"] for d in day])
        target = next(e for e in ga.pool if e.name == old_name)
        neighbours = nearest_neighbours(target, ga.pool, k=3,
                                        exclude=[d["exercise"] for d in day])
        if not neighbours:
            st.info("No other exercises available with your equipment and level.")
        else:
            st.dataframe(pd.DataFrame({
                "Similar exercise": [e.name for e, _ in neighbours],
                "Muscle": [e.muscle for e, _ in neighbours],
                "Equipment": [e.equipment for e, _ in neighbours],
                "Distance": [round(dist, 2) for _, dist in neighbours],
            }), hide_index=True, width="stretch")
            new_name = st.radio("Replace with", [e.name for e, _ in neighbours], horizontal=True)
            if st.button(f"Swap {old_name} → {new_name}"):
                before = result.fitness
                genome, score, breakdown, plan = ga.swap(result.genome, day_idx, old_name, new_name)
                result.genome, result.fitness, result.breakdown, result.plan = genome, score, breakdown, plan
                st.session_state["swap_msg"] = (f"Swapped {old_name} for {new_name} on day {day_idx + 1}. "
                                                f"Plan fitness {before} → {score}.")
                st.rerun()

    with tab_ai:
        left, right = st.columns(2)
        with left:
            st.markdown("**Fitness per generation**")
            hist = pd.DataFrame({"Best plan": result.history_best,
                                 "Population average": result.history_avg})
            hist.index = range(1, len(hist) + 1)
            hist.index.name = "Generation"
            st.line_chart(hist)
        with right:
            st.markdown("**Score per criterion (best plan)**")
            bd = pd.DataFrame({"score": result.breakdown}).rename_axis("criterion")
            st.bar_chart(bd, horizontal=True)
            st.dataframe(pd.DataFrame({"weight": WEIGHTS, "score": result.breakdown}),
                         width="stretch")

        # ----- GA vs random search ----------------------------------------
        st.divider()
        rs_best, rs_history = st.session_state["random_search"]
        ga_best = st.session_state["original_fitness"]
        st.markdown("**Genetic algorithm vs random search, with the same number of tries**")
        st.caption(f"Random search tries {len(rs_history) * ga.population_size + ga.population_size:,} "
                   "random plans, as many as the GA evaluates, and keeps the best one. "
                   "If the GA scores higher, the evolution matters, not just the number of tries.")
        m1, m2 = st.columns(2)
        m1.metric("Genetic algorithm", f"{ga_best} / 100", f"{ga_best - rs_best:+.1f} vs random search")
        m2.metric("Random search", f"{rs_best} / 100")
        comp = pd.DataFrame({"Generation": range(1, len(rs_history) + 1),
                             "Genetic algorithm": result.history_best,
                             "Random search": rs_history})
        comp = comp.melt("Generation", var_name="Method", value_name="Best fitness")
        low = max(0, min(comp["Best fitness"]) - 3)
        chart = alt.Chart(comp).mark_line(strokeWidth=3).encode(
            x=alt.X("Generation", title="Generation (or the same number of random tries)"),
            y=alt.Y("Best fitness", scale=alt.Scale(domain=[low, 100])),
            color=alt.Color("Method", scale=alt.Scale(range=["#FF6B35", "#8D919C"])))
        st.altair_chart(chart, width="stretch")

    with tab_how:
        st.markdown(f"""
**1. Chromosome.** A weekly plan is a list of {genome_length} genes
({len(result.plan)} days × {slots} exercises). Each gene is one of the
{pool_size} exercises that match your equipment and level.

**2. Fitness function.** Every plan gets a score from 0 to 100, a weighted sum of six rules:
muscle balance (30%), recovery between days (20%), no repeated exercises (15%),
compound-lift ratio for your goal (15%), push/pull balance (10%), and session structure (10%).

**3. Selection.** Tournament selection: 3 random plans compete, the best becomes a parent.

**4. Crossover.** Each training day of the child comes from parent A or parent B,
so good sessions stay intact.

**5. Mutation.** Each exercise has a small chance to be swapped for a random one,
so the algorithm keeps exploring.

**6. Elitism.** The 2 best plans always survive to the next generation, so the best score
never goes down.

**7. Exercise swap (KNN).** Each exercise is a vector of 32 numbers (muscle, secondary
muscles, movement pattern, compound, difficulty, equipment). The swap suggests the 3 exercises
with the smallest Euclidean distance, then re-scores the plan with the fitness function.
""")

st.divider()
st.caption("⚠️ This planner is a school project, not medical advice. Check with a doctor "
           "before starting a new training program, especially with injuries or health "
           "conditions. Your inputs are not stored anywhere.")
