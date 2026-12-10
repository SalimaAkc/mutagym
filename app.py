"""
Mutagym - AI workout-planner agent (Ollama + LangChain), Streamlit chat app.

Run with:   streamlit run app.py
Needs Ollama running with a tool-calling model, e.g.  ollama pull qwen2.5:3b
"""

import json
import threading

import altair as alt
import pandas as pd
import streamlit as st

import tools as T
from agent import DEFAULT_MODEL, KEEP_ALIVE, NUM_CTX, MutagymAgent
from planner_ga import day_label


@st.cache_resource(show_spinner=False)
def warm_up(model):
    """Load the model into Ollama once, in the background, so the first real answer
    doesn't have to wait for it. Runs once per model; can never crash the app."""
    status = {"ready": False, "error": None}

    def work():
        try:
            from langchain_ollama import ChatOllama
            # Same num_ctx as the agent, otherwise Ollama would reload the model later
            ChatOllama(model=model, num_ctx=NUM_CTX, keep_alive=KEEP_ALIVE,
                       num_predict=1).invoke("hi")
            status["ready"] = True
        except Exception as err:   # noqa: BLE001 - the warm-up is only a speed-up
            status["error"] = str(err)

    threading.Thread(target=work, daemon=True).start()
    return status


@st.fragment(run_every=2)
def model_status(status):
    """Sidebar badge that refreshes itself until the warm-up is done."""
    if status["ready"]:
        st.success("Model ready")
    elif status["error"]:
        st.caption("Couldn't preload the model; the first answer may be slower.")
    else:
        st.info("Loading the model…")

st.set_page_config(page_title="Mutagym", page_icon="🏋️", layout="wide")

# ---------------------------------------------------------------- styling
ACCENT = "#C6F432"
st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1400px; }}
  header[data-testid="stHeader"] {{ background: transparent; }}

  /* hero header */
  .mg-hero {{ margin-bottom: .5rem; }}
  .mg-hero h1 {{
    font-size: 2.8rem; font-weight: 800; letter-spacing: -.03em; margin: 0; padding: 0;
    background: linear-gradient(90deg, {ACCENT} 0%, #5EEAD4 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }}
  .mg-hero p {{ color: #9AA3B5; margin: .25rem 0 0; font-size: 1rem; }}
  .mg-pill {{
    display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .78rem;
    background: rgba(198,244,50,.12); color: {ACCENT}; border: 1px solid rgba(198,244,50,.35);
    margin-right: .35rem; font-weight: 600;
  }}
  .mg-pill.mg-warn {{
    background: rgba(251,191,36,.12); color: #FBBF24; border-color: rgba(251,191,36,.4);
  }}
  h3 .mg-pill {{ vertical-align: middle; font-size: .72rem; }}
  .mg-section {{
    font-size: .78rem; text-transform: uppercase; letter-spacing: .12em;
    color: #7C8599; font-weight: 700; margin: 1.2rem 0 .4rem;
  }}

  /* chat bubbles */
  [data-testid="stChatMessage"] {{
    background: #12161F; border: 1px solid #222838; border-radius: 18px;
    padding: .9rem 1.1rem; margin-bottom: .6rem;
  }}

  /* example prompts as soft cards */
  .stButton > button {{
    border-radius: 14px; text-align: left; justify-content: flex-start;
    transition: border-color .15s, transform .15s, background .15s;
  }}
  .stButton > button:hover {{
    border-color: {ACCENT}; background: rgba(198,244,50,.06); transform: translateY(-1px);
  }}

  /* metrics as cards */
  [data-testid="stMetric"] {{
    background: #12161F; border: 1px solid #222838; border-radius: 16px; padding: .9rem 1rem;
  }}
  [data-testid="stMetricValue"] {{ font-weight: 800; }}

  /* expanders */
  [data-testid="stExpander"] details {{ border-radius: 14px; border-color: #222838; }}

  /* sidebar */
  [data-testid="stSidebar"] {{ background: #0F1219; border-right: 1px solid #1E2330; }}

  /* chat input */
  [data-testid="stChatInput"] textarea {{ font-size: 1rem; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("planner_state", T.PlannerState(seed=42))
ss.setdefault("messages", [])        # what the chat shows: role, content, tools
T.set_state(ss.planner_state)        # the tools work on this session's plan


def can_use_tools(ollama, name):
    """True if Ollama says the model supports tool calling (or can't tell us)."""
    try:
        caps = ollama.show(name).capabilities
    except Exception:   # noqa: BLE001
        return True
    return caps is None or "tools" in caps


@st.cache_data(ttl=30, show_spinner=False)
def installed_models():
    """(tool-calling models, number of models without tools, error or None)."""
    try:
        import ollama
        names = sorted(m.model for m in ollama.list().models)
    except Exception as err:   # noqa: BLE001
        return [], 0, str(err)
    usable = [n for n in names if can_use_tools(ollama, n)]
    return usable, len(names) - len(usable), None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="mg-hero"><h1 style="font-size:1.8rem">Mutagym</h1>'
                '<p>Local AI agent · genetic-algorithm workout plans</p></div>',
                unsafe_allow_html=True)

    models, hidden, problem = installed_models()
    if problem is not None:
        installed_models.clear()   # check again on the next reload
        st.error("Ollama isn't running. Start the Ollama app, then reload this page.")
        model = st.text_input("Model", DEFAULT_MODEL)
    elif not models:
        installed_models.clear()
        st.warning(f"No models with tool calling installed. Run `ollama pull {DEFAULT_MODEL}` "
                   "in a terminal.")
        model = st.text_input("Model", DEFAULT_MODEL)
    else:
        st.success(f"Ollama is running · {len(models)} model(s) with tool calling")
        start = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model = st.selectbox("Model", models, index=start,
                             help="Only models that support tool calling are listed"
                                  + (f" ({hidden} other model(s) hidden)." if hidden else "."))
        model_status(warm_up(model))
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1,
                            help="Low = more predictable tool use. High = more creative wording.")
    ss.planner_state.seed = 42 if st.toggle("Demo mode (same plan every time)", value=True) else None

    if st.button("🧹 New conversation", width="stretch"):
        ss.messages = []
        ss.planner_state = T.PlannerState(seed=ss.planner_state.seed)
        ss.pop("agent", None)
        ss.pop("agent_key", None)   # so a fresh agent is created below
        st.rerun()

    st.divider()
    st.subheader("🧠 What I remember")
    facts = T.load_memory()
    if facts:
        for f in facts:
            st.markdown(f"- {f}")
        if st.button("Forget everything", width="stretch"):
            T.clear_memory()
            st.rerun()
    else:
        st.caption("Nothing yet. Tell me about your goals, injuries or equipment.")

    st.subheader("💾 Saved plans")
    saved = T.saved_plans()
    if saved:
        st.caption("Click a plan to open it.")
        for i, r in enumerate(saved):
            open_col, del_col = st.columns([5, 1], vertical_alignment="center")
            if open_col.button(f"📄 {r['name']}", key=f"open_{r['file']}", width="stretch",
                               help=f"Saved {r['saved_at']} · fitness {r['fitness']}"):
                T.run_tool("load_plan", {"name": r["name"]})
                ss.messages.append({"role": "assistant",
                                    "content": f"I opened your saved plan **{r['name']}**. "
                                               "You can see it on the right."})
                st.rerun()
            with del_col.popover("🗑", help="Delete this plan"):
                st.markdown(f"Delete **{r['name']}**?")
                if st.button("Yes, delete", key=f"del_{r['file']}", type="primary"):
                    T.delete_saved_plan(r)
                    st.rerun()
    else:
        st.caption("No saved plans yet.")

# (re)create the agent when the model or temperature changes
key = (model, temperature)
if "agent" not in ss or ss.get("agent_key") != key:
    old_history = ss["agent"].history if "agent" in ss else []
    ss.agent = MutagymAgent(model=model, temperature=temperature)
    ss.agent.history = old_history
    ss.agent_key = key

# ---------------------------------------------------------------- layout
chat_col, plan_col = st.columns([3, 2], gap="large")

EXAMPLES = [
    "I'm a beginner and I want to build muscle. I can train 3 days a week for 45 minutes and I have dumbbells.",
    "Make me a strength plan for 4 days a week, 60 minutes, I go to a full gym.",
    "Which plans have I saved?",
]


def show_tools(tool_calls):
    for name, args, result in tool_calls:
        icon = "❌" if result.startswith("Error") else "🔧"
        with st.expander(f"{icon} Tool: {name}", expanded=False):
            st.code(json.dumps(args, indent=2, ensure_ascii=False), language="json")
            st.text(result)


with chat_col:
    st.markdown(f"""
<div class="mg-hero">
  <h1>Mutagym</h1>
  <p>Your AI workout planner, evolved by a genetic algorithm.</p>
  <div style="margin-top:.6rem">
    <span class="mg-pill">● {model}</span><span class="mg-pill">Runs locally · Ollama</span>
  </div>
</div>""", unsafe_allow_html=True)
    if not ss.messages:
        with st.chat_message("assistant", avatar="🏋️"):
            st.markdown("Hi! I'm Mutagym. Tell me your **goal**, your **experience**, how many "
                        "**days** and **minutes** you can train, and your **equipment**, and I'll "
                        "build your weekly plan.")
        st.markdown('<div class="mg-section">Try one of these</div>', unsafe_allow_html=True)
        for ex in EXAMPLES:
            if st.button(ex, width="stretch"):
                ss.pending = ex
                st.rerun()
    for msg in ss.messages:
        with st.chat_message(msg["role"], avatar="🏋️" if msg["role"] == "assistant" else "🙂"):
            if msg.get("tools"):
                show_tools(msg["tools"])
            st.markdown(msg["content"])

prompt = st.chat_input("Message Mutagym...") or ss.pop("pending", None)
if prompt:
    ss.messages.append({"role": "user", "content": prompt})
    with chat_col:
        with st.chat_message("user", avatar="🙂"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🏋️"):
            calls = []
            with st.status("Thinking...", expanded=False) as status:
                def on_tool(name, args, result):
                    calls.append((name, args, result))
                    status.update(label=f"Using tool: {name}...")
                reply = ss.agent.chat(prompt, on_tool=on_tool)
                status.update(label=f"Done · {len(calls)} tool call(s)", state="complete")
    ss.messages.append({"role": "assistant", "content": reply, "tools": calls})
    st.rerun()

# ---------------------------------------------------------------- current plan
with plan_col:
    state = ss.planner_state
    st.markdown('<div class="mg-section" style="margin-top:.4rem">Your weekly plan</div>',
                unsafe_allow_html=True)
    if not state.plan:
        with st.container(border=True):
            st.markdown("#### 📅 No plan yet")
            st.caption("Your plan appears here once Mutagym has made it.")
    else:
        if not state.name:
            status = '<span class="mg-pill mg-warn">not saved</span>'
        elif state.unsaved_changes:
            status = '<span class="mg-pill mg-warn">unsaved changes</span>'
        else:
            status = '<span class="mg-pill">✓ saved</span>'
        st.markdown(f"### {state.name or 'Current plan'} {status}", unsafe_allow_html=True)
        p = state.profile
        tags = [f'<span class="mg-pill">{t}</span>' for t in
                [p.goal, p.level, f"{p.days} days", f"{p.minutes} min", *p.equipment]]
        tags += [f'<span class="mg-pill mg-warn">avoids {part} strain</span>' for part in p.avoid]
        st.markdown(" ".join(tags), unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.metric("Plan fitness", f"{state.fitness} / 100",
                  f"{state.fitness - state.random_baseline:+.1f} vs random"
                  if state.random_baseline else None)
        if state.random_baseline:
            c2.metric("Random plans", f"{state.random_baseline} / 100")
        for i, day in enumerate(state.plan, 1):
            with st.expander(f"Day {i}: {day_label(day)}", expanded=i == 1):
                st.dataframe(pd.DataFrame({
                    "Exercise": [d["exercise"] for d in day],
                    "Sets × reps": [f'{d["sets"]} × {d["reps"]}' for d in day],
                }), hide_index=True, width="stretch")
                st.caption(f"Rest between sets: {day[0]['rest']}")
        if state.history_best:
            with st.container(border=True):
                st.markdown('<div class="mg-section" style="margin-top:0">Genetic algorithm · '
                            'best fitness per generation</div>', unsafe_allow_html=True)
                df = pd.DataFrame({"Generation": range(len(state.history_best)),
                                   "Fitness": state.history_best})
                low = min([*state.history_best, state.random_baseline or 100])
                y = alt.Scale(domain=[max(0, int(low) - 5), 100])
                line = alt.Chart(df).mark_line(color=ACCENT, strokeWidth=3).encode(
                    x=alt.X("Generation:Q", title="Generation"),
                    y=alt.Y("Fitness:Q", title="Best fitness", scale=y),
                    tooltip=["Generation", alt.Tooltip("Fitness:Q", format=".1f")])
                layers = [line]
                if state.random_baseline:
                    base = pd.DataFrame({"y": [state.random_baseline],
                                         "label": [f"Random plans: {state.random_baseline}"]})
                    layers.append(alt.Chart(base).mark_rule(color="#7C8599", strokeDash=[6, 4])
                                  .encode(y=alt.Y("y:Q", scale=y)))
                    layers.append(alt.Chart(base).mark_text(align="left", dx=4, dy=-8,
                                                            color="#9AA3B5")
                                  .encode(y="y:Q", x=alt.value(0), text="label:N"))
                st.altair_chart(alt.layer(*layers).properties(height=200), width="stretch")

st.divider()
st.caption("⚠️ Mutagym gives general training suggestions, not medical advice. If you have an "
           "injury or a health condition, talk to a doctor or physiotherapist first. "
           "Your data stays on this computer.")
