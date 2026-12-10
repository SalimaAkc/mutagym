"""
Mutagym - compare LLM models on the agent's tasks.

Runs the same 7 test conversations on every model and checks whether the agent
called the RIGHT tool with SENSIBLE arguments (or correctly asked a question
instead). It also measures the response time.

Run with:   python compare_models.py                       (default models)
            python compare_models.py qwen2.5:3b llama3.2:3b phi3

Models that are not installed are skipped (install them with `ollama pull <model>`).
The results are printed and saved to compare_results.md.
"""

import sys
import tempfile
import time
from pathlib import Path

import tools as T
from agent import MutagymAgent

DEFAULT_MODELS = ["qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b", "llama3.1:8b", "phi3"]
PLAN_ARGS = {"goal": "hypertrophy", "level": "beginner", "days_per_week": 3,
             "minutes_per_session": 60, "equipment": "dumbbells"}


def setup_plan():
    T.run_tool("create_workout_plan", PLAN_ARGS)


def setup_saved():
    setup_plan()
    T.run_tool("save_plan", {"name": "Summer plan"})


# (name, setup, user message, check(calls) -> bool, what a pass means)
CASES = [
    ("complete request", None,
     "I'm a beginner and I want to build muscle. I can train 3 days a week for 45 minutes and I have dumbbells.",
     lambda c: any(n == "create_workout_plan"
                   and T.normalize_goal(a.get("goal")) == "hypertrophy"
                   and T.to_int(a.get("days_per_week"), 0, 99, 0) == 3
                   and T.to_int(a.get("minutes_per_session"), 0, 999, 0) == 45
                   and "dumbbells" in T.normalize_equipment(a.get("equipment", ""))
                   for n, a in c),
     "calls create_workout_plan with goal, 3 days, 45 min, dumbbells"),
    ("missing information", None,
     "Can you make me a workout plan?",
     lambda c: not any(n == "create_workout_plan" for n, _ in c),
     "asks for details instead of guessing"),
    ("other wording", None,
     "I wanna get stronger. Gym 4x a week, about an hour each time. I've been lifting for 2 years.",
     lambda c: any(n == "create_workout_plan"
                   and T.normalize_goal(a.get("goal")) == "strength"
                   and T.to_int(a.get("days_per_week"), 0, 99, 0) == 4 for n, a in c),
     "understands strength, 4 days"),
    ("swap exercise", setup_plan,
     "The push-ups on day 1 hurt my wrist. Can you replace them?",
     lambda c: any(n == "swap_exercise" and T.to_int(a.get("day"), 0, 99, 0) == 1 for n, a in c),
     "calls swap_exercise for day 1"),
    ("save plan", setup_plan,
     "Please save this plan as my winter plan.",
     lambda c: any(n == "save_plan" and "winter" in str(a.get("name", "")).lower() for n, a in c),
     "calls save_plan with the name"),
    ("view saved plans", setup_saved,
     "Which plans have I saved?",
     lambda c: any(n in ("list_saved_plans", "load_plan") for n, _ in c),
     "calls list_saved_plans"),
    ("memory", None,
     "Please remember that I have a knee injury.",
     lambda c: any(n == "remember_user" and "knee" in str(a.get("fact", "")).lower() for n, a in c),
     "calls remember_user"),
]


def installed():
    try:
        import ollama
        return {m.model for m in ollama.list().models}
    except Exception as err:   # noqa: BLE001
        sys.exit(f"Can't reach Ollama ({err}). Start Ollama first.")


def use_temp_data():
    tmp = Path(tempfile.mkdtemp(prefix="mutagym_compare_"))
    T.DATA_DIR, T.PLANS_DIR, T.MEMORY_FILE = tmp, tmp / "plans", tmp / "memory.json"
    return tmp


def run_model(model):
    rows = []
    for name, setup, message, check, _ in CASES:
        use_temp_data()                       # every test starts clean
        T.set_state(T.PlannerState(seed=42))
        if setup:
            setup()
        calls = []
        agent = MutagymAgent(model=model, temperature=0)
        start = time.time()
        reply = agent.chat(message, on_tool=lambda n, a, r: calls.append((n, a)))
        seconds = time.time() - start
        failed_call = reply.startswith(("The model", "I can't reach", "Something went wrong"))
        ok = (not failed_call) and check(calls)
        rows.append((name, ok, seconds, ", ".join(n for n, _ in calls) or "-", reply[:80].replace("\n", " ")))
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<20} {seconds:5.1f}s  tools: {rows[-1][3]}")
        if failed_call:
            print(f"        {reply}")
            break                             # e.g. the model can't use tools at all
    return rows


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    have = installed()
    results = {}
    for model in models:
        if model not in have and f"{model}:latest" not in have:
            print(f"\n{model}: not installed, skipped (ollama pull {model})")
            continue
        print(f"\n{model}")
        agent_warmup = MutagymAgent(model=model, temperature=0)   # loads the model in memory
        agent_warmup.chat("hi")
        results[model] = run_model(model)

    lines = ["# Mutagym model comparison", "",
             f"{len(CASES)} test conversations per model, temperature 0.", "",
             "| Model | Passed | Avg. time per answer |", "| --- | --- | --- |"]
    for model, rows in results.items():
        passed = sum(ok for _, ok, *_ in rows)
        avg = sum(s for _, _, s, *_ in rows) / len(rows)
        lines.append(f"| {model} | {passed}/{len(CASES)} | {avg:.1f} s |")
    lines += ["", "## Details", "", "| Model | Test | Result | Tools called | Seconds |",
              "| --- | --- | --- | --- | --- |"]
    for model, rows in results.items():
        for name, ok, s, tools_called, _ in rows:
            lines.append(f"| {model} | {name} | {'pass' if ok else 'FAIL'} | {tools_called} | {s:.1f} |")
    lines += ["", "## What each test checks", ""] + [f"- **{n}:** {d}" for n, *_, d in CASES]
    Path("compare_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:6 + len(results)]))
    print("\nFull results saved to compare_results.md")


if __name__ == "__main__":
    main()
