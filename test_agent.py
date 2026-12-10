"""
Offline tests for Mutagym: run with   python test_agent.py
A scripted fake LLM plays the model, so these run without Ollama.
They check the agent loop, every tool and the error handling.
"""

import shutil
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

import tools as T
from agent import MAX_STEPS, MutagymAgent, build_system_prompt, hide_tool_names

# Work in a throw-away folder so the tests never touch the real saved plans and memory.
_TMP = Path(tempfile.mkdtemp(prefix="mutagym_test_"))
T.DATA_DIR, T.PLANS_DIR, T.MEMORY_FILE = _TMP, _TMP / "plans", _TMP / "memory.json"


class FakeLLM:
    """Returns scripted AIMessages one by one and records what it was sent."""
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        item = self.script.pop(0) if self.script else AIMessage("ok")
        if isinstance(item, Exception):
            raise item
        return item


def call(name, args, i="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": i, "type": "tool_call"}])


def fresh():
    shutil.rmtree(T.DATA_DIR, ignore_errors=True)
    T.set_state(T.PlannerState(seed=42))


def test_asks_when_info_missing():
    fresh()
    llm = FakeLLM([AIMessage("What's your goal, and what equipment do you have?")])
    reply = MutagymAgent(llm=llm).chat("Make me a plan")
    assert "goal" in reply and not T.STATE.plan


def test_full_flow_plan_swap_save_list():
    fresh()
    events = []
    llm = FakeLLM([
        call("create_workout_plan", {"goal": "build muscle", "level": "beginner", "days_per_week": 3,
                                     "minutes_per_session": "60", "equipment": "dumbbells"}),
        AIMessage("Here is your plan."),
        call("swap_exercise", {"day": 1, "exercise": "Walking lunge"}, "c2"),
        AIMessage("Swapped it."),
        call("save_plan", {"name": "Winter plan"}, "c3"),
        AIMessage("Saved."),
        call("list_saved_plans", {}, "c4"),
        AIMessage("You have one plan."),
    ])
    agent = MutagymAgent(llm=llm)
    on = lambda n, a, r: events.append((n, r))
    agent.chat("Beginner, build muscle, 3 x 60 min, dumbbells", on_tool=on)
    assert T.STATE.plan and T.STATE.fitness > 90, T.STATE.fitness
    agent.chat("Swap the lunges on day 1", on_tool=on)
    assert "Swapped" in events[-1][1]
    agent.chat("Save it as Winter plan", on_tool=on)
    assert (T.PLANS_DIR / "winter-plan.json").exists()
    agent.chat("What did I save?", on_tool=on)
    assert "Winter plan" in events[-1][1]
    # the tool result goes back to the model with the matching id
    last = llm.seen[-1]
    assert isinstance(last[-1], ToolMessage) and last[-1].tool_call_id == "c4"
    # the system prompt now carries the current plan (context)
    assert "Saved as 'Winter plan'" in build_system_prompt()


def test_load_plan_in_new_session():
    fresh()
    T.run_tool("create_workout_plan", {"goal": "strength", "level": "intermediate", "days_per_week": 4,
                                       "minutes_per_session": 60, "equipment": "full gym"})
    T.run_tool("save_plan", {"name": "Gym plan"})
    T.set_state(T.PlannerState())                    # new session
    out = T.run_tool("load_plan", {"name": "gym"})
    assert "Loaded 'Gym plan'" in out and len(T.STATE.plan) == 4
    assert "Swapped" in T.run_tool("swap_exercise", {"day": 2, "exercise": T.STATE.plan[1][0]["exercise"]})


def test_memory_is_in_prompt():
    fresh()
    llm = FakeLLM([call("remember_user", {"fact": "Has a knee injury"}), AIMessage("Noted.")])
    MutagymAgent(llm=llm).chat("I have a knee injury")
    assert "Has a knee injury" in build_system_prompt()


def test_ollama_down_is_friendly():
    fresh()
    llm = FakeLLM([ConnectionError("Failed to connect to Ollama")])
    reply = MutagymAgent(llm=llm).chat("hi")
    assert "Ollama" in reply


def test_model_without_tools_is_friendly():
    fresh()
    llm = FakeLLM([Exception("registry.ollama.ai/library/phi3 does not support tools (status code: 400)")])
    reply = MutagymAgent(model="phi3", llm=llm).chat("hi")
    assert "can't use tools" in reply


def test_bad_tool_calls_do_not_crash():
    fresh()
    llm = FakeLLM([
        call("create_workout_plan", {"goal": "strength"}),     # missing arguments
        call("teleport", {}, "c2"),                              # tool that doesn't exist
        call("swap_exercise", {"day": "two", "exercise": 42}, "c3"),  # wrong types, no plan
        AIMessage("Sorry, I need more information."),
    ])
    reply = MutagymAgent(llm=llm).chat("strength plan")
    assert reply.startswith("Sorry")
    results = [m.content for m in llm.seen[-1] if isinstance(m, ToolMessage)]
    assert all(r.startswith("Error") for r in results), results


def test_endless_tool_loop_stops():
    fresh()
    llm = FakeLLM([call("list_saved_plans", {}, f"c{i}") for i in range(20)])
    reply = MutagymAgent(llm=llm).chat("loop")
    assert "rephrase" in reply and len(llm.seen) == MAX_STEPS


def test_history_trim_keeps_pairs():
    fresh()
    agent = MutagymAgent(llm=FakeLLM([]))
    for i in range(30):
        agent.llm.script += [call("list_saved_plans", {}, f"x{i}"), AIMessage("done")]
        agent.chat(f"message {i}")
    h = agent._recent_history()
    assert h[0].type == "human" and len(h) <= 16


def test_real_chatollama_binds_tools():
    """ChatOllama converts our @tool functions to Ollama's schema (no server needed)."""
    from langchain_ollama import ChatOllama
    bound = ChatOllama(model="qwen2.5:3b").bind_tools(T.TOOLS)
    names = [t["function"]["name"] for t in bound.kwargs["tools"]]
    assert names == [t.name for t in T.TOOLS], names


def test_tool_names_are_hidden_from_user():
    fresh()
    llm = FakeLLM([AIMessage("Your plan is saved as 'x'. You can use the `list_saved_plans` "
                             "function to view it. Just ask me any time!")])
    agent = MutagymAgent(llm=llm)
    reply = agent.chat("save it")
    assert reply == "Your plan is saved as 'x'. Just ask me any time!", reply
    assert "list_saved_plans" not in agent.history[-1].content
    assert hide_tool_names("Use save_plan.") == "Use save plan."   # never an empty reply


PLAN = {"goal": "hypertrophy", "level": "beginner", "days_per_week": 3,
        "minutes_per_session": 60, "equipment": "dumbbells"}


def test_swap_unknown_exercise_changes_nothing():
    fresh()
    T.run_tool("create_workout_plan", PLAN)
    before = [x["exercise"] for day in T.STATE.plan for x in day]
    out = T.run_tool("swap_exercise", {"day": 1, "exercise": "flying kick"})
    assert out.startswith("Error") and "not in the plan" in out, out
    assert [x["exercise"] for day in T.STATE.plan for x in day] == before
    first = T.STATE.plan[0][0]["exercise"]
    assert f"Swapped {first}" in T.run_tool("swap_exercise", {"day": 1, "exercise": f"the {first.lower()}s"})


def test_hours_and_words_are_understood():
    fresh()
    out = T.run_tool("create_workout_plan", dict(PLAN, days_per_week="four", minutes_per_session="1 hour"))
    assert "4 days, 60 min" in out, out
    assert T.to_minutes("an hour and a half") == 90 and T.to_minutes("45 min") == 45
    assert T.to_minutes("1h30") == 90 and T.to_minutes("half an hour") == 30
    out = T.run_tool("create_workout_plan", dict(PLAN, days_per_week="whenever"))
    assert out.startswith("Error") and "days_per_week" in out, out


def test_injury_from_memory_changes_the_plan():
    fresh()
    T.run_tool("remember_user", {"fact": "Has a knee injury"})
    out = T.run_tool("create_workout_plan", dict(PLAN, equipment="full gym"))
    from exercises import INJURY_RISKS
    names = {x["exercise"] for day in T.STATE.plan for x in day}
    assert not names & INJURY_RISKS["knee"], names & INJURY_RISKS["knee"]
    assert T.STATE.profile.avoid == ("knee",) and "knee injury" in out
    T.run_tool("save_plan", {"name": "Knee plan"})            # avoid survives save + load
    T.set_state(T.PlannerState())
    T.run_tool("load_plan", {"name": "knee plan"})
    assert T.STATE.profile.avoid == ("knee",)
    assert "Swapped" in T.run_tool("swap_exercise", {"day": 1, "exercise": T.STATE.plan[0][0]["exercise"]})
    assert not {x["exercise"] for day in T.STATE.plan for x in day} & INJURY_RISKS["knee"]


def test_injury_argument_and_unsaved_changes():
    fresh()
    T.run_tool("create_workout_plan", dict(PLAN, injuries="sore shoulder"))
    assert T.STATE.profile.avoid == ("shoulder",)
    assert "NOT saved yet" in build_system_prompt()
    T.run_tool("save_plan", {"name": "Shoulder plan"})
    assert "Saved as 'Shoulder plan'" in build_system_prompt()
    out = T.run_tool("swap_exercise", {"day": 1, "exercise": T.STATE.plan[0][0]["exercise"]})
    assert "NOT saved yet" in out and T.STATE.unsaved_changes
    assert "changes are NOT saved" in build_system_prompt()
    assert "Updated the saved plan" in T.run_tool("save_plan", {"name": "Shoulder plan"})
    assert not T.STATE.unsaved_changes


def test_odd_names_do_not_overwrite_and_delete_works():
    fresh()
    T.run_tool("create_workout_plan", PLAN)
    T.run_tool("save_plan", {"name": "!!!"})
    T.run_tool("save_plan", {"name": "???"})
    assert len(T.saved_plans()) == 2
    assert T.run_tool("delete_plan", {"name": "zzz"}).startswith("Error")
    assert "Deleted" in T.run_tool("delete_plan", {"name": "???"})
    assert [r["name"] for r in T.saved_plans()] == ["!!!"]


def test_wrist_pain_swap_avoids_wrist_exercises():
    from exercises import INJURY_RISKS
    demo = dict(PLAN, minutes_per_session=45)       # the demo plan: day 1 has an incline push-up
    # injury passed as argument / remembered earlier / only in the user's message (the
    # model forgot the argument, as qwen2.5:3b really does)
    for how in ("argument", "memory", "message"):
        fresh()
        T.run_tool("create_workout_plan", demo)
        assert "Incline push-up" in [x["exercise"] for x in T.STATE.plan[0]]
        if how == "argument":
            out = T.run_tool("swap_exercise", {"day": 1, "exercise": "push-ups", "injuries": "wrist"})
        elif how == "memory":
            T.run_tool("remember_user", {"fact": "My wrist hurts"})
            out = T.run_tool("swap_exercise", {"day": 1, "exercise": "push-ups"})
        else:
            seen = []
            llm = FakeLLM([call("swap_exercise", {"day": 1, "exercise": "Incline push-up"}), AIMessage("Done.")])
            MutagymAgent(llm=llm).chat("The push-ups on day 1 hurt my wrist.",
                                       on_tool=lambda n, a, r: seen.append((a, r)))
            assert seen[0][0]["injuries"] == "wrist", seen
            out = seen[0][1]
        assert out.startswith("Swapped Incline push-up"), out
        day1 = {x["exercise"] for x in T.STATE.plan[0]}
        assert not day1 & INJURY_RISKS["wrist"], day1 & INJURY_RISKS["wrist"]
        assert "wrist injury" in out and "doctor" in out, out


def test_broken_data_files_are_ignored():
    fresh()
    T.DATA_DIR.mkdir(parents=True)
    for content in ("5", '{"a": 1}', "{not json"):
        T.MEMORY_FILE.write_text(content, encoding="utf-8")
        assert T.load_memory() == [] and "(nothing yet)" in build_system_prompt()
    T.MEMORY_FILE.write_text('["Has a knee injury", 7]', encoding="utf-8")
    assert T.load_memory() == ["Has a knee injury"]
    T.PLANS_DIR.mkdir()
    (T.PLANS_DIR / "broken.json").write_text("{oops", encoding="utf-8")
    (T.PLANS_DIR / "partial.json").write_text('{"name": "x"}', encoding="utf-8")
    (T.PLANS_DIR / "list.json").write_text("[1, 2]", encoding="utf-8")
    assert T.saved_plans() == []
    assert T.run_tool("list_saved_plans", {}) == "No saved plans yet."
    T.run_tool("create_workout_plan", PLAN)
    T.run_tool("save_plan", {"name": "Good plan"})
    assert [r["name"] for r in T.saved_plans()] == ["Good plan"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    shutil.rmtree(T.DATA_DIR, ignore_errors=True)
    print(f"\nAll {len(tests)} tests passed.")
