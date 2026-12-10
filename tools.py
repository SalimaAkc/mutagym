"""
Mutagym - the agent's tools.

The LLM decides WHEN to call a tool and with WHICH arguments. The tool does
the actual work and returns a short text result that goes back to the LLM.

    create_workout_plan  -> genetic algorithm (planner_ga.py)
    swap_exercise        -> K-nearest neighbours (knn.py)
    save_plan            -> writes the plan to data/plans/<name>.json
    list_saved_plans     -> lists the saved plans
    load_plan            -> opens a saved plan again
    delete_plan          -> deletes a saved plan
    remember_user        -> long-term memory in data/memory.json

Injuries (said now, or remembered in memory.json) make create_workout_plan leave out
exercises that stress the injured body part (see INJURY_RISKS in exercises.py).

Small local models often send slightly wrong arguments ("dumbbell" instead of
"dumbbells", "3" instead of 3). Every tool cleans its input first and returns
an error message instead of crashing, so the agent can correct itself.
"""

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

from exercises import BODY_PART_WORDS, EQUIPMENT, INJURY_RISKS
from knn import nearest_neighbours
from planner_ga import GOALS, LEVELS, UserProfile, WorkoutGA, day_label

DATA_DIR = Path(__file__).parent / "data"
PLANS_DIR = DATA_DIR / "plans"
MEMORY_FILE = DATA_DIR / "memory.json"


# ---------------------------------------------------------------------------
# Shared state: the plan the user is working on right now
# ---------------------------------------------------------------------------
@dataclass
class PlannerState:
    ga: WorkoutGA | None = None
    profile: UserProfile | None = None
    genome: list = field(default_factory=list)
    plan: list = field(default_factory=list)
    fitness: float = 0.0
    random_baseline: float = 0.0
    history_best: list = field(default_factory=list)
    name: str = ""          # set when saved or loaded
    seed: int | None = None  # fixed seed for a repeatable demo
    unsaved_changes: bool = False  # True when a saved/loaded plan was changed afterwards


STATE = PlannerState()


def set_state(state: PlannerState):
    """The Streamlit app keeps one state per browser session and plugs it in here."""
    global STATE
    STATE = state


# ---------------------------------------------------------------------------
# Input cleaning
# ---------------------------------------------------------------------------
def normalize_goal(text):
    t = str(text).lower()
    if any(w in t for w in ("strength", "strong", "power", "heavy")):
        return "strength"
    if any(w in t for w in ("muscle", "hypertroph", "size", "bulk", "tone", "build", "mass")):
        return "hypertrophy"
    if any(w in t for w in ("endurance", "cardio", "stamina", "run", "lose", "fat", "weight", "condition")):
        return "endurance"
    return "general fitness"


def normalize_level(text):
    t = str(text).lower()
    if any(w in t for w in ("advanc", "expert", "experienced", "pro")):
        return "advanced"
    if any(w in t for w in ("inter", "some", "medium", "moderate")):
        return "intermediate"
    return "beginner"


EQUIPMENT_WORDS = {
    "dumbbell": ["dumbbells"], "kettlebell": ["dumbbells"],
    "barbell": ["barbell"], "squat rack": ["barbell"],
    "machine": ["machines"], "cable": ["machines"],
    "pull-up": ["pull-up bar"], "pullup": ["pull-up bar"], "pull up": ["pull-up bar"], "chin": ["pull-up bar"],
    "band": ["resistance bands"],
    "gym": ["dumbbells", "barbell", "machines", "pull-up bar"],
}


def normalize_equipment(value):
    """Accepts 'dumbbells, a pull-up bar', ['Dumbbell'], 'full gym', 'nothing' ..."""
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    t = str(value).lower()
    found = {"bodyweight"}          # everyone can do bodyweight exercises
    for word, items in EQUIPMENT_WORDS.items():
        if word in t:
            found.update(items)
    return tuple(e for e in EQUIPMENT if e in found)


NUMBER_WORDS = {"one": 1, "a": 1, "an": 1, "two": 2, "twice": 2, "three": 3, "four": 4,
                "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
                "fifty": 50, "sixty": 60, "ninety": 90}


def parse_number(value):
    """'3', '3 days', 'four', '1.5' -> a number, or None if there is none."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    t = str(value).lower()
    found = re.findall(r"\d+(?:[.,]\d+)?", t)
    if found:
        return float(found[0].replace(",", "."))
    for word in sorted(NUMBER_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", t) and word not in ("a", "an"):
            return float(NUMBER_WORDS[word])
    return None


def to_int(value, low, high, default):
    number = parse_number(value)
    if number is None:
        return default
    return max(low, min(high, int(number)))


def to_minutes(value):
    """'60', '45 min', '1 hour', 'an hour', '1.5 hours', 'half an hour' -> minutes (or None)."""
    t = str(value).lower()
    if "half an hour" in t or "half hour" in t:
        return 30
    if re.search(r"\b(hours?|hrs?|h)\b", t) or re.search(r"\d\s*h(?![a-z])", t):
        hours = parse_number(t)
        if hours is None:
            hours = 1.0                      # "an hour"
        if "and a half" in t:
            hours += 0.5
        extra = re.search(r"\d\s*h(?:ours?|rs?)?\s*(?:and\s*)?(\d+)", t)   # "1h30", "1 hour 15 min"
        return int(hours * 60 + (int(extra.group(1)) if extra else 0))
    number = parse_number(t)
    return None if number is None else int(number)


def injuries_in(text):
    """Find injured body parts in a text: 'bad knee, sore shoulder' -> ('knee', 'shoulder')."""
    t = str(text).lower()
    return tuple(sorted({part for word, part in BODY_PART_WORDS.items()
                         if re.search(rf"\b{word}s?\b", t)}))


INJURY_WORDS = ("injur", "pain", "hurt", "sore", "surgery", "operat", "problem", "bad ", "weak",
                "torn", "sprain", "broke", "fractur", "tendin")


def injuries_mentioned(text):
    """Body parts the user says are injured or painful: 'push-ups hurt my wrist' -> ('wrist',)."""
    return injuries_in(text) if any(w in str(text).lower() for w in INJURY_WORDS) else ()


def injuries_from_memory():
    """Body parts mentioned in remembered facts that are about an injury."""
    parts = set()
    for fact in load_memory():
        if any(w in fact.lower() for w in INJURY_WORDS):
            parts.update(injuries_in(fact))
    return tuple(sorted(parts))


def plan_as_text(plan, fitness=None):
    lines = []
    if fitness is not None:
        lines.append(f"Plan fitness: {fitness}/100.")
    for i, day in enumerate(plan, 1):
        items = ", ".join(f'{d["exercise"]} {d["sets"]}x{d["reps"]}' for d in day)
        lines.append(f"Day {i} ({day_label(day)}): {items}. Rest {day[0]['rest']}.")
    return "\n".join(lines)


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:40].strip("-")
    if not s:   # a name like "!!!" -> a unique file name instead of a shared "plan.json"
        s = "plan-" + hashlib.md5(str(name).encode("utf-8")).hexdigest()[:6]
    return s


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def create_workout_plan(goal: str, level: str, days_per_week: int, minutes_per_session: int,
                        equipment: str, focus_muscles: str = "", injuries: str = "") -> str:
    """Create a personal weekly workout plan with a genetic algorithm.
    Only call this when you know the user's goal, level, days per week, minutes per
    session and equipment. Never write a workout plan yourself: always use this tool.

    Args:
        goal: strength, hypertrophy (build muscle), endurance, or general fitness.
        level: beginner, intermediate or advanced.
        days_per_week: training days per week, 2 to 6.
        minutes_per_session: minutes per training session, 30 to 120.
        equipment: comma-separated list, e.g. "dumbbells, pull-up bar". Use "none" for bodyweight only.
        focus_muscles: optional comma-separated muscles to train extra, e.g. "glutes, back".
        injuries: optional injured or painful body parts, e.g. "knee" or "shoulder, wrist".
    """
    # Injuries the user mentions now AND injuries remembered from earlier conversations
    avoid = tuple(sorted(set(injuries_in(injuries)) | set(injuries_from_memory())))
    profile = UserProfile(
        goal=normalize_goal(goal),
        level=normalize_level(level),
        days=to_int(days_per_week, 2, 6, 3),
        minutes=to_int(minutes_per_session, 30, 120, 60),
        equipment=normalize_equipment(equipment),
        focus=tuple(m for m in ("chest", "back", "shoulders", "quads", "hamstrings", "glutes",
                                "biceps", "triceps", "core", "calves")
                    if m in str(focus_muscles).lower()),
        avoid=avoid,
    )
    try:
        ga = WorkoutGA(profile, seed=STATE.seed)
    except ValueError as err:
        return f"Error: {err}"
    result = ga.run()

    STATE.ga, STATE.profile, STATE.genome = ga, profile, result.genome
    STATE.plan, STATE.fitness = result.plan, result.fitness
    STATE.random_baseline, STATE.history_best = result.random_baseline, result.history_best
    STATE.name, STATE.unsaved_changes = "", False

    used = (f"Used: goal={profile.goal}, level={profile.level}, {profile.days} days, "
            f"{profile.minutes} min, equipment={', '.join(profile.equipment)}.")
    if avoid:
        used += (f" Because of the user's {', '.join(avoid)} injury, exercises that stress it "
                 "were left out; mention this and advise checking with a doctor or physio.")
    notes = " ".join(result.warnings)
    return (f"Plan created by the genetic algorithm ({ga.generations} generations). {used}\n"
            f"Random plans score {result.random_baseline}/100 on average; this plan scores "
            f"{result.fitness}/100.\n{plan_as_text(result.plan)}\n{notes}").strip() + (
            "\nNow answer the user in 2-4 short sentences: what each day trains, and the fitness "
            "score compared with random plans. The full plan is already shown next to the chat, "
            "so don't list every exercise. The plan is not saved yet, so finish your answer by "
            "asking if you should save it.")


@tool
def swap_exercise(day: int, exercise: str, injuries: str = "") -> str:
    """Replace one exercise in the current plan with the most similar exercise (K-nearest
    neighbours). Use this when the user dislikes an exercise, finds it too hard, or it hurts.

    Args:
        day: the day number of the exercise in the plan (1 = first day).
        exercise: the name of the exercise to replace, as it appears in the plan.
        injuries: optional body part that hurts, e.g. "wrist" when an exercise hurts the wrist.
    """
    if not STATE.plan:
        return "Error: there is no plan yet. Create a plan first."
    d = to_int(day, 1, len(STATE.plan), 1) - 1
    names = [x["exercise"] for x in STATE.plan[d]]
    old = find_exercise(exercise, names)
    if not old:                                       # maybe it is on another day
        for i, other in enumerate(STATE.plan):
            old = find_exercise(exercise, [x["exercise"] for x in other])
            if old:
                d = i
                break
    if not old:
        return (f"Error: '{exercise}' is not in the plan. Day {d + 1} has: {', '.join(names)}. "
                "Ask the user which of these exercises they mean.")
    target = next(e for e in STATE.ga.pool if e.name == old)
    # Injuries said now, remembered earlier, or already in the plan's profile: never
    # suggest a replacement that stresses the same body part.
    avoid = tuple(sorted(set(injuries_in(injuries)) | set(injuries_from_memory())
                         | set(STATE.profile.avoid if STATE.profile else ())))
    risky = set().union(*(INJURY_RISKS.get(part, set()) for part in avoid))
    neighbours = nearest_neighbours(target, STATE.ga.pool, k=3,
                                    exclude=[x["exercise"] for x in STATE.plan[d]] + sorted(risky))
    if not neighbours:
        return f"Error: no similar exercise is available with this equipment to replace {old}."
    new, distance = neighbours[0]
    before = STATE.fitness
    STATE.genome, STATE.fitness, _, STATE.plan = STATE.ga.swap(STATE.genome, d, old, new.name)
    others = ", ".join(f"{e.name} ({dist:.2f})" for e, dist in neighbours[1:])
    note = ""
    if avoid:
        note += (f"\nBecause of the user's {', '.join(avoid)} injury, exercises that stress it "
                 "were left out; mention this and advise checking with a doctor or physio.")
    if STATE.name:
        STATE.unsaved_changes = True
        note += (f"\nThis change is NOT saved yet. Ask the user if they want to save the updated "
                f"plan (as '{STATE.name}' again, or under a new name).")
    return (f"Swapped {old} for {new.name} on day {d + 1} (KNN distance {distance:.2f}). "
            f"Plan fitness {before} -> {STATE.fitness}. Other similar options: {others or 'none'}.\n"
            f"{plan_as_text([STATE.plan[d]]).replace('Day 1', f'Day {d + 1}')}{note}")


def find_exercise(query, names):
    """Match what the user/model typed ('the push-ups', 'RDL squat') to an exercise name.
    Strict on purpose: better to ask again than to swap the wrong exercise."""
    q = str(query).lower().strip()
    if not q:
        return None
    lower = {n.lower(): n for n in names}
    if q in lower:
        return lower[q]
    inside = [n for low, n in lower.items() if low in q]          # "the push-ups" -> Push-up
    if inside:
        return max(inside, key=len)
    containing = [n for low, n in lower.items() if q.rstrip("s") in low]   # "lunges" -> Walking lunge
    if containing:                     # "squat" on a day with two squats -> the first one
        return containing[0]
    close = difflib.get_close_matches(q, list(lower), n=1, cutoff=0.75)
    return lower[close[0]] if close else None


@tool
def save_plan(name: str) -> str:
    """Save the current workout plan so the user can view it later.

    Args:
        name: a short name for the plan, e.g. "winter plan".
    """
    if not STATE.plan:
        return "Error: there is no plan to save yet."
    PLANS_DIR.mkdir(parents=True, exist_ok=True)
    p = STATE.profile
    record = {
        "name": str(name), "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "profile": {"goal": p.goal, "level": p.level, "days": p.days, "minutes": p.minutes,
                    "equipment": list(p.equipment), "focus": list(p.focus),
                    "avoid": list(p.avoid)},
        "fitness": STATE.fitness, "genome": STATE.genome, "plan": STATE.plan,
    }
    path = PLANS_DIR / f"{slug(name)}.json"
    verb = "Updated the saved plan" if path.exists() else "Saved the plan as"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    STATE.name, STATE.unsaved_changes = str(name), False
    return (f"{verb} '{name}' ({path.name}). Now confirm this to the user in your "
            f"own words, for example: Your plan is saved as '{name}'. Just ask me any time to "
            "show your saved plans or to open it again. The plan is saved now, so do NOT ask "
            "to save it again.")


PLAN_KEYS = {"name", "saved_at", "profile", "fitness", "genome", "plan"}
PROFILE_KEYS = {"goal", "level", "days", "minutes", "equipment"}


def saved_plans():
    """All readable saved plans, newest first. Broken or incomplete files are skipped."""
    if not PLANS_DIR.exists():
        return []
    plans = []
    for f in sorted(PLANS_DIR.glob("*.json")):
        try:
            record = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            continue
        if (not isinstance(record, dict) or not PLAN_KEYS <= record.keys()
                or not isinstance(record["profile"], dict) or not PROFILE_KEYS <= record["profile"].keys()):
            continue
        record["name"], record["saved_at"] = str(record["name"]), str(record["saved_at"])
        record["file"] = f.name
        plans.append(record)
    return sorted(plans, key=lambda r: r.get("saved_at", ""), reverse=True)


@tool
def list_saved_plans() -> str:
    """List all workout plans the user saved earlier."""
    plans = saved_plans()
    if not plans:
        return "No saved plans yet."
    return "Saved plans:\n" + "\n".join(
        f"- {r['name']} (saved {r['saved_at']}, {r['profile']['goal']}, "
        f"{r['profile']['days']} days, fitness {r['fitness']})" for r in plans)


@tool
def load_plan(name: str) -> str:
    """Open a saved workout plan again, so the user can view or change it.

    Args:
        name: the name of the saved plan.
    """
    plans = saved_plans()
    if not plans:
        return "Error: there are no saved plans."
    r = find_saved_plan(name, plans)
    if r is None:
        return (f"Error: no plan called '{name}'. "
                f"Saved plans: {', '.join(x['name'] for x in plans)}.")
    pr = r["profile"]
    profile = UserProfile(goal=pr["goal"], level=pr["level"], days=pr["days"], minutes=pr["minutes"],
                          equipment=tuple(pr["equipment"]), focus=tuple(pr.get("focus", ())),
                          avoid=tuple(pr.get("avoid", ())))   # same pool -> genome still fits
    ga = WorkoutGA(profile)
    STATE.ga, STATE.profile, STATE.genome = ga, profile, r["genome"]
    STATE.plan, STATE.fitness, STATE.name = r["plan"], r["fitness"], r["name"]
    STATE.history_best, STATE.random_baseline, STATE.unsaved_changes = [], 0.0, False
    return f"Loaded '{r['name']}' (saved {r['saved_at']}).\n{plan_as_text(r['plan'], r['fitness'])}"


def find_saved_plan(name, plans=None):
    """Find a saved plan by (part of) its name. Returns the record or None."""
    plans = saved_plans() if plans is None else plans
    by_lower = {r["name"].lower(): r for r in plans}
    q = str(name).lower().strip()
    if q in by_lower:
        return by_lower[q]
    part = [r for low, r in by_lower.items() if q and (q in low or low in q)]
    if part:
        return part[0]
    close = difflib.get_close_matches(q, list(by_lower), n=1, cutoff=0.6)
    return by_lower[close[0]] if close else None


def delete_saved_plan(record):
    """Delete a saved plan's file (used by the tool and by the app's delete button)."""
    (PLANS_DIR / record["file"]).unlink(missing_ok=True)
    if STATE.name == record["name"]:
        STATE.name, STATE.unsaved_changes = "", False   # the open plan is no longer saved


@tool
def delete_plan(name: str) -> str:
    """Delete a saved workout plan. Only use this when the user clearly asks to delete one.

    Args:
        name: the name of the saved plan to delete.
    """
    plans = saved_plans()
    r = find_saved_plan(name, plans) if plans else None
    if r is None:
        names = ", ".join(x["name"] for x in plans) or "none"
        return f"Error: no saved plan called '{name}'. Saved plans: {names}."
    delete_saved_plan(r)
    return f"Deleted the saved plan '{r['name']}'."


# ---------------------------------------------------------------------------
# Long-term memory
# ---------------------------------------------------------------------------
def load_memory():
    """The remembered facts, or [] when the file is missing, broken or not a list of texts."""
    try:
        facts = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return []
    return [f for f in facts if isinstance(f, str)] if isinstance(facts, list) else []


def clear_memory():
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()


@tool
def remember_user(fact: str) -> str:
    """Remember a lasting fact about the user for future conversations, such as their
    goal, experience, available equipment, schedule or an injury.

    Args:
        fact: one short fact, e.g. "Has a knee injury" or "Trains at home with dumbbells".
    """
    fact = str(fact).strip()
    if not fact:
        return "Error: the fact is empty."
    facts = load_memory()
    if fact.lower() not in (f.lower() for f in facts):
        facts.append(fact)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        MEMORY_FILE.write_text(json.dumps(facts[-20:], indent=2), encoding="utf-8")
    return f"Remembered: {fact}"


TOOLS = [create_workout_plan, swap_exercise, save_plan, list_saved_plans, load_plan, delete_plan,
         remember_user]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def run_tool(name, args):
    """Run a tool safely: fix argument types, and turn ANY error into a message the
    LLM can read and react to, so the agent never crashes during the demo."""
    t = TOOLS_BY_NAME.get(name)
    if t is None:
        return f"Error: there is no tool called '{name}'. Available tools: {', '.join(TOOLS_BY_NAME)}."
    args = dict(args or {})
    unreadable = []
    for key, spec in t.args.items():
        if key in args and spec.get("type") == "integer" and not isinstance(args[key], int):
            number = to_minutes(args[key]) if "minutes" in key else parse_number(args[key])
            if number is None:
                unreadable.append(f"{key}={args[key]!r}")
                del args[key]
            else:
                args[key] = int(number)
        if key in args and spec.get("type") == "string" and not isinstance(args[key], str):
            args[key] = ", ".join(map(str, args[key])) if isinstance(args[key], (list, tuple)) else str(args[key])
    missing = [k for k in t.args if k not in args and "default" not in t.args[k]]
    if missing:
        detail = f" (could not read a number from {', '.join(unreadable)})" if unreadable else ""
        return (f"Error: missing information for {name}: {', '.join(missing)}{detail}. "
                "Ask the user for it before calling the tool again.")
    try:
        return str(t.invoke(args))
    except Exception as err:   # noqa: BLE001 - the demo must never crash
        return f"Error while running {name}: {err}. Check the arguments and try again."
