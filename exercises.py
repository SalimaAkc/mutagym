"""
Exercise database for Mutagym, the AI workout planner.

Every exercise is described by a few features that the genetic algorithm's
fitness function uses to judge a plan:

- muscle:     primary muscle group (used for weekly volume and recovery)
- secondary:  muscle groups that also work (count as half a set)
- pattern:    movement pattern ("push", "pull", "legs", "core") for balance
- compound:   True if the exercise uses several joints (squat, row, ...)
- equipment:  what you need to do it
- difficulty: 1 = beginner, 2 = intermediate, 3 = advanced
"""

from dataclasses import dataclass, field

MUSCLE_GROUPS = ["chest", "back", "shoulders", "quads", "hamstrings",
                 "glutes", "biceps", "triceps", "core", "calves"]

EQUIPMENT = ["bodyweight", "dumbbells", "barbell", "machines",
             "pull-up bar", "resistance bands"]


@dataclass(frozen=True)
class Exercise:
    name: str
    muscle: str
    pattern: str
    compound: bool
    equipment: str
    difficulty: int
    secondary: tuple = field(default_factory=tuple)


EXERCISES = [
    # ---------- Chest (push) ----------
    Exercise("Push-up", "chest", "push", True, "bodyweight", 1, ("triceps", "shoulders")),
    Exercise("Incline push-up", "chest", "push", True, "bodyweight", 1, ("triceps",)),
    Exercise("Barbell bench press", "chest", "push", True, "barbell", 2, ("triceps", "shoulders")),
    Exercise("Dumbbell bench press", "chest", "push", True, "dumbbells", 1, ("triceps", "shoulders")),
    Exercise("Incline dumbbell press", "chest", "push", True, "dumbbells", 2, ("shoulders", "triceps")),
    Exercise("Machine chest press", "chest", "push", True, "machines", 1, ("triceps",)),
    Exercise("Dumbbell fly", "chest", "push", False, "dumbbells", 2),
    Exercise("Band chest press", "chest", "push", True, "resistance bands", 1, ("triceps",)),
    Exercise("Dips", "chest", "push", True, "bodyweight", 3, ("triceps", "shoulders")),

    # ---------- Back (pull) ----------
    Exercise("Pull-up", "back", "pull", True, "pull-up bar", 3, ("biceps",)),
    Exercise("Chin-up", "back", "pull", True, "pull-up bar", 2, ("biceps",)),
    Exercise("Barbell row", "back", "pull", True, "barbell", 2, ("biceps",)),
    Exercise("One-arm dumbbell row", "back", "pull", True, "dumbbells", 1, ("biceps",)),
    Exercise("Lat pulldown", "back", "pull", True, "machines", 1, ("biceps",)),
    Exercise("Seated cable row", "back", "pull", True, "machines", 1, ("biceps",)),
    Exercise("Band row", "back", "pull", True, "resistance bands", 1, ("biceps",)),
    Exercise("Inverted row", "back", "pull", True, "bodyweight", 2, ("biceps",)),

    # ---------- Shoulders (push / pull) ----------
    Exercise("Overhead barbell press", "shoulders", "push", True, "barbell", 2, ("triceps",)),
    Exercise("Dumbbell shoulder press", "shoulders", "push", True, "dumbbells", 1, ("triceps",)),
    Exercise("Lateral raise", "shoulders", "push", False, "dumbbells", 1),
    Exercise("Pike push-up", "shoulders", "push", True, "bodyweight", 2, ("triceps",)),
    Exercise("Band face pull", "shoulders", "pull", False, "resistance bands", 1, ("back",)),
    Exercise("Rear delt fly", "shoulders", "pull", False, "dumbbells", 1, ("back",)),

    # ---------- Legs ----------
    Exercise("Bodyweight squat", "quads", "legs", True, "bodyweight", 1, ("glutes",)),
    Exercise("Barbell back squat", "quads", "legs", True, "barbell", 2, ("glutes", "core")),
    Exercise("Goblet squat", "quads", "legs", True, "dumbbells", 1, ("glutes",)),
    Exercise("Leg press", "quads", "legs", True, "machines", 1, ("glutes",)),
    Exercise("Walking lunge", "quads", "legs", True, "bodyweight", 1, ("glutes", "hamstrings")),
    Exercise("Bulgarian split squat", "quads", "legs", True, "dumbbells", 2, ("glutes",)),
    Exercise("Leg extension", "quads", "legs", False, "machines", 1),
    Exercise("Romanian deadlift", "hamstrings", "legs", True, "barbell", 2, ("glutes", "back")),
    Exercise("Dumbbell Romanian deadlift", "hamstrings", "legs", True, "dumbbells", 1, ("glutes",)),
    Exercise("Conventional deadlift", "hamstrings", "legs", True, "barbell", 3, ("glutes", "back", "core")),
    Exercise("Lying leg curl", "hamstrings", "legs", False, "machines", 1),
    Exercise("Glute bridge", "glutes", "legs", False, "bodyweight", 1, ("hamstrings",)),
    Exercise("Barbell hip thrust", "glutes", "legs", True, "barbell", 2, ("hamstrings",)),
    Exercise("Band lateral walk", "glutes", "legs", False, "resistance bands", 1),
    Exercise("Standing calf raise", "calves", "legs", False, "bodyweight", 1),
    Exercise("Machine calf raise", "calves", "legs", False, "machines", 1),

    # ---------- Arms ----------
    Exercise("Dumbbell biceps curl", "biceps", "pull", False, "dumbbells", 1),
    Exercise("Barbell curl", "biceps", "pull", False, "barbell", 1),
    Exercise("Band curl", "biceps", "pull", False, "resistance bands", 1),
    Exercise("Triceps pushdown", "triceps", "push", False, "machines", 1),
    Exercise("Overhead dumbbell extension", "triceps", "push", False, "dumbbells", 1),
    Exercise("Bench dips", "triceps", "push", False, "bodyweight", 1, ("chest",)),

    # ---------- Core ----------
    Exercise("Plank", "core", "core", False, "bodyweight", 1),
    Exercise("Dead bug", "core", "core", False, "bodyweight", 1),
    Exercise("Hanging leg raise", "core", "core", False, "pull-up bar", 3),
    Exercise("Side plank", "core", "core", False, "bodyweight", 1),
    Exercise("Band Pallof press", "core", "core", False, "resistance bands", 2),
]


# Exercises that put a lot of stress on an injured body part. When the user has an
# injury, the planner leaves these out (a simple, conservative rule - not medical advice).
INJURY_RISKS = {
    "knee": {"Walking lunge", "Bulgarian split squat", "Barbell back squat", "Leg extension",
             "Bodyweight squat"},
    "shoulder": {"Overhead barbell press", "Dumbbell shoulder press", "Pike push-up", "Dips",
                 "Bench dips", "Lateral raise", "Pull-up"},
    "back": {"Conventional deadlift", "Romanian deadlift", "Barbell row", "Barbell back squat",
             "Dumbbell Romanian deadlift"},
    "wrist": {"Push-up", "Incline push-up", "Pike push-up", "Dips", "Bench dips",
              "Barbell curl", "Barbell bench press"},
    "elbow": {"Dips", "Bench dips", "Overhead dumbbell extension", "Triceps pushdown",
              "Barbell curl", "Chin-up"},
    "ankle": {"Walking lunge", "Bulgarian split squat", "Standing calf raise",
              "Machine calf raise", "Band lateral walk"},
    "hip": {"Bulgarian split squat", "Walking lunge", "Conventional deadlift",
            "Barbell hip thrust", "Band lateral walk"},
}
BODY_PART_WORDS = {"knee": "knee", "shoulder": "shoulder", "back": "back", "spine": "back",
                   "wrist": "wrist", "elbow": "elbow", "ankle": "ankle", "hip": "hip"}


def available_exercises(equipment, max_difficulty, avoid=()):
    """Content-based filter: keep only exercises the user can actually (and safely) do.
    `avoid` lists injured body parts, e.g. ("knee",)."""
    blocked = set().union(*(INJURY_RISKS.get(part, set()) for part in avoid))
    return [e for e in EXERCISES
            if e.equipment in equipment and e.difficulty <= max_difficulty
            and e.name not in blocked]
