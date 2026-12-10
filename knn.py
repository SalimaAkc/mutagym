"""
Mutagym - exercise swap with K-Nearest Neighbours (lesson 5).

Every exercise becomes a feature vector (a point in space). Two exercises that
are close to each other train the body in a similar way. To swap an exercise,
we look for its k nearest neighbours: the exercises with the smallest
Euclidean distance to it.

Feature vector of one exercise (32 numbers):
  - primary muscle   one-hot, 10 values   (chest = [1,0,0,...])
  - secondary muscles multi-hot, 10 values, weight 0.5
  - movement pattern one-hot, 4 values    (push, pull, legs, core)
  - compound         1 value              (1 = multi-joint, 0 = isolation)
  - difficulty       1 value, scaled 0..1 (beginner 0, advanced 1)
  - equipment        one-hot, 6 values, small weight 0.3

The primary muscle and pattern weigh the most, so a swap for "Barbell bench
press" is another chest press, not a biceps curl.
"""

import math

from exercises import EQUIPMENT, MUSCLE_GROUPS

PATTERNS = ["push", "pull", "legs", "core"]

# How much each feature group counts in the distance
W_MUSCLE = 2.0
W_SECONDARY = 0.5
W_PATTERN = 1.0
W_COMPOUND = 1.0
W_DIFFICULTY = 0.5
W_EQUIPMENT = 0.3


def features(ex):
    """Turn an exercise into a list of numbers."""
    vec = [W_MUSCLE if ex.muscle == m else 0.0 for m in MUSCLE_GROUPS]
    vec += [W_SECONDARY if m in ex.secondary else 0.0 for m in MUSCLE_GROUPS]
    vec += [W_PATTERN if ex.pattern == p else 0.0 for p in PATTERNS]
    vec.append(W_COMPOUND if ex.compound else 0.0)
    vec.append(W_DIFFICULTY * (ex.difficulty - 1) / 2)
    vec += [W_EQUIPMENT if ex.equipment == q else 0.0 for q in EQUIPMENT]
    return vec


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def nearest_neighbours(target, pool, k=3, exclude=()):
    """Return the k exercises in `pool` closest to `target`, as (exercise, distance).

    `exclude` holds exercise names that may not be suggested
    (the exercise itself and the others already in that session).
    """
    t = features(target)
    candidates = [(e, euclidean(t, features(e))) for e in pool
                  if e.name != target.name and e.name not in exclude]
    candidates.sort(key=lambda pair: pair[1])
    return candidates[:k]


if __name__ == "__main__":
    from exercises import EXERCISES, available_exercises
    pool = available_exercises(("bodyweight", "dumbbells"), 1)
    target = next(e for e in EXERCISES if e.name == "Dumbbell bench press")
    print(f"Nearest neighbours of {target.name}:")
    for ex, dist in nearest_neighbours(target, pool, k=3):
        print(f"  {ex.name:<28} distance {dist:.2f}")
