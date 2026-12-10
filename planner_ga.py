"""
Mutagym - genetic algorithm engine of the AI workout planner.

The idea (lesson 11, genetic algorithms):

  1. Initialization  - create a population of random weekly plans
  2. Fitness         - score every plan: how good is it for THIS user?
  3. Selection       - better plans get a higher chance to become parents
  4. Crossover       - children combine days/exercises of two parents
  5. Mutation        - randomly swap an exercise, to keep exploring
  6. Repeat for a number of generations, keep the best plan (elitism)

A chromosome is a weekly plan: a flat list of genes, where every gene is the
index of an exercise in the user's pool. The list is cut into training days:

    [ 3, 17, 25, 8 | 11, 40, 2, 30 | 25, 9, 14, 6 ]
       day 1           day 2           day 3
"""

import random
from dataclasses import dataclass, field

from exercises import MUSCLE_GROUPS, available_exercises

# ---------------------------------------------------------------------------
# Training rules per goal (based on common strength & conditioning guidelines)
# ---------------------------------------------------------------------------
GOALS = {
    "strength":    {"sets": 5, "reps": "3-5",   "rest": "2-3 min", "minutes_per_ex": 12, "compound_target": 0.80},
    "hypertrophy": {"sets": 4, "reps": "8-12",  "rest": "60-90 s", "minutes_per_ex": 9,  "compound_target": 0.60},
    "endurance":   {"sets": 3, "reps": "15-20", "rest": "30-45 s", "minutes_per_ex": 6,  "compound_target": 0.50},
    "general fitness": {"sets": 3, "reps": "10-12", "rest": "60 s", "minutes_per_ex": 8, "compound_target": 0.60},
}

LEVELS = {"beginner": 1, "intermediate": 2, "advanced": 3}

# Big muscle groups need more weekly volume than small ones
MAJOR_MUSCLES = {"chest", "back", "shoulders", "quads", "hamstrings", "glutes"}

# How much each fitness criterion counts (sums to 1.0)
WEIGHTS = {
    "muscle balance": 0.30,
    "recovery": 0.20,
    "no repeats": 0.15,
    "compound ratio": 0.15,
    "push/pull balance": 0.10,
    "session structure": 0.10,
}


@dataclass
class UserProfile:
    goal: str = "hypertrophy"
    level: str = "beginner"
    days: int = 3
    minutes: int = 60
    equipment: tuple = ("bodyweight", "dumbbells")
    focus: tuple = ()  # muscle groups the user wants extra work on
    avoid: tuple = ()  # injured body parts, e.g. ("knee",): risky exercises are left out


@dataclass
class GAResult:
    plan: list                      # list of days, each a list of dicts
    fitness: float                  # 0-100
    breakdown: dict                 # score per criterion, 0-100
    history_best: list = field(default_factory=list)
    history_avg: list = field(default_factory=list)
    random_baseline: float = 0.0    # average fitness of random plans
    warnings: list = field(default_factory=list)
    genome: list = field(default_factory=list)  # the best chromosome itself


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------
class WorkoutGA:
    def __init__(self, profile: UserProfile, population_size=120, generations=150,
                 mutation_rate=0.08, crossover_rate=0.9, tournament_size=3,
                 elitism=2, seed=None):
        self.p = profile
        self.seed = seed
        self.rng = random.Random(seed)
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.elitism = elitism

        self.rules = GOALS[profile.goal]
        self.pool = available_exercises(profile.equipment, LEVELS[profile.level], profile.avoid)
        if len(self.pool) < 4:
            raise ValueError("Not enough exercises for this equipment. Add more equipment.")

        # Tell the user when their equipment makes a good plan impossible
        self.warnings = []
        patterns = {e.pattern for e in self.pool}
        for pat, tip in [("pull", "a pull-up bar or resistance bands"),
                         ("push", "dumbbells or resistance bands"),
                         ("legs", "dumbbells")]:
            if pat not in patterns:
                self.warnings.append(f"No '{pat}' exercises available at your level with this "
                                     f"equipment, so the plan will be unbalanced. Try adding {tip}.")

        # Exercises per session, from available time (10 min warm-up)
        per_day = round((profile.minutes - 10) / self.rules["minutes_per_ex"])
        self.slots = max(3, min(8, per_day))
        self.genome_length = profile.days * self.slots

        # Beginners do one set less per exercise
        self.sets = max(2, self.rules["sets"] - (1 if profile.level == "beginner" else 0))

        # Desired share of the weekly volume for each muscle group
        weights = {}
        for m in MUSCLE_GROUPS:
            w = 1.0 if m in MAJOR_MUSCLES else 0.5
            if m in profile.focus:
                w *= 1.6
            weights[m] = w
        # Only aim for muscles that can actually be trained with this pool
        trainable = {e.muscle for e in self.pool} | {s for e in self.pool for s in e.secondary}
        total = sum(w for m, w in weights.items() if m in trainable)
        self.target_share = {m: (weights[m] / total if m in trainable else 0.0)
                             for m in MUSCLE_GROUPS}

    # ----- representation ---------------------------------------------------
    def random_individual(self):
        return [self.rng.randrange(len(self.pool)) for _ in range(self.genome_length)]

    def split_days(self, genome):
        return [genome[d * self.slots:(d + 1) * self.slots] for d in range(self.p.days)]

    # ----- fitness ----------------------------------------------------------
    def evaluate(self, genome):
        """Return (fitness 0-100, breakdown dict). Each criterion is scored 0..1."""
        days = self.split_days(genome)
        ex = self.pool
        scores = {}

        # 1. Muscle balance: compare weekly volume share with the target share.
        volume = {m: 0.0 for m in MUSCLE_GROUPS}
        for day in days:
            for g in day:
                volume[ex[g].muscle] += self.sets
                for s in ex[g].secondary:
                    volume[s] += self.sets * 0.5
        total = sum(volume.values())
        l1 = sum(abs(volume[m] / total - self.target_share[m]) for m in MUSCLE_GROUPS)
        scores["muscle balance"] = max(0.0, 1 - l1 / 2)   # L1 distance is in [0, 2]

        # 2. Recovery: avoid hitting the same big muscle with a compound lift
        #    on two training days in a row (muscles need ~48h).
        def heavy(day):
            return {ex[g].muscle for g in day if ex[g].compound and ex[g].muscle in MAJOR_MUSCLES}
        overlaps = 0
        pairs = len(days) - 1 if len(days) < 5 else len(days)   # 5+ days: week wraps around
        for d in range(pairs):
            overlaps += len(heavy(days[d]) & heavy(days[(d + 1) % len(days)]))
        scores["recovery"] = 1 / (1 + 0.35 * overlaps)

        # 3. No repeats: same exercise twice in one session, or > 2x per week.
        repeats = 0
        week_count = {}
        for day in days:
            repeats += len(day) - len(set(day))
            for g in set(day):
                week_count[g] = week_count.get(g, 0) + 1
        repeats += sum(c - 2 for c in week_count.values() if c > 2)
        scores["no repeats"] = max(0.0, 1 - repeats / self.slots)

        # 4. Compound ratio: strength plans need mostly multi-joint lifts.
        share = sum(ex[g].compound for g in genome) / len(genome)
        scores["compound ratio"] = max(0.0, 1 - 2 * abs(share - self.rules["compound_target"]))

        # 5. Push / pull balance protects the shoulders.
        push = sum(1 for g in genome if ex[g].pattern == "push")
        pull = sum(1 for g in genome if ex[g].pattern == "pull")
        scores["push/pull balance"] = min(push, pull) / max(push, pull) if max(push, pull) else 0.0

        # 6. Session structure: every day has >= 1 compound lift and does not
        #    spend more than half of the session on a single muscle group.
        good_days = 0
        for day in days:
            has_compound = any(ex[g].compound for g in day)
            biggest = max(sum(1 for g in day if ex[g].muscle == m) for m in MUSCLE_GROUPS)
            if has_compound and biggest <= self.slots / 2:
                good_days += 1
        scores["session structure"] = good_days / len(days)

        fitness = 100 * sum(WEIGHTS[k] * v for k, v in scores.items())
        return fitness, {k: round(100 * v, 1) for k, v in scores.items()}

    def fitness(self, genome):
        return self.evaluate(genome)[0]

    # ----- genetic operators ------------------------------------------------
    def tournament_selection(self, population, fitnesses):
        """Pick k random plans, the fittest one becomes a parent."""
        contenders = self.rng.sample(range(len(population)), self.tournament_size)
        best = max(contenders, key=lambda i: fitnesses[i])
        return population[best]

    def crossover(self, a, b):
        """Day-wise uniform crossover: each training day comes from parent A or B.
        This keeps good sessions intact instead of cutting them in half."""
        if self.rng.random() > self.crossover_rate:
            return a[:], b[:]
        c1, c2 = [], []
        for d in range(self.p.days):
            s = slice(d * self.slots, (d + 1) * self.slots)
            if self.rng.random() < 0.5:
                c1 += a[s]; c2 += b[s]
            else:
                c1 += b[s]; c2 += a[s]
        return c1, c2

    def mutate(self, genome):
        """Each gene has a small chance to be replaced by a random exercise."""
        return [self.rng.randrange(len(self.pool)) if self.rng.random() < self.mutation_rate else g
                for g in genome]

    # ----- main loop --------------------------------------------------------
    def run(self, on_generation=None):
        population = [self.random_individual() for _ in range(self.population_size)]
        fitnesses = [self.fitness(ind) for ind in population]
        random_baseline = sum(fitnesses) / len(fitnesses)
        history_best, history_avg = [], []

        for gen in range(self.generations):
            # Elitism: the best plans survive unchanged
            ranked = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
            new_population = [population[i][:] for i in ranked[:self.elitism]]

            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(population, fitnesses)
                parent2 = self.tournament_selection(population, fitnesses)
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(self.mutate(child1))
                if len(new_population) < self.population_size:
                    new_population.append(self.mutate(child2))

            population = new_population
            fitnesses = [self.fitness(ind) for ind in population]
            history_best.append(max(fitnesses))
            history_avg.append(sum(fitnesses) / len(fitnesses))
            if on_generation:
                on_generation(gen + 1, self.generations)

        best = population[max(range(len(population)), key=lambda i: fitnesses[i])]
        score, breakdown = self.evaluate(best)
        return GAResult(plan=self.decode(best), fitness=round(score, 1), breakdown=breakdown,
                        history_best=history_best, history_avg=history_avg,
                        random_baseline=round(random_baseline, 1), warnings=self.warnings,
                        genome=best[:])

    # ----- baseline: random search -----------------------------------------
    def random_search(self, evaluations=None):
        """Try random plans and keep the best one, with the SAME number of
        fitness evaluations as the GA (population x (generations + 1)).
        If the GA wins, the evolution matters - not just the number of tries.
        Returns (best fitness, best-so-far per generation-sized chunk)."""
        budget = evaluations or self.population_size * (self.generations + 1)
        rng = random.Random(None if self.seed is None else self.seed + 10_000)
        best, history = 0.0, []
        for i in range(budget):
            genome = [rng.randrange(len(self.pool)) for _ in range(self.genome_length)]
            best = max(best, self.fitness(genome))
            if (i + 1) % self.population_size == 0:
                history.append(best)
        return round(best, 1), history[1:]   # chunk 0 = the GA's random first generation

    # ----- KNN swap: replace one exercise and re-score ----------------------
    def swap(self, genome, day_index, old_name, new_name):
        """Replace an exercise in one training day and return the new GAResult
        parts (genome, fitness, breakdown, plan)."""
        new_gene = next(i for i, e in enumerate(self.pool) if e.name == new_name)
        genome = genome[:]
        start = day_index * self.slots
        for pos in range(start, start + self.slots):
            if self.pool[genome[pos]].name == old_name:
                genome[pos] = new_gene
        score, breakdown = self.evaluate(genome)
        return genome, round(score, 1), breakdown, self.decode(genome)

    # ----- turn a chromosome into a readable plan --------------------------
    def decode(self, genome):
        order = {"legs": 0, "push": 1, "pull": 1, "core": 3}
        plan = []
        for day in self.split_days(genome):
            exercises = [self.pool[g] for g in dict.fromkeys(day)]  # drop in-session duplicates
            # Compound lifts first while fresh, isolation next, core last
            exercises.sort(key=lambda e: (e.pattern == "core", not e.compound, order[e.pattern]))
            plan.append([{
                "exercise": e.name,
                "muscle": e.muscle,
                "type": "compound" if e.compound else "isolation",
                "equipment": e.equipment,
                "sets": self.sets,
                "reps": "30-45 s" if e.name in ("Plank", "Side plank") else self.rules["reps"],
                "rest": self.rules["rest"],
            } for e in exercises])
        return plan


def day_label(day):
    """Name a session after the muscles it trains most."""
    counts = {}
    for item in day:
        weight = 1.0 if item["muscle"] in MAJOR_MUSCLES else 0.4   # big muscles name the day
        counts[item["muscle"]] = counts.get(item["muscle"], 0) + weight
    top = sorted(counts, key=counts.get, reverse=True)[:2]
    return " & ".join(m.capitalize() for m in top)


if __name__ == "__main__":
    profile = UserProfile(goal="hypertrophy", level="intermediate", days=4, minutes=60,
                          equipment=("bodyweight", "dumbbells", "barbell", "pull-up bar"))
    result = WorkoutGA(profile, seed=42).run()
    print(f"Random plans: {result.random_baseline}  ->  GA best: {result.fitness}")
    print(result.breakdown)
    for i, day in enumerate(result.plan, 1):
        print(f"\nDay {i}: {day_label(day)}")
        for item in day:
            print(f"  {item['exercise']:<28} {item['sets']} x {item['reps']}")
