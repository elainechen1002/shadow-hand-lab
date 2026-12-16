"""Train five adaptive pouring policies by cross-entropy search on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, astuple
import json
from pathlib import Path

import numpy as np

from .feedback import FEEDBACK_POLICY, Meter, adaptive_motion, rollout
from .policy import load_policy
from .scenarios import random_case
from .task import PourTask


SEEDS = (71, 113, 227, 379, 521)
BOUNDS = np.array(((1.78, 2.13), (.44, .83), (2.4, 7.2), (.35, .69), (-.065, .04)))


def fitness(task, motion, candidate, cases):
    meter = Meter(*candidate.tolist())
    scores = []
    for start, conditions in cases:
        result = rollout(task, motion, meter, start, conditions)
        scores.append(result.reward + .16 * result.success - .002 * task.steps * .02)
    return float(np.mean(scores))


def train_seed(seed, motion, rounds, population, cases_per_round):
    rng = np.random.default_rng(seed)
    task = PourTask()
    initial = np.array(astuple(Meter()))
    mean = initial.copy()
    spread = np.diff(BOUNDS, axis=1)[:, 0] * .22
    min_spread = spread * .16
    champion = mean.copy()
    finalists = []
    episodes = 0
    for index in range(rounds):
        cases = [random_case(rng, i) for i in range(cases_per_round)]
        samples = np.clip(rng.normal(mean, spread, (population - 2, len(mean))), *BOUNDS.T)
        candidates = np.vstack((mean, champion, samples))
        scores = np.array([fitness(task, motion, candidate, cases) for candidate in candidates])
        episodes += len(candidates) * len(cases)
        elite = candidates[np.argsort(scores)[-3:]]
        champion = elite[-1]
        finalists.append(champion.copy())
        finalists.append(elite[-2].copy())
        mean = .35 * mean + .65 * elite.mean(axis=0)
        spread = np.maximum(min_spread, .4 * spread + .6 * elite.std(axis=0))
        print(f"Seed {seed} · round {index + 1}/{rounds} · best return {max(scores):.3f}", flush=True)

    validation_rng = np.random.default_rng(41149)
    cases = [random_case(validation_rng, i) for i in range(18)]
    finalists = np.unique(np.vstack((*finalists, mean)), axis=0)
    finalists = finalists[np.any(finalists != initial, axis=1)]
    scores = [fitness(task, motion, candidate, cases) for candidate in finalists]
    episodes += len(finalists) * len(cases)
    best = int(np.argmax(scores))
    return {"seed": seed, "selection_return": scores[best], "episodes": episodes,
            "meter": asdict(Meter(*finalists[best].tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--population", type=int, default=7)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=FEEDBACK_POLICY)
    args = parser.parse_args()
    if (args.rounds < 1 or args.population < 5 or args.cases < 3 or args.cases % 3
            or args.workers < 1 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use distinct seeds, positive rounds and workers, a population of at least five, and cases in multiples of three.")

    legacy_motion = load_policy().tolist()
    motion = adaptive_motion(legacy_motion)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as executor:
        jobs = [executor.submit(train_seed, seed, motion, args.rounds, args.population, args.cases)
                for seed in args.seeds]
        policies = [job.result() for job in jobs]
    seed = max(policies, key=lambda p: p["selection_return"])["seed"]
    record = {"version": 1, "motion": motion, "legacy_motion": legacy_motion, "selected_seed": seed, "rounds": args.rounds,
              "population": args.population, "cases": args.cases, "policies": policies}
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {args.output} · selected seed {seed} on the training distribution"
          f" · {sum(policy['episodes'] for policy in policies)} episodes")


if __name__ == "__main__":
    main()
