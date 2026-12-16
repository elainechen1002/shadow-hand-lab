"""Train the wrist and finger policy with episodic cross-entropy RL."""

import argparse
import json
from pathlib import Path

import numpy as np

from .policy import BASELINE, PARAMETER_NAMES, POLICY_PATH, POLICY_VERSION, SCALES
from .task import START_PAIRS, PourTask, random_start, start_at


# Keep the trained grasp and search the two aim axes, height, pitch, and cutoff.
POUR_AXES = [0, 1, 2, 3, 8]


def expand(candidate):
    parameters = np.array(BASELINE)
    parameters[POUR_AXES] = candidate * SCALES[POUR_AXES]
    return parameters


def fitness(task, parameters, starts):
    return float(np.mean([task.run(parameters, start).reward for start in starts]))


def train(task, rng, iterations, population, cases_per_candidate):
    # Sample candidate policies, evaluate complete rollouts, and fit a Gaussian to the elites.
    mean = np.asarray(BASELINE)[POUR_AXES] / SCALES[POUR_AXES]
    deviation = np.array((.24, .20, .28, .28, .43))
    champions = [mean.copy()]
    comparisons = 0
    for iteration in range(iterations):
        starts = [random_start(rng) for _ in range(cases_per_candidate)]
        sample = np.clip(rng.normal(mean, deviation, (population - 2, len(mean))), -1, 1)
        sample[:, -1] = np.maximum(sample[:, -1], 0.)
        if iteration == 0:
            sample[:, -1] = rng.uniform(0., 1., len(sample))
        candidates = np.vstack((mean, champions[-1], sample))
        returns = np.array([fitness(task, expand(candidate), starts) for candidate in candidates])
        comparisons += len(candidates) * len(starts)
        elite_indices = np.argsort(returns)[-max(2, population // 3):]
        elites = candidates[elite_indices]
        mean = .25 * mean + .75 * elites.mean(axis=0)
        deviation = np.maximum(.045, .25 * deviation + .75 * elites.std(axis=0))
        champions.append(elites[-1].copy())
        print(f"Iteration {iteration + 1:2}/{iterations}   best return {returns[elite_indices[-1]]:.3f}", flush=True)

    # Pick a checkpoint on the reference grid. New random placements are evaluated separately.
    grid = [start_at(*pair) for pair in START_PAIRS]
    finalists = np.unique(np.vstack((champions, mean)), axis=0)
    returns = [fitness(task, expand(candidate), grid) for candidate in finalists]
    comparisons += len(finalists) * len(grid)
    best = int(np.argmax(returns))
    return expand(finalists[best]), returns[best], comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--population", type=int, default=9)
    parser.add_argument("--cases", type=int, default=3, help="training starts per candidate per iteration")
    parser.add_argument("--output", type=Path, default=POLICY_PATH)
    args = parser.parse_args()
    if args.iterations < 1 or args.population < 5 or args.cases < 1:
        parser.error("Require at least one iteration, five candidate policies, and one case.")

    parameters, score, episodes = train(
        PourTask(), np.random.default_rng(args.seed), args.iterations, args.population, args.cases,
    )
    record = {
        "version": POLICY_VERSION,
        "method": "episodic cross-entropy policy search",
        "seed": args.seed,
        "iterations": args.iterations,
        "population": args.population,
        "cases_per_candidate": args.cases,
        "simulated_episodes": episodes,
        "mean_selection_return": score,
        "parameters": dict(zip(PARAMETER_NAMES, parameters.tolist())),
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {args.output} after {episodes} episodes. Selection return {score:.3f}.")


if __name__ == "__main__":
    main()
