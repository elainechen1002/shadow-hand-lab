"""Train a structured contact-feedback policy with episodic cross-entropy RL."""

import argparse
import json
from pathlib import Path

import numpy as np

from .charts import TRAIN_TEMPOS, generated_chart
from .play import FingerPolicy, Game, PARAMETERS


CHECKPOINT = Path(__file__).with_name("checkpoint.json")
VERSION = 1


def load_policy(path):
    record = json.loads(Path(path).read_text())
    if record.get("version") != VERSION or set(record["parameters"]) != set(PARAMETERS):
        raise ValueError("Incompatible rhythm checkpoint.")
    return FingerPolicy([record["parameters"][name] for name in PARAMETERS])


def batch(rng, cases, stage):
    return tuple(generated_chart(rng, int(rng.choice(TRAIN_TEMPOS)), stage, phrases=4)
                 for _ in range(cases))


def train(seed, iterations, population, cases):
    rng = np.random.default_rng(seed)
    validation = batch(np.random.default_rng(seed + 1_000_000), max(8, 2*cases), 3)
    game = Game()
    center = np.zeros(len(PARAMETERS))
    spread = np.full_like(center, .48)
    champions = [center.copy()]
    evaluations = 0

    def fitness(weights, charts):
        nonlocal evaluations
        policy = FingerPolicy(weights)
        evaluations += len(charts)
        return float(np.mean([game.run(chart, policy).score.reward / len(chart.notes) for chart in charts]))

    log = []
    for iteration in range(iterations):
        stage = 2 if iteration < max(1, iterations // 3) else 3
        charts = batch(rng, cases, stage)
        sample = np.clip(rng.normal(center, spread, size=(population-3, len(center))), -1, 1)
        candidates = np.vstack((center, champions[-1], np.zeros_like(center), sample))
        returns = np.array([fitness(weights, charts) for weights in candidates])
        top = np.argsort(returns)[-max(2, population//4):]
        elites = candidates[top]
        center = .25 * center + .75 * elites.mean(axis=0)
        spread = np.maximum(.07, .3 * spread + .7 * elites.std(axis=0))
        champions.append(elites[-1].copy())
        best = float(returns[top[-1]])
        log.append({"iteration": iteration+1, "stage": stage, "best_reward_per_note": round(best, 5)})
        print(f"Iteration {iteration+1}/{iterations} | stage {stage} | best reward/note {best:.3f}", flush=True)

    finalists = np.unique(np.vstack((champions, center)), axis=0)
    validation_scores = [fitness(w, validation) for w in finalists]
    best = int(np.argmax(validation_scores))
    baseline = fitness(np.zeros_like(center), validation)
    return {
        "version": VERSION, "method": "episodic cross-entropy policy search with reward from physical contacts",
        "seed": seed, "iterations": iterations, "population": population, "cases_per_iteration": cases,
        "episodes": evaluations, "iteration_scores": log,
        "validation_reward_per_note": round(validation_scores[best], 5),
        "untrained_validation_reward_per_note": round(baseline, 5),
        "parameters": dict(zip(PARAMETERS, finalists[best].tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if not 0 <= args.seed < 900_000 or args.iterations < 2 or args.population < 5 or args.cases < 1:
        parser.error("Use a seed in [0, 900000), at least two iterations, five candidates, and one chart.")
    record = train(args.seed, args.iterations, args.population, args.cases)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {args.output} after {record['episodes']} rollouts")
    print(f"Validation reward/note {record['untrained_validation_reward_per_note']:.3f}"
          f" → {record['validation_reward_per_note']:.3f}")


if __name__ == "__main__":
    main()
