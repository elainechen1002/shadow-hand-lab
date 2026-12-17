"""Train a structured contact-feedback policy with episodic cross-entropy RL."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from .charts import STAGES, TRAIN_TEMPOS, generated_chart
from .dynamics import Dynamics, Factors
from .judge import FLICK_DISTANCE
from .mobile_charts import MOBILE_STAGES, mobile_chart
from .mobile_control import MobilePolicy
from .mobile_holdout import (bridge_chart, counterstep_chart, quartet_chart, relay_chart,
                             span_chart, sprint_chart, transfer_chart, wide_chart)
from .model import MOBILE_LANE_COUNT
from .motion_search import MotionSearch
from .play import FingerPolicy, Game, PARAMETERS
from .training_domain import Domain


CHECKPOINT = Path(__file__).with_name("checkpoint.json")
MOBILE_CHECKPOINT = Path(__file__).with_name("checkpoint_mobile.json")
VERSION = 2
MOBILE_PATTERNS = {
    "bridge": (bridge_chart, 4),
    "counterstep": (counterstep_chart, 4),
    "quartets": (quartet_chart, 2),
    "relay": (relay_chart, 4),
    "span": (span_chart, 4),
    "sprint": (sprint_chart, 2),
    "transfer": (transfer_chart, 4),
    "wide": (wide_chart, 4),
}


def load_policy(path):
    record = json.loads(Path(path).read_text())
    if record.get("version") not in (1, VERSION) or set(record.get("parameters", {})) != set(PARAMETERS):
        raise ValueError("Incompatible rhythm checkpoint.")
    policy = MobilePolicy if record.get("suite") == "mobile" else FingerPolicy
    return policy([record["parameters"][name] for name in PARAMETERS]).configure_flicks(record.get("motion", {}))


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def batch(rng, cases, stage, suite="standard", tempos=TRAIN_TEMPOS, mobile_sprints=None, mobile_relays=False,
          mobile_families=None):
    if suite == "mobile":
        if mobile_families is None:
            if mobile_sprints is None and not mobile_relays:
                return tuple(mobile_chart(rng, int(rng.choice(tempos)), stage, phrases=4) for _ in range(cases))
            mobile_families = ["mix", "sprint" if mobile_sprints else "mix"]
            if mobile_relays:
                mobile_families.append("relay")
        charts = []
        for case in range(cases):
            bpm = int(rng.choice(tempos))
            chart_rng = np.random.default_rng(int(rng.integers(2**32)))
            name = mobile_families[case % len(mobile_families)]
            if stage == 3 and name != "mix":
                generator, phrases = MOBILE_PATTERNS[name]
                charts.append(generator(chart_rng, bpm, phrases=phrases))
            else:
                charts.append(mobile_chart(chart_rng, bpm, stage, phrases=4))
        return tuple(charts)
    if suite == "standard" or stage == 2:
        return tuple(generated_chart(rng, int(rng.choice(tempos)), stage, phrases=4)
                     for _ in range(cases))
    from .experiments.stress_charts import STRESS_FAMILIES, stress_chart

    available = ("standard", *STRESS_FAMILIES)
    if suite == "composed":
        from .experiments.challenge_charts import CHALLENGE_FAMILIES, challenge_chart

        available += CHALLENGE_FAMILIES
    families = np.resize(available, cases)
    rng.shuffle(families)
    charts = []
    for family in families:
        bpm = int(rng.choice(tempos))
        if family == "standard":
            chart = generated_chart(rng, bpm, stage, phrases=4)
        elif family in STRESS_FAMILIES:
            chart = stress_chart(rng, bpm, family, phrases=4)
        else:
            chart = challenge_chart(rng, bpm, family, phrases=4)
        charts.append(chart)
    return tuple(charts)


def train(seed, iterations, population, cases, *, motion=None, state_path=None,
          suite="standard", start_weights=None, tempos=TRAIN_TEMPOS, domain=None, motion_bounds=None,
          mobile_sprints=False, mobile_validation_sprints=False, mobile_relays=False, mobile_mix=None,
          flick_training_progress=0.):
    motion = {} if motion is None else motion
    rng = np.random.default_rng(seed)
    combined_validation = mobile_sprints or mobile_validation_sprints
    validation = batch(np.random.default_rng(seed + 1_000_000), max(8, 2*cases), 3, suite, tempos,
                       mobile_sprints=True if combined_validation else None, mobile_relays=mobile_relays,
                       mobile_families=mobile_mix["validation"] if mobile_mix else None)
    mobile = suite == "mobile"
    game = Game(MOBILE_LANE_COUNT if mobile else 4)
    policy_type = MobilePolicy if mobile else FingerPolicy
    dynamics = Dynamics(game) if domain else None
    validation_factors = domain.sample(len(validation), seed, 0, validation=True) if domain else None
    base = np.zeros(len(PARAMETERS)) if start_weights is None else np.asarray(start_weights)
    policy_type(base).configure_flicks(motion)
    search = MotionSearch(motion, motion_bounds) if motion_bounds else None
    if search:
        for edge in (np.zeros_like(search.initial) - 1, np.ones_like(search.initial)):
            policy_type(base).configure_flicks({**motion, **search.decode(edge)})
    initial = np.concatenate((base, search.initial)) if search else base
    center = initial.copy()
    spread = np.full_like(center, .48 if start_weights is None else .33)
    champions = [center.copy()]
    evaluations = 0
    log = []
    config = {
        "seed": seed, "iterations": iterations, "population": population, "cases": cases, "motion": motion,
        "suite": suite, "start_weights": initial.tolist(), "tempos": list(tempos),
        "validation_seed": seed + 1_000_000,
        "mujoco": mujoco.__version__, "numpy": np.__version__,
        "source_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ("train.py", "play.py", "charts.py", "model.py", "judge.py")},
    }
    source_dir = Path(__file__).parent
    extra_sources = [source_dir / "experiments" / "parallel_feedback.py"]
    if suite != "standard":
        extra_sources.append(source_dir / "experiments" / "stress_charts.py")
    if suite == "composed":
        extra_sources.append(source_dir / "experiments" / "challenge_charts.py")
    if mobile:
        extra_sources.extend(source_dir / name for name in ("mobile_charts.py", "mobile_control.py"))
        if combined_validation or mobile_relays or mobile_mix:
            extra_sources.append(source_dir / "mobile_holdout.py")
        config.update(mobile_sprints=mobile_sprints, mobile_validation_sprints=combined_validation, mobile_relays=mobile_relays)
        if mobile_mix:
            config["mobile_mix"] = mobile_mix
    if search:
        config["motion_bounds"] = {name: list(bounds) for name, bounds in motion_bounds.items()}
        extra_sources.append(source_dir / "motion_search.py")
    if flick_training_progress:
        config["flick_training_progress"] = flick_training_progress
    if domain:
        extra_sources.extend(source_dir / name for name in ("dynamics.py", "training_domain.py"))
        config["domain"] = {**asdict(domain), "friction": list(domain.friction),
                            "wrist_stiffness": list(domain.wrist_stiffness), "mount_height_m": list(domain.mount_height_m),
                            "physics_timesteps_s": list(domain.physics_timesteps_s)}
        config["validation_factors"] = [asdict(factors) for factors in validation_factors]
    config["source_sha256"].update({path.name: sha256(path.read_bytes()).hexdigest() for path in extra_sources})
    if state_path is not None and state_path.exists():
        state = json.loads(state_path.read_text())
        if state["config"] != config:
            raise ValueError("Resume requires the original training configuration and sources.")
        rng.bit_generator.state = state["rng"]
        center = np.array(state["center"])
        spread = np.array(state["spread"])
        champions = [np.array(candidate) for candidate in state["champions"]]
        evaluations, log = state["evaluations"], state["log"]
        print(f"Resuming seed {seed} after {len(log)} saved iterations", flush=True)
    elif state_path is not None and (domain or suite in ("composed", "mobile") or search):
        snapshot = state_path.parent / "source"
        snapshot.mkdir(parents=True, exist_ok=True)
        local = [source_dir / name for name in config["source_sha256"] if (source_dir / name).exists()]
        for path in local + extra_sources:
            (snapshot / path.name).write_bytes(path.read_bytes())

    def motion_for(weights):
        return {**motion, **search.decode(weights[len(PARAMETERS):])} if search else motion

    def policy_for(weights):
        return policy_type(weights[:len(PARAMETERS)]).configure_flicks(motion_for(weights))

    def rollout(weights, charts, factors):
        nonlocal evaluations
        policy = policy_for(weights)
        evaluations += len(charts)
        if factors is None:
            return [game.run(chart, policy) for chart in charts]
        trials = []
        for chart, trial in zip(charts, factors, strict=True):
            dynamics.apply(trial)
            trials.append(game.run(chart, policy))
        return trials

    def fitness(trials, progress=0.):
        values = []
        for trial in trials:
            value = trial.score.reward
            if progress:
                value += progress * sum(min(1., max(0., result.travel_mm / (1000 * FLICK_DISTANCE)))
                                        for result in trial.results if result.travel_mm is not None)
            values.append(value / len(trial.chart.notes))
        return float(np.mean(values))

    for iteration in range(len(log), iterations):
        stage = 2 if iteration < max(1, iterations // 3) else 3
        charts = batch(rng, cases, stage, suite, tempos,
                       mobile_sprints=mobile_sprints if combined_validation else None, mobile_relays=mobile_relays,
                       mobile_families=mobile_mix["training"] if mobile_mix else None)
        factors = domain.sample(len(charts), seed, iteration) if domain else None
        sample = np.clip(rng.normal(center, spread, size=(population-3, len(center))), -1, 1)
        candidates = np.vstack((center, champions[-1], initial, sample))
        evaluated = [rollout(weights, charts, factors) for weights in candidates]
        returns = np.array([fitness(trials, flick_training_progress) for trials in evaluated])
        top = np.argsort(returns)[-max(2, population//4):]
        elites = candidates[top]
        center = .25 * center + .75 * elites.mean(axis=0)
        spread = np.maximum(.07, .3 * spread + .7 * elites.std(axis=0))
        champions.append(elites[-1].copy())
        best = fitness(evaluated[top[-1]])
        log.append({"iteration": iteration+1, "stage": stage, "best_reward_per_note": round(best, 5)})
        if flick_training_progress:
            log[-1]["best_training_fitness"] = round(float(returns[top[-1]]), 5)
        if factors is not None:
            log[-1]["factors"] = [asdict(trial) for trial in factors]
        if state_path is not None:
            save(state_path, {
                "config": config, "rng": rng.bit_generator.state, "evaluations": evaluations, "log": log,
                "center": center.tolist(), "spread": spread.tolist(),
                "champions": [candidate.tolist() for candidate in champions],
            })
        print(f"Iteration {iteration+1}/{iterations} | stage {stage} | best reward/note {best:.3f}", flush=True)

    finalists = np.unique(np.vstack((champions, center)), axis=0)
    finalist_trials = [rollout(weights, validation, validation_factors) for weights in finalists]
    validation_scores = [fitness(trials) for trials in finalist_trials]
    if dynamics:
        dynamics.apply(Factors())
    eligible = range(len(finalists))
    if suite != "standard":
        eligible = []
        signature = MOBILE_STAGES["sweep"] if mobile else STAGES["signature"]
        for index, weights in enumerate(finalists):
            score = game.run(signature, policy_for(weights)).score
            evaluations += 1
            if score.hits == len(signature.notes) and not (score.misses or score.extras or score.broken_holds or score.failed_flicks):
                eligible.append(index)
        if not eligible:
            raise RuntimeError("No trained finalist passed the complete signature sequence.")
    best = max(eligible, key=lambda index: validation_scores[index])
    untrained = initial.copy()
    untrained[:len(PARAMETERS)] = 0.
    baseline = fitness(rollout(untrained, validation, validation_factors))
    warm = next(index for index, weights in enumerate(finalists) if np.array_equal(weights, initial))
    record = {
        "version": VERSION, "method": "episodic cross-entropy policy search with reward from physical contacts",
        "seed": seed, "iterations": iterations, "population": population, "cases_per_iteration": cases,
        "episodes": evaluations, "iteration_scores": log,
        "validation_reward_per_note": round(validation_scores[best], 5),
        "untrained_validation_reward_per_note": round(baseline, 5),
        "starting_validation_reward_per_note": round(validation_scores[warm], 5),
        "parameters": dict(zip(PARAMETERS, finalists[best][:len(PARAMETERS)].tolist(), strict=True)),
        "motion": motion_for(finalists[best]),
        "suite": suite,
        "tempos": list(tempos),
    }
    if domain:
        record["domain"] = config["domain"]
        record["validation_factors"] = config["validation_factors"]
        record["validation"] = {name: [trial.score.record() for trial in finalist_trials[index]]
                                for name, index in (("warm_start", warm), ("selected", best))}
    if search:
        record["motion_bounds"] = config["motion_bounds"]
    if flick_training_progress:
        record["flick_training_progress"] = flick_training_progress
    if mobile:
        record.update(mobile_sprints=mobile_sprints, mobile_validation_sprints=combined_validation, mobile_relays=mobile_relays)
        if mobile_mix:
            record["mobile_mix"] = mobile_mix
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", type=Path, help="JSON motion profile")
    parser.add_argument("--state", type=Path, help="Save and resume after each search iteration")
    parser.add_argument("--suite", choices=("standard", "mixed", "composed", "mobile"), default="standard")
    parser.add_argument("--tempos", nargs="+", type=int, default=TRAIN_TEMPOS, metavar="BPM",
                        help="Training tempos used for chart sampling and validation")
    parser.add_argument("--domain", type=Path, help="JSON configuration for paired mechanics training and validation")
    parser.add_argument("--motion-bounds", type=Path, help="JSON bounds for motion settings to learn alongside timing")
    parser.add_argument("--mobile-sprints", action="store_true", help="Train on fast alternating five-lane patterns")
    parser.add_argument("--mobile-validation-sprints", action="store_true",
                        help="Use the same sprint validation bank for a control without sprint training")
    parser.add_argument("--mobile-relays", action="store_true", help="Include Outer Relay charts in training and validation")
    parser.add_argument("--mobile-mix", type=Path, help="JSON lists of five-lane training and validation chart families")
    parser.add_argument("--flick-training-progress", type=float, default=0.,
                        help="Training reward for measured travel toward a flick, independent of validation and game scoring")
    parser.add_argument("--warm-start", type=Path, help="Seed the search with the learned weights from this checkpoint")
    args = parser.parse_args()
    if args.output is None:
        args.output = MOBILE_CHECKPOINT if args.suite == "mobile" else CHECKPOINT
    if not 0 <= args.seed < 900_000 or args.iterations < 2 or args.population < 5 or args.cases < 1:
        parser.error("Use a seed in [0, 900000), at least two iterations, five candidates, and one chart.")
    if any(bpm <= 0 for bpm in args.tempos):
        parser.error("Training tempos must be positive.")
    if not np.isfinite(args.flick_training_progress) or args.flick_training_progress < 0.:
        parser.error("Flick training progress weight must be finite and nonnegative.")
    legacy_mix = args.mobile_sprints or args.mobile_validation_sprints or args.mobile_relays
    if (legacy_mix or args.mobile_mix) and args.suite != "mobile":
        parser.error("Five-lane chart families require --suite mobile.")
    if legacy_mix and args.mobile_mix:
        parser.error("Choose a JSON chart mix or the individual mobile chart flags.")
    mobile_mix = None
    if args.mobile_mix:
        try:
            mobile_mix = json.loads(args.mobile_mix.read_text())
            available = {"mix", *MOBILE_PATTERNS}
            if (not isinstance(mobile_mix, dict) or set(mobile_mix) != {"training", "validation"}
                    or any(not isinstance(families, list) or not families or
                           any(not isinstance(family, str) or family not in available for family in families)
                           for families in mobile_mix.values())):
                raise ValueError(f"List training and validation families from {', '.join(sorted(available))}.")
        except (OSError, ValueError) as error:
            parser.error(str(error))
    motion = json.loads(args.profile.read_text()) if args.profile else {}
    domain = Domain(**json.loads(args.domain.read_text())) if args.domain else None
    bounds = json.loads(args.motion_bounds.read_text()) if args.motion_bounds else None
    start_weights = None
    if args.warm_start is not None:
        checkpoint = json.loads(args.warm_start.read_text())
        start_weights = [checkpoint["parameters"][name] for name in PARAMETERS]
    record = train(args.seed, args.iterations, args.population, args.cases, motion=motion, state_path=args.state,
                   suite=args.suite, start_weights=start_weights, tempos=args.tempos, domain=domain, motion_bounds=bounds,
                   mobile_sprints=args.mobile_sprints, mobile_validation_sprints=args.mobile_validation_sprints,
                   mobile_relays=args.mobile_relays, mobile_mix=mobile_mix,
                   flick_training_progress=args.flick_training_progress)
    record["command"] = shlex.join([sys.executable, "-m", "rhythm.train", *sys.argv[1:]])
    save(args.output, record)
    print(f"Saved {args.output} after {record['episodes']} rollouts")
    print(f"Validation reward/note {record['starting_validation_reward_per_note']:.3f}"
          f" → {record['validation_reward_per_note']:.3f}")


if __name__ == "__main__":
    main()
