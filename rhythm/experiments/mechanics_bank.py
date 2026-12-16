"""Resume a paired chart bank under measured perturbations of the hand and screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import mujoco
import numpy as np

from rhythm.charts import STAGES, generated_chart
from rhythm.dynamics import Dynamics, Factors
from rhythm.evaluate import physical_checks, success
from rhythm.play import Game
from rhythm.train import load_policy, save
from .away_load_relief import LoadRelief
from .challenge_charts import CHALLENGE_FAMILIES, challenge_chart
from .holdout_charts import HOLDOUT_FAMILIES, holdout_chart
from .paired import collect, paired_intervals, summary
from .parallel_feedback import ParallelFlickControl
from .physics_robustness import panel_friction
from .stress_charts import stress_chart
from .tangent_feedback import TangentFeedback


def policies(spec, game):
    arms = {}
    seen = {}
    for arm, row in spec.items():
        key = json.dumps(row, sort_keys=True)
        if key in seen:
            arms[arm] = seen[key]
            continue
        policy = load_policy(row["checkpoint"]).configure_flicks(row.get("motion", {}))
        gain = row.get("away_load_gain", 0.)
        tangent_gain = row.get("away_tangent_gain", 0.)
        slack = row.get("away_load_progress_slack_m")
        if not all(np.isfinite(value) and value >= 0. for value in (gain, tangent_gain, slack or 0.)):
            raise ValueError("The experimental slide feedback settings must be finite and nonnegative.")
        if gain:
            policy = LoadRelief(policy, game, gain, slack)
        if tangent_gain:
            policy = TangentFeedback(policy, game, tangent_gain)
        stagger = row.get("parallel_stagger_s", 0.)
        toward_stagger = row.get("parallel_toward_stagger_s", stagger)
        away_stagger = row.get("parallel_away_stagger_s", stagger)
        parallel_gain = row.get("parallel_toward_wrist_gain", 0.)
        requires_hold = row.get("parallel_away_requires_hold", False)
        if not (all(np.isfinite(value) for value in (toward_stagger, away_stagger, parallel_gain))
                and parallel_gain >= 0. and type(requires_hold) is bool):
            raise ValueError("Parallel flick timing and wrist gain must be finite with nonnegative gain.")
        if toward_stagger or away_stagger or parallel_gain:
            policy = ParallelFlickControl(policy.action, toward_stagger, away_stagger, parallel_gain, requires_hold)
        arms[arm] = policy
        seen[key] = arms[arm]
    return arms


class Evaluation:
    def __init__(self, config):
        self.game = Game()
        self.dynamics = Dynamics(self.game)
        self.factors = {name: Factors(**values) for name, values in config["factors"].items()}
        self.policies = {name: policies(arms, self.game) for name, arms in config["checkpoints"].items()}
        self.phrases = config["phrases"]

    def chart(self, family, bpm, seed):
        rng = np.random.default_rng(seed)
        if family == "standard":
            return generated_chart(rng, bpm, phrases=self.phrases[family])
        if family in CHALLENGE_FAMILIES:
            return challenge_chart(rng, bpm, family, self.phrases[family])
        if family in HOLDOUT_FAMILIES:
            return holdout_chart(rng, bpm, family, self.phrases[family])
        return stress_chart(rng, bpm, family, self.phrases[family])

    def trial(self, checkpoint, factor, family, bpm, seed):
        chart = self.chart(family, bpm, seed)
        self.dynamics.apply(self.factors[factor])
        arms, measured = {}, {}
        for name, policy in self.policies[checkpoint].items():
            if policy not in measured:
                measured[policy] = collect(self.game, chart, policy)
            arms[name] = measured[policy]
        return {"checkpoint": checkpoint, "factor": factor, "family": family, "bpm": bpm, "seed": seed,
                "arms": arms}

    def verify(self):
        physical_checks(self.game)
        output = {}
        for factor, values in self.factors.items():
            self.dynamics.apply(values)
            reference = next(iter(self.policies.values()))["baseline"]
            output[factor] = {"effective_sliding_friction": panel_friction(self.game, reference),
                              "finger_gain": self.game.model.actuator_gainprm[:, 0].tolist(),
                              "mount_height_m": float(self.game.model.body("rh_forearm").pos[2]),
                              "physics_timestep_s": self.game.model.opt.timestep,
                              "solver": mujoco.mjtSolver(self.game.model.opt.solver).name,
                              "solver_iterations": self.game.model.opt.iterations,
                              "control_interval_s": self.game.control_steps * self.game.model.opt.timestep}
            for seed, arms in self.policies.items():
                for name, policy in arms.items():
                    signature = self.game.run(STAGES["signature"], policy)
                    score = signature.score.record()
                    disabled = self.game.run(STAGES["signature"], policy, contact=False)
                    if disabled.touches or disabled.score.hits or (values == Factors() and not success(signature, 4)):
                        raise RuntimeError(f"Failed contact or nominal signature control for {seed}/{name}/{factor}")
                    output[f"{seed}/{name}/{factor}"] = {"signature": score, "contact_disabled": disabled.score.record()}
        return output


evaluation = None


def init_worker(config):
    global evaluation
    evaluation = Evaluation(config)


def run_case(case):
    return evaluation.trial(*case)


def case_key(row):
    return row["checkpoint"], row["factor"], row["family"], row["bpm"], row["seed"]


def load_journal(journal):
    rows = []
    journal.seek(0)
    while line := journal.readline():
        if not line.endswith(b"\n"):
            journal.truncate(journal.tell() - len(line))
            break
        rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    checkpoints = config["checkpoints"]
    arm_names = set(next(iter(checkpoints.values())))
    if "baseline" not in arm_names or any(set(arms) != arm_names for arms in checkpoints.values()):
        parser.error("All checkpoints must use the same arms, including baseline.")
    if config["factors"].get("nominal") != {} or args.workers < 1:
        parser.error("Include the unperturbed nominal factor and at least one worker.")

    args.out.mkdir(parents=True, exist_ok=True)
    directory = Path(__file__).resolve().parent
    sources = [directory / name for name in ("mechanics_bank.py", "paired.py", "away_load_relief.py", "physics_robustness.py",
                                            "stress_charts.py", "challenge_charts.py", "holdout_charts.py", "tangent_feedback.py",
                                            "parallel_feedback.py")]
    sources += [directory.parent / f"{name}.py" for name in ("dynamics", "charts", "model", "play", "judge", "train",
                                                            "evaluate", "training_domain", "motion_search")]
    provenance = {"mujoco": mujoco.__version__, "numpy": np.__version__,
                  "sources": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources},
                  "checkpoints": {seed: {arm: sha256(Path(row["checkpoint"]).read_bytes()).hexdigest()
                                         for arm, row in arms.items()} for seed, arms in checkpoints.items()}}
    cases = [(checkpoint, factor, family, int(bpm), seed) for checkpoint in checkpoints
             for factor in config["factors"] for family, tempos in config["seeds"].items()
             for bpm, seeds in tempos.items() for seed in seeds]
    if not cases or len(cases) != len(set(cases)):
        parser.error("The chart bank must contain distinct cases.")
    manifest = args.out / "manifest.json"
    with (args.out / "run.lock").open("w") as lock, (args.out / "trials.jsonl").open("a+b") as journal:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            header = json.loads(manifest.read_text())
            if header["config"] != config or header["provenance"] != provenance:
                raise ValueError("Resume with the original chart bank, code, and policies.")
        else:
            command = shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]])
            header = {"config": config, "provenance": provenance, "command": command,
                      "controls": Evaluation(config).verify()}
            source_copy = args.out / "source"
            source_copy.mkdir(exist_ok=True)
            for path in sources:
                (source_copy / path.name).write_bytes(path.read_bytes())
            save(manifest, header)
        rows = load_journal(journal)
        done = {case_key(row) for row in rows}
        print(f"Saved {len(done)}/{len(cases)} matched trials", flush=True)
        pending = [case for case in cases if case not in done]
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                     initargs=(config,)) as workers:
                for future in as_completed([workers.submit(run_case, case) for case in pending]):
                    row = future.result()
                    journal.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
                    journal.flush()
                    rows.append(row)
                    if len(rows) % 48 == 0:
                        print(f"Saved {len(rows)}/{len(cases)} matched trials", flush=True)
        rows.sort(key=case_key)
        report = {"summary": summary(rows), "trials": len(rows)}
        for field in ("checkpoint", "factor", "family", "bpm"):
            values = dict.fromkeys(row[field] for row in rows)
            report[f"by_{field}"] = {str(value): summary([row for row in rows if row[field] == value]) for value in values}
        report["paired_gain_ci_percentage_points"] = paired_intervals(rows, config["bootstrap_seed"])
        save(args.out / "report.json", report)
        print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
