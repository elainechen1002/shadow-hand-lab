"""Select saved search finalists on a separate mechanics bank."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rhythm.charts import STAGES
from rhythm.evaluate import success
from rhythm.motion_search import MotionSearch
from rhythm.play import FingerPolicy, Game, PARAMETERS
from rhythm.train import VERSION, save


def prepare(config_path, out):
    config = json.loads(config_path.read_text())
    states = config.pop("states")
    count = config.pop("candidates_per_seed")
    config["checkpoints"] = {}
    game = Game()
    for seed, state_path in states.items():
        path = Path(state_path)
        state = json.loads(path.read_text())
        settings = state["config"]
        if len(state["log"]) != settings["iterations"]:
            raise ValueError(f"Training for seed {seed} is incomplete.")
        profile = settings["motion"]
        search = MotionSearch(profile, settings["motion_bounds"]) if "motion_bounds" in settings else None
        warm = settings["start_weights"]
        candidates = [warm, *state["champions"], state["center"]]
        records = []
        seen = set()
        for index, weights in enumerate(candidates):
            key = tuple(weights)
            if key in seen:
                continue
            seen.add(key)
            core = weights[:len(PARAMETERS)]
            motion = {**profile, **search.decode(np.array(weights[len(PARAMETERS):]))} if search else profile
            policy = FingerPolicy(core).configure_flicks(motion)
            if not success(game.run(STAGES["signature"], policy), 4):
                if index == 0:
                    raise RuntimeError(f"Warm checkpoint for seed {seed} failed its signature.")
                continue
            records.append({"version": VERSION, "parameters": dict(zip(PARAMETERS, core, strict=True)),
                            "motion": motion, "training_state": state_path,
                            "training_state_sha256": sha256(path.read_bytes()).hexdigest(),
                            "candidate_index": index})
        arms = {}
        for index in range(count):
            arm = "baseline" if index == 0 else f"candidate_{index}"
            if index < len(records):
                candidate = out / "checkpoints" / f"seed-{seed}-{arm}.json"
                save(candidate, records[index])
                arms[arm] = {"checkpoint": str(candidate)}
            else:
                arms[arm] = arms["baseline"]
        config["checkpoints"][seed] = arms
        print(f"Seed {seed} has {min(count, len(records))} distinct eligible finalists.")
    save(out / "bank.json", config)


def choose(bank, out):
    manifest = json.loads((bank / "manifest.json").read_text())
    config = manifest["config"]
    report = json.loads((bank / "report.json").read_text())
    totals = defaultdict(lambda: [0., 0, 0, 0])
    index = 0
    with (bank / "trials.jsonl").open() as handle:
        for index, line in enumerate(handle, 1):
            row = json.loads(line)
            for arm, result in row["arms"].items():
                values = totals[row["checkpoint"], arm, row["factor"]]
                for i, field in enumerate(("return", "notes", "hits", "broken_holds")):
                    values[i] += result[field]
        if index != report["trials"]:
            raise ValueError("The selection bank is incomplete.")
    selections = {}
    for seed, arms in config["checkpoints"].items():
        scores = {}
        nominal_warm = totals[seed, "baseline", "nominal"]
        for arm in arms:
            rows = [totals[seed, arm, factor] for factor in config["factors"]]
            skills = [score / notes for score, notes, _, _ in rows]
            nominal = totals[seed, arm, "nominal"]
            scores[arm] = {"eligible": nominal[2] >= nominal_warm[2] and nominal[3] <= nominal_warm[3],
                           "worst_reward_per_note": min(skills), "mean_reward_per_note": float(np.mean(skills)),
                           "nominal_hits": nominal[2], "nominal_broken_holds": nominal[3]}
        best = max((arm for arm in scores if scores[arm]["eligible"]),
                   key=lambda arm: (scores[arm]["worst_reward_per_note"], scores[arm]["mean_reward_per_note"]))
        checkpoint = json.loads(Path(arms[best]["checkpoint"]).read_text())
        checkpoint["selection_bank"] = str(bank / "manifest.json")
        checkpoint["selection"] = scores[best]
        save(out / f"checkpoint-{seed}.json", checkpoint)
        selections[seed] = {"arm": best, "scores": scores}
        print(seed, best, scores[best])
    save(out / "selection.json", selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    create = subparsers.add_parser("prepare")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    select = subparsers.add_parser("choose")
    select.add_argument("--bank", type=Path, required=True)
    select.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.config, args.out)
    else:
        choose(args.bank, args.out)


if __name__ == "__main__":
    main()
