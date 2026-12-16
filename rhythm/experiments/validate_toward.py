"""Validate the minimum toward sweep on independent checkpoints and fresh charts."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rhythm.charts import STAGES, TEST_TEMPOS, generated_chart
from rhythm.evaluate import compare, physical_checks, success
from rhythm.play import Game
from rhythm.train import CHECKPOINT, load_policy, train


HERE = Path(__file__).parent
SEEDS = (137, 509)
TOWARD = .070
OUT = HERE / "toward_validation.json"


def save(path, record):
    part = path.with_suffix(".partial")
    part.write_text(json.dumps(record, indent=2) + "\n")
    part.replace(path)


def main():
    settings = {
        "baseline_hash": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "training_seeds": list(SEEDS), "toward_min_s": TOWARD,
        "training": {"iterations": 7, "population": 12, "cases": 3},
        "charts": {str(bpm): [740000 + bpm * 10 + i for i in range(8)] for bpm in TEST_TEMPOS},
    }
    report = json.loads(OUT.read_text()) if OUT.exists() else {"settings": settings, "runs": {}}
    if report["settings"] != settings:
        raise ValueError("Existing validation uses a different protocol.")
    checks = physical_checks(Game())
    report["contact_checks"] = {name: row["score"] for name, row in checks.items()}
    save(OUT, report)
    charts = tuple(generated_chart(np.random.default_rng(seed), int(bpm))
                   for bpm, seeds in settings["charts"].items() for seed in seeds)
    for label in ("saved", *SEEDS):
        if str(label) in report["runs"]:
            continue
        path = CHECKPOINT if label == "saved" else HERE / f"checkpoint-seed-{label}.json"
        if not path.exists():
            save(path, train(label, **settings["training"]))
        base, fix = load_policy(path), load_policy(path)
        fix.toward_sweep = max(fix.toward_sweep, TOWARD)
        game = Game()
        signature = game.run(STAGES["signature"], fix)
        if not success(signature, 4):
            raise RuntimeError(f"Signature failed at seed {label}.")
        disabled = game.run(STAGES["signature"], fix, contact=False)
        if disabled.score.hits or disabled.touches:
            raise RuntimeError(f"Contact-disabled control failed at seed {label}.")
        comparison = compare(game, {"learned": base, "minimum_toward_sweep": fix}, charts)
        report["runs"][str(label)] = {
            "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            "signature": signature.score.record(), "contact_disabled": disabled.score.record(),
            "held_out": comparison,
        }
        save(OUT, report)
        print(label, {m: sum(row["hits"] for row in tempos.values()) for m, tempos in comparison.items()}, flush=True)


if __name__ == "__main__":
    main()
