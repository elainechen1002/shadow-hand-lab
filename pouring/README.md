# Shadow Hand half-mug pour

The bottle and mug start upright and free-standing on the table. The bottle starts with about 255 mL of simulated water and the mug starts empty. The Shadow Hand picks up the bottle, carries it over the mug, and returns it upright after pouring about 122 mL, half of the modeled mug's roughly 245 mL capacity.

Each new trial samples continuous X and Y coordinates for the bottle and mug independently within the wrist's reach.

The scale-feedback experiment extends this task to 25%, 50%, and 75% targets under changing flow. It has a separate five-seed benchmark. [Feedback training and results](feedback_notes.md)

The demo and training use the reservoir-and-parcel approximation described below. The standalone [water physics check](fluid_notes.md) evaluates a free-surface solver before it is used for pouring.

## Demo

This command opens the demo from the project directory on macOS.

```sh
.venv/bin/mjpython -m pouring.demo
```

On Linux or Windows, use `python -m pouring.demo` with the virtual environment active. Press **R** to replay the same positions or **N** to sample new ones. Use `--seed 983` for repeatable positions. The viewer shows the water levels, and the terminal reports the pickup height, the mug's fill percentage, the water left in the bottle, and spills.

Use `--no-tilt` to watch the upright lift and carry, or `--no-grip` to keep the fingers open. Pass `--bottle 1 --cup 1` to start at a reference pair. Both options accept 1 through 4.

## Train and verify

Use Python 3.12 with the root `requirements.txt`.

```sh
.venv/bin/python -m pouring.train --seed 71
.venv/bin/python -m pouring.evaluate --per-start
```

Cross-entropy policy search tunes aim, pour height, wrist pitch, and when to begin returning the bottle upright. The policy uses the earlier learned grasp and the simulated object positions. The reward penalizes both overfill and underfill, with an additional penalty for spilling. The controller begins returning upright before the target to account for the water released during that motion.

The mug holds the equivalent of 48 parcels. The target is 24, with a tolerance of two parcels and zero spills. The evaluator checks table-supported starts, a verified pickup, and pours in 16 reference configurations and 24 fresh randomized configurations. The upright and open-hand controls check conservation and contact-based pickup.

The included [checkpoint](policy.json) was selected after 247 simulated episodes. It filled the mug to exactly 50% with zero spills in all 16 reference trials and all 24 held-out randomized trials at seed 983. The zero-lead baseline filled the mug to 66.7%, and the upright control kept all 50 parcels in the bottle.

## Physics and model sources

- The Shadow Hand E3M5 uses coupled finger tendons and a four-axis wrist rig. Both vessels have free joints, and the hand lifts the bottle through contact. [MuJoCo Menagerie Shadow Hand](https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand)
- The bottle uses the MS-Human-700 water-bottle mesh with an opened cap. Fluid uses a volume-conserving reservoir that releases equal-volume parcels from the spout according to the bottle's tilt and remaining volume. Released parcels follow MuJoCo contact physics. The viewer draws the equivalent liquid levels from the reservoir and the parcels caught. [Menagerie bottle source](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/ms_human_700/assets/geometry/waterbottle) · [License](assets/bottle/LICENSE)
- The official MuJoCo mug keeps its mesh, texture, and hollow collision model, scaled uniformly to 92% so a full bottle can supply more than one full mug. [MuJoCo mug model](https://github.com/google-deepmind/mujoco/tree/3.1.6/model/mug) · [License](assets/mug/LICENSE)
