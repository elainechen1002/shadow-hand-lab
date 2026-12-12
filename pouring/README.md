# Shadow Hand pouring

The task is to pour from a bottle into a mug. Each episode starts with the bottle held upright in the right Shadow Hand. The policy moves and tips the hand while adjusting the squeeze on its four finger tendons. Four bottle starts and four cup starts can be paired independently.

## Demo

From the project directory, use the same Python 3.12 environment and dependencies as the click dial. On macOS run:

```sh
.venv/bin/mjpython -m pouring.demo --bottle 1 --cup 1
```

On Linux or Windows, use `python -m pouring.demo` with the virtual environment active. Press **R** to replay the same pair or **N** to advance through the 16 pairs. The terminal reports the number of particles in the cup, in the bottle, and spilled after each pour. Use `--no-tilt` for the upright control trial.

## Training and evaluation

```sh
.venv/bin/python -m pouring.train --seed 17
.venv/bin/python -m pouring.evaluate --per-start
```

Training uses episodic cross-entropy policy search. Each sampled policy controls the hand over a full simulation episode. Its five learned parameters adjust wrist aim in X and Y, pour height, tilt angle, and the squeeze of the four native flexion tendons. The motion uses a scripted transport and tilt schedule. The terminal reward credits the fraction of water caught, deducts 0.7 times the fraction spilled, and penalizes a dropped bottle or an unstable simulation. The trainer selects a checkpoint on the 16 nominal starts. It explores additional positions with independent bottle and cup jitter.

The evaluation compares the trained and untrained policy on new jittered starts. The upright control runs the trained policy with wrist tilt disabled. Success means at least 18 of the 24 water particles finish in the cup with the bottle held and the simulation stable.

The included [checkpoint](policy.json) was selected after 384 simulated episodes. With MuJoCo 3.1.6 and held-out seed 983, it transferred all 24 particles in every trial across the 16 nominal pairs and the 16 held-out pairs.

| Held-out policy | Captured | Spilled | Left in bottle | Success |
| --- | ---: | ---: | ---: | ---: |
| Untrained | 42.7% | 57.3% | 0.0% | 0/16 |
| Trained | 100.0% | 0.0% | 0.0% | 16/16 |
| Trained with tilt disabled | 0.0% | 0.0% | 100.0% | 0/16 |

## Physics and model sources

- The right Shadow Hand E3M5 retains its articulated fingers and original coupled tendons. A four-axis wrist rig moves the hand. A temporary constraint centers the bottle while the pregrasp closes during reset, then releases before the episode. Finger and palm friction support the bottle during transport and tipping. [MuJoCo Menagerie Shadow Hand](https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand)
- The bottle uses the MS-Human-700 water-bottle mesh. The scene opens its visual cap and adds a hollow collision shell with a tapered shoulder and neck. [Menagerie bottle source](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/ms_human_700/assets/geometry/waterbottle) · [License](assets/bottle/LICENSE)
- The receiving cup uses the official MuJoCo 3.1.6 mug mesh, texture, and hollow collision model. The task places it on the table at the chosen start position. [MuJoCo mug model](https://github.com/google-deepmind/mujoco/tree/3.1.6/model/mug) · [License](assets/mug/LICENSE)
- Water is approximated with 24 equal-mass, interacting rigid spheres. The cup and bottle have hollow collision walls. Each particle is counted once by where it ends the episode.
