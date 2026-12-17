# Shadow Hand manipulation in MuJoCo

**Touch Circuit** is a five-lane touchscreen rhythm game played by a MuJoCo Shadow Hand. The hand slides sideways for outer tiles and spreads its fingers for chords and holds across the panel. See the [rhythm demo, checkpoint, and evaluation](rhythm/README.md).

The [pouring task](pouring/README.md) trains the Shadow Hand to pick up a bottle from the table and fill a mug halfway. Both objects start at randomized positions.

## Click-dial milestone

MuJoCo Menagerie’s right Shadow Hand E3M5 turns a 12-notch dial with its index fingertip. The wrist is fixed. After the finger pushes the peg past the midpoint and lifts away, the dial settles into the next notch under passive hinge forces.

## Open the demo

From the project directory on macOS, run `.venv/bin/mjpython demo.py`. On Linux or Windows, run `python demo.py` with the virtual environment active. The teal fingertip is the index finger. Press **R** to replay or **C** to toggle fingertip collisions and replay from the same notch. The terminal prints the final angle, peak angle, last loaded contact, and contacting finger.

Use `--start 11` to see the dial cross 360°, `--no-contact` to open with fingertip collisions disabled, or `--once` to close the viewer after one trial.

To set up a fresh checkout on macOS or Linux, use Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py --all-notches
```

## Model and controller

[scene.xml](scene.xml) mounts the Shadow Hand beside the dial. The vendored model retains all 22 finger joints, 18 finger actuators, native distal meshes, and the four coupled finger tendons. The adaptation fixes both wrist joints, filters collisions on the fixed mount, adds a collision mask for fingertip–peg contact, increases the three index position gains, and colors the index tip teal. The contact toggle keeps the finger controls, hand self-collision, and detents active. See the [upstream source and license](vendor/shadow_hand/README.md).

[shadow_controller.py](shadow_controller.py) uses a time-based approach, sweep, and lift. Inverse kinematics turns the index path into targets for abduction, proximal flexion, and the combined distal tendon. The other fingers hold a parked pose. [simulation.py](simulation.py) applies the same state-dependent detent torque from the first milestone, `−0.019 sin(12θ)` N·m, through MuJoCo’s passive force callback. The dial hinge supplies viscous damping.

## Verification

`python check.py` runs five starting notches in both contact modes. `python check.py --all-notches` runs all 12 in both modes and exits with status 1 on a failure. The check verifies that only the finger joints are actuated, only the intended peg is pushed, and the index fingertip releases within the target detent’s basin. A loaded contact has more than 1 mN of normal force.

Settling requires the dial to stay within 0.1° of its expected angle and below 0.2°/s for the final 0.30 seconds. Overshoot means the peak exceeds the expected angle by more than 0.1°. The limit for drift with fingertip contact disabled is 0.000001° over the entire trial.

All 24 trials passed with MuJoCo 3.1.6. The dial peaked at its reported settled angle in all trials to 0.001°. Angles are unwrapped, so 360° is notch 0 after a full turn.

| Start | Settled with contact | Last loaded contact | Settled with contact disabled |
| ---: | ---: | ---: | ---: |
| 0° | 30.000° | 16.859° | 0.000° |
| 60° | 90.000° | 76.859° | 60.000° |
| 150° | 180.000° | 166.859° | 150.000° |
| 240° | 270.000° | 256.859° | 240.000° |
| 330° | 360.000° | 346.859° | 330.000° |

Every enabled trial registered only the index finger, with about 13.141° of passive travel after its last loaded contact. Every disabled trial had zero measured drift and no fingertip contact. No trial overshot.
