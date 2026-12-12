# MuJoCo click dial

A fixed wrist and two articulated fingers sit beside a 12-notch dial. The index finger pushes a peg, then retracts. The dial completes the 30° click under its own detent and damping forces. The middle finger holds a parked pose.

## Run locally

Use Python 3.12. The project was verified with MuJoCo 3.1.6.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py --all-notches
```

Open the local MuJoCo viewer with `mjpython demo.py` on macOS, or `python demo.py` on Linux or Windows. Press **R** in the viewer to replay and close the window to quit. Optional arguments include `--start 11` to watch the dial cross 360°, `--no-contact` to run the control, and `--once` to close the viewer after one trial.

## Physics and controller

- [scene.xml](scene.xml) models a fixed wrist, two hinge joints per finger, and an unactuated dial hinge. Only fingertip and peg geoms participate in collisions.
- [simulation.py](simulation.py) gives the dial 12 stable angles. The passive hinge torque is `-0.019 sin(12θ)` N·m, with viscous damping on the hinge. The detent calculation runs in MuJoCo's [passive force callback](https://mujoco.readthedocs.io/en/3.1.6/APIreference/APIglobals.html#mjcb-passive).
- The scripted finger setpoints come from planar inverse kinematics. The index approaches through the gap, sweeps the peg past the midpoint between notches, then retracts. The same time-based motion runs at every starting notch and in the disabled-contact trial.

## Verification

`python check.py` tests five starting notches plus a control at notch 0. `--all-notches` tests every starting notch plus the control. The check exits with status 1 on failure. It requires a final 0.30 seconds within 0.1° of the target and below 0.2°/s in absolute speed. Overshoot means the peak exceeds the target by more than 0.1°. A finger counts as touching when the normal force on a dial peg exceeds 1 mN. With fingertip collisions disabled, the drift limit is 0.000001° over the entire run.

All 13 trials passed. Angles are unwrapped around the hinge, so 360° represents notch 0 after a full revolution.

| Contact | Start | Settled | Peak | Last loaded contact | Overshot | Finger |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| Enabled | 0° | 30.000° | 30.000° | 25.295° | No | Index |
| Enabled | 60° | 90.000° | 90.000° | 85.295° | No | Index |
| Enabled | 150° | 180.000° | 180.000° | 175.295° | No | Index |
| Enabled | 240° | 270.000° | 270.000° | 265.295° | No | Index |
| Enabled | 330° | 360.000° | 360.000° | 355.295° | No | Index |
| Disabled | 0° | 0.000° | 0.000° | — | No | None |

Across all enabled trials, the dial traveled about 4.705° after the last loaded contact. The disabled-contact trial had zero measured drift.
