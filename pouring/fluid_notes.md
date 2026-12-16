# Water physics check

[`check_fluid.py`](check_fluid.py) runs a headless 3D water sloshing experiment using SPlisHSPlasH. Its DFSPH solver uses particle interactions to enforce near-incompressibility and evolve a free surface under gravity. The benchmark uses a single liquid phase with the density and kinematic viscosity of room-temperature water. Surface tension is disabled for the comparison with linear gravity-wave theory. [DFSPH paper](https://dankoschier.github.io/resources/papers/BK17.pdf)

## Run locally

From the project directory, install the optional solver in the project's virtual environment and run the check. The commands were tested with Python 3.12 on Apple Silicon and macOS 26. [Prebuilt platform wheels](https://pypi.org/project/pySPlisHSPlasH/3.0.0/#files)

```sh
.venv/bin/python -m pip install pysplishsplash==3.0.0
.venv/bin/python -m pouring.check_fluid --csv /tmp/shadow-slosh.csv
```

`--spacing-mm 3` increases particle resolution, `--fill-mm 75` raises the initial water level, and `--wall volume` selects the volume-map wall treatment. The optional CSV records time and the horizontal center-of-mass offset. The script exits with status 1 if it misses the benchmark tolerance.

## What the check measures

The tank is 120 mm long and 60 mm wide. After 1.2 seconds of settling, a single small velocity perturbation excites the first sloshing mode. The period is the median interval between rising zero crossings of the liquid center of mass. The reference is the first-mode period `2π / sqrt(g k tanh(k h))`, where `k = π / L` and `h` is the water volume divided by the tank's internal floor area. The check requires at least three complete periods, period error within 5%, and zero escaped or missing particles at the sampled times. [NASA rectangular-tank sloshing reference](https://ntrs.nasa.gov/api/citations/19670006555/downloads/19670006555.pdf?attachment=true#page=24)

## Results

| Walls | Particle spacing | Mass-equivalent depth | Theory | Measured | Period error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Volume map | 4 mm | 32.48 mm | 0.4716 s | 0.4071 s | 13.66% |
| Tube map | 4 mm | 32.48 mm | 0.4716 s | 0.4208 s | 10.77% |
| Tube map | 3 mm | 33.35 mm | 0.4676 s | 0.4218 s | 9.80% |
| Tube map | 4 mm | 64.96 mm | 0.4054 s | 0.3794 s | 6.41% |

Every run retained all particles at the sampled times. The measured periods were shorter than theory and missed the 5% tolerance.

## Fixed bottle replay

The prescribed replay rotates a bottle to 112°, holds it for 0.30 s, and returns it upright. The fluid solver moves the water through the actual opening in the collision geometry. The bottle and mug use the same internal dimensions as the pouring task, represented by smooth rotational profiles. This replay isolates the fluid and vessel motion from the hand controller.

At 3.5 mm particle spacing, the replay began with 216.8 mL and ended with 119.5 mL in the mug, 89.1 mL in the bottle, and 8.1 mL outside the vessels. The motion was selected to approach the 122 mL half-mug target. An upright control deposited 0 mL in the mug and classified 0.5 mL as outside the vessels. Volumes are estimated from the particle centers and recorded with the pose at 30 samples per simulated second.

```sh
.venv/bin/python -m pip install pillow==11.3.0 imageio-ffmpeg==0.6.0
.venv/bin/python -m pouring.fixed_replay --output /tmp/shadow-pour
.venv/bin/python -m pouring.render_replay /tmp/shadow-pour/fixed-pour.npz /tmp/shadow-pour/fixed-pour.mp4
```

## Bottle validation

Before training with this solver, validate the bottle and mug geometry at the chosen resolution. Replay a fixed tilt-and-return motion and compare the mug's scale trace against the same motion with a real bottle. Compare pour onset, mass flow, final mass, and water still in flight after the bottle starts returning upright. A single-phase benchmark leaves out the air entering the bottle neck. Glugging needs air–water modeling or a model calibrated against the measured discharge. [Bottle glugging study](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/on-the-glugglug-of-ideal-bottles/5A464C2AAC3343B091CF2B27D76E0E4C)

After validating discharge, synchronize fluid substeps with the MuJoCo bottle and mug poses, and apply the fluid's reaction forces and torques to the rigid bodies. The prior policy scores apply to the original training environment.
