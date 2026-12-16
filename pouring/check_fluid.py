"""Verify the first sloshing mode of a 3D free-surface liquid solver."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


LENGTH, WIDTH, HEADROOM = 0.120, 0.060, 0.044  # m
GRAVITY, WATER_DENSITY, KINEMATIC_VISCOSITY = 9.81, 998.2, 1.004e-6
DT, SETTLE_SECONDS, STOP_SECONDS = 0.001, 1.2, 3.5
MAX_PERIOD_ERROR = 0.05

# Triangulated unit box with outward normals. The volume map is inverted to
# hold fluid inside. The ceiling is well above the wave used for measurement.
UNIT_BOX = """\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 4 3
f 1 3 2
f 5 6 7
f 5 7 8
f 1 5 8
f 1 8 4
f 2 3 7
f 2 7 6
f 1 2 6
f 1 6 5
f 4 8 7
f 4 7 3
"""


def write_scene(directory: Path, spacing: float, fill: float, wall: str) -> Path:
    tank_size = (LENGTH, fill + HEADROOM, WIDTH)
    scene = {
        "Configuration": {
            "pause": False,
            "timeStepSize": DT,
            "particleRadius": spacing / 2,
            "cflMethod": 0,
            "boundaryHandlingMethod": {"volume": 2, "tube": 3}[wall],
            "simulationMethod": 4,  # DFSPH pressure solver
            "gravitation": [0, -GRAVITY, 0],
        },
        "Materials": [
            {
                "id": "Fluid",
                "density0": WATER_DENSITY,
                "viscosityMethod": 1,
                "Standard viscosity": {
                    "viscosity": KINEMATIC_VISCOSITY,
                    "viscosityBoundary": KINEMATIC_VISCOSITY,
                },
            },
        ],
        "RigidBodies": [
            {
                "geometryFile": "tank.obj",
                "scale": tank_size,
                "mapInvert": True,
                "isWall": True,
                "mapResolution": [int(np.ceil(size / spacing)) + 5 for size in tank_size],
                "tubeMapOrder": 0,  # Planar wall approximation for tube maps
            },
        ],
        "FluidBlocks": [{"start": [0, 0, 0], "end": [LENGTH, fill, WIDTH]}],
    }
    (directory / "tank.obj").write_text(UNIT_BOX)
    path = directory / "scene.json"
    path.write_text(json.dumps(scene))
    return path


def slosh(spacing: float, fill: float, wall: str):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import pysplishsplash as sph

    start = perf_counter()
    with TemporaryDirectory(prefix="shadow-fluid-") as temp:
        directory = Path(temp)
        base = sph.Exec.SimulatorBase()
        base.init(
            sceneFile=str(write_scene(directory, spacing, fill, wall)),
            outputDir=temp, useGui=False, useCache=False, initialPause=False,
            stopAt=STOP_SECONDS + DT,
        )
        timeseries = []
        time_manager = sph.TimeManager.getCurrent()
        simulation = sph.Simulation.getCurrent()
        max_escaped = 0
        equivalent_depth = None
        n_particles = None

        def sample():
            nonlocal equivalent_depth, n_particles, max_escaped
            step = round(time_manager.getTime() / DT)
            if step % 10:
                return
            fluid = simulation.getFluidModel(0)
            count = fluid.numActiveParticles()
            if n_particles is None:
                n_particles = count
                equivalent_depth = sum(fluid.getVolume(i) for i in range(count)) / (LENGTH * WIDTH)
            positions = np.array([fluid.getPosition(i) for i in range(count)], dtype=np.float64)
            outside = (~np.isfinite(positions) | (positions < 0) |
                       (positions > (LENGTH, fill + HEADROOM, WIDTH))).any(axis=1)
            max_escaped = max(max_escaped, int(outside.sum()), abs(count - n_particles))
            timeseries.append((step * DT, positions[:, 0].mean() - LENGTH / 2))

            if step == round(SETTLE_SECONDS / DT):
                # Give the settled liquid a single small initial velocity field.
                # It satisfies the rectangular tank's zero normal wall velocity.
                # After this impulse the motion is entirely from the fluid solver.
                x, y, _ = positions.T
                k = np.pi / LENGTH
                omega = np.sqrt(GRAVITY * k * np.tanh(k * equivalent_depth))
                amplitude = 0.0018  # equivalent linear wave height in metres
                scale = amplitude * GRAVITY * k / (omega * np.cosh(k * equivalent_depth))
                vx = scale * np.sin(k * x) * np.cosh(k * y)
                vy = -scale * np.cos(k * x) * np.sinh(k * y)
                for i, velocity in enumerate(zip(vx, vy, np.zeros_like(vx))):
                    fluid.setVelocity(i, velocity)

        callback_id = base.addTimeStepCB(sample)
        try:
            base.run()
        finally:
            base.removeTimeStepCB(callback_id)

    trace = np.asarray(timeseries)
    if not len(trace) or trace[-1, 0] < STOP_SECONDS or equivalent_depth is None:
        raise RuntimeError("The fluid run ended before the last sample.")
    wavenumber = np.pi / LENGTH
    reference = 2 * np.pi / np.sqrt(GRAVITY * wavenumber * np.tanh(wavenumber * equivalent_depth))
    return trace, reference, n_particles, equivalent_depth, max_escaped, perf_counter() - start


def measure_period(trace: np.ndarray) -> tuple[float, int]:
    # The first mode is also visible in the horizontal center of mass. Use
    # interpolated rising zero crossings, excluding the initial impulse.
    time, com = trace.T
    crossings = np.flatnonzero(
        (time[:-1] >= SETTLE_SECONDS + 0.1) & (com[:-1] < 0) & (com[1:] >= 0)
    )
    crossing_times = time[crossings] - (
        com[crossings] * (time[crossings + 1] - time[crossings]) /
        (com[crossings + 1] - com[crossings])
    )
    periods = np.diff(crossing_times)
    return (float(np.median(periods)) if len(periods) else float("nan"), len(periods))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing-mm", type=int, choices=(3, 4), default=4)
    parser.add_argument("--fill-mm", type=int, choices=(40, 75), default=40, help="Height of the initial fluid block")
    parser.add_argument("--wall", choices=("volume", "tube"), default="tube")
    parser.add_argument("--csv", type=Path, help="Write time and horizontal center-of-mass offset")
    args = parser.parse_args()
    try:
        trace, reference, count, depth, escaped, elapsed = slosh(
            args.spacing_mm / 1000, args.fill_mm / 1000, args.wall
        )
    except ModuleNotFoundError as error:
        if error.name != "pysplishsplash":
            raise
        parser.exit(1, "Install the optional solver with python -m pip install pysplishsplash==3.0.0\n")
    measured, cycles = measure_period(trace)
    error = abs(measured / reference - 1)
    passed = cycles >= 3 and error <= MAX_PERIOD_ERROR and escaped == 0 and np.isfinite(trace).all()
    if args.csv is not None:
        np.savetxt(args.csv, trace, delimiter=",", header="time_s,center_of_mass_x_offset_m", comments="")
    print(f"{args.wall.capitalize()} map | spacing {args.spacing_mm} mm | {count:,} fluid particles")
    print(f"Mass-equivalent water depth {depth * 1000:.2f} mm")
    print(f"Analytical {reference:.4f} s | measured {measured:.4f} s | error {error:.2%} | {cycles} measured cycles")
    print(f"Largest escaped or missing particle count {escaped} | wall time {elapsed:.1f} s")
    print(f"{'PASS' if passed else 'FAIL'} (period error at most {MAX_PERIOD_ERROR:.0%}, no particle loss)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
