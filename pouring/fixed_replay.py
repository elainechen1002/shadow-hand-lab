"""Replay a prescribed bottle motion against the standalone SPH solver."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .check_fluid import GRAVITY, KINEMATIC_VISCOSITY, UNIT_BOX, WATER_DENSITY
from .model import BOTTLE_MOUTH, BOTTLE_PROFILE, BOTTLE_REST, MUG_FLOOR, MUG_RADIUS, MUG_RIM


FPS = 30
DT = 0.001
END = 4.5
TILT_START, TILT_END, RETURN_START, RETURN_END = 0.6, 1.8, 2.10, 3.30
MAX_TILT = np.deg2rad(112)
HOME_MOUTH = np.array([-0.110, 0.161, 0.0])
POUR_MOUTH = np.array([-0.028, 0.109, 0.0])
WALL = 0.005
BOTTLE_OUTSIDE = tuple((height, radius + WALL) for height, radius in BOTTLE_PROFILE)
BOTTLE_OUTSIDE = ((-BOTTLE_REST, BOTTLE_OUTSIDE[0][1]), *BOTTLE_OUTSIDE[1:])
MUG_OUTSIDE = ((0.0, MUG_RADIUS + WALL), (MUG_RIM, MUG_RADIUS + WALL))


def bottle_pose(time):
    def ramp(start, end):
        u = np.clip((time - start) / (end - start), 0, 1)
        position = u**3 * (10 + u * (-15 + 6 * u))
        rate = 30 * u**2 * (1 - u)**2 / (end - start)
        return position, rate

    tilt, tilt_rate = ramp(TILT_START, TILT_END)
    returning, return_rate = ramp(RETURN_START, RETURN_END)
    progress, speed = tilt - returning, tilt_rate - return_rate
    angle = MAX_TILT * progress
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
    mouth = HOME_MOUTH + progress * (POUR_MOUTH - HOME_MOUTH)
    origin = mouth - BOTTLE_MOUTH * rotation[:, 1]
    velocity = speed * (POUR_MOUTH - HOME_MOUTH - MAX_TILT * BOTTLE_MOUTH * np.array([cos, -sin, 0]))
    return angle, rotation, origin, velocity, -MAX_TILT * speed


def write_vessel(path, outside, inside=()):
    """Write a triangulated lathed shell, with a closed solid wall and open mouth."""
    sides = 48
    theta = np.arange(sides) * (2 * np.pi / sides)
    vertices = [(r * np.cos(phi), y, r * np.sin(phi)) for y, r in (*outside, *inside) for phi in theta]
    faces = []

    def join(lower, upper, flip=False):
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend(((lower+i, upper+i, upper+j), (lower+i, upper+j, lower+j)))
            if flip:
                faces[-2:] = [face[::-1] for face in faces[-2:]]

    def cap(ring, height, flip=False):
        center = len(vertices)
        vertices.append((0.0, height, 0.0))
        for i in range(sides):
            face = (center, ring+i, ring+(i+1) % sides)
            faces.append(face[::-1] if flip else face)

    for i in range(len(outside) - 1):
        join(i * sides, (i + 1) * sides)
    cap(0, outside[0][0])
    if inside:
        start = len(outside)
        for i in range(start, start + len(inside) - 1):
            join(i * sides, (i + 1) * sides, flip=True)
        join((start - 1) * sides, (start + len(inside) - 1) * sides)
        cap(start * sides, inside[0][0], flip=True)
    else:
        cap((len(outside) - 1) * sides, outside[-1][0], flip=True)

    with path.open("w") as stream:
        for x, y, z in vertices:
            stream.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for a, b, c in faces:
            stream.write(f"f {a+1} {b+1} {c+1}\n")


def write_scene(directory, spacing):
    _, _, origin, _, _ = bottle_pose(0)
    write_vessel(directory / "bottle.obj", BOTTLE_OUTSIDE, BOTTLE_PROFILE)
    write_vessel(directory / "mug.obj", MUG_OUTSIDE, ((MUG_FLOOR, MUG_RADIUS), (MUG_RIM, MUG_RADIUS)))
    write_vessel(directory / "initial-water.obj", ((-0.060, 0.027), (0.026, 0.027), (0.044, 0.013)))
    (directory / "table.obj").write_text(UNIT_BOX)
    scene = {
        "Configuration": {
            "pause": False, "timeStepSize": DT, "cflMethod": 0, "particleRadius": spacing / 2,
            "simulationMethod": 4, "boundaryHandlingMethod": 3, "gravitation": [0, -GRAVITY, 0],
            "DFSPH": {"maxError": 0.05, "maxErrorV": 0.10},
        },
        "Materials": [{
            "id": "Fluid", "density0": WATER_DENSITY, "viscosityMethod": 1,
            "Standard viscosity": {"viscosity": KINEMATIC_VISCOSITY,
                                   "viscosityBoundary": KINEMATIC_VISCOSITY},
        }],
        "RigidBodies": [
            {"geometryFile": "mug.obj", "mapResolution": [32, 28, 32], "tubeMapOrder": 0},
            {"geometryFile": "table.obj", "translation": [-0.34, -0.02, -0.17],
             "scale": [0.54, 0.02, 0.34], "mapResolution": [55, 12, 36], "tubeMapOrder": 0},
            {"geometryFile": "bottle.obj", "translation": origin.tolist(), "isAnimated": True,
             "mapResolution": [30, 48, 30], "tubeMapOrder": 0},
        ],
        "FluidModels": [{
            "particleFile": "initial-water.obj", "translation": origin.tolist(),
            "resolutionSDF": [24, 36, 24],
        }],
    }
    path = directory / "scene.json"
    path.write_text(json.dumps(scene))
    return path


def simulate(path, spacing):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import pysplishsplash as sph

    times, frames, volumes, angles, rotations, origins = [], [], [], [], [], []
    with TemporaryDirectory(prefix="shadow-fixed-pour-") as temp:
        scene = write_scene(Path(temp), spacing)
        base = sph.Exec.SimulatorBase()
        base.init(sceneFile=str(scene), outputDir=temp, useCache=False, initialPause=False,
                  useGui=False, stopAt=END + DT)
        simulation = sph.Simulation.getCurrent()
        step = 0
        count = None
        particle_ml = None
        body = None
        fluid = None

        def capture():
            nonlocal step, body, fluid, count, particle_ml
            step += 1
            time = DT * step
            if body is None:
                body = simulation.getBoundaryModel(2).getRigidBodyObject()
                if not body.isAnimated():
                    raise RuntimeError("The bottle boundary is not animated.")
                fluid = simulation.getFluidModel(0)
                count = fluid.numActiveParticles()
                particle_ml = fluid.getVolume(0) * 1e6
            angle, rotation, origin, velocity, angular = bottle_pose(time)
            body.setPosition(origin)
            body.setWorldSpaceRotation(rotation)
            body.setVelocity(velocity)
            body.setAngularVelocity([0, 0, angular])
            body.updateMeshTransformation()

            if step >= round(len(frames) / (FPS * DT)) and time <= END:
                if fluid.numActiveParticles() != count:
                    raise RuntimeError("The active water particle count changed.")
                xyz = np.array([fluid.getPosition(i) for i in range(count)], dtype=np.float32)
                if not np.isfinite(xyz).all():
                    raise RuntimeError("The solver produced a non-finite position.")
                local = (xyz - origin) @ rotation
                heights, radii = np.transpose(BOTTLE_PROFILE)
                bore = np.interp(local[:, 1], heights, radii)
                in_bottle = ((local[:, 1] >= heights[0]) & (local[:, 1] < heights[-1])
                             & (np.hypot(local[:, 0], local[:, 2]) < bore))
                in_mug = ((xyz[:, 1] >= MUG_FLOOR) & (xyz[:, 1] < MUG_RIM)
                          & (np.hypot(xyz[:, 0], xyz[:, 2]) < MUG_RADIUS))
                in_air_or_spilled = count - np.count_nonzero(in_bottle | in_mug)
                volumes.append(np.array([in_bottle.sum(), in_mug.sum(), in_air_or_spilled]) * particle_ml)
                frames.append(xyz)
                times.append(time)
                angles.append(angle)
                rotations.append(rotation)
                origins.append(origin)
                if len(frames) % FPS == 1:
                    print(f"t={time:.2f} s | bottle, mug, outside (mL): {volumes[-1].round(1)}", flush=True)

        callback = base.addTimeStepCB(capture)
        try:
            base.run()
        finally:
            base.removeTimeStepCB(callback)
    if not times or times[-1] < END - 1 / FPS:
        raise RuntimeError("The solver did not record the complete replay.")
    np.savez_compressed(path, time=np.array(times), positions=np.stack(frames),
                        volume_ml=np.stack(volumes), particle_ml=particle_ml,
                        angle=np.stack(angles), rotation=np.stack(rotations), origin=np.stack(origins))


def write_csv(path, replay):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "bottle_angle_deg", "bottle_ml", "mug_ml", "outside_ml"))
        for time, angle, volumes in zip(replay["time"], replay["angle"], replay["volume_ml"]):
            writer.writerow((f"{time:.3f}", f"{np.rad2deg(angle):.2f}",
                             *(f"{volume:.3f}" for volume in volumes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--spacing-mm", type=float, choices=(3, 3.5, 4), default=3.5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "fixed-pour.npz"
    simulate(path, args.spacing_mm / 1000)
    with np.load(path) as replay:
        write_csv(args.output / "fixed-pour.csv", replay)


if __name__ == "__main__":
    main()
