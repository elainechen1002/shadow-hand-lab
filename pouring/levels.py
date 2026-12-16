"""Draw the equivalent liquid volume from the simulated parcel counts."""

from math import pi

import mujoco
import numpy as np

from .model import BOTTLE_PROFILE, MUG_CAPACITY, MUG_FLOOR, MUG_RADIUS, MUG_RIM, MUG_VOLUME_ML


def cylinder(scene, vessel, radius, lower, upper, alpha):
    if upper <= lower:
        return
    rotation = vessel.xmat.reshape(3, 3)
    center = vessel.xpos + rotation[:, 2] * ((lower + upper) / 2)
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array((radius, (upper - lower) / 2, 0.)),
        center, vessel.xmat, np.array((.065, .53, .85, alpha), dtype=np.float32),
    )
    scene.ngeom += 1


def draw_levels(scene, display, caught, remaining):
    mug_level = min(caught / MUG_CAPACITY, 1.) * (MUG_RIM - MUG_FLOOR)
    cylinder(scene, display.body("mug"), MUG_RADIUS - .001, MUG_FLOOR, MUG_FLOOR + mug_level, .91)

    bottle = display.body("bottle")
    alpha = .86 * np.clip((bottle.xmat[8] - .56) / .4, 0., 1.)
    if alpha <= 0.:
        return
    volume = remaining * MUG_VOLUME_ML / MUG_CAPACITY * 1e-6
    for (start_z, start_r), (end_z, end_r) in zip(BOTTLE_PROFILE, BOTTLE_PROFILE[1:]):
        # Stable cylindrical sections approximate the narrow curved shoulder in the viewer.
        slices = 1 if start_r == end_r else 12
        height = (end_z - start_z) / slices
        for index in range(slices):
            if volume <= 0.:
                return
            radius = start_r + (end_r - start_r) * (index + .5) / slices
            section = pi * radius**2
            filled = min(height, volume / section)
            base = start_z + index * height
            cylinder(scene, bottle, radius - .001, base, base + filled, alpha)
            volume -= filled * section
