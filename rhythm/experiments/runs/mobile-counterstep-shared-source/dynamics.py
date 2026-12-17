"""Apply reproducible fingertip friction and passive-wrist perturbations."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import ACTUATORS, WRIST_JOINT


SOLVERS = {name: mujoco.mjtSolver.__members__[f"mjSOL_{name.upper()}"] for name in ("newton", "cg", "pgs")}


@dataclass(frozen=True)
class Factors:
    friction: float = 1.
    wrist_stiffness: float = 1.
    finger_gain: float = 1.
    control_steps: int | None = None
    timestep_s: float | None = None
    hand_height_m: float = 0.
    solver: str | None = None
    solver_iterations: int | None = None

    def __post_init__(self):
        if not all(np.isfinite(n) and n > 0 for n in (self.friction, self.wrist_stiffness, self.finger_gain)):
            raise ValueError("Mechanics factors must be positive and finite.")
        if self.control_steps is not None and (type(self.control_steps) is not int or self.control_steps < 1):
            raise ValueError("Use an integer number of physics steps between control updates.")
        if self.timestep_s is not None and (not np.isfinite(self.timestep_s) or self.timestep_s <= 0.):
            raise ValueError("Physics timestep must be positive and finite.")
        if not np.isfinite(self.hand_height_m):
            raise ValueError("Mount height offset must be finite.")
        if self.solver is not None and self.solver not in SOLVERS:
            raise ValueError("Choose the Newton, CG, or PGS solver.")
        if self.solver_iterations is not None and (type(self.solver_iterations) is not int or self.solver_iterations < 1):
            raise ValueError("Solver iteration limit must be a positive integer.")


class Dynamics:
    """Scale each trial from the original model so changes never accumulate."""

    def __init__(self, game):
        self.game = game
        self.model = game.model
        self.wrist = self.model.joint(WRIST_JOINT)
        self.dof = int(self.wrist.dofadr[0])
        self.qpos = int(self.wrist.qposadr[0])
        self.stiffness = float(self.wrist.stiffness[0])
        self.damping = float(self.model.dof_damping[self.dof])
        self.rest = float(self.model.qpos_spring[self.qpos])
        self.geoms = [game.panel, *sorted(game.tips)]
        # Both surfaces determine the effective friction at equal priority.
        self.friction = self.model.geom_friction[self.geoms, 0].copy()
        self.fingers = [self.model.actuator(name).id for name in ACTUATORS]
        self.finger_gain = self.model.actuator_gainprm[self.fingers, 0].copy()
        self.finger_bias = self.model.actuator_biasprm[self.fingers, 1:3].copy()
        self.control_steps = game.control_steps
        self.timestep = self.model.opt.timestep
        self.mount = self.model.body("rh_forearm")
        self.mount_height = float(self.mount.pos[2])
        self.solver = self.model.opt.solver
        self.solver_iterations = self.model.opt.iterations

    def apply(self, factors):
        scale = factors.wrist_stiffness
        self.model.geom_friction[self.geoms, 0] = self.friction * factors.friction
        self.wrist.stiffness[0] = self.stiffness * scale
        self.model.dof_damping[self.dof] = self.damping * np.sqrt(scale)
        self.model.qpos_spring[self.qpos] = self.rest / scale
        self.model.actuator_gainprm[self.fingers, 0] = self.finger_gain * factors.finger_gain
        self.model.actuator_biasprm[self.fingers, 1] = self.finger_bias[:, 0] * factors.finger_gain
        self.model.actuator_biasprm[self.fingers, 2] = self.finger_bias[:, 1] * np.sqrt(factors.finger_gain)
        self.mount.pos[2] = self.mount_height + factors.hand_height_m
        timestep = factors.timestep_s or self.timestep
        self.model.opt.timestep = timestep
        self.model.opt.solver = self.solver if factors.solver is None else SOLVERS[factors.solver]
        self.model.opt.iterations = factors.solver_iterations or self.solver_iterations
        self.game.control_steps = factors.control_steps or max(1, round(self.control_steps * self.timestep / timestep))
