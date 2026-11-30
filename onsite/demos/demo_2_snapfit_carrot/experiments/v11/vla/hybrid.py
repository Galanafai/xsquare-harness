"""CAD-assisted assembly for the kinematic simulation in run.py."""
from copy import deepcopy

import numpy as np

from .run import transform


def state_vector(world, arm):
    return np.r_[world.ee[arm], world.rpy[arm], world.opening[arm]]


def rpy(matrix):
    pitch = np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0]))
    if abs(np.cos(pitch)) < 1e-8:
        return np.array([0, pitch, np.arctan2(-matrix[0, 1], matrix[1, 1])])
    return np.array([np.arctan2(matrix[2, 1], matrix[2, 2]), pitch,
                     np.arctan2(matrix[1, 0], matrix[0, 0])])


def cost(world, stage):
    arm, part = stage.arm, stage.part
    if stage.operation == "pick":
        if world.held[arm] == part:
            height = world.frames[part][2, 3] - world.start[part][2, 3]
            return max(0, .015 - height)
        return .025 + np.linalg.norm(world.ee[arm] - transform(world.grips[part], world.frames[part]))
    position, angle = world.errors(stage)
    if world.held[arm] != part:
        return float("inf")
    return position + .04 * np.radians(angle)


def model_prefix(world, actions, stage, frames):
    """Try contiguous VLA prefixes and use the best one that improves the stage."""
    best = None
    best_cost = cost(world, stage)
    for length in range(1, frames + 1):
        trial = deepcopy(world, {id(world.mesh): world.mesh, id(world.stages): world.stages})
        passed, _, executed = trial.apply(actions, stage, length, hold_other=True, snap_release=False)
        score = cost(trial, stage)
        if passed or score < best_cost - .0005:
            best = (passed, executed)
            best_cost = score
        if passed:
            break
    return best


def execute_waypoint(world, stage, target):
    """Interpolate the active gripper to a known CAD waypoint, then apply it."""
    arm = stage.arm
    initial = state_vector(world, arm)
    target = np.asarray(target, dtype=float).copy()
    target[3:6] = initial[3:6] + (target[3:6] - initial[3:6] + np.pi) % (2*np.pi) - np.pi
    count = max(2, int(np.ceil(np.linalg.norm(target[:3] - initial[:3]) / .006)),
                int(np.ceil(np.linalg.norm(target[3:6] - initial[3:6]) / .12)))
    actions = [np.tile(state_vector(world, i), (count, 1)) for i in range(2)]
    actions[arm] = np.linspace(initial, target, count + 1)[1:]
    return world.apply(actions, stage, count, hold_other=True, snap_release=False,
                       finish_early=False)


def approach_grasp(world, stage):
    grip = transform(world.grips[stage.part], world.frames[stage.part])
    orientation = world.rpy[stage.arm]
    for clearance in (.035, .012):
        execute_waypoint(world, stage, np.r_[grip + [0, 0, clearance], orientation, .9])


def approach_seat(world, stage):
    """Bring a held slider or pin to a point 10 mm short of seating."""
    arm = stage.arm
    if world.held[arm] != stage.part:
        return False
    direction = (np.array([1., 0., 0.]) if stage.name == "seat_core"
                 else stage.target[:3, 2])
    approach = stage.target.copy()
    approach[:3, 3] -= .010 * direction
    tool = approach @ np.linalg.inv(world.part_from_ee[arm])
    execute_waypoint(world, stage, np.r_[tool[:3, 3], rpy(tool[:3, :3]), .1])
    return True


def recover(world, stage):
    """Generate recovery moves from CAD. Success still requires sim state changes."""
    arm, part = stage.arm, stage.part
    if stage.operation == "pick":
        if world.held[arm] is None:
            grip = transform(world.grips[part], world.frames[part])
            current = state_vector(world, arm)
            if execute_waypoint(world, stage, np.r_[current[:6], .9])[0]:
                return True
            for xyz, opening in ((grip + [0, 0, .035], .9), (grip + [0, 0, .006], .9),
                                 (grip + [0, 0, .006], .1)):
                if execute_waypoint(world, stage, np.r_[xyz, current[3:6], opening])[0]:
                    return True
        if world.held[arm] != part:
            return False
        lift = state_vector(world, arm)
        lift[2] += .025
        return execute_waypoint(world, stage, lift)[0]

    if world.held[arm] != part:
        return False
    tool = stage.target @ np.linalg.inv(world.part_from_ee[arm])
    target = np.r_[tool[:3, 3], rpy(tool[:3, :3]), .1]
    execute_waypoint(world, stage, target)
    if stage.operation == "release":
        target[-1] = .9
        return execute_waypoint(world, stage, target)[0]
    distance, angle = world.errors(stage)
    return world.held[arm] == part and distance <= .001 and angle <= 1
