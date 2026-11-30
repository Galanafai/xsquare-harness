"""Estimate the blue shell pose from the front image of the isolated scene."""

import numpy as np

from demos.cup_on_tray.vision import FRONT_CAMERA, camera_basis, color_mask

from .run import rotation

SHELL_MID_HEIGHT = .01275
STANDOFF = .031


def estimate_shell(image, table_z):
    """Return the silhouette centre and symmetric long-axis yaw in metres/radians."""
    v, u = np.nonzero(color_mask(image, "blue"))
    if len(u) < 200:
        return None
    height, width = image.shape[:2]
    eye, right, up, forward = camera_basis()
    focal = (height / 2) / np.tan(np.radians(FRONT_CAMERA["fovy"]) / 2)
    rays = (forward + (u + .5 - width / 2)[:, None] * right / focal
            - (v + .5 - height / 2)[:, None] * up / focal)
    z = table_z + SHELL_MID_HEIGHT
    if np.any(rays[:, 2] >= 0) or z >= eye[2]:
        return None
    footprint = (eye + ((z - eye[2]) / rays[:, 2])[:, None] * rays)[:, :2]
    variance, axes = np.linalg.eigh(np.cov(footprint.T))
    if variance[-1] < 2 * variance[0]:
        return None
    yaw = np.arctan2(axes[1, -1], axes[0, -1]) % np.pi
    return np.r_[footprint.mean(axis=0), z], float(yaw)


def align_shell(robot, centre, yaw, capture):
    orientation = rotation([0, np.pi / 2, yaw])
    for height in (.10, STANDOFF):
        robot.move_tcp("right", centre + [0, 0, height], orientation, duration=1.6, opening=1.5)
        capture()
    return orientation


def scripted_grasp(robot, grasp, centre, orientation, hold_steps, capture):
    robot.move_tcp("right", centre + [0, 0, .001], orientation, duration=1.0, opening=1.5)
    grasp.observe()
    capture("script_descend")
    if grasp.stage != "close":
        grasp.recover()
        return
    robot.hold("right", .6, opening=0)
    for _ in range(8):
        robot.step(hold_steps)
        grasp.observe()
        if grasp.stage == "lift":
            break
    capture("script_close")
    if grasp.stage != "lift":
        grasp.recover()
        return
    robot.move_tcp("right", centre + [0, 0, .045], orientation, duration=1.2, opening=0)
    grasp.observe()
    capture("script_lift")
    if grasp.stage != "hold":
        grasp.recover()
        return
    while grasp.stage == "hold":
        robot.step(hold_steps)
        grasp.observe()
    capture("hold_check")
