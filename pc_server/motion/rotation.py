"""Exact SO(3) rotation utilities shared across motion control, preview, and EXPLORE.

Avoids Euler-angle gimbal-lock artifacts at pitch = +/-90 deg when measuring
orientation error or interpolating 3D orientations.
"""

from __future__ import annotations

import math


def wrap_angle_deg(angle_deg: float) -> float:
    wrapped = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return 180.0 if abs(wrapped + 180.0) < 1e-9 else wrapped


def rpy_to_matrix(rpy_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    """Convert ZYX intrinsic Euler angles (roll, pitch, yaw in deg) to 3x3 rotation matrix."""
    roll, pitch, yaw = (math.radians(float(v)) for v in rpy_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def matrix_to_rpy(
    rot: tuple[tuple[float, float, float], ...],
    *,
    roll_ref_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to ZYX intrinsic Euler angles (deg), gimbal-lock safe."""
    sin_p = max(-1.0, min(1.0, -float(rot[2][0])))
    pitch = math.asin(sin_p)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(rot[2][1], rot[2][2])
        yaw = math.atan2(rot[1][0], rot[0][0])
    else:
        roll = math.radians(float(roll_ref_deg))
        if sin_p > 0.0:
            # At pitch = +90 deg: R[0][1] = -sin(yaw - roll), R[1][1] = cos(yaw - roll)
            yaw = math.atan2(-rot[0][1], rot[1][1]) + roll
        else:
            # At pitch = -90 deg: R[0][1] = -sin(yaw + roll), R[1][1] = cos(yaw + roll)
            yaw = math.atan2(-rot[0][1], rot[1][1]) - roll
    return (
        wrap_angle_deg(math.degrees(roll)),
        wrap_angle_deg(math.degrees(pitch)),
        wrap_angle_deg(math.degrees(yaw)),
    )


def rotation_error_deg(rpy_a: tuple[float, float, float], rpy_b: tuple[float, float, float]) -> float:
    """Exact geodesic SO(3) rotation angle error in degrees (gimbal-lock invariant)."""
    ra = rpy_to_matrix(rpy_a)
    rb = rpy_to_matrix(rpy_b)
    trace = sum(ra[i][j] * rb[i][j] for i in range(3) for j in range(3))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.degrees(math.acos(cos_theta))


def slerp_rpy_deg(
    start_rpy: tuple[float, float, float],
    target_rpy: tuple[float, float, float],
    fraction: float,
) -> tuple[float, float, float]:
    """Exact SO(3) geodesic interpolation between two ZYX RPY orientations."""
    frac = max(0.0, min(1.0, float(fraction)))
    if frac <= 0.0:
        return tuple(wrap_angle_deg(v) for v in start_rpy)
    if frac >= 1.0:
        return tuple(wrap_angle_deg(v) for v in target_rpy)
    ra = rpy_to_matrix(start_rpy)
    rb = rpy_to_matrix(target_rpy)
    # R_err = Rb @ Ra^T
    r_err = tuple(
        tuple(sum(rb[i][k] * ra[j][k] for k in range(3)) for j in range(3))
        for i in range(3)
    )
    trace = r_err[0][0] + r_err[1][1] + r_err[2][2]
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-6:
        return tuple(wrap_angle_deg(v) for v in target_rpy)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-6:
        pivot = max(range(3), key=lambda i: r_err[i][i])
        axis = [r_err[i][pivot] + int(i == pivot) for i in range(3)]
        norm = math.hypot(*axis)
        ux, uy, uz = (a / norm for a in axis)
    else:
        ux = (r_err[2][1] - r_err[1][2]) / (2.0 * sin_theta)
        uy = (r_err[0][2] - r_err[2][0]) / (2.0 * sin_theta)
        uz = (r_err[1][0] - r_err[0][1]) / (2.0 * sin_theta)
    ang = theta * frac
    c = math.cos(ang)
    s = math.sin(ang)
    oc = 1.0 - c
    # Rodrigues formula for exp(ang * [u]_x)
    r_delta = (
        (c + ux * ux * oc, ux * uy * oc - uz * s, ux * uz * oc + uy * s),
        (uy * ux * oc + uz * s, c + uy * uy * oc, uy * uz * oc - ux * s),
        (uz * ux * oc - uy * s, uz * uy * oc + ux * s, c + uz * uz * oc),
    )
    r_interp = tuple(
        tuple(sum(r_delta[i][k] * ra[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )
    return matrix_to_rpy(r_interp, roll_ref_deg=start_rpy[0])
