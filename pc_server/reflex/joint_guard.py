"""Evaluate each joint's lower and upper margins in degrees, before and after a step."""

import math
from ..config.safety import MIN_JOINT_MARGIN_DEG


def margins_deg(qpos, limits):
    return [
        (math.degrees(q - lo), math.degrees(hi - q))
        for q, (lo, hi) in zip(qpos, limits, strict=True)
    ]


def check_margins(before, after, feedback, *, measured=False):
    if not before or not after or len(before) != len(after):
        raise ValueError("joint_feedback_unavailable")
    field = "actualMarginDeg" if measured else "predictedMarginDeg"
    closest = None
    for index, (old, new) in enumerate(zip(before, after), start=1):
        for side, prev, nxt in zip(("lower", "upper"), old, new, strict=True):
            if not math.isfinite(prev) or not math.isfinite(nxt):
                raise ValueError("invalid_joint_feedback")
            row = dict(joint=index, side=side, marginDeg=prev)
            row[field] = nxt
            row["trend"] = (
                "improving"
                if nxt > prev
                else "unchanged"
                if nxt == prev
                else "worsening"
            )
            # Never move into a warning band or further into an existing one.
            if nxt <= 0 or (nxt < MIN_JOINT_MARGIN_DEG and nxt <= prev):
                feedback["joint"] = row
                raise ValueError("JOINT_LIMIT")
            if closest is None or prev < closest["marginDeg"]:
                closest = row
    if closest["marginDeg"] < MIN_JOINT_MARGIN_DEG:
        feedback["joint"] = {**feedback.get("joint", {}), **closest}


def preflight(backend, target, rpy, feedback):
    current = getattr(backend, "joint_margins_deg", None)
    minimum = getattr(backend, "min_joint_margin_deg", None)
    predict = getattr(backend, "predict_joint_margins", None)
    if minimum is not None and not math.isfinite(minimum):
        raise ValueError("invalid_joint_feedback")
    if not current or not callable(predict):
        if minimum is not None and minimum < MIN_JOINT_MARGIN_DEG:
            feedback["joint"] = dict(marginDeg=minimum, trend="prediction_unavailable")
            raise ValueError("JOINT_LIMIT")
        if getattr(backend, "requires_joint_prediction", False):
            raise ValueError("joint_feedback_unavailable")
        return None
    predicted = predict(target, rpy)
    if predicted is None:
        raise ValueError("IK_UNREACHABLE")
    check_margins(current, predicted, feedback)
    return current


def recovery_candidate(backend, reflex, distance, orientation):
    """Kinematic hint only. Keep the attempted step size and never issue a command."""
    if not distance or not getattr(backend, "joint_margins_deg", None):
        return None
    best = None
    best_margin = -math.inf
    for axis in range(3):
        for sign in (-1, 1):
            delta = [0.0, 0.0, 0.0]
            delta[axis] = sign * distance
            target = tuple(x + d for x, d in zip(backend.ee_pos_cm, delta))
            try:
                _, clipped = reflex.guard_workspace(target)
                if clipped:
                    continue
                prediction = backend.predict_joint_margins(target, orientation)
                check_margins(backend.joint_margins_deg, prediction, {})
            except (ValueError, AttributeError, TypeError):
                continue
            margin = min(map(min, prediction))
            if margin > best_margin:
                best_margin = margin
                best = delta
    return best


def guarded_move(backend, target, control):
    """Guard direct reverse-return and collision-recovery steps outside the action loop."""
    prior = preflight(backend, target, control.get("rpyDeg"), {})
    if not backend.move_tcp(target, control):
        return False
    if prior is not None:
        check_margins(prior, backend.joint_margins_deg, {}, measured=True)
    return True
