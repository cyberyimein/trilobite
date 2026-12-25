# PC Motion (`pc_server/motion/`)

## 1. Responsibilities & Entry Points
- **Closed-loop motion execution** (`MotionController`, `MotionError` in [controller.py](controller.py)): trajectory stepping, directional `CONTACT_STOP`, settling convergence, optional advisory `path_check`, and pixel/region measurement helpers.
- **Read-only chained kinematic preview** (`preview_motion_candidates` in [preview.py](preview.py)): zero-physics-step IK rehearsal for candidate action chains (`collisionChecked=false`).
- **3D orientation math** (`rpy_to_matrix`, `matrix_to_rpy_deg`, `slerp_rpy_deg`, `rotation_error_deg`, `wrap_angle_deg` in [rotation.py](rotation.py)): `Rz(yaw) * Ry(pitch) * Rx(roll)` convention.
- Thin compatibility re-exports remain at `pc_server/motion_controller.py`, `pc_server/motion_preview.py`, and `pc_server/rotation_utils.py`.

## 2. Inputs, Outputs & Units
- **Inputs**: Operation name (`move_delta`, `move_ee`, `move_to`, `align_pixel`, `descend`, `rotate`, `orient`, `grip`, `home`, `measure_pixel`), args in `cm` / `deg` / `N`, `SimBackend`, `ReflexEngine`, frozen observation.
- **Outputs**: Motion result dict (`deltaCm`, `note`, `motionFeedback`, optional `measurement`, `regionMeasurement`, `pathCheck`) or `MotionPreviewResult`.

## 3. State & Lifecycle
- `MotionController` owns `last_feedback`, `last_path_check`, `last_measurement`, `last_step_was_clamped`, and static `_path_check_fn` selected once from `BodyConfig`.
- `preview.py` and `rotation.py` are pure and stateless (0 physics steps, 0 state mutation).

## 4. Dependencies & Consumers
- **Depends on**: [../config/motion.py](../config/motion.py), [../reflex/engine.py](../reflex/engine.py), [../reflex/contact.py](../reflex/contact.py), [../reflex/joint_guard.py](../reflex/joint_guard.py), [../body/grasp_depth.py](../body/grasp_depth.py), [../body/region.py](../body/region.py), [../backend/maniskill.py](../backend/maniskill.py).
- **Consumed by**: [../action_executor.py](../action_executor.py), [../explore_session.py](../explore_session.py), compatibility re-exports.

## 5. Configuration Sources
- Step limits, tolerances, PD gains, and preview limits live in [../config/motion.py](../config/motion.py); advisory path check switch comes from [../../contracts/body.json](../../contracts/body.json).

## 6. Error Handling
- Hard collision raises `MotionError("COLLISION_ESTOP")`; joint-limit refusal returns structured `JOINT_LIMIT` feedback with optional IK-only `recoveryDeltaCm`; gentle opposing contact returns `COMPLETED` with `note="CONTACT_STOP"`.

## 7. Disabling & Scope
- **Required module** for robot motion execution (cannot be disabled; only advisory `path_check` is gated by `contracts/body.json`).

## 8. Minimal Verification
```sh
python3 -m unittest pc_server/tests/test_motion_reliability.py pc_server/tests/test_motion_preview.py pc_server/tests/test_p5_execution_invariants.py
```
