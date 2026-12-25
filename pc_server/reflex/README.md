# PC Local Reflex & Safety (`pc_server/reflex/`)

## 1. Responsibilities & Entry Points
- **L0 Reflex Engine** (`ReflexEngine`, `HoldState`, `HOLD_PROFILE_BOUNDS` in [engine.py](engine.py)): grasp-hold & anti-slip, workspace geofence, step clamping, compliant touch-stop, `COLLISION_ESTOP` locking, watchdog, and recovery hysteresis.
- **Contact classification & directional force projection** (`estimate_contact`, `opposing_contact_force_n`, `contact_direction_from_vector` in [contact.py](contact.py)).
- **Joint-limit preflight & margin guard** (`preflight`, `check_margins`, `margins_deg`, `recovery_candidate` in [joint_guard.py](joint_guard.py)).
- Thin compatibility re-exports remain at `pc_server/reflex_engine.py`, `pc_server/contact.py`, and `pc_server/joint_guard.py`.

## 2. Inputs, Outputs & Units
- **Inputs**: Contact force scalar & 3D vector (`N`), finger forces (`N`), grip width (`cm`), joint positions/limits (`rad`/`deg`), monotonic timestamps (`ms`), Brain goal constraints (tightening only).
- **Outputs**: `HoldState`, reflex event dicts, lock IDs, recovery approval decisions, and joint margin diagnostics (`deg`).

## 3. State & Lifecycle
- `ReflexEngine` exclusively owns `hold_state`, `hold_profile`, `locked`, `lock_id`, `force_stop_n`, `touch_stop_n`, and reflex metrics; reset per episode via `reset_episode()`.
- `contact.py` and `joint_guard.py` are pure stateless functions.

## 4. Dependencies & Consumers
- **Depends on**: [../config/safety.py](../config/safety.py), [../config/motion.py](../config/motion.py), [../config/perception.py](../config/perception.py), [../config/timing.py](../config/timing.py).
- **Consumed by**: [../action_executor.py](../action_executor.py), [../motion/controller.py](../motion/controller.py), [../motion/preview.py](../motion/preview.py), [../backend/maniskill.py](../backend/maniskill.py), [../server.py](../server.py).

## 5. Configuration Sources
- Local hard limits live in [../config/safety.py](../config/safety.py). Brain Goal constraints may only tighten (`min`) active thresholds.

## 6. Error Handling
- Critical safety violations (`COLLISION_ESTOP`, `GRIP_LOST`, `HARD_STALL`, `WATCHDOG_STOP`) latch a unique `lock_id` and block subsequent motion until PC-verified recovery succeeds.

## 7. Disabling & Scope
- **Required safety module** — hard protection (`forceStopN`, `touchStopN`, joint limits, workspace geofence, anti-slip) can NEVER be disabled.

## 8. Minimal Verification
```sh
python3 -m unittest pc_server/tests/test_motion_reliability.py pc_server/tests/test_p2_contracts_and_boundaries.py pc_server/tests/test_p5_execution_invariants.py
```
