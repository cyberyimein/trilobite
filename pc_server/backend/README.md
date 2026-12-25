# PC Backend & Clock (`pc_server/backend/`)

## 1. Responsibilities & Entry Points
- **Camera calibration & depth projection** (`CameraCalibration`, `depth_pixel_to_cm` in [calibration.py](calibration.py)).
- **Simulation clock & step accounting** (`SimulationClock` in [clock.py](clock.py)).
- **Backend protocol & offline mock** (`SimBackend`, `MockSimBackend` in [mock.py](mock.py)).
- **ManiSkill3 adapter** (`ManiSkillBackend` in [maniskill.py](maniskill.py); deferred ManiSkill imports, re-exporting calibration & mock symbols for backwards compatibility).
- Thin compatibility re-exports remain at `pc_server/maniskill_env.py` and `pc_server/simulation_clock.py`.

## 2. Inputs, Outputs & Units
- **Inputs**: Episode reset task, control step targets (`cm`, `deg`), gripper targets (`cm`), image resolution (`256` or `512`).
- **Outputs**: Raw observations (RGB-D camera views, `CameraCalibration`, TCP pose `cm`/`deg`, joint state, contact forces `N`), task evaluation results, and clock metrics (`physicsStep`, `controlSteps`, `captureMonoMs`).

## 3. State & Lifecycle
- Backend instances own the simulator/mock environment state and `SimulationClock`; `reset()` initializes a fresh episode and clock state.

## 4. Dependencies & Consumers
- **Depends on**: [../config/explore.py](../config/explore.py), [../config/motion.py](../config/motion.py), [../config/perception.py](../config/perception.py), [../config/safety.py](../config/safety.py), [../reflex/engine.py](../reflex/engine.py), [../reflex/contact.py](../reflex/contact.py), [../reflex/joint_guard.py](../reflex/joint_guard.py).
- **Consumed by**: [../action_executor.py](../action_executor.py), [../motion/controller.py](../motion/controller.py), [../server.py](../server.py).

## 5. Configuration Sources
- Backend calibration & stepping parameters live in `pc_server/config/`.

## 6. Error Handling
- Out-of-bounds pixels return `None` from calibrated depth samplers; missing ManiSkill dependencies fail cleanly when instantiating `ManiSkillBackend` while keeping `MockSimBackend` offline-usable.

## 7. Disabling & Scope
- **Required module** for execution backend and clock domains (cannot be disabled).

## 8. Minimal Verification
```sh
python3 -m unittest pc_server/tests/test_phase01.py pc_server/tests/test_p5_execution_invariants.py
```
