# PC Memory (`pc_server/memory/`)

## 1. Responsibilities & Entry Points
- **Body Memory (`body.py`)**: System-native read-only proprioception (`jawAxisBase`, `approachAxisBase`, `tightestJoint`) + automatic rigid-body held-object tracking (`BodyMemory`, `HeldObjectState`, pure RGB-D PCA helper `_estimate_held_geometry_from_rgbd`). Re-exported via [../body_memory.py](../body_memory.py).
- **World / Spatial Memory (`spatial.py`)**: Shared external 3D anchor map (`DynamicSpatialMemory`, `SpatialAnchor`) updated by Brain semantic commits (`spatial_memory_patch`) and maintained physically by PC ray-depth consistency, contact disturbance, swept-volume proximity, and attached kinematics. Re-exported via [../spatial_memory.py](../spatial_memory.py).

## 2. Inputs, Outputs & Units
- **Inputs**: Measured TCP pose (`cm`, `deg` RPY), grip width (`cm`), hold state, contact state, joint margins (`deg`), calibrated RGB-D observations, and Brain `spatial_memory_patch`.
- **Outputs**: `BodyMemory` snapshot dict (`heldObject`, `jawAxisBase`, `approachAxisBase`, `tightestJoint`) and `SpatialMemoryEntry[]` list (`VISIBLE`, `PARTIAL`, `OCCLUDED`, `ATTACHED`, `DISTURBED`, `LOST`).

## 3. State & Lifecycle
- **Exclusive writers**: `ActionExecutor` owns single instances of `BodyMemory` and `DynamicSpatialMemory` per episode (`reset()` clears both).
- **High-risk snapshot boundary**: `BodyMemory.build_snapshot()` preserves exact ordering for confidence degradation on slip/hard contact, release when gripper opens, and world anchor restoration back into `DynamicSpatialMemory`.

## 4. Dependencies & Consumers
- **Depends on**: [../config/perception.py](../config/perception.py), [../body/grasp_depth.py](../body/grasp_depth.py), [../body/region.py](../body/region.py), [../rotation_utils.py](../rotation_utils.py).
- **Consumed by**: [../action_executor.py](../action_executor.py), [../body_memory.py](../body_memory.py), [../spatial_memory.py](../spatial_memory.py).

## 5. Configuration Sources
- Heuristic & tolerance parameters live in [../config/perception.py](../config/perception.py).

## 6. Error Handling
- Missing/occluded geometry on grasp produces `"holding": True` with degraded/unknown shape rather than fabricating coordinates; `DISTURBED` anchors prompt Brain re-measurement.

## 7. Disabling & Scope
- **Required module** for RUA proprioception and world anchor tracking (cannot be disabled on PC; individual role visibility is controlled via `src/brain/config.yaml` and `src/cerebellum/config.yaml`).

## 8. Minimal Verification
```sh
python3 -m unittest pc_server/tests/test_body_memory.py pc_server/tests/test_spatial_memory.py pc_server/tests/test_p4_memory_and_explore.py
```
