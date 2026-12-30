# EmbodiedBench Transport Adapter (`src/transport/embodiedbench/`)

Second-embodiment adapter connecting RUA's `RobotEnv` boundary to `eb_server/` (EmbodiedBench EB-Manipulation, upstream commit `9be4e980`).

## Modules

- [capabilities.ts](capabilities.ts): `native / derived / estimated / unavailable` capability manifest, `EvidenceRecord`, and `UnsupportedCapabilityError`.
- [action-codec.ts](action-codec.ts): Strict 7-DoF discrete action validation (`X,Y,Z ∈ [0,99]`, `R,P,Y ∈ [0,120]`, `Gripper ∈ {0,1}`), angle wrap-around quantization, indistinguishability checks, and refusal of unsupported ManiSkill opcodes / speed parameters.
- [privacy.ts](privacy.ts): Allowlist-only observation sanitizer and honest `TelemetryFrame` projection (absent sensors stay `'unknown'`, hidden simulator fields never enter decision frames).
- [eb-robot-env.ts](eb-robot-env.ts): Turn-based `EmbodiedBenchRobotEnv implements RobotEnv` with local pre-step validation, post-termination refusal, audit trail, and evaluator-only `evaluate()`.

## Verification

```bash
node --test tests/eb-embodiment-contracts.test.ts
python3 -m unittest discover -s eb_server/tests -v
```
