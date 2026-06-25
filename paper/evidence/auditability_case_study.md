# Auditability Case Study: HO-3D Cache Bug

The strongest evidence for SceneHand's auditability is the post-hoc diagnosis of the HO-3D main-run cache bug.

- Initial stale result: `100/180`.
- Audited failure subset: `69` F1 failures.
- Localized cause: missing local GroundingDINO cache entries for the potted-meat-can subset, not downstream trajectory or rendering failure.
- Same samples after cache repair: `68/69` reached downstream success.
- Corrected full optional-stack result: `165/180`.
- SceneHand core result after paired cache repair: `167/180`.

This case is an empirical demonstration of stage-attributable failure logging: the JSON artifacts identify the failing stage, the missing cache state, and the downstream effect after repair.
