# Phase 4 Curriculum Learning — Results

Deterministic 100-episode decision evals (see `eval-batch-size` convention: 100
episodes for accept/reject decisions, 20-episode "pulses" only for quick
in-training checks). "Collision" below is always the clean/exploration-free
rate from `scripts/eval_outcome_breakdown.py`-style deterministic eval, not
the exploration-inflated training rollout mix.

| Level | Obstacles | Success | Collision | Outcome |
|---|---|---|---|---|
| 1 (no obstacles) | 0 | high | — | solved |
| 1.5 (single obstacle, clear LOS) | 1 | **99%** | 0% | solved at update 20, warm-started Level 2 |
| 2 (wide gaps) | 2 | **61%** | **34%** | plateaued — accepted, `phase4_level2_from15_update0050.pt` |
| 3 (moderate gaps) | 5 | **44%** | **38%** | plateaued — accepted, `phase4_level3_from_level2_update0100.pt` |

## Level 3: accepted at 44% success / 38% collision

Level 3 was warm-started from the accepted Level 2 checkpoint and run for 100
updates (`scripts/train_level3_warmstart.py`, logs in
`results/logs/level3_from_level2_u1-50.log` and `_u51-100.log`). Both blocks
showed the same plateau signature as Level 2 — entropy converging smoothly
with no re-spike, success rate flat/noisy across the block — but Level 3
reached it in half the updates Level 2 needed (100 vs. Level 2's ~150).

`scripts/diagnose_level3_failure_geometry.py` (100 fresh deterministic
episodes, `results/logs/level3_failure_geometry.log`) confirms this is a
broad-based avoidance-capability limit, not a fixable geometry problem:

- **68% of failures** occur when the straight start→goal line is occluded by
  an obstacle (81% failure rate when occluded vs. 34% when clear).
- **No single obstacle dominates** — each obstacle's share of collisions
  roughly tracks its share of path exposure (obs4, the center obstacle most
  often in the way, accounts for 32% of collisions vs. 26% exposure; no
  obstacle is wildly over- or under-represented).
- Mean crash-to-obstacle-surface distance is 0.14 m, confirming these are
  genuine surface hits, not measurement artifacts.

**Conclusion:** Level 3 is accepted at its current performance. Further
training at Level 3 is not expected to move the needle — this is the same
architecture-limited ceiling diagnosed at Level 2
(`level2-plateau-diagnosis` memory), now confirmed to generalize to a harder
5-obstacle field.
