# Academy follow-up, December 26

## Wall Play

The previous review left Wall Play at Level 6. After training resumed, generation 161,631 passed 286/300 on the fixed development check. In some floor approaches the predicted ball path was accurate, but the car diverged on the curved ramp. Rounding normalized launch position and velocity to float32 could change the wheel impulse enough to miss contact or send the ball wide.

The planner now receives the same visible fields at higher precision on the first Wall Play decision. The neural network, retries, replay rows, training tensors and checkpoints retain their existing float32 format. Only the planner's private prediction uses the reconstructed car. Actual contact, rival touches, ball travel and accuracy still come from the full field.

For a paired comparison, the frozen generation 161,590 controller ran the same 108 independent starts per row with the old and new observation precision. The scores include all quality checks.

| Level | Audit seed | Original | Higher precision |
|---|---|---:|---:|
| 6 | 26122599 | 106 | 107 |
| 7 | 26122625 | 102 | 107 |
| 7 | 26122626 | 99 | 104 |
| Total | | 307/324 | 318/324 |

Training resumed from generation 161,632 with the precision change. Generation 161,639 passed 297/300 on the development check, then 599/600, 597/600 and 594/600 on the three exams. Retests of Levels 1 through 5 passed with 300, 299, 298, 300 and 299 out of 300. Norm advanced to Level 7.

A second source of drift came from converting an observed heading back into the simulator's rotation matrix. For a flat wall approach the planner now compensates for that conversion only if the new matrix reproduces the measured heading exactly. It leaves airborne and tilted cars alone.

With the frozen Level 6 certificate at generation 161,639, this correction affected eight of 432 starts. Replaying those eight with and without the correction raised the total from 426 to 430 passes. The sample used the three rows above plus 108 Level 7 starts with seed 26122627. These counts use a different checkpoint from the first comparison.

## Earlier lessons and coverage

The Aerial certificate at generation 156,278 records six earlier-level retests at 300, 300, 300, 300, 299 and 299 out of 300. The three random graduation batches passed with 594, 594 and 596 out of 600.

All 47 certified physics lessons preceding Wall Play were checked using their frozen certificates on 18 fresh Level 7 starts each, seed 2026122628. They passed 845/846. Car Control missed one. Driving uses a separate controller. The previous [full curriculum audit](ACADEMY_FOLLOWUP_2026-12-25_EVENING.md) covered its 252 driving starts and all 581 physics lesson and level combinations. This update changes learner planning only. The instructor, field generator, scoring rules and promotion thresholds are unchanged.

## Kuxir pinches

The additional search starts from nearby verified profiles. When the initial transfers miss, it varies boost timing, countersteer, pitch and roll together. It is limited to 540 additional profiles on this lesson. Hard starts take longer.

An isolated learner fitted with 39 verified profiles from 54 Level 7 demonstrations (seed 2026122526) ran full-field attempts on four disjoint sets without instructor inputs.

| Audit seed | Prior planner | Revised planner |
|---|---:|---:|
| 2026122599 | 12/18 | 16/18 |
| 2026122600 | 39/54 | 47/54 |
| 2026122601 | 42/54 | 49/54 |
| 2026122606 | 29/54 | 42/54 |
| Total | 122/180 | 154/180 |

This limited sample remains below the 98% mastery requirement. The live trainer has yet to reach Kuxir pinches. None of the independent tests added training or exam credit.
