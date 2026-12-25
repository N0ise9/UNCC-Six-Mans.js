# Academy audit, December 25

The audit covered all 84 lessons at all seven levels. Instructor simulations ran outside training, with independent starts and no qualification credit. Every lesson supplied passing examples at every level. Instructor results tell us how often good examples are available. Only the live learner's exams can certify mastery.

## Coordinated Passing

The live Level 1 sample had 290 aimed passes, 92 receptions and 35 successful plays in 300 attempts. The prior possession check could accept a ball still moving toward the defending goal, and a loose ball's travel could count toward a carry.

The updated course practices breakouts. The press targets the release, recovering defenders start deeper, and the receiver has room to carry upfield. Those geometry changes mean old and new pass rates measure different setups. The assigned receiver can run upfield or check back. The sender and runner learn timing from successful paired examples. A complete play needs a real delivery to that runner followed by active upfield control, a controlled carry, a shot or a relay. The 0.8-second retention check requires positive net progress and upfield velocity. Loose-ball distance cannot count toward the 350-unit controlled carry.

At the checkpoint transition, the trainer preserved weights, the 41 prior lessons and an archived count of 6,796 Level 1 practice successes. The new course started its qualification count at zero. The trainer cleared the first five levels by generation 120,702. Level 5 exam scores were 598/600, 598/600 and 599/600.

At generation 120,670 a separate comparison used the same frozen learner on 432 fresh Level 7 starts from seed 12259626. Adapting only the receiver timing yielded 424 passes. Trying nearby sender speeds when no prompt catch was forecast yielded 426. Three misses became passes and one pass became a miss. This is a small difference in one sample.

Five blind input sequences were tried on three fields per physics lesson, including a held boost and a brief acceleration followed by coasting. None of the 1,245 attempts completed the assigned maneuver. Independent tests also let the intended receiver coast after an otherwise successful reception and verified that the play failed.

## Instructor checks

For each physics lesson, `academy_audit.py` used seed 2026122501, nine starts per level, three candidates and no optional refinement. Each level included three standard, three varied and three pressure starts. The audit repeated affected lessons after editing them. A pass requires the maneuver, the required ball outcome and all applicable quality thresholds. The instructors passed 5,185 of 5,229 starts. All nine passed in 542 of the 581 lesson and level combinations.

Driving has a separate reference controller. It finished 252 of 252 attempts across seven levels and four variants, with nine starts each. The seed was `261225 * 100 + level * 4 + variant`, with native braking enabled. Driving completion is a separate measure.

## Harder follow-up

Each row below uses the same 27 Level 7 starts before and after the changes, with seed 2026122524 and optional control refinement enabled. The two pinch lessons use new roll and timing options. Kuxir still misses some goals. Aerial and wall approaches can now correct steering over several ticks. Air Bump checks the shot, goalkeeper contact and resulting goal. Pancake checks the pin and release. Hel Jump and Ceiling Musty Double were repeat checks.

| Instructor | Earlier passes | Updated passes |
|---|---:|---:|
| Air dribble bumps | 7/27 | 26/27 |
| Ceiling Musty doubles | 26/27 | 26/27 |
| Pancake | 11/27 | 27/27 |
| Hel jump | 27/27 | 27/27 |
| Kuxir pinches | 15/27 | 21/27 |
| Ground pinch | 22/27 | 26/27 |
| Aerial | 24/27 | 25/27 |
| Wall play | 23/27 | 24/27 |

## Transfer checks

These are separate experiments using fitted controls on fresh starts without the instructor. The controllers use observations, verified practice examples and simulated forecasts. A forecast has no authority to award credit. Each input sequence has to succeed on the full field. These samples cannot establish a 98% graduation rate or predict match play.

| Fitted controller | Level | Fresh passes |
|---|---|---:|
| Coordinated Passing | 1 / 4 / 7 | 54/54, 52/54, 54/54 |
| Redirect | 1, 4 and 7 combined | 215/216 |
| Air Control | 7 | 108/108 |
| Pancake | 1 / 7 | 53/54, 27/27 |
| Aerial | 1 / 2 / 3 | 54/54, 54/54, 53/54 |
| Wall | 1 / 7 | 54/54, 53/54 |

The airborne Aerial starts now bound the lateral offset using projected flight time. Heading, speed, the crossing ball and takeoff practice from the floor are preserved. Before this change a separate small-bank test at Level 7 passed 48/54 Aerial starts. More testing at the final precision threshold is warranted.

## Instructor details

Each cell counts fully qualified examples out of nine.

| Lesson | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 8 | 9 | 9 | 9 | 9 | 8 | 9 |
| Half flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Dodge | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Diagonal flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wave dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed flip | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Kickoff | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Boost management | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Small boost pads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pacing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ball control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Catching | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Bounce dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground shooting | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hit direction | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Shot placement | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Power shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flip shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hook shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Chip and shoot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Trajectory reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reaction time | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Defense | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Low boost save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Corner clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 50/50 challenges | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Fake challenge | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Fake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Demolitions | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Demo avoidance | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Boost steal | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Positioning | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pass play | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Coordinated passing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Redirect | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall play | 9 | 9 | 9 | 8 | 9 | 8 | 8 |
| Wall shot | 9 | 8 | 9 | 8 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble bumps | 9 | 9 | 8 | 9 | 9 | 9 | 8 |
| Ceiling shot | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
| Double touch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Triple touch | 9 | 8 | 9 | 8 | 9 | 8 | 9 |
| Quadruple touches | 9 | 9 | 8 | 9 | 9 | 9 | 9 |
| Flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 45° flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 90° flicks | 9 | 9 | 9 | 8 | 8 | 9 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flip reset | 9 | 9 | 8 | 9 | 8 | 9 | 8 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 8 | 8 | 9 |
| Kuxir pinches | 8 | 9 | 8 | 9 | 9 | 9 | 7 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 8 | 8 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 8 | 9 | 9 | 9 | 7 | 6 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Musty doubles | 9 | 8 | 8 | 9 | 8 | 9 | 7 |
