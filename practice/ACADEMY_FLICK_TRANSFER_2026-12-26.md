# Flick and transfer review, 26 December 2026

## Why Level 7 kept repeating

A frozen model from generation 180,579 attempted all 300 development starts. All five misses occurred on pressure feeds and were real flicks that went 4.23 to 12.64 degrees off target. The 295/300 overall rate met 98%, but the pressure group scored 95/100. Every group must reach 98%. The trainer was right to withhold the certificate.

The planner foresaw those wide shots. The issue was that the turns it tried all began with the same minimum throttle. On a short feed with high closing speed, Norm ran too far under the ball. New proposals retest the launch using softer acceleration or a short brake pulse. The forecast uses the same brake timing as the full field and the same two-tick sample boundaries when a collision spans decisions.

An approaching opponent can make a normal flick too slow. In a close race the ordinary flick can use a shorter first jump with a distinct release before the dodge. The angled variants compare time to actual contact among accurate turns. The delayed variant must keep the full 0.4-second wait. An exact six-decision gap now survives rounding at the clock boundary.

The flight and native dodge still decide success. A setup touch alone gives no precision points. Rotating through an angled dodge can earn partial turn credit even if the ball escapes. Execution Quality separates an interruption, a missed touch, insufficient forward or upward speed, and insufficient change in velocity.

## Live qualification and saved progress

- With the repaired controller the same generation passed 300/300 on development. A separate frozen Level 6 checkpoint went from 289/297 to 297/297 at final precision on audit domain 2026123104. That set was used to investigate misses.
- The live trainer qualified Flick at generation 181,787 with 1,799/1,800 mastery, 1,800/1,800 retention and 1,794/1,800 graduation attempts. This was the 61st qualification. The trainer advanced to 45-degree flicks.
- During diagnostics Windows denied replacement of a live model file. Reading that file at the same time may have contributed to the lock. Generation 181,781 was intact and passed the model validation. The trainer resumed there, one generation behind the published status. That last batch of 23 practice successes had to be repeated. No qualification was lost. Atomic writers now retry Windows sharing failures for about eight seconds. The previous file stays intact on persistent failure. The regression exercise holds a real file open beyond the old 37 ms retry window.

## Transfer checks

A saved Level 7 model for each of the 59 previously qualified physics skills cleared 1,054 of 1,062 fresh starts. Car control, Pathing, Dodge, Boost, Powerslide, Chip shot, Wall play and Air dribble bumps each missed once in 18 starts. All other tested models cleared all 18. These are small samples and cannot certify a 98% rate in each group.

For upcoming drills, small sets of demonstrations were used to fit the skill controllers. The tests then froze learning and ran on separate starts with the instructor out of the decision loop. The results measure the combined controller, including physics previews. They do not establish how well the neural network alone plays full matches.

- Flicks used 36 teaching starts per variant on domain 2026123105 and 54 evaluation starts on 2026123106. All 216 passed. With 72 teaching starts on 2026123124 and 108 evaluation starts per variant on 2026123125 the results were 108 ordinary, 108 diagonal, 105 sideways and 107 delayed. Loss of contact can still cost points. The second sample of sideways flicks was below 98%.
- Single resets prefer stable departures after the wheels restore the flip. Chain resets revisit the second approach using the actual first impact. Wall Mustys now test nearby release and boost timings. Frozen checks gave 160/162 single resets, 108/108 chain resets, 108/108 wall Mustys and 54/54 ceiling Mustys.
- Refining pinch controls near a legal strike improved ground pinches from 57 to 60 of 63 and wall pinches from 58 to 61 of 63. Ceiling pinches held at 36/36. Favoring earlier confirmed goals while preserving aim improved Kuxir pinches from 75 to 80 of 81. Ground and wall pinches remain below 98% in these samples. No miss was excluded from the denominator.
- Stall demonstrations now use the visible bank to choose between mirrored pairs of opposite yaw and roll. From the same starting weights and the same 192 optimizer steps on 72 teaching starts, the learner went from 37/54 with random mirror choices to 54/54 with consistent ones on evaluation domain 2026123132.

Some probes were reused while diagnosing and tuning the controllers. These checks do not substitute for the live randomized exams. No qualification thresholds, completed certificates or scenario groups were removed.

## Instructor coverage

Driving passed 252/252 reference checks across four variants and all seven levels. For every other skill the table gives successful demonstrations out of nine starts per level, with three starts in each scenario group. The instructor may retry a start using its standard proposals. The audit used `academy_audit.probe(key, level, 2026123101, 9, 3, False)`. In total 5,218 of 5,229 starts passed. All 581 skill and level combinations had at least seven successes. Separately, none of 1,245 attempts with blind control patterns across the 83 drills passed.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 9 | 9 | 9 | 8 | 9 | 8 | 9 |
| Half flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Dodge | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Diagonal flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wave dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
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
| Demo avoidance | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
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
| Wall play | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble bumps | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double touch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Triple touch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Quadruple touches | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 45-degree flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 90-degree flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flip reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Kuxir pinches | 8 | 9 | 9 | 9 | 9 | 8 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 8 | 7 |
