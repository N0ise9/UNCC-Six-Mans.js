# 90-degree flicks and Academy transfer review, 27 December 2026

## Why practice kept repeating

The first live check was generation 216,568. The Level 7 practice counter reached 715,843 of 6,000, but the current 300-start development check was 293/300. The three groups scored 100, 95 and 98 out of 100. Every carry met the ground control requirement. The seven misses happened during the turn or launch. In competing runs a defender could jump into the ball before the planned strike.

Training the network alone was unlikely to fix this. On a separate 108-start Level 7 run, the fitted controller supplied 2,389 of 2,391 actions. Switching the network from zero weights to random weights did not change a single success or aim result. The controller had forgotten the initial pedal setting when it stored demonstrations. It also saw only one rival, and the same short list of turns kept repeating. A verified correction could disappear after eight 24-start updates.

- The controller now retains the approach pedal, final ground steer and up to 48 verified repairs per technique alongside its 192 recent profiles. A repair must pair a failed practice attempt with a successful demonstration on the same observation.
- All visible opposing cars contribute to the estimate of challenge timing. When a race is tight, the planner can initiate yaw on the last grounded input. It tests a nine-decision airborne turn as well as the usual ten. The scorer still measures the full angle from the heading at takeoff. Removing that steering pulse alone loses the required precision in the recorded regression.
- A failed mastery group now receives extra work on fresh practice starts until the next development check. Only the group's name carries over. No exam input is reused. No promotion or accuracy threshold changed.

## Verification

| 90-degree flick test | Result |
|---|---:|
| Same frozen generation 193,828 on two comparison sets of 180 | 347/360 before, 360/360 after |
| New controller with 72 teaching starts, separate 297-start assessment | 296/297 |
| Live generation 216,964 development | 300/300 |
| Live mastery | 1,797/1,800 |
| Live retention across six levels | 1,797/1,800 |
| Live randomized graduation | 1,797/1,800 |

The comparison domains 2027010102 and 2027010103 were used to diagnose misses. The separate run used 2027010104 for teaching and 2027010105 for assessment. Live training resumed from generation 216,960 with the previous 62 qualifications intact. Norm earned his 63rd qualification four updates later. These results measure the complete drill controller. They do not establish the same ability in an unscripted match.

## Other skills

- Delayed flicks initially passed 195/198 at Level 7. Comparing the time of actual contact after the full 0.4-second delay recovered all three misses with the same profiles. An independent 198 starts passed with a freshly fitted controller. Teaching used domain 2027010106, the comparison used 2027010107 and the independent check used 2027010108.
- The ground and wall pinch controllers can dodge at the instant of a legal squeeze when the approach alone would miss. On the same 99 starts per skill, ground pinches improved from 90 to 99 and wall pinches from 94 to 98. The remaining wall pinch missed by 0.33 degrees beyond the target. New 36-example banks each passed 54/54 on a separate domain. Tests replay the same inputs with jump removed and verify that the ball misses the intended result.
- Ceiling Musty doubles now learn the pursuit timing from verified rebounds. The preview checks the backflip contact, wall reversal and finishing strike. With 72 teaching starts a frozen controller passed 430/432, including 108/108 on the final untouched group. Some earlier groups were reused for tuning.
- Kuxir instruction now shares the learner's preference for a direct goal within 4.8 seconds. The planner can refine individual inputs if an accurate but slower shot lets a defender recover. Only a real goal against the active field qualifies.
- Previously certified Level 7 controllers passed 1,092 of 1,098 fresh attempts across 61 physics skills on domain 2027010100. Car control, Diagonal flip, Speed flip, Hook shot, Positioning and Joint pass each missed once in 18. The remaining 55 passed all 18. These samples are too small to establish 98% reliability in each group.

## Instructor coverage

Driving completed all 252 reference starts across four variants and seven levels. Each cell below records successful demonstrations on nine starts, three per group. The test uses `academy_audit.probe(key, level, 2027010101, 9, 3, False)`, including the usual limit of three proposals per start. A failed proposal can still be corrected on the same field. The eight remaining misses count against the instructor. They do not grant practice credit or skip a graduation requirement.

The total was 5,221/5,229. Backboard reads had three misses, including two at Level 7. The previously certified backboard controller passed 18/18 in its separate small sample. Neither sample predicts every future exam. A separate check tried five blind input patterns on three fields in each of the 83 drills. Zero of those 1,245 attempts passed.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Recovery | 9 | 9 | 9 | 8 | 9 | 9 | 9 |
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
| Wall play | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 8 | 7 |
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
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
