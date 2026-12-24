# Academy training checks

## Save and curriculum audit, December 24

See the [84-lesson audit](ACADEMY_AUDIT_2026-12-24.md) for results by level and the additional probes on lessons with no final-level passes.

The saved learner at generation 89,005 had stopped 300/300 shots but only cleared 255 at the required angle in the last development check. Level 2 required 285 overall and at least 90 in each group of 100. Its 19,757 practice successes already exceeded the quota of 1,200. On 90 independent Level 2 starts, seed 8054913, the learner passed 81 and its instructor passed 80 including retries.

Defense, Save and Low boost save now maintain separate steering fits. Save learns takeoff timing relative to the incoming ball. Its approach fit ends at the first touch, while credit still depends on the entire safety window. The fast crosses retain their speed and height range with extra space to turn and jump. In the low-reserve drill the approach has a lane beside the goal pad and supporting teammates start wider. Picking up boost still fails the attempt.

| Verification | Result |
|---|---|
| Updated learner after 99 Level 2 demonstrations on a separate practice sample | Passed all 90 original Level 2 starts and 88/90 at final limits |
| Save learner after 54 Level 2 and 144 Level 7 demonstrations | Passed 180/180 at seed 6252109, 180/180 at seed 7443 and 90/90 at maximum difficulty, seed 6125, all at final limits |
| Low boost save learner with the same practice counts | Passed 180/180 at seed 6252109 and 90/90 at maximum difficulty, seed 6125 |
| Two isolated updates from generation 89,005 on CUDA, followed by a reload | Passed 300/300 on the development check. The temporary run left the original checkpoint unchanged. |
| Live Save Level 2, generation 89,013 | Passed 300/300 on development, then 600/600 on each of three exams and advanced to Level 3 |

Only the last row contributes to the live course. The high-level probes use copies with extra practice to check the learning path. They do not certify a later level. Competitive play was not tested.

## Defense clearances, December 23

At generation 87,282 Norm had accumulated 29,389 practice successes against a quota of 1,200, yet scored 278/300 on the Level 2 development check. The instructor usually challenged the ball directly. Its alternative steering aimed at fixed offsets. The required outlet was on the side of the ball immediately before contact, which could change as a cross developed.

Academy now budgets the defender's lateral run against the predicted intercept. Long crosses can launch from farther upfield while preserving goal-line aim, downfield speed and vertical speed. Slow rollers stay close enough to threaten the goal. The other trainer's versioned transfer fixtures retain the original starts. The qualification rules, including the three-second goal threat and clearance checks, are unchanged.

The instructor tests analog turns in isolated physics. The learner estimates steering separately for each demonstrated timing and uses its own forecasts from the initial observation. Only verified first proposals within 2° feed that fit. The real simulator still judges the attempted clear with all cars present. The forecast cannot supply a score or a demonstration during assessment.

| Check | Result |
|---|---|
| Same 90 original Level 2 starts, audit seed 7623101 | Generation 87,053 passed 79/90. The previous instructor passed 55/90 including retries. Generation 87,344 passed 90/90, including 88/90 at final limits. |
| Separate 90 Level 1 and 90 Level 7 starts, seed 453883, both graded at final limits | The Level 2 certificate with 24 qualifying examples passed 89/90 and 86/90. Generation 87,344 with 1,488 examples passed 90/90 on both sets. |
| Live Level 2 exams, generation 87,283 | 600/600, 600/600 and 599/600 |
| Live Level 3 exams, generation 87,358 | 600/600 on all three |
| 90 additional maximum-difficulty shots, seed 973614, Level 3 certificate, final limits | 89/90 with Norm's own steering. Replaying a different attempt's steering on each start, mirrored to turn toward the incoming shot, passed 1/90. Boosting straight ahead passed 0/90. |

Run `python -m unittest neural_academy_outlet_test neural_academy_deflections_test` for both teams, varied starts, checkpoint compatibility, CPU and CUDA calibration, frozen assessment, transfer fixture isolation and ball outcomes. These tests and the separate probes grant no practice credit.

## Side-wall trajectory reads, December 23

The original instructor led the rebound using three lateral offsets and full-left, neutral or full-right steering. It ignored the angle from the contact point to goal center. At generation 83,930 Norm had 11,106 practice successes and 227/300 on the Level 3 development check. The target was 285/300 overall and 90/100 per group. The correction search previously stayed off when demonstrations frequently completed the maneuver but missed the accuracy requirement.

The updated instructor searches continuous offsets and takeoff times. The learner stores fitted steering and approach coefficients and motion averages from verified practice. It cannot access the instructor during an exam. Both controllers observe the actual wall reversal and update steering and jump inputs as the ball moves. The practice controller also checks the recent precision of both drivers for all mechanics.

| Check | Result |
|---|---|
| Same 90 fresh Level 3 starts, audit seed 982078 | Generation 83,496 passed 64/90 at Level 3. Generation 83,937 passed 90/90 even at the final two-degree limit. |
| Live generation 83,937 | Three 600/600 exams. Earlier Level 1 and Level 2 retests passed 299/300 and 300/300. |
| Frozen Level 3 certificate on separate Level 1 and Level 7 starts, audit seed 34106372 | 90/90 for each at the final limits. The Level 7 sample had a 95th percentile error of 1.20°. |

The isolated probes give no advancement credit. Run `python -m unittest neural_academy_rebound_test neural_academy_precision_test neural_awareness_test` for transfer, instructor isolation, identical CPU and GPU calibration, practice-only corrections and blind controls.

## Verify the scoring contact, December 23

In the previous Chip and Shoot setup, all 180 attempts in a probe had two touches, but 142 first pops would have scored without the follow-up. Hit Direction also ended at an upfield marker with no goal requirement. The revised drills start off center. Chip and Shoot tests the first pop independently, including rebounds, and requires a separate scoring strike. Hit Direction measures the lane angle and requires the ball to finish directly in the open half of the net.

All scoring lessons check the driver, car speed before impact, horizontal velocity change and interference by other cars. Placement, power, flip and hook finishes must clear the frame directly and score in the live arena. The planner checks post and crossbar clearance when selecting launch timing. Pinches and backboard maneuvers retain their own valid paths. The practice replay distinguishes the unopposed continuation from full-field play.

| Check | Result |
|---|---|
| Saved Level 7 models for the first six shooting lessons and the active Chip and Shoot model, 108 new Level 7 starts per lesson under final limits, audit seed 815183492 | 754/756 passed. Hook Shots passed 106/108. Another car touched the ball on both misses. All other lessons passed 108/108. |
| Restored generation 82,099, 180 maximum-difficulty Chip and Shoot starts | Learner 180/180. Instructor 179/180 with one 2.049° miss. |
| Chip and Shoot Level 3 after the change | 1,152 prior practice successes recorded separately. The trainer re-earned the quota and passed all three 600-start exams and both earlier-level retests at generation 82,174. |

The separate probes award no practice or exam credit. Use `python -m unittest neural_academy_ball_test neural_academy_chip_setup_test neural_academy_chip_test neural_academy_strikers_test neural_academy_refine_test neural_academy_execution_test` to check simultaneous touches, weak impacts, misleading score changes, old and new chip setups, CPU/GPU calibration after resume, direct finishes and blind controls.

## Power Shots and transfer to other lessons, December 23

Power Shots stalled at Level 5 despite passing the practice quota several times over. At generation 79,558, all 72 learner attempts scored on practice probe 483091257. Only 61 met the current accuracy limit. The learner spent 883 of 1,516 decisions after the strike and 38 of 72 retries changed an input after it was too late to correct the shot. On a separate 54-start Level 5 probe, Norm used the same jump timing 53 times. The instructor varied the timing and passed 54/54 under the final two-degree limit. Norm passed 20/54.

Single-strike lessons now give the full example weight to the decisions through contact. Retry selection uses the same interval. The original trajectories still drive the outcome, replay, precision and time checks. Mechanics practice also checks for four consecutive batches with an instructor passing at least 80% and leading by at least five percentage points. After the quota, a qualifying demonstration can then add a small correction at the first differing control on a matching observation. Simultaneous changes to multiple controls cannot earn this correction.

| Check | Result |
|---|---|
| Frozen copy of generation 79,808, same 90 fresh Level 7 starts, seed 6141392, learned Power Shot planner disabled | 82 completions, 24/90 passed |
| Same snapshot and starts, planner enabled | 90/90 passed, 95th percentile error 0.43°, worst 1.33° |
| Live Level 5 exams, generation 79,759 | 600/600, 600/600 and 599/600 |
| Live Level 6 exams, generation 79,960 | 600/600 in all three, passed the five earlier-level retests and advanced to Level 7 |
| Instructors, 60 Level 7 and 60 maximum-difficulty starts per lesson, seed 17231291 | Power 120/120, flip 120/120, hook 119/120, chip 119/120 |

The central Hook Shot challenger now starts on the goal side so the third opponent can contest the finish without spawning alongside the moving ball. A blocked hook and a chip beyond two degrees still failed the instructor probe. Only live exams count toward promotion. A good instructor score alone does not establish learner proficiency.

Run `python -m unittest neural_academy_credit_test neural_academy_strikers_test neural_academy_chip_test neural_academy_refine_test` to check decision windows across the syllabus, timing transfer on new starts, checkpoint compatibility, instructor isolation and difficult crosses.

## Ball outcomes and upcoming shooting lessons, December 23

Hit Direction used the velocity at contact. It now tracks the ball for 1,200 uu of upfield travel and measures the open-lane angle there. The old Shot Placement instructor reached the final two-unit target just once over 135 starts, even though many of the shots scored. The revised instructor previews the rolling ball and tests different lines and boost release speeds. Both lessons fit separate steering and approach coefficients from qualifying demonstrations. The learner uses its own observations and coefficients during exams.

| Check | Result |
|---|---|
| Placement instructor, 45 starts each at difficulty 0, 0.5 and 1, seeds 700–744 | 135/135 at final quality |
| Power, flip, hook and chip instructors, 24 starts each at difficulty 1, seeds 462003–462026 | 22, 24, 22 and 24 passed at final quality |
| Separate learner starting from generation 77,281, 48 demonstrations and 18 practice updates per lesson, then 24 fresh Level 1 starts per lesson | Placement 24, power 23, flip 23, hook 24, chip 24 |
| Live Hit Direction Level 6 at generation 77,122 | 1,800/1,800 in three exams, 95th percentile error 0.31° |
| Live Hit Direction Level 7 at generation 77,372 | 1,800/1,800 exams, 1,800/1,800 earlier-level retests and 1,800/1,800 graduation checks |
| Backboard instructor, 24 starts each at difficulty 0, 0.5 and 1, seeds 64111–64134 | 70/72 at final quality |

The learner probe used practice seed 1787281 and a separate evaluation seed 728912. Only the live exams earned credit. Introductory scores do not establish final proficiency. In a separate short transfer probe, practicing on maximum-difficulty starts alone transferred poorly to easier power and flip shots. Practice continues to use the progressive curriculum.

The rebound audit reproduced a double touch that was aimed to within 0.36° horizontally, yet struck the crossbar. The old straight-line projection accepted it. Rebound drills now follow the finish in RocketSim. The double, triple and quadruple examples have room to chase the ball after a real board reversal. Both teams have verified lower-level finishes. Fully randomized triple and quadruple touch demonstrations still need work. Neither instructor completed a maximum-difficulty attempt in a small 18-start sample per lesson. Those misses remain ineligible for credit.

Run `python -m unittest neural_academy_ball_test neural_academy_deflections_test neural_academy_finishing_test neural_academy_board_test neural_air_long_chain_test neural_academy_execution_test` to check coverage, adversarial ball trajectories, instructor and learner transfer, blind controls and agreement between grades and Execution Quality.

## Ground shooting, December 23

The old Level 1 trainer was still scoring 235/300 after 34,689 practice successes at generation 75,615. A generic approach, low jumping contacts and a short flight estimate made those successes unreliable. The displayed replay cut off at the touch. The revised lesson preserves the checkpoint and completed certificates, records that old practice count separately and requires fresh evidence for the unfinished level.

The instructor and learner share a physics planner. The learner fits its steering response and initial approach from qualifying demonstrations. It gets no instructor, scenario seed or live simulator handle at assessment. The planner previews the approach using the observed car and ball. The grader uses the actual contact against the full field, then simulates the resulting ball alone to test the finish.

| Check | Result |
|---|---|
| Instructor, 72 starts each at Levels 1, 4 and 7, seed 53195 | 216/216 |
| Separate learner from generation 75,508 after practice at those levels, 90 fresh starts per level, seed 764817 and final quality limits | 270/270 |
| Running trainer, Level 1 exams at generation 75,641 | 1,800/1,800 |
| Running trainer, Level 2 exams at generation 75,691 | 1,800/1,800 |

The first two checks earned no live training credit. Tests cover spin, floor bounces, both ends of the field, posts and crossbars, blind steering, jumping, checkpoint upgrades and separate approach and flight recordings. These results measure the ground-shot exercise. A defender can still save the ball in open play.

## Pacing and upcoming lessons, December 23

The earlier Pacing controller hit the ball too hard and oscillated during the follow-through. In one live check all 300 starts had first contact, but only 135 cleared the impact-speed test and 116 passed overall. The old first instructor proposal passed only 2 of 27 Level 7 starts (seed 80081).

The new grader requires a longer hold, a sustained velocity match and evidence of adjusting the pedal when needed. The updated instructor passed 54/54 Level 7 starts on that seed. A separate controlled test on 400 starts across both teams preserved the instructor's initial approach and replaced every action after contact. Constant throttle at 0, 0.105 and 1 scored zero full completions across all 1,200 attempts. The instructor completed 399 of those 400 starts with its own follow-through.

### Independent learner checks

These simulator checks use separate copies, fresh starts from Levels 1, 4 and 7 and the final quality limits. The checks have no training or exam credit. The controls are specific to each Academy task. Choosing a mechanic during a match requires separate evaluation.

| Lesson | Learner passes | Test seed |
|---|---:|---:|
| Pacing | 162/162 | 51374 |
| Ball control | 108/108 | 51374 |
| Catching | 162/162 | 701413 |
| Ground dribble | 81/81 | 86633 |
| Bounce dribble | 81/81 | 86633 |

Pacing and Ball control used 45 Level 1 practice starts each (727119) with a copied Pacing policy. Catching used 54 Level 1 demonstrations and ten batches of 16 optimization steps from the Small Boost Pads certificate. Each dribble used 27 Level 1 demonstrations (8833) and a neutral network to isolate the fitted controls.

The live trainer resumed generation 69,482 with its prior weights and certificates. It recorded the count of 14,715 earlier practice successes separately and required fresh practice credit for the unfinished level. On the new Pacing check it improved from 43/300 at resume to 300/300 at generation 69,490. The three Level 1 exams passed 600/600 each at generation 69,508. Level 2 repeated those results at generation 69,558.

### Screening the remaining 68 instructors

The baseline used nine independent starts per lesson and level with up to three candidates and refinement (seed 122323793). This is a screening sample. Zero passes can signal difficult geometry, a weak instructor or an incompatible scoring condition. It does not establish impossibility.

| Level | Passing starts | Lessons with a pass |
|---|---:|---:|
| 1 | 493/612 | 68/68 |
| 4 | 316/612 | 57/68 |
| 7 | 180/612 | 36/68 |

Air Dribble previously used a fixed yaw pulse even as the required turn grew. The revised instructor uses the observed bank and lateral drift to line up and pursue the ball between touches. On the same nine starts per level it improved from 3 to 7, 1 to 5 and 0 to 1. On 54 fresh Level 7 starts with three attempts and no refinement it passed 5. Wide approaches still need work.

### Where extra practice helps

Of the 32 instructors with no Level 7 success in the baseline, 19 completed the maneuver at least once but missed a quality requirement. The other 13 failed to complete the maneuver. The updated review sampled nine fresh starts per lesson from Levels 1, 4 and 6 with the Level 7 limits. It found qualifying examples for 12 lessons. A second sample of nine per remaining lesson found three more. These are examples for practice only. Full Level 7 performance still needs independent testing.

| Evidence from the two review samples | Lessons |
|---|---|
| At least one example met all final limits | Ground to air, Air dribble, Quadruple touches, Hel jump, Ceiling Musty doubles, Bounce dribble, Fast aerial, Reverse aerial, Air dribble bumps, Ceiling shot, Flip reset, Pogo, Kuxir pinches, Corner clear, Triple touches |
| No qualifying example yet in these samples | Chain reset, Ceiling Mustys, Wall pinch, Ceiling pinch, Ground pinch, Doomsee dishes, Turtle dribbles, Defense, Passing, Redirect, Air roll shot, Backboard reads, Backboard clear, Squishy save, Wall Mustys, Two wheel drift, Lix jump |

For the baseline use `academy_audit.py` at revision `c462ab9` with `--levels 1 7 4 --count 9 --seed 122323793 --candidates 3 --refine` on the skills following Pacing. The two extra checks used `_review_starts` and `_review_demo`, two proposals per start and no precision edits, with independent seed domains 122323979 and 122323981. No review changes the recorded practice score.

## Previous checks

December 22, 2026

The instructor showed at least one fully qualifying Level 1 example in every mechanic. At Level 7, **60 of 83 instructors** produced at least one full pass across the initial sample and follow-ups. **23 still need work.** A single successful demonstration establishes that the instructor can show the technique under those conditions. Norm must still pass independent exams and retention checks without the instructor.

## Norm's Half Flip certificate

Generation 34,050 cleared Level 7 with 6,038 successful practice starts. The saved certificate records these results for the frozen policy. The controls learned for this exercise activate only on Half Flip observations. These checks do not measure when Norm would choose to half-flip in match play.

| Assessment | Passed | Worst accepted drift |
|---|---:|---:|
| Level 7 exams | 1,790 / 1,800 | 1.05° |
| Six earlier levels at the final precision standard | 1,797 / 1,800 | 1.08° |
| Fresh randomized graduation | 1,790 / 1,800 | 1.05° |

The three randomized exams passed individually with 600, 597 and 593 successful starts out of 600. Failures count against the success rate. The angle column describes accepted attempts only.

## Wave Dash follow-up

The original table below measured airborne starts only for Wave Dash. After adding rolling ground starts, the instructor passed 378 of 378 independent simulations across seven levels. Each level used 27 ground starts and 27 descents with one proposal per start (`academy_audit.probe` with seed 68031 and count 54). A separate Level 7 instructor check passed 300 of 300 for each start type.

On a separate Level 4 sample, Norm's frozen generation 56,701 passed 33 of 36 ground starts and 31 of 36 descents. Each successful ground start showed a jump press, release and second press on descent. This sample used `academy_audit.starts` with seed 2267209 and count 72. It carries no exam credit.

## Speed Flip certificate

On December 23, the Speed Flip test began measuring the worst travel angle over the drive out after tire contact. Generation 65,087 completed 297 of 300 development maneuvers but held the two-degree limit on only 23. The instructor had used a full steering tap for large starting errors and left smaller errors uncorrected.

Generation 65,096 learned a continuous turn and mirrored flight and landing controls from 215 verified primary practice demonstrations. It passed 299 of the same 300 development starts. The saved Level 7 certificate records the following independent assessments.

| Assessment | Passed | Worst accepted drift |
|---|---:|---:|
| Level 7 exams | 1,788 / 1,800 | 1.95° |
| Six earlier levels at the final precision standard | 1,799 / 1,800 | 0.52° |
| Fresh randomized graduation | 1,790 / 1,800 | 1.82° |

The three randomized exams passed individually with 597, 596 and 597 successes out of 600. This measures execution from rolling starts in the Speed Flip lesson. Choosing when to use the move in a match requires separate testing.

## Kickoff and boost checks, December 23

The instructor and learner were evaluated separately. The independent instructor samples covered all seven levels. The learner probes used separate simulator starts and frozen copies of Norm under the final two-unit limit. They have no exam credit.

| Lesson | Instructor passes | Learner probe passes |
|---|---:|---:|
| Kickoff | 234 / 234 | 81 / 81 |
| Boost management | 558 / 558 | 81 / 81 |
| Small boost pads | 378 / 378 | 81 / 81 |

The kickoff probe used 144 independent practice demonstrations and a frozen policy from generation 65,473. The two resource probes each used 54 practice demonstrations, the Speed Flip certificate as a starting point and 26 batches of 16 updates. On the same 81 fresh starts, the boost learner initially passed 76. The five misses exceeded the fuel budget or left too little in reserve. Learning a burst limit from effective practice runs resolved those misses.

The live Kickoff policy at generation 65,580 passed all 300 development starts and all 1,800 Level 1 exam starts. These checks cover the simulator's legal spawn layouts and scripted opponents. They do not establish performance against unfamiliar players.

## Where guidance is weakest

Each lesson below received nine Level 7 starts with the extra correction attempts enabled, followed by another 18 fresh starts with those attempts enabled. All 23 supplied at least one partial comparison between inputs. A partial comparison can teach an individual control and earns no pass credit.

**No completed maneuver in those 27 starts**

Air dribble, Double touch, Triple touch, Chain reset, Ceiling Mustys, Ceiling pinch, Kuxir pinches, Doomsee dishes, Turtle dribbles, Hel jump.

**Completed the maneuver but missed one or more quality requirements**

Defense, Corner clear, Fake, Pass play, Fast aerial, Air roll shot, Backboard clear, Ground to air, Quadruple touches, Wall Mustys, Wall pinch, Ground pinch, Ceiling Musty doubles.

These samples identify gaps in the instructors. They do not prove that a level is impossible. The measured gaps should be checked again before relying on these instructors for high-level training.

## What changed

- Half Flip now uses measured yaw, turn rate and reverse speed before launch. A separate steering calibration and phase controller learn from fully qualifying practice examples. The frozen policy uses observed motion to pick a response. It has no instructor calls during assessments. The grade includes the worst travel angle over the final third of a second after landing.
- Dodge lines up before the jump. Double Jump forecasts the approach in a separate arena. Only the actual attempt against the full field earns credit. Ground shots and power shots lead the ball and account for its sideways velocity.
- Passes require the designated outlet, and possession requires effective driving. Shot Placement checks the goal line and the scoring frame. A 50/50 measures the resulting contested deflection. A late rebound cannot change the result.
- Aerial chains require the exact number of separated setup touches. Chip and rebound precision use the finishing hit. Carry measurements follow the bank of the car. Reset precision uses the last pose before the wheel impulse at 120 Hz, with the same 15 Hz control rate.
- When the instructor completes a maneuver but misses precision and examples are scarce, it can use the existing four retries to estimate a better fractional steering or yaw input. The simulator replays the choice and verifies all requirements.

## Matched instructor runs

The main comparison uses 5,229 starts per version with seed 12222310. Each of the 83 mechanics has nine starts at each of seven levels, split equally between standard, varied and pressure groups. Field sizes cover 1v1 through 3v3 where legal. A pass requires the native maneuver and all four checks for precision, speed, efficiency and stability at the fully tightened level. Ground driving has a different test and is listed separately.

The baseline used commit `09e47f2`. Both runs used three instructor candidates with early stopping and the Recovery alternatives. They used 10,782 and 10,434 graded attempts respectively. Separate forecasts are excluded from those totals. Instructor logic and scoring both changed. Results improved in 13 mechanics and were unchanged in 70 when summed over all seven levels.

| Level | Before / 747 | After / 747 | Lessons without a pass |
|---|---:|---:|---:|
| 1 | 595 | 615 | 0 |
| 2 | 547 | 564 | 2 |
| 3 | 452 | 481 | 7 |
| 4 | 377 | 401 | 17 |
| 5 | 320 | 356 | 21 |
| 6 | 235 | 276 | 32 |
| 7 | 202 | 244 | 39 |
| **Total** | **2,728 / 5,229** | **2,937 / 5,229** | |

**Ground driving** passed 630 of 630 reference starts. Idle controls passed zero. Each level used 90 starts with the fast redirect variant, native braking and seed 12222310 plus the level.

**Blind controls** earned zero completions across 1,245 simulator attempts. Each mechanic faced five unresponsive input patterns at three difficulties. These checks cover common accidental successes. They cannot rule out every possible shortcut.

**Learning check** used independent copies of the same Recovery Level 7 checkpoint from generation 32,392. For each mechanic, nine Level 1 starts used the main policy, a perturbed retry and up to three instructor candidates. The usual example filter and optimizer ran on CPU without saving the model. 83 of 83 updates changed the network. All weights stayed finite. 615 of 747 starts supplied a verified play. A weight change confirms the training path runs. Its effect on future performance needs separate evaluation.

## Results by lesson

Before and After count full passes out of 63. Each level column counts full passes out of nine. Done counts Level 7 completions before the four additional quality checks. Retry counts Level 7 full passes after enabling the four extra corrections on the same nine starts. Fresh uses 18 independent Level 7 starts with corrections and seed 12222381. A dash means no follow-up was needed. Follow-up counts are excluded from the main totals.

### Driving and recovery

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Car control | 62 | 62 | 9 | 9 | 9 | 9 | 9 | 9 | 8 | 9 | - | - |
| Speed | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Pathing | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Powerslide | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Recovery | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Half flip | 58 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Dodge | 47 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Diagonal flip | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Double jump | 27 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Wave dash | 58 | 58 | 9 | 9 | 9 | 9 | 9 | 7 | 6 | 9 | - | - |
| Speed flip | 53 | 53 | 9 | 9 | 9 | 9 | 9 | 4 | 4 | 9 | - | - |
| Kickoff | 32 | 32 | 8 | 8 | 5 | 4 | 3 | 2 | 2 | 7 | - | - |

### Possession and boost

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Boost management | 57 | 57 | 9 | 9 | 9 | 9 | 7 | 7 | 7 | 9 | - | - |
| Small boost pads | 55 | 55 | 9 | 9 | 8 | 9 | 6 | 8 | 6 | 7 | - | - |
| Pacing | 45 | 45 | 9 | 9 | 9 | 8 | 4 | 5 | 1 | 5 | - | - |
| Ball control | 56 | 56 | 9 | 9 | 8 | 9 | 9 | 5 | 7 | 9 | - | - |
| Catching | 48 | 48 | 9 | 9 | 8 | 9 | 7 | 3 | 3 | 7 | - | - |
| Ground dribble | 47 | 47 | 9 | 9 | 9 | 9 | 9 | 2 | 0 | 8 | 1 | - |
| Bounce dribble | 20 | 20 | 6 | 4 | 2 | 6 | 1 | 0 | 1 | 5 | - | - |

### Shooting

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground shooting | 36 | 58 | 8 | 9 | 9 | 9 | 9 | 9 | 5 | 8 | - | - |
| Hit direction | 61 | 61 | 9 | 9 | 9 | 9 | 9 | 9 | 7 | 9 | - | - |
| Shot placement | 33 | 33 | 9 | 9 | 9 | 5 | 1 | 0 | 0 | 9 | 7 | - |
| Power shot | 14 | 56 | 9 | 9 | 9 | 8 | 8 | 8 | 5 | 5 | - | - |
| Flip shot | 26 | 26 | 9 | 9 | 5 | 0 | 2 | 0 | 1 | 4 | - | - |
| Hook shot | 36 | 36 | 9 | 9 | 9 | 6 | 2 | 1 | 0 | 7 | 4 | - |
| Chip and shoot | 14 | 14 | 6 | 3 | 3 | 1 | 1 | 0 | 0 | 3 | 3 | - |

### Defense and pressure

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trajectory reads | 46 | 46 | 9 | 9 | 8 | 6 | 9 | 3 | 2 | 9 | - | - |
| Reaction time | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Defense | 16 | 16 | 9 | 4 | 3 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| Save | 32 | 32 | 9 | 9 | 4 | 6 | 4 | 0 | 0 | 9 | 1 | - |
| Low boost save | 29 | 29 | 8 | 8 | 5 | 3 | 4 | 1 | 0 | 9 | 1 | - |
| Corner clear | 33 | 33 | 9 | 9 | 9 | 5 | 1 | 0 | 0 | 9 | 0 | 0 |
| 50/50 challenges | 38 | 38 | 8 | 9 | 9 | 7 | 3 | 1 | 1 | 3 | - | - |
| Fake challenge | 60 | 60 | 9 | 9 | 9 | 9 | 9 | 8 | 7 | 9 | - | - |
| Fake | 26 | 26 | 9 | 5 | 5 | 3 | 3 | 1 | 0 | 9 | 0 | 0 |
| Demolitions | 51 | 51 | 9 | 9 | 9 | 8 | 8 | 5 | 3 | 9 | - | - |
| Demo avoidance | 50 | 50 | 7 | 9 | 7 | 5 | 8 | 7 | 7 | 8 | - | - |
| Boost steal | 53 | 53 | 9 | 9 | 9 | 9 | 9 | 6 | 2 | 6 | - | - |

### Team play

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Positioning | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Pass play | 15 | 15 | 5 | 4 | 1 | 3 | 2 | 0 | 0 | 1 | 0 | 0 |
| Coordinated passing | 27 | 27 | 4 | 5 | 5 | 3 | 6 | 3 | 1 | 4 | - | - |
| Redirect | 3 | 4 | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 2 | 1 | - |

### Flight and walls

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Air control | 60 | 60 | 9 | 9 | 9 | 9 | 9 | 9 | 6 | 8 | - | - |
| Aerial | 20 | 20 | 4 | 6 | 4 | 3 | 2 | 1 | 0 | 5 | 0 | 5 |
| Fast aerial | 21 | 21 | 8 | 6 | 3 | 2 | 1 | 1 | 0 | 4 | 0 | 0 |
| Reverse aerial | 26 | 26 | 8 | 8 | 6 | 2 | 1 | 1 | 0 | 2 | 0 | 1 |
| Air roll shot | 15 | 15 | 4 | 6 | 3 | 2 | 0 | 0 | 0 | 1 | 0 | 0 |
| Wall play | 47 | 47 | 9 | 9 | 9 | 7 | 4 | 4 | 5 | 9 | - | - |
| Wall shot | 27 | 27 | 7 | 7 | 5 | 3 | 4 | 0 | 1 | 3 | - | - |
| Backboard reads | 7 | 7 | 5 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | - |
| Backboard clear | 22 | 22 | 9 | 6 | 4 | 2 | 0 | 1 | 0 | 4 | 0 | 0 |
| Squishy save | 20 | 20 | 9 | 8 | 1 | 1 | 0 | 1 | 0 | 9 | 0 | 2 |
| Ground to air | 6 | 6 | 2 | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Air dribble | 9 | 9 | 4 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Air dribble bumps | 42 | 42 | 9 | 9 | 8 | 7 | 4 | 3 | 2 | 3 | - | - |
| Ceiling shot | 17 | 17 | 8 | 4 | 3 | 0 | 2 | 0 | 0 | 2 | 1 | - |
| Double touch | 0 | 14 | 5 | 3 | 3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| Triple touch | 3 | 16 | 4 | 5 | 5 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Quadruple touches | 2 | 8 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Flicks and resets

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flick | 38 | 38 | 9 | 9 | 9 | 3 | 3 | 1 | 4 | 9 | - | - |
| 45° flicks | 61 | 61 | 9 | 9 | 9 | 9 | 9 | 7 | 9 | 9 | - | - |
| 90° flicks | 42 | 42 | 7 | 6 | 5 | 5 | 6 | 6 | 7 | 8 | - | - |
| Delayed flick | 29 | 29 | 8 | 6 | 6 | 3 | 3 | 1 | 2 | 9 | - | - |
| Flip reset | 16 | 29 | 7 | 9 | 5 | 4 | 3 | 0 | 1 | 2 | - | - |
| Chain reset | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Wall Mustys | 11 | 11 | 6 | 4 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Ceiling Mustys | 13 | 13 | 8 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Pinches and dishes

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wall pinch | 13 | 13 | 4 | 5 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ceiling pinch | 3 | 3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ground pinch | 14 | 14 | 5 | 6 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Kuxir pinches | 5 | 5 | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Doomsee dishes | 12 | 12 | 7 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Freestyle

| Lesson | Before | After | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Done | Retry | Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stall | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Pancake | 27 | 53 | 7 | 8 | 9 | 9 | 9 | 7 | 4 | 9 | - | - |
| Pogo | 30 | 30 | 9 | 8 | 8 | 3 | 2 | 0 | 0 | 2 | 0 | 1 |
| Turtle dribbles | 4 | 4 | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Two wheel drift | 38 | 38 | 9 | 9 | 9 | 9 | 2 | 0 | 0 | 6 | 0 | 1 |
| Ceiling shuffles | 14 | 14 | 6 | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| Horse dash | 63 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Hel jump | 16 | 16 | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sonic flip | 49 | 63 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - | - |
| Lix jump | 9 | 10 | 8 | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| Ceiling Musty doubles | 7 | 7 | 5 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Repeat the simulator checks

Run from the practice directory using the neural environment. Select unused output names. To reproduce the follow-ups exactly, restrict the last two audit commands with `--skills` and the respective IDs from the Retry and Fresh columns. Without that flag they cover all 83 mechanics. The audit uses its own scenario seeds and never awards training credit.

```shell
python academy_audit.py --seed 12222310 --count 9 --output instructors.jsonl
python academy_audit.py --seed 12222310 --count 9 --levels 7 --refine --output corrections.jsonl
python academy_audit.py --seed 12222381 --count 18 --levels 7 --refine --output fresh.jsonl
python -m unittest neural_academy_execution_test neural_academy_half_flip_test neural_academy_metrics_test neural_academy_feedback_test neural_flight_instructor_test neural_jump_instructor_test
```
