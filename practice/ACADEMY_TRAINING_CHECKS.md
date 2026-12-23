# Academy training checks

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
