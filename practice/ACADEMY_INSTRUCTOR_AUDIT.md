# Academy instructor audit

The [December 24 audit](ACADEMY_AUDIT_2026-12-24.md) covers every lesson at all seven levels and lists which instructors still failed to provide a qualifying example on larger follow-up sets.

See the [latest training checks](ACADEMY_TRAINING_CHECKS.md) for all 84 lessons, the revised graders and follow-up tests on the weakest Level 7 instructors. This earlier audit covers the 82 mechanics after Car control.

December 22, 2026

The audit tested all 82 mechanics after Car control on the same 5,166 starts before and after the changes. Instructors supplied passing examples on **2,638 starts**, up from **1,600**. The count improved for 66 lessons and stayed the same for 16. A second run on 1,476 fresh Level 1 starts produced 1,177 passes, with at least one pass in every lesson.

**The main remaining risk is advanced precision.** In 39 lessons the revised instructor had no passing example in the nine Level 7 starts. These small samples identify where to look for weak guidance. They cannot establish feasibility, impossibility or Norm's own proficiency. A larger follow-up on those lessons appears below. The learner must still pass independent exams without assistance.

## What was measured

Each start used RocketSim with a moving field of teammates and opponents appropriate to the drill. Each level included three standard, three varied and three pressure starts. They cover singles, doubles and triples where legal. Joint passing uses doubles and triples. A pass requires the native maneuver plus precision, speed, efficiency and stability together at that level's fully tightened limits.

The previous instructor at commit `9b4b24e` made one attempt per start. The revised instructor could try up to three approaches on that same start and stopped after a pass. This used 10,818 simulations in total, so the comparison includes extra computation. The live trainer normally tries up to two and expands to three when practice lacks passing examples or development stalls.

| Level | Earlier passes / 738 | Revised passes / 738 | Lessons with zero passing examples |
|---|---:|---:|---:|
| 1 | 445 | 591 | 0 |
| 2 | 360 | 515 | 5 |
| 3 | 276 | 432 | 12 |
| 4 | 206 | 365 | 21 |
| 5 | 136 | 305 | 26 |
| 6 | 95 | 235 | 35 |
| 7 | 82 | 195 | 39 |

## Checking the learning path

I tested the first training update in isolation for each lesson. The final run used separate copies of Car control from generation 12,411. Each update used 24 Level 1 practice starts and up to two instructor approaches per start. In the first run, Ceiling Musty had zero usable examples. After the timing fix, it provided 21 on the same 24 starts. The final run supplied 1,563 verified examples across 1,968 starts. All 82 lessons changed the copied weights and every resulting weight was finite. A weight change confirms that training ran. It cannot establish improvement on unseen plays. These checks supplied no practice credit and saved no policy.

## Results by lesson

Each level column shows passes out of nine. The two totals compare all 63 matched starts per skill. The last column shows a separate check on 18 new Level 1 starts per skill.

### Driving and recovery

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 62 | 63 | 18 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 7 | 61 | 61 | 18 |
| Powerslide | 9 | 9 | 8 | 8 | 9 | 7 | 7 | 5 | 57 | 17 |
| Recovery | 7 | 5 | 5 | 7 | 7 | 7 | 6 | 30 | 44 | 11 |
| Half flip | 9 | 9 | 9 | 9 | 9 | 8 | 4 | 31 | 57 | 18 |
| Dodge | 9 | 9 | 9 | 9 | 8 | 4 | 3 | 51 | 51 | 18 |
| Diagonal flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 62 | 63 | 18 |
| Double jump | 9 | 6 | 7 | 2 | 1 | 2 | 2 | 29 | 29 | 17 |
| Wave dash | 9 | 9 | 9 | 9 | 8 | 7 | 3 | 27 | 54 | 18 |
| Speed flip | 9 | 9 | 9 | 9 | 7 | 7 | 4 | 23 | 54 | 18 |
| Kickoff | 6 | 5 | 4 | 4 | 3 | 5 | 2 | 17 | 29 | 15 |

### Possession and boost

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Boost management | 9 | 9 | 9 | 8 | 8 | 8 | 7 | 50 | 58 | 18 |
| Small boost pads | 9 | 9 | 8 | 7 | 8 | 6 | 3 | 38 | 50 | 18 |
| Pacing | 9 | 9 | 8 | 8 | 6 | 1 | 1 | 34 | 42 | 18 |
| Ball control | 9 | 9 | 9 | 8 | 7 | 7 | 7 | 44 | 56 | 18 |
| Catching | 8 | 8 | 9 | 5 | 8 | 6 | 3 | 2 | 47 | 18 |
| Ground dribble | 9 | 9 | 9 | 9 | 5 | 2 | 3 | 30 | 46 | 18 |
| Bounce dribble | 5 | 7 | 4 | 5 | 3 | 2 | 0 | 0 | 26 | 10 |

### Shooting

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground shooting | 5 | 5 | 5 | 6 | 8 | 4 | 3 | 33 | 36 | 8 |
| Hit direction | 9 | 9 | 9 | 9 | 9 | 8 | 8 | 32 | 61 | 18 |
| Shot placement | 9 | 9 | 7 | 2 | 1 | 1 | 0 | 16 | 29 | 18 |
| Power shot | 5 | 5 | 1 | 0 | 0 | 0 | 0 | 11 | 11 | 15 |
| Flip shot | 8 | 7 | 5 | 2 | 2 | 1 | 0 | 24 | 25 | 17 |
| Hook shot | 9 | 9 | 6 | 6 | 5 | 0 | 1 | 30 | 36 | 18 |
| Chip and shoot | 1 | 3 | 2 | 0 | 0 | 0 | 0 | 1 | 6 | 6 |

### Defense and pressure

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trajectory reads | 9 | 9 | 8 | 6 | 5 | 1 | 1 | 1 | 39 | 18 |
| Reaction time | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 10 | 63 | 18 |
| Defense | 9 | 6 | 3 | 1 | 0 | 0 | 0 | 17 | 19 | 18 |
| Save | 9 | 9 | 5 | 7 | 3 | 2 | 0 | 19 | 35 | 18 |
| Low boost save | 9 | 6 | 5 | 4 | 3 | 2 | 3 | 14 | 32 | 17 |
| Corner clear | 9 | 9 | 9 | 5 | 2 | 0 | 0 | 22 | 34 | 18 |
| 50/50 challenges | 9 | 8 | 8 | 4 | 3 | 0 | 0 | 25 | 32 | 17 |
| Fake challenge | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 4 | 63 | 18 |
| Fake | 9 | 6 | 2 | 4 | 1 | 0 | 0 | 12 | 22 | 16 |
| Demolitions | 9 | 9 | 9 | 9 | 5 | 6 | 6 | 51 | 53 | 18 |
| Demo avoidance | 8 | 8 | 9 | 7 | 9 | 6 | 5 | 25 | 52 | 15 |
| Boost steal | 9 | 9 | 9 | 9 | 9 | 7 | 7 | 53 | 59 | 18 |

### Team play

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Positioning | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 34 | 63 | 18 |
| Pass play | 3 | 5 | 3 | 1 | 0 | 0 | 0 | 1 | 12 | 5 |
| Coordinated passing | 6 | 6 | 4 | 5 | 6 | 3 | 0 | 0 | 30 | 14 |
| Redirect | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 4 | 8 |

### Flight and walls

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Air control | 9 | 9 | 9 | 9 | 9 | 8 | 7 | 11 | 60 | 18 |
| Aerial | 1 | 4 | 5 | 4 | 5 | 2 | 0 | 14 | 21 | 14 |
| Fast aerial | 9 | 4 | 3 | 0 | 1 | 0 | 1 | 16 | 18 | 15 |
| Reverse aerial | 9 | 7 | 7 | 2 | 2 | 0 | 0 | 27 | 27 | 18 |
| Air roll shot | 7 | 5 | 3 | 3 | 0 | 0 | 0 | 18 | 18 | 10 |
| Wall play | 9 | 9 | 9 | 9 | 6 | 4 | 5 | 44 | 51 | 18 |
| Wall shot | 9 | 7 | 5 | 4 | 1 | 2 | 1 | 12 | 29 | 14 |
| Backboard reads | 4 | 3 | 2 | 1 | 0 | 0 | 1 | 0 | 11 | 4 |
| Backboard clear | 9 | 4 | 3 | 2 | 1 | 0 | 0 | 12 | 19 | 16 |
| Squishy save | 9 | 4 | 3 | 2 | 3 | 0 | 1 | 21 | 22 | 18 |
| Ground to air | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 7 |
| Air dribble | 4 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 8 | 6 |
| Air dribble bumps | 9 | 9 | 8 | 8 | 4 | 4 | 4 | 1 | 46 | 18 |
| Ceiling shot | 7 | 6 | 2 | 1 | 1 | 1 | 0 | 10 | 18 | 17 |
| Double touch | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 5 | 5 | 1 |
| Triple touch | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 3 | 5 |
| Quadruple touches | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 2 |

### Flicks and resets

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flick | 9 | 9 | 8 | 6 | 3 | 3 | 3 | 4 | 41 | 18 |
| 45° flicks | 9 | 9 | 9 | 8 | 9 | 9 | 7 | 6 | 60 | 18 |
| 90° flicks | 7 | 8 | 7 | 6 | 5 | 4 | 2 | 3 | 39 | 17 |
| Delayed flick | 9 | 9 | 5 | 5 | 4 | 2 | 1 | 4 | 35 | 15 |
| Flip reset | 6 | 4 | 3 | 0 | 0 | 0 | 0 | 7 | 13 | 14 |
| Chain reset | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 2 |
| Wall Mustys | 7 | 4 | 0 | 0 | 0 | 0 | 0 | 7 | 11 | 15 |
| Ceiling Mustys | 8 | 5 | 0 | 0 | 0 | 0 | 0 | 1 | 13 | 13 |

### Pinches and dishes

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wall pinch | 6 | 1 | 0 | 0 | 1 | 0 | 0 | 6 | 8 | 6 |
| Ceiling pinch | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 5 |
| Ground pinch | 6 | 5 | 1 | 0 | 0 | 0 | 0 | 8 | 12 | 11 |
| Kuxir pinches | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 6 | 6 |
| Doomsee dishes | 4 | 3 | 0 | 0 | 0 | 0 | 0 | 4 | 7 | 9 |

### Freestyle

| Skill | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Earlier / 63 | Revised / 63 | Fresh L1 / 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 63 | 63 | 18 |
| Pancake | 9 | 9 | 9 | 4 | 0 | 1 | 0 | 30 | 32 | 17 |
| Pogo | 9 | 8 | 8 | 7 | 1 | 1 | 0 | 32 | 34 | 18 |
| Turtle dribbles | 1 | 3 | 1 | 0 | 0 | 0 | 0 | 4 | 5 | 7 |
| Two wheel drift | 9 | 9 | 9 | 7 | 1 | 0 | 0 | 33 | 35 | 18 |
| Ceiling shuffles | 6 | 3 | 1 | 1 | 0 | 0 | 1 | 12 | 12 | 12 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 63 | 63 | 18 |
| Hel jump | 8 | 5 | 2 | 0 | 0 | 0 | 0 | 15 | 15 | 18 |
| Sonic flip | 9 | 9 | 9 | 9 | 8 | 2 | 2 | 48 | 48 | 18 |
| Lix jump | 6 | 2 | 1 | 0 | 0 | 0 | 0 | 6 | 9 | 15 |
| Ceiling Musty doubles | 6 | 3 | 0 | 0 | 0 | 0 | 0 | 9 | 9 | 10 |

## Extra Level 7 checks

For the 39 lessons with zero passes in the nine-start Level 7 sample, I tested another 36 starts per lesson, then repeated them with up to four extra one-control changes per unresolved start. On these 1,404 starts, passes rose from **9 to 32**. The number of lessons with a pass rose from 6 to 12. **27 lessons still had no passing example.**

On 480 additional starts, changing one control improved maneuver progress, or improved both precision and reward on a completed maneuver. On 393 other starts, replacing one input made the result measurably worse. The trainer can use the original input in those cases. Both types supply a target for only one control at one decision. They earn no pass credit. All 39 lessons produced a pass or a correction. The live trainer spends this additional compute only when fewer than one in six recent starts supplied a verified example from either Norm or the instructor.

| Lesson | Passes / 36 | Passes with edits / 36 | Better after change | Better with original input |
|---|---:|---:|---:|---:|
| Bounce dribble | 0 | 0 | 6 | 25 |
| Shot placement | 0 | 0 | 7 | 28 |
| Power shot | 0 | 0 | 22 | 9 |
| Flip shot | 1 | 5 | 9 | 12 |
| Chip and shoot | 0 | 0 | 7 | 23 |
| Defense | 0 | 0 | 29 | 7 |
| Save | 1 | 4 | 15 | 10 |
| Corner clear | 0 | 0 | 4 | 31 |
| 50/50 challenges | 0 | 4 | 17 | 12 |
| Fake | 0 | 1 | 29 | 4 |
| Pass play | 0 | 0 | 7 | 17 |
| Coordinated passing | 1 | 2 | 3 | 21 |
| Redirect | 0 | 0 | 35 | 1 |
| Aerial | 4 | 9 | 15 | 8 |
| Reverse aerial | 0 | 0 | 5 | 14 |
| Air roll shot | 0 | 0 | 12 | 8 |
| Backboard clear | 0 | 2 | 4 | 15 |
| Ground to air | 0 | 0 | 3 | 0 |
| Air dribble | 0 | 0 | 36 | 0 |
| Ceiling shot | 0 | 0 | 7 | 15 |
| Double touch | 0 | 0 | 17 | 4 |
| Triple touch | 0 | 0 | 27 | 1 |
| Quadruple touches | 0 | 0 | 25 | 1 |
| Flip reset | 0 | 1 | 3 | 2 |
| Chain reset | 0 | 0 | 1 | 3 |
| Wall Mustys | 0 | 1 | 4 | 16 |
| Ceiling Mustys | 0 | 0 | 0 | 8 |
| Wall pinch | 0 | 0 | 30 | 1 |
| Ceiling pinch | 0 | 0 | 10 | 5 |
| Ground pinch | 0 | 1 | 31 | 3 |
| Kuxir pinches | 0 | 0 | 6 | 23 |
| Doomsee dishes | 0 | 0 | 8 | 5 |
| Pancake | 1 | 1 | 24 | 8 |
| Pogo | 1 | 1 | 12 | 4 |
| Turtle dribbles | 0 | 0 | 10 | 14 |
| Two wheel drift | 0 | 0 | 0 | 10 |
| Hel jump | 0 | 0 | 0 | 5 |
| Lix jump | 0 | 0 | 0 | 1 |
| Ceiling Musty doubles | 0 | 0 | 0 | 19 |

## Repeat the checks

Run these commands from the practice directory in the neural environment. Use new output filenames. The audit uses a separate seed range and writes only measurements. It does not consume or modify training checkpoints. The earlier totals come from the previous instructor code. The current default includes Car control, so exclude its row when comparing to this historical sample. Compare only the 39 listed in the follow-up, or restrict the run with `--skills` followed by the relevant skill IDs.

```shell
python academy_audit.py --seed 20261222 --count 9 --candidates 3 --output instructor-check.jsonl
python academy_audit.py --seed 842117 --count 18 --levels 1 --candidates 3 --output instructor-fresh.jsonl
python academy_audit.py --seed 945713 --count 36 --levels 7 --output instructor-strict.jsonl
python academy_audit.py --seed 945713 --count 36 --levels 7 --refine --output instructor-edited.jsonl
```
