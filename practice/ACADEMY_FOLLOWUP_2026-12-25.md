# Academy follow-up, December 25

## What stopped Air Control

At generation 154,042, Level 7 had accumulated 743,133 practice successes against a quota of 6,000. All 100 recent development assessments were 297/300. Standard and varied starts passed 100/100 each. Pressure starts passed 97/100, one short of the required 98. The last three displayed exam scores were from Level 6 at generation 122,821.

A forecast could accept a low impact. On steeply banked starts the original roll direction and boost timing sometimes left the car unable to move across the ball in time. The updated controller checks height and the actual roll correction, explores both roll directions on inverted starts and adjusts timing and aim. The course, development starts, 98% group thresholds and two-unit precision requirement remained in place.

The live trainer preserved the checkpoint at generation 154,280. Generation 154,281 cleared Air Control with the following results.

| Check | Passes |
|---|---|
| Development | 300/300 |
| Three qualification exams | 600/600, 600/600, 599/600 |
| Earlier-level retests under final limits | All six at 300/300 |
| Random graduation batches | 600/600, 599/600, 600/600 |

## Corrections across the curriculum

A plateau in one group could be invisible when overall practice was strong. After the practice quota and a stall, mechanics lessons now use aggregate counts to target extra corrections on new starts in the weakest failing group. Only verified repairs to real misses get extra rehearsal. That memory holds at most eight plays, ages them out and clears when focus changes. Neither retries nor rehearsals give extra credit. The routine correction sample rotates so it reaches both Wave Dash start types.

## Earlier skills

Each previously completed mechanic was checked on 18 new Level 7 starts from audit seed 2026122514. During Air Control the latest network alone passed 402/756 and scored zero in 16 lessons. The original certificates passed 753/756. Explicit selection of the certified controls reproduced each lesson's score on those same starts. These small samples test skill access and cannot certify a standalone model's proficiency.

Academy selects a complete frozen controller when a completed lesson is explicitly requested. It checks the run, generation and qualification evidence. The index is rebuilt from certificates during startup. Two recently used controllers can stay in the process cache. This creates no new copies on disk. The active lesson continues to train independently. The dashboard reports a rotating nine-start Level 7 check of earlier skills every 64 generations during a lesson. These checks have no training or qualification credit. Generation 154,486 used the Half Flip certificate from generation 34,050 and passed 9/9.

This is specific to identified Academy tasks. It does not teach a live match policy to recognize which mechanic to use or establish competitive skill.

| Completed mechanic | Air Control network | Original certificate | Selected certificate |
|---|---:|---:|---:|
| Car control | 0 | 17 | 17 |
| Speed | 0 | 18 | 18 |
| Pathing | 0 | 18 | 18 |
| Powerslide | 0 | 18 | 18 |
| Recovery | 18 | 18 | 18 |
| Half flip | 16 | 16 | 16 |
| Dodge | 0 | 18 | 18 |
| Diagonal flip | 0 | 18 | 18 |
| Double jump | 0 | 18 | 18 |
| Wave dash | 0 | 18 | 18 |
| Speed flip | 18 | 18 | 18 |
| Kickoff | 18 | 18 | 18 |
| Boost management | 0 | 18 | 18 |
| Small boost pads | 0 | 18 | 18 |
| Pacing | 0 | 18 | 18 |
| Ball control | 2 | 18 | 18 |
| Catching | 0 | 18 | 18 |
| Ground dribble | 1 | 18 | 18 |
| Bounce dribble | 18 | 18 | 18 |
| Ground shooting | 16 | 18 | 18 |
| Hit direction | 18 | 18 | 18 |
| Shot placement | 2 | 18 | 18 |
| Power shot | 18 | 18 | 18 |
| Flip shot | 18 | 18 | 18 |
| Hook shot | 18 | 18 | 18 |
| Chip and shoot | 18 | 18 | 18 |
| Trajectory reads | 18 | 18 | 18 |
| Reaction time | 0 | 18 | 18 |
| Defense | 18 | 18 | 18 |
| Save | 18 | 18 | 18 |
| Low boost save | 18 | 18 | 18 |
| Corner clear | 18 | 18 | 18 |
| 50/50 challenges | 18 | 18 | 18 |
| Fake challenge | 18 | 18 | 18 |
| Fake | 18 | 18 | 18 |
| Demolitions | 5 | 18 | 18 |
| Demo avoidance | 0 | 18 | 18 |
| Boost steal | 0 | 18 | 18 |
| Positioning | 0 | 18 | 18 |
| Pass play | 18 | 18 | 18 |
| Coordinated passing | 18 | 18 | 18 |
| Redirect | 18 | 18 | 18 |

## Upcoming lessons

Separate fitted-controller probes used new starts away from the demonstrations. Aerial and Wall used 81 demonstrations from seed 622526 and 81 starts from seed 622527. Aerial improved from 74 to 80 passes after retargeting the launch and adjusting boost. Wall improved from 75 to 76. Fast Aerial, Reverse Aerial and Air Roll Shot each passed 108/108. Wall Shot passed 104/108. Wall skills still need monitoring.

The Ceiling Shot instructor now varies drop throttle and flip timing. It improved from 5/9 to 9/9 on the original Level 7 starts. A fitted learner passed 54/54 separate Level 7 starts. The regression suite also delays the flip so the ball goes over the bar and verifies that good horizontal aim cannot earn credit for a missed goal.

## Independent instructor checks

Driving completed all 252 reference runs, using four variants of nine starts at each level, seed `26122513 * 100 + level * 4 + variant` and native braking. Every other lesson used `academy_audit.probe` with seed 2026122513, nine starts per level, three candidates and no optional refinement. Air Control and Ceiling Shot were rerun after their instructor changes. The final count was 5,173/5,229. Each cell below counts passes out of nine. The last column shows a second sample of 27 Level 7 starts with refinement enabled, seed 2026122518, for selected lessons. A dash means the extra probe was omitted.

Every instructor produced at least six qualifying attempts at each level sampled. A demonstration is evidence that the skill can be taught. Norm must still pass his own exams. Across the 83 physics lessons, five blind control patterns on three fields each earned zero completions in 1,245 attempts.

| Instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 | Extra L7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 8 | 9 | - |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Recovery | 9 | 8 | 9 | 9 | 9 | 9 | 9 | - |
| Half flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Dodge | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Diagonal flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Double jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Wave dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Speed flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Kickoff | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Boost management | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Small boost pads | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Pacing | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ball control | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Catching | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ground dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Bounce dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ground shooting | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Hit direction | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Shot placement | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Power shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Flip shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Hook shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Chip and shoot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Trajectory reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Reaction time | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Defense | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Save | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Low boost save | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Corner clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| 50/50 challenges | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Fake challenge | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Fake | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Demolitions | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Demo avoidance | 8 | 9 | 9 | 8 | 9 | 9 | 9 | - |
| Boost steal | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Positioning | 9 | 9 | 9 | 9 | 9 | 9 | 8 | - |
| Pass play | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Coordinated passing | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Redirect | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Air control | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Aerial | 9 | 9 | 9 | 9 | 8 | 7 | 9 | 24 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Wall play | 9 | 9 | 9 | 9 | 8 | 7 | 8 | 23 |
| Wall shot | 9 | 8 | 8 | 9 | 9 | 9 | 9 | - |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Air dribble bumps | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ceiling shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 27 |
| Double touch | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Triple touch | 9 | 8 | 8 | 8 | 8 | 9 | 6 | 25 |
| Quadruple touches | 9 | 8 | 9 | 9 | 9 | 9 | 9 | - |
| Flick | 9 | 9 | 9 | 9 | 8 | 9 | 9 | - |
| 45° flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| 90° flicks | 9 | 9 | 9 | 9 | 8 | 9 | 9 | - |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 8 | - |
| Flip reset | 9 | 9 | 9 | 9 | 8 | 7 | 7 | 22 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 8 | 9 | - |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Wall pinch | 9 | 9 | 9 | 9 | 8 | 9 | 7 | 25 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 8 | 9 | - |
| Kuxir pinches | 8 | 9 | 9 | 8 | 7 | 7 | 8 | 24 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 8 | - |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 | - |
| Hel jump | 9 | 8 | 8 | 9 | 9 | 7 | 7 | 27 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 8 | - |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 7 | 8 | 23 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 8 | 7 | 9 | 27 |
