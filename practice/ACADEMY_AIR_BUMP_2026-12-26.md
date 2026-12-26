# Air Dribble Bumps and Academy review, December 26

## Why the lesson changed

The old lesson let a single hit, a subsequent airborne bump and a goal count as an air dribble bump. The shared shot check also rejected a second touch. The old instructor produced exactly one recorded ball contact in each of 27 observed successful examples. At generation 171,347 the active lesson was already on Level 5 with 6,921 practice successes. That progress measured a different maneuver.

The new run begins at Level 1 of Air Dribble Bumps. When migrating an incomplete legacy run, Mechanics keeps the original files intact, carries forward the weights, optimizer, global generation and previous certifications, and saves the revised lesson in its own versioned directory. The transition is idempotent. Completed lessons and fresh runs keep their original layout.

## What counts

1. Take off from the ground. Cushion a rising feed above the car with the car at least 135 units high. Keep the ball at least 35 units above the car, moving upfield at 500 uu/s or faster, with relative speed no greater than 800 uu/s.
2. Keep the ball within reach. Separate by more than 185 units and make another controlled airborne contact after at least 0.32 seconds, 300 units of upfield travel and 3 boost. The first touch still has to meet the shared physical strike check.
3. Fly underneath the released ball, spend at least 3 more boost, and displace or demolish the keeper before the ball passes the keeper. The bump must occur in the same flight, above 55 units, within 1.5 seconds of the last touch.
4. The same challenge is simulated independently from the pre-impact ball and keeper states without the attacker. The keeper has to intercept and prevent a goal in that simulation. This checks one specific jumping keeper policy. It does not predict how every human keeper would respond.
5. The full field must register a goal within 1.6 seconds of the bump. Another player's touch, an extra attacker touch after the bump or a goal without the required sequence disqualifies the attempt.

These are breakaways against the last defender. Other opponents recover from behind on the flanks. Feed speeds, launch positions, heights, lane angles, offsets, boost and remaining distance vary. The instructor tests pitch adjustments and boost timing, then repeats the forecast with rebuilt cars because native collision order can turn a clean finish into another touch. The learner fits a bounded set of control profiles from distinct, verified demonstrations and uses the visible field for its own forecasts. That is a hybrid controller. These results concern the Academy exercise and do not measure competitive match performance.

## Verification

- A fresh controller fitted on 36 Level 1 demonstrations from seed 2026122821 passed 647/648 full-field starts with instructor access disabled. Each of Levels 1, 4 and 7 used 108 starts on each of seeds 2026122822 and 2026122823, all graded at the final standard. The one miss failed the keeper approach.
- The running trainer resumed from generation 171,347. By 171,373 it passed 300/300 development starts and had 600 successful practice attempts on the new lesson. The Level 1 exams scored 600, 600 and 599 out of 600, advancing Norm to Level 2. One actual learner recording marked touches at frames 8 and 19, release at 20, keeper bump at 30 and goal at 2.25 seconds. The study dashboard opens this lesson from the side and provides event buttons.
- Doomsee Dishes scored goals outside the allowed angle. Refining pitch around a promising scoring attempt took Level 7 from 5/9 to 9/9 on the audit seed. Another 72 independent starts passed. Triple and Quadruple Touch diagnostics now identify which pursuit uses boost.
- The 54 earlier physics certificates passed 968/972 independent Level 7 starts at seed 2026122826. Diagonal Flip, Positioning, Pass Play and Ground to Air missed once each. Driving passed 252/252 reference starts with native braking and seeds `26122826 * 100 + level * 4 + variant`.
- The blind control regression ran five patterns on three fields for all 83 physics lessons and found no completions. Graduation still requires individual exams and retests.

## All instructors

Each cell counts successful demonstrations out of nine generated starts. The audit used seed 2026122807, up to three candidates and no optional refinement. Changed instructors were rerun on the same seed. The result was 5,201/5,229 across 581 lesson and level combinations. These counts measure instructor coverage only.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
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
| Aerial | 9 | 9 | 9 | 8 | 7 | 8 | 9 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall play | 9 | 9 | 9 | 9 | 9 | 7 | 8 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble bumps | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double touch | 9 | 9 | 9 | 9 | 8 | 8 | 9 |
| Triple touch | 9 | 9 | 9 | 7 | 9 | 9 | 8 |
| Quadruple touches | 9 | 8 | 9 | 9 | 9 | 9 | 9 |
| Flick | 9 | 9 | 9 | 9 | 9 | 9 | 7 |
| 45 degrees flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 90 degrees flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Delayed flick | 8 | 9 | 9 | 9 | 9 | 9 | 8 |
| Flip reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 7 |
| Kuxir pinches | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Sonic flip | 9 | 8 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 8 | 8 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 8 | 8 |
