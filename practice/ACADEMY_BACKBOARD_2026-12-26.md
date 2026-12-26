# Backboard Reads and curriculum review, December 26

## Live training

Wall Shot graduated at generation 163,247 with three random exams at 600/600. Backboard Reads then spent more than 2,000 generations at Level 7 without improving its best result. By generation 167,190 the exam total was 591/600, including 194/200 pressure attempts against a minimum of 196. Extra practice successes could not make up for that missing requirement.

Wide feeds exposed a timing problem. Flying straight after lining up at the wall left the car short of lateral speed on the return. On difficult feeds the planner can now turn immediately, delay boost until facing across the field, align before the bounce and cut across the rebound. The forecast also checks the actual turn, uses the controller's float32 axis representation, includes spin and checks the full ball at the goal opening. A sampled center-point check previously accepted some shots that glanced off the bar. The full-field grader still decides the result independently. The dashboard now reports a clean bounce separately from a late or incomplete turn.

With the same frozen generation 164,934 and no instructor during evaluation, eight previously failed starts went from 0/8 to 8/8. A separate comparison selected the 108 pressure starts from each set of 324 Level 7 audit cases, covering 1v1 through 3v3. The remaining miss had no qualifying route.

| Independent seed | Original | Revised |
|---|---:|---:|
| 2026122711 | 103/108 | 108/108 |
| 2026122712 | 103/108 | 107/108 |
| 2026122713 | 106/108 | 108/108 |
| Total | 312/324 | 323/324 |

The live trainer saved and resumed at 167,237 with 79,935 practice successes. Generation 167,238 passed development at 299/300, three qualification exams at 598/600 each, six earlier levels at 300/300 each and random graduation at 598, 599 and 597 out of 600. The group threshold stayed at 98% and the finish tolerance stayed at two degrees. Backboard Clear then scored 300/300 on the first development check after practice.

## Additional findings

- Backboard Clear and Squishy Save could lose the sole verified example of an uncommon jump, boost or midair correction when the bank filled. The replacement policy now preserves rare timings when duplicates are available. In a 27-slot turnover test, the same five difficult fields went from one pass to five. Production storage stays at 256 entries per skill.
- Ground to Air can now try takeoff two control frames earlier or later after the neighboring timings fail. After fitting on Level 7 demonstrations, this reduced one Level 1 miss from 8.55 to 0.75 units. Coasting from the first touch failed all 18 sampled Ground to Air and Air Dribble starts.
- The Kuxir instructor could repeat a single turn duration. It now tries alternate durations, boost timings and contact angles if the usual attempts fail. This costs extra simulation time on hard examples. The same instructor sample went from 55/63 to 62/63, and to 63/63 with optional refinement.
- Flip Reset previews now check that the car settled before impact, the ball was actually touched and the car exited under control within the allowed time. Once the nominal approach fails, the instructor can vary counter-roll and airborne throttle. The grader continues to require a real reset. The two audit sets improved from 82/90 to 90/90.
- Ceiling Musty Double retries now vary when the short pursuit starts. Holding boost longer from the same point could carry the car past the return. Delaying by one decision recovered all eight misses on the two audit sets. A third sample on seed 2026122722 passed 26/27 on Levels 1, 4 and 7.
- Triple Touch retains the two normal pursuit angles and can use a shallower final retry on slower approaches. The first sample held at 59/63 and the second rose from 24/27 to 26/27. Both Triple Touch and Flip Reset scored 27/27 in an additional check on seed 2026122722.

## Curriculum coverage

The 49 frozen physics certificates through Wall Shot passed 878/882 fresh Level 7 starts at seed 2026122681, without instructor help. Car Control, Speed Flip, Power Shot and Demo Avoidance each missed once. Driving's reference controller completed 252/252 starts across seven levels and four variants with seeds `26122681 * 100 + level * 4 + variant`. Blind idle, held boost, constant turn, alternating turn and brief acceleration followed by coasting completed 0/1,245 trials across 83 physics lessons.

Each table cell counts passing instructor demonstrations out of nine generated starts at the stated level. The audit used seed 2026122680, up to three proposals and no optional refinement. Changed instructors were rerun on the same fields. The total was 5,206/5,229, with passing examples in every one of 581 lesson and level combinations. For the 14 lessons that had misses in the first pass, a second sample at Levels 1, 4 and 7 returned 374/378 on seed 2026122717. These tests measure demonstration quality. Only the trainer's separate exams certify what the learner can do.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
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
| Save | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Aerial | 9 | 9 | 8 | 9 | 8 | 8 | 9 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall play | 9 | 8 | 8 | 8 | 7 | 8 | 9 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble bumps | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double touch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Triple touch | 7 | 9 | 8 | 8 | 9 | 9 | 9 |
| Quadruple touches | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 45 degrees flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 90 degrees flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Flip reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 9 | 8 | 9 | 9 | 9 | 9 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 7 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
