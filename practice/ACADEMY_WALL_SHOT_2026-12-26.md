# Wall Shot and curriculum review, December 26

## Live issue

Wall Play graduated at generation 161,890. Its three random graduation batches passed with 598, 597 and 597 out of 600.

Wall Shot then stalled at Level 1. At generation 162,032 the learner passed the physical takeoff and strike checks in 300/300 starts. In all 24 failures another car touched the shot. A separate simulation tracked the defenders. On audit seed 26122630 all eight Level 1 failures and all three Level 7 failures were saves by a defender from the far wing. The earlier planner checked only whether a ball could reach an empty net.

The planner now uses observed positions, velocities, headings and boost to simulate a possible challenge. If the defender can intercept a proposed shot, it varies takeoff timing, steering, pitch, vertical contact and boost timing. Grounded opponents are modeled as challengers. The prediction does not know the actual opponent policy or use future game data. Teammates and airborne defenders can still interfere in the real attempt. The normal full-field scorer still requires a direct goal without another touch.

The final refinement adds a diagonal dodge just before forecast contact when simpler adjustments leave a covered bounce. On identical independent starts with the frozen Level 1 certificate, predicting a challenge improved the pass count from 310/324 to 323/324. Both variants played in full fields. For the baseline, every candidate scoring in the empty arena was treated as having an open lane. Both were graded under final accuracy and quality limits. Audit seed 2026122675 supplied 108 starts per level.

| Wall Shot level | Empty-net planner | Challenge-aware planner |
|---|---:|---:|
| 1 | 98 | 107 |
| 2 | 105 | 108 |
| 7 | 107 | 108 |

The live trainer resumed at generation 162,408. Its next development score was 293/300, up from 277/300. Norm advanced to Level 2 at generation 162,416 after exam scores of 593, 592 and 571 out of 600 under the existing Level 1 requirements. The trainer loaded the diagonal dodge refinement at generation 162,466. Generation 162,467 passed the Level 2 development check 300/300, the three exams 598/600, 600/600 and 599/600, and the Level 1 retest 300/300. Norm advanced to Level 3.

## Upcoming lessons

The instructor could complete the backboard and wall save exercises, while the learner had difficulty reproducing the actions from different starting positions. After 400 optimizer steps on 54 Level 1 demonstrations per lesson, independent Level 1 checks on 36 starts each passed 18 Backboard Reads, 25 Backboard Clears and 19 Squishy Saves. These short probes measure initial transfer and cannot predict the eventual result of a full training run.

New controllers retain bounded sets of successful approaches and retarget timing and steering from the observed ball and car. They require at least 24 distinct qualified examples. Tests disable instructor access during assessment. The following separate samples use the strict final standard and do not give the live trainer credit.

| Lesson | Fitting sample | Independent checks |
|---|---|---|
| Backboard Reads | 53 accepted from 54 Level 7 starts, seed 2026122668 | 107/108 at Level 7, seeds 2026122669 and 2026122670 |
| Backboard Clear | 54 Level 1 starts, seed 26122661 | 162/162 across Levels 1, 4 and 7, seed 26122662 |
| Squishy Save | 54 Level 1 starts, seed 26122661 | 162/162 across Levels 1, 4 and 7, seed 26122662 |

## Full curriculum

All 83 physics lesson instructors ran nine starts at each of seven levels using audit seed 2026122650, three candidate attempts, no optional refinement. Changed instructors were rerun with the same seed. They passed 5,201/5,229 attempts and supplied passing examples at all 581 lesson and level combinations. Each number below is out of nine. These are instructor results. A live certificate requires independent exams and retention checks.

Driving completed 252/252 reference starts with native braking, four variants per level and nine starts per variant. The seed was `26122652 * 100 + level * 4 + variant`. An earlier reference could orbit close targets until timeout. Applying the existing turn clearance maneuver before the precision stage recovered four failed runs in a larger paired sample of 864 and left the completion times for the other 860 unchanged. Reference times can now be stricter on formerly timed-out starts.

Hel Jump now settles before takeoff and controls the speed entering the partial-wheel landing. The revised instructor passed 63/63 on the audit and 80/81 on a separate sample at Levels 2, 6 and 7, seed 2026122662.

Frozen certificates for all 48 physics lessons before Wall Shot passed 861/864 fresh Level 7 attempts on seed 2026122652. Dodge, Flip Shot and Positioning missed one each. Separately, five blind input patterns on three fields per physics lesson completed zero of 1,245 attempts. These checks can expose passive completions but cannot establish mastery of untrained skills.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 8 | 9 | 9 | 9 | 9 | 9 | 8 |
| Half flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Dodge | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Diagonal flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Aerial | 9 | 9 | 9 | 9 | 8 | 8 | 8 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall play | 9 | 9 | 9 | 9 | 9 | 6 | 9 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air dribble bumps | 8 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Double touch | 9 | 9 | 8 | 9 | 9 | 9 | 9 |
| Triple touch | 9 | 8 | 7 | 9 | 9 | 9 | 8 |
| Quadruple touches | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 45° flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| 90° flicks | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flip reset | 9 | 9 | 8 | 9 | 9 | 9 | 7 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 9 | 8 | 9 | 8 | 7 | 7 | 9 |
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
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
