# Academy review, 26 December 2026

## Double Touch stall

At generation 175,279 the development run passed 259 of 300. Only three starts missed the setup, while the finish succeeded on 260. A high count of successful practice repetitions was hiding an unreliable independent finish. The trainer still showed Level 1 with 59,791 practice successes at the checkpoint before the update.

There were two distinct problems.

- Small errors in approach spin and boost timing changed the shooting angle after the board. Norm now learns the closing gap, acceleration duration, and one or two pitch corrections from verified practice examples. A damped yaw calculation cancels residual spin before contact. An isolated RocketSim forecast checks the number of separated touches, the reversal, and the shot. The full attempt is still executed and scored separately.
- RocketSim briefly reported ground contact with four wheels on the ball in midair. The reproduced finish was 264 units from the end wall at a height of 890. Only a new hit after separation and a board return can use this exception. It requires four-wheel contact, a restored flip, a close ball, continuous flight, space from arena surfaces and no world contact. A grounded wall landing still fails. Execution Quality now identifies invalid contacts and distinguishes pursuit, minimum speed, and time to goal.

The new controls apply to Academy tasks selected by objective flags. The tests measure controlled drill execution. They do not establish how often a free-playing agent will choose these moves in matches.

## Transfer checks

For the three touch counts, fit 45 Level 1 demonstrations per task from audit seed 2026122905. Disable the instructor during assessment and use the Level 7 criteria at every difficulty. Use audit seed 2026122904 for each row below. Double Touch uses the saved generation 173,382 shared policy for both runs. The longer chains start with zeroed shared-network weights to isolate the fitted controller.

| Controller | L1 | L4 | L7 |
|---|---:|---:|---:|
| Double Touch before fitting | 25/108 | 16/108 | 14/108 |
| Double Touch after fitting | 108/108 | 108/108 | 108/108 |
| Triple Touch after fitting | 54/54 | 54/54 | 54/54 |
| Quadruple Touch after fitting | 54/54 | 54/54 | 54/54 |

The two longer chains each had one initial miss in this comparison. These rows include the subsequent tuning of the release window. Separate regression cases exercise both teams, removal of the steering or pursuit input, narrow arrival windows and the rare four-wheel contact.

The next four flick lessons learn catch depth, launch timing and dodge inputs from successful practice. Single Flip Reset learns wheel alignment and exit control. Frozen assessments produced the following results.

- With 45 Level 1 demonstrations per flick type, the four flick controllers passed 143/144 fresh Level 1 and 137/144 fresh Level 7 attempts at final precision. The 90-degree flick accounted for four of the seven harder misses. With 36 Level 7 demonstrations per type, a separate sample passed 214/216 across three levels.
- Single Flip Reset passed 106/108, with 36/36 at Level 1 and 35/36 each at Levels 4 and 7. Two real exits failed after contact. The scorer still requires a native reset and a controlled exit.
- A minimum of 24 distinct verified examples is required to use a new fitted controller. The parameters are stored in bounded checkpoint buffers. Older checkpoints load with empty buffers for the new skills. No assessment trajectories or seed lookups are needed for planning.

## Live validation

The trainer saved generation 175,870 and restarted with the previous 57 qualifications. Twelve workers and CUDA assessment were active. Level 1 passed 300/300 in development and 1,796/1,800 on the three mastery sets. Level 2 passed 1,798/1,800, Level 3 passed 1,800/1,800 and Level 4 passed 1,798/1,800. The entry and Lix Jump changes were loaded from a second checkpoint at generation 176,183 in Level 5. No thresholds or prior qualifications were reset.

I also loaded the actual Level 2 checkpoint from generation 175,921, disabled the instructor and assessed 180 fresh Level 7 starts on seed 2026122993. All 60 standard, 60 varied and 60 pressure attempts met the final criteria. The 95th percentile angular error was 0.54 degrees.

## Curriculum coverage

- The driving reference passed 252/252 over seven levels, four variants and nine cases each.
- The 56 saved physics qualifications passed 1,007/1,008 fresh Level 7 starts, with one Dodge miss. A separate 27-start check of each of Wall Play, Aerial and Dodge on the instructor audit scenarios at Levels 5-7 produced 27, 26 and 27 passes respectively.
- Blind inputs failed all 1,245 attempts from five control patterns on three field sizes across all 83 physics tasks. The Lix Jump entry changed later and has a separate passive and missing-dodge check. These negative controls catch passive success, but cannot rule out every unintended strategy.
- The wall and aerial instructors now consider the crossing time when steering corrections fail. The original 114/126 became 124/126. A second instructor sample for the three chains, wall, aerial, four flicks and single reset passed 269/270 on seed 26122938 at Levels 1, 4 and 7. The remaining miss was Wall Play.
- Four Lix Jump starts had the car too far past the ramp transition for the assumed suspension state. Both the instructor and the learner missed the native wall reset. Height now varies continuously between 286 and 293 units at maximum difficulty. The previous integer range was 285 to 295. The speed ranges and the native reset, height and exit rules are unchanged. A new test removes the dodge and requires failure on all four cases. Across 36 starts from Levels 4-7 on the original domain and 54 further Level 7 starts, the instructor passed 90/90 and a frozen learner passed 89/90 at final precision.

## Per-level instructor checks

Each cell shows full passes out of nine at that level's requirements. The audit uses three proposals without learner correction, with a separate domain from practice and exams. Run `academy_audit.probe(key, level, 2026122901, 9, 3, False)` for each physics lesson and level. Affected lessons were rerun after the fixes. The result was **5,209/5,229** across 83 physics lessons and all seven levels. The 20 remaining misses are included in the table. The sample checks the instructor and scenario setup. Norm still has to earn the individual qualifications on larger independent tests.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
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
| Small boost pads | 9 | 9 | 8 | 9 | 9 | 9 | 9 |
| Pacing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ball control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Catching | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Demo avoidance | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Boost steal | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Positioning | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pass play | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Coordinated passing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Redirect | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Aerial | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
| Fast aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Reverse aerial | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Air roll shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall play | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Wall shot | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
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
| 90-degree flicks | 9 | 9 | 8 | 9 | 9 | 9 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Flip reset | 9 | 9 | 9 | 9 | 8 | 8 | 9 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 8 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 8 | 8 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 7 | 9 | 9 | 9 | 9 | 9 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
