# Power pinches and Academy review, 27 December 2026

## What looked slow

When checked at generation 227,857, Kuxir pinches had just reached the Level 7 practice target. A 297/300 readiness result coexisted with weak shots because the drill accepted a wall squeeze and a goal at any remaining speed. Its forward component had to be at least 1,700 uu/s (61.2 km/h). The earlier planner preferred goals within 4.8 seconds and could accept slower goals. It never tried a dodge for this skill. The dashboard also played at half speed and the speed gauge tracked the car.

With the frozen generation 227,858, all 108 comparison starts passed under the old rules. No approach used a dodge. Median horizontal speeds were 85.8 km/h leaving the wall and 50.0 km/h at the last observation before the goal. Including vertical speed gave 95.0 and 52.3 km/h. Median time from start to goal was 4.3 seconds.

## Revised exercise

- Train a dodge-assisted power pinch. Vary the pose, side, arrival time, height, speed and ball motion. Start deeper in the defensive half so the shot can leave the wall at a shallow angle and still reach the far net. The exercise begins airborne, with the first jump already used. It isolates lining up, squeezing and finishing. It does not teach the preceding ground setup.
- Require the actual airborne dodge no more than 0.20 seconds before contact, the native wall contact geometry, an active turn, at least 120 km/h horizontal launch speed, and at least 100 km/h horizontal speed when the simulator awards the goal. Additional touches, reversals and corner deflections still invalidate the shot. Vertical speed cannot make up a deficit. These speed floors are Academy coaching choices. The conversion uses the [RLBot unit scale](https://wiki.rlbot.org/v4/botmaking/useful-game-values/). The [Kuxir pinch guide](https://www.gamepressunited.com/rocket-league-blog/kuxir-pinch-tutorial/) describes several approaches, including the dodge-assisted technique taught here. The 98% final group gates and two-degree precision limit remain in place.
- Store the verified dodge lead and direction alongside the banked approach controls. Reuse them on new angles, vary the launch and counterturn, and refine the strike in an independent physics preview. The full simulation with the other cars scores the attempt. The instructor and learner have separate sources of controls. The learned controller can override the raw network during the drill. These results measure the complete drill controller.
- Resume at generation 227,858 with all 71 certificates, the network, optimizer and steering profiles. Archive the 6,030 previous Level 7 successes in the report. Re-earn the active level under the new criteria and retest earlier levels at the final standard. Completed courses stay intact.
- Show measured horizontal speed during a Kuxir replay, after the hit and at a confirmed goal. Other pinches use full ball speed. Default playback is 1x with optional slow motion. Older clips without recorded velocities do not get fabricated speeds.

## Checks

The revised frozen controller passed 108/108 on domain 2027010302. All 108 used a dodge. Median horizontal launch speed was 133.1 km/h and median measured speed at the actual goal was 106.39 km/h. Median duration was 3.12 seconds. The domain and checkpoint were held constant, but the positions, speed and grading changed. This compares exercise behavior and does not isolate network learning. The original speed at the net used the final pre-goal observation.

A separate 300-start development assessment was 300/300. The live trainer repeated 300/300 after restoring the checkpoint. At generation 227,871 the new Level 7 practice counter had reached 311/6,000 after 312 starts. A recorded shot with 132.85 km/h at launch and 104.97 km/h at goal passed. Another reached 124.02 km/h and scored at 99.02 km/h, correctly missing the new standard.

Three additional controllers each fitted 53 or 54 verified profiles from 54 new teacher starts (domains 2027010314 through 2027010316). With instructor proposals disabled, they passed 315/315 fresh starts across seven levels in domain 2027010318, all graded at the Level 7 precision standard.

Six simulated approaches were replayed with only the dodge removed. All six failed. Other regression checks independently raised each speed requirement above the possible maximum for the same shot and verified that neither requirement could be skipped.

## Other courses

- Pancake improved from 416/441 to 441/441 with a controller fitted from 72 Level 7 teaching starts. Fresh tests passed 216/216 at final precision across Levels 1, 4 and 7. Short entries start earlier on the same flight. Braking after the pin releases the suspension. Removing the brake in four targeted cases kept the reset but lost the required airborne exit.
- Turtle improved from 136/162 to 162/162 with the same 68 verified profiles. The preview distinguishes a continuous roof scrape from a separate hit and verifies boost consumption. The controller combines the approach and release from learned profiles. A separate assessment passed 162/162. The more extensive preview took about 57 seconds versus 30 for 162 trials on one CPU thread.
- Fresh transfer screens for Stall and Ceiling Shuffle passed 161/162 and 162/162. Lix jumps and Ceiling Musty doubles passed 162/162 and 161/162. These were targeted screens, not full qualifications.
- The previously certified Level 7 controllers passed 1,257/1,260 fresh starts across 70 mechanics in domain 2027010305. Car control, Wave dash and Aerial each missed once. The driving reference finished 252/252 over four variants and seven levels. Blind inputs failed all 1,245 trials across the 83 mechanics.

## Instructor screen

Each cell reports passes out of nine independent starts at the indicated level, three per group, using the three-candidate setting without extra refinement in domain 2027010301. Kuxir, Pancake and Turtle were reprobed after repairs. The instructors passed 5,223/5,229. This small sample checks that instructors can demonstrate the exercises. It cannot guarantee graduation or competitive play.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 9 | 8 | 9 | 9 | 9 | 8 | 9 |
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
| Positioning | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Backboard reads | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Backboard clear | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Squishy save | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground to air | 9 | 9 | 9 | 9 | 9 | 8 | 9 |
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
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
