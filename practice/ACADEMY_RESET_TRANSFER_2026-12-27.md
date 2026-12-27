# Flip resets and Academy transfer checks, 27 December 2026

## Why the reset kept repeating

At generation 221,559 Norm had completed 64 courses and recorded 70,343 successful Level 7 starts against a minimum of 6,000. His development score was 294/300. All 300 attempts regained the flip. Five lost control on exit and one missed the wheel angle. The requirements apply independently to every group, so a 98% aggregate can still fall short.

The active drill controller learns from verified approaches and uses simulated contact to select controls. The old preview assigned the same score to many different exits. Even when it predicted that every option ended in a spin, the planner could keep the first proposal without refining it. The controller now distinguishes failed exits and ranks the remaining spin margin. It can adjust air throttle after 0.4 seconds, independently of the initial approach. Old checkpoints default to coasting at that point. A small dead zone also stops the controller reversing a nearly arrested roll. In five paired regressions, removing just the late pedal adjustment still regained the dodge every time, but all five lost the required control.

After this change the live trainer reached the earlier-level retests. It scored 285/300 on Foundation, including 90/100 on standard starts. Some short approaches gave fewer than four control decisions to turn over and arrest the roll. With only four decisions, a measured full roll reached 5.5 rad/s against the required pre-contact limit of 3.9. Holding the roll longer or relaxing the scoring would have hidden the problem.

The Academy now starts those short entries earlier in the same flight. Both bodies rewind just enough whole decisions for six projected decisions to wheel height. The rewind accounts for gravity and ball drag. In five regression cases, coasting to the original instant reproduced both positions and velocities within 0.002 game units or units per second. Coasting alone failed all five. Longer entries and non-Academy play are unchanged. The reset must still be real, with the flip retained, a controlled exit within 0.14 seconds of both wheel acquisition and ball contact, and at most two degrees of error at the final standard.

## Verification

| Check | Result |
|---|---:|
| Same frozen generation 221,640 on 300 development and 297 comparison starts | 582/597 before, 596/597 after |
| Further Level 7 diagnostic set | 360/360 |
| Separate Level 7 set after controller changes | 448/450 |
| New controller fitted from 72 teaching starts at Level 7 | 293/297 |
| New controller on short entries after rewind, Levels 1 and 2 | 251/252 comparison, 360/360 separate |
| Live Level 7 development, generation 221,871 | 299/300 |
| Live mastery | 1,786/1,800 |
| Live retention across six levels | 1,788/1,800 |
| Live randomized graduation | 1,787/1,800 |

The final reload resumed the checkpoint at generation 221,871. Norm passed Foundation at 299/300 and earned the 65th qualification with all previous qualifications intact. At generation 221,883 he was practicing Chain reset with a live score of 300/300 on Level 1 development and 264 practice successes. He subsequently passed the Level 1 exams at 1,800/1,800. At generation 221,898 all 12 workers and CUDA assessment were active on Level 2.

The Level 7 comparison, diagnostic, separate, teaching and new-controller tests used domains 2027010202 through 2027010206 respectively. A small fresh bank missed the standard group requirement at 96/99 despite its high aggregate score. Short-entry checks used 2027010205 for teaching, 2027010209 for diagnosis and 2027010211 for fresh assessment. The 125/126 Foundation comparison had one missed contact. The passing rate in its weakest group was 41/42, below the live gate. Live qualification uses its own larger tests.

## Upcoming mechanics

These tests isolate transfer from fresh demonstrations to other simulated starts. The controllers can supply inputs in place of the raw network during the drill. Their scores measure the combined Academy behavior and do not establish unscripted match ability or count as live qualifications.

- Chain resets passed 540/540 across three fresh Level 7 sets after 72 teaching starts. In a separate group of 27, removing the jump left a single reset and prevented every second reset. No change was needed.
- Ceiling Mustys improved from 210/216 to 216/216 and passed another 108/108. Wall Mustys improved from 107/108 to 108/108 on a separate set. The preview checks the change in ball speed and adapts the backflip yaw, hold and burn to the strike.
- Pogo recovery passed 324/324 with three new banks. Pad pickups no longer erase measured boost use in the preview. The controller learns the pitch, bank and direction of the rebound and times boost from that rebound.
- Two-wheel drift improved from 83/108 to 108/108 on the same weights. Independent checks passed 216/216 at Level 7 and 81/81 at Levels 1, 4 and 6. The controller transfers the transition from the bank to countersteering.
- Horse dash and Sonic flip passed 108/108 each. Hel jump passed 216/216 across four levels. Removing the final dodge defeats all three in the regression tests. The profiles transfer jump sequences, steering response and launch speed to new starts.
- Doomsee finishes produced 216 real goals from two sets of 108 and met the angle requirement on 215. The first set had a 2.34-degree miss. The second passed 108/108. Removing either the wall jump or the dodge prevented the required finish.

## Curriculum screen

Driving used a separate reference on all seven levels and four variants, 252/252. For the 63 other previously completed skills, the saved Level 7 controllers passed 1,131/1,134 fresh starts in domain 2027010200. Pathing, Power shots and Delayed flicks missed one each. Blind controls failed all 1,245 checks across the 83 mechanics.

Each cell below is the number of successful instructor demonstrations out of nine starts, three per group. The screen used domain 2027010201, the three-candidate instructor setting, no extra refinement, and each level's own standard. The total was 5,222/5,229. This samples instructor coverage. A single miss warrants tracking and the sample is too small to certify any skill.

On fresh starts from domain 2027010212, the seven instructor and level combinations with misses passed 246/252. Recovery and Pogo each missed twice at Level 7. Demo avoidance missed once each at Levels 1 and 6. The other three combinations passed 36/36 apiece. Enabling instructor refinement on the original seven misses did not convert them to passes. The controller can still outperform the instructor by transferring several verified demonstrations.

The three saved controllers with misses also ran 108 additional Level 7 starts each in domain 2027010212. Pathing passed 108, Power shots passed 107 with one precision miss, and Delayed flicks passed 106 with two incomplete attempts. These small screens are diagnostic and do not supersede the live exams. No score, certificate or saved weight was manually changed.

| Physics instructor | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car control | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Speed | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pathing | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Powerslide | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Recovery | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Flip shot | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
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
| Demo avoidance | 8 | 9 | 8 | 9 | 9 | 8 | 9 |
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
| 90-degree flicks | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Delayed flick | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Flip reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Chain reset | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Mustys | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Wall pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ground pinch | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Kuxir pinches | 8 | 9 | 9 | 9 | 9 | 9 | 9 |
| Doomsee dishes | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Stall | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pancake | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Pogo | 9 | 9 | 9 | 9 | 9 | 9 | 8 |
| Turtle dribbles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Two wheel drift | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling shuffles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Horse dash | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Hel jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Sonic flip | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Lix jump | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| Ceiling Musty doubles | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
