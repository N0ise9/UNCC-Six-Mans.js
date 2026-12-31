# Earlier league checkpoints

[Practice home](../README.md)

This reference covers the predecessors of the large network. To resume an existing large network, use the launcher without changing any markers. To bootstrap a new installation, work forward from the [original league](#what-norm-learns-in-full-matches) through [replay learning](#learning-from-the-replay-library), then [architecture search](#comparing-neural-networks). The data paths below are relative to the competitive training folder unless otherwise marked.

## Comparing neural networks

With a saved replay learner, pause training and wait for the save to finish. Put an empty `league/design.enabled` file under the competitive data folder and resume from **Autonomous League**. The desktop launcher and dashboard use the same exclusive trainer slot. The previous league and its unfinished exam remain saved. **Show saved league report** displays that older run.

The comparison starts six fresh networks. Baseline uses the previous two-layer layout. Residual uses wider layers and skip connections. Attention reads the ball, teammates and opponents as separate objects. Motion adds changes across six previous 15 Hz observations. GRU learns a recurrent summary of that window. Joint controls uses the motion window and conditions all five analog axes on jump, boost and slide together. Every model can refine its controls at 30 Hz. A separate value head learns from simulation.

* The reader starts at the saved replay cursor, wraps to the beginning and covers the skipped prefix before starting the next pass. Each active network sees the same games, frame order and history perturbations. Only the compatible parts of the previous learner's predictions that agree with measured labels influence the initial training. This influence fades over 20 million examples.
* About one game in ten is reserved by replay fingerprint. No gradients or simulated starts come from these games. Compare average absolute control error and button F1 over the most recent 32 held-out games. Lower error and higher F1 are better. Strong pitch shows how often predicted and estimated stick positions exceed 90% magnitude.
* Replays omit some inputs. Flight dynamics, measured flip impulses and a separately validated ensemble of three inverse models estimate a subset of them. Uncertain axes receive no imitation loss. Estimator accuracy comes from known RocketSim commands and may differ in recorded matches. The actor sees past and present observations only.
* Approximately every 24 training games, all active designs run separate GPU self-play from the same set of up to 64 positions for up to four seconds. Both teams supply experience. Resets require all cars to be grounded, separated and have known fuel. Pad timers and wheel state are approximate. The recorded actions stop at handover. PPO uses the simulated consequences and can stop a second optimization pass early if the policy changes too far. With **Brain** open, each new clip follows one seat until the end of the play, a demolition or the four-second cutoff. Clips rotate among designs while practice is active.

| Round | Additional training games per active design | Full games per design | Designs kept |
| --- | ---: | ---: | ---: |
| 1 | 384 | 12 | 3 of 6 |
| 2 | 768 | 24 | 2 of 3 |
| 3 | 1,536 | 36 | 1 of 2 |

Each round uses new mirrored starts in 1v1, 2v2 and 3v3 against the same frozen champion. The trainer checks the exported controller against the GPU, calibrates kickoffs and runs driving diagnostics. Match points decide the ranking. Ties use the weakest mode, goal difference, saves, recoveries, approaches and then parameter count. Only the leader enters the independent league exam. The exam has 72 full games with up to 72 additional games for confirmation and includes Nexto as an external comparison. A leader can lose this exam. LAN keeps the last approved champion until a promotion.

The leader continues studying the library with another exam every 2,048 training replays. After eight exams all six designs resume from their individual checkpoints. They receive matching new examples in a round but may have different lifetime totals. The displayed saved champion and driver records describe actual deployments and evaluations. A higher replay score alone cannot establish stronger play.

**Concurrent training and testing.** Full league games use frozen drivers on CPU workers. During the first seven exams the GPU can study up to the next 2,048 training replays while the previous candidate plays. The dashboard shows both counts. Any promotion publishes exactly the tested weights. Checkpoints save the newer learner separately within the same file, including its progress toward the next exam. Practice waits if it reaches that boundary early, during elimination matches and during the eighth exam before all designs return. After a minute, the dashboard also shows the rolling rate of completed training replays. It includes time spent testing and excludes held-out games and skips from the count.

CUDA graphs replay the repeated work for target reconstruction, previous-input augmentation, full optimizer batches and both halves of simulator steps. The first visit to a mode can take longer while the GPU prepares its graphs. Only real seats generate policy draws and training examples. Short final optimizer batches retain their exact sizes. A machine without enough memory for capture can continue with ordinary CUDA operations. Archive reads, decoding and independent RocketSim matches still use CPU workers.

The trainer saves weights, optimizer states, replay fingerprints, cursor, random states and finished assessment results to `league/design-search.pt`. Unfinished matches restart on the same draw. Confirmed drivers are archived in `league/champions` and published separately to `league/design-champion.npz`. The original `league/champion.pt`, `league/champion.npz`, `league/training.pt` and `league/replay-training.pt` stay intact. To return to the previous learner, pause, wait for the save, remove only `league/design.enabled`, then resume. The comparison is tied to the original replay checkpoint and refuses to mix runs if that file has changed.

## Learning from the replay library

For an existing league, pause at a saved checkpoint, create an empty `league/replay.enabled` file under the competitive data folder and start the league. The first run reads the existing learner and saves a separate `league/replay-training.pt`. This file becomes the resume point for the same dashboard and desktop controls. The original `league/training.pt` stays frozen. Only the normal independent promotion test can replace the champion that LAN uses.

The reader builds locally with Cargo when needed. It streams files from Replay Training and the directories in its Sources.txt. Keep those drives connected. Norm saves anonymous rank labels, replay fingerprints, progress, optimizer state and weights locally. It does not extract the collection or upload recordings. If the library changes, the scan starts again and skips previously processed games in the current pass. A complete pass starts another epoch.

For a separate neural replay library, put an optional `league/Sources.txt` under the competitive data folder. List one absolute directory per line. Lines beginning with `#` are ignored. While this file exists the trainer uses only those directories. The Discord bot keeps its own settings. An empty library on resume stops the trainer with the previous cursor intact.

The CPU handles archive I/O, replay decoding, checkpoint writes and independent RocketSim matches. Three reusable readers can feed the trainer while it processes earlier recordings. During replay study the number of concurrent evaluation games is limited to half the logical processors, subject to the usual memory and LAN limits. The game count and scoring stay the same. CUDA graphs reuse the work to build observations and supervision targets and to run gradient updates. Each short final batch keeps its original sample count. The GPU rejects nonfinite gradients before Adam can update the parameters.

After 15 seconds of progress the dashboard shows files and player examples per second over up to the last two minutes of elapsed time. The estimate covers the current pass over the library at that rate. Simulated practice, other programs and long overtime matches can change the pace.

The trainer uses each available seat at each usable timestamp in standard 1v1, 2v2 and 3v3 play. Replays are network recordings. Individual cars may repeat between updates. Nonplay, incomplete rosters and demolition gaps are excluded. Missing controls are masked. Pitch, yaw and roll are estimated only during clean airborne intervals. A training-only layer predicts motion over 0.25, 1 and 3 seconds, nearby players at one second, likely near-term touches and ball travel following contact. Future frames never enter the driving observations. Pro examples receive weight 1, confirmed all-SSL games 0.95 and other or uncertain examples 0.65.

### Reading the play

Every usable player frame still contributes. If the car physics repeats and the recorded controls stay the same, its control loss carries less weight. Changes in inputs, approaches in the second before contact, and touches with favorable evidence get more weight. The adjustment applies to 40% of the control loss and is normalized within a batch. On clear late jump or dodge reports, Norm moves the target press back one decision to precede the measured impulse. The car's input history is always causal. A dodge flag alone supplies no stick direction.

The driver learns to predict its destination, speed and facing after 0.75 seconds. Other prediction targets cover starting a jump, dodge, boost or powerslide, closing distance, falling back, supporting the play and turning away after approaching. These movements provide evidence of possible intent. A recording cannot establish what a player was thinking.

Norm also predicts the next touch by itself, a teammate or a rival, the time and location of that contact, and the subsequent ball motion. After a clear personal touch, the trainer checks 0.35 seconds of uninterrupted travel, whether a ball coming toward the defensive end changed course, and which team made the next identifiable touch within 1.5 seconds. An ambiguous touch or cut masks the affected targets. Both prediction layers train the hidden layers of the actual driver. Only the driver and its existing movement choices run in a match.

The dashboard counts player frames, new car states, approaches, clear touches and uncontested outcomes once per processed occurrence. Categories overlap. Extra optimizer passes, duplicate games and validation examples do not add to those counters. On upgrade, the counters begin at the saved update. Earlier games receive the new lessons on the next library pass.

### Ball touches in simulation

During a session, Norm collects one usable starting situation per held-out game, aiming for four per mode with both colors represented. The panel closes at 12 situations or after 64 held-out games. It stays in memory until the trainer stops. Each new candidate and the frozen pre-replay driver start from the same car and ball states with identical traffic policies. Other cars react through the starting driver. The controlled seat must start on its wheels because a replay cannot reliably establish a remaining flip in the air. The simulator approximates boost pad availability and other airborne cars' jump state.

The driver sees a short history before taking control. Only the scorer sees the recorded contact and exit. The car must move at least 200 units and make the first uncontested touch within 0.32 seconds of the recorded time. A direction match also requires a significant impulse within 60 degrees of the observed impulse and a ball path within about 37 degrees of the recorded exit, without interference. Treat the counts as a small paired execution test. They never supply gradients, rewards, or votes toward promotion. Compare versions within the same session since restarting selects a fresh panel.

About 10% of game keys are reserved for evaluation. Every seat stays in the same split. Match GUIDs take priority over replay IDs and file hashes. Older files without shared IDs can leave different recordings of one match undetected. The dashboard compares the changing learner and frozen starting driver over up to 32 recent held-out games. Each score averages normalized steering and throttle error scores with F1 for jump, boost and powerslide. Check the independent full-match results for evidence of stronger play.

The three comparisons measure imitation with different prior inputs. Recorded controls preserve missing data. Known air controls use neutral prior pitch, yaw and roll with the availability flag set as it would be in a match. This isolates the flag's effect without claiming to know the player's actual air inputs. The last comparison hides all previous controls. Training independently randomizes previous command swaps and air availability, so the flag cannot reveal which commands were swapped. Extra passes use the lower of the first two scores, averaged with the hidden-input score.

The candidate used for replay scores, exports and promotion checks averages the latest driver weights into the previous candidate at 2.5% per accepted learning wave. The optimizer keeps the full-rate weights separately. The checkpoint saves both together.

Before each new replay candidate enters a champion check, Norm verifies the frozen driver's weights, button biases and 30 Hz controls. When a recent replay batch is available, Norm also compares all eight outputs on a sample of its observations with the CPU driver used by the match workers. The exam's `handoff` report records the differences. Future motion targets train the same hidden layers as driving. Neither future frames nor optimizer state are available to the driver during games.

Norm also tries the learned kickoff from mirrored starting positions in 1v1, 2v2 and 3v3. For each team-relative spawn, the designated kicker must personally touch the ball within 150 ms of the first contact on every sampled start. The resulting play must be at least as favorable as the same driver's saved launch on each matched start. A miss or a worse result keeps the saved option for that spawn. These short checks are separate from the promotion draw and contribute no wins or learning updates. The exam freezes the resulting choices through restarts and confirmation. A promoted driver keeps them in LAN and as a practice opponent. Older snapshots keep their original launch behavior.

Replay learning takes all practice waves through the end of the first library pass. Independent champion checks continue. If replay study had already entered a mixed schedule, the saved split resumes automatically afterward. That stage needs three new comparisons before it can change again.

Blending requires at least 32 held-out games, three fresh comparisons per stage and a gain of at least three points on each of the three imitation measures. After 1,000 training games and at least 40% of available points against the champion, the replay share falls to 75%. After 5,000 and 50% it falls to 40%. After 20,000, 50% and a post-start promotion it falls to 10%. Draws count for half a point. These are shares of learner waves, independent of elapsed time or minibatch counts. Replay labels never enter the on-policy reward calculation.

## What Norm learns in full matches

One autonomous learner plays full 1v1, 2v2 and 3v3 matches. The GPU runs the physics, drivers and policy updates. Each mode starts with the same practice mix and can adjust it independently. Both sides learn in self-play. Frozen opponents stay fixed through each game.

The learner controls throttle, braking, reverse, steering, pitch, yaw, roll, jump, boost and powerslide. It can use saved movements and launches or choose its own controls. Teammates share the score, so setting up a goal counts as much as finishing it.

- Scoring earns 6 reward points. Conceding costs 5. Winning adds 2 and losing costs 2.
- An opponent who touches the ball and keeps uncontested control for three consecutive decisions costs the team 0.18 once per takeover. The same car must stay close and move with the ball. Parking nearby or trading deflections cannot establish control.
- Projected shots help judge a car's touch. A shot approaching, missing or leaving the forecast gives no team credit. A defender must actually touch the ball and remove the projected threat to earn save credit.

Each car also earns points for its own contribution. For touch, entry and speed credit, a play starts when its projected intercept comes within one second or it reaches the ball. An entire second beyond a 1.5-second intercept, a demolition or a restart ends the approach. A single identifiable car must touch the ball in an open-play decision to start earning these three bonuses.

- A helpful change in ball velocity toward the opposing net or away from our own earns up to 0.06. Creating or removing an immediate shot takes priority over raw power. Height together with airtime can raise the limit to 0.09. Each better touch earns only the improvement over the previous best in this play.
- The first useful contact earns up to 0.02 times the square root of the boost fraction at entry, scaled by the quality of the contact. Taking a pad or spending boost after entry leaves that reading unchanged.
- Speed earns up to 0.03 once, scaled by speed just before a useful touch and the quality of that touch. Within two seconds the team must score or the contributing car must establish control or make a save that stays clear for six decisions. An opposing touch cancels pending credit. A fast bystander gets no speed credit.

The league uses simulator events and short sequences of observations to judge the play. Positive individual rewards are suppressed while the ball projects into that car's net. The forecast checks which goal the ball would enter first, including sidewall rebounds and low shots that curve or reverse because of spin. Replay handovers use the incoming spin from the first decision. The direct-shot test estimates time to the goal line at current speed and requires a confirmed crossing. A banked goal still counts toward the team score even when it misses the direct-shot bonus.

- A save earns 0.30 after six clear decisions. The incoming ball must have been on target **before** the defender moved it. An own goal costs the responsible car another 0.60 if its unique touch created the goal path and the ball went in within three seconds without another car touching it. An unsuccessful block of an incoming shot costs only the team concession.
- A won challenge earns 0.04. A committed miss that carries the car past the ball and loses the play costs 0.025. Opposing touches within three decisions count as one 50/50. After up to nine decisions each side gets 0.01 for a neutral outcome, or the winner gets 0.04 and the loser gets nothing.
- Moving with the ball under uncontested control earns the controlling car up to 0.015 per second, with an equal cost to each opponent. This ramps over two seconds and stops at 0.12 per possession. Parking stops the time bonus. Passing back and forth cannot refresh the allowance.
- Demolishing an opponent earns 0.05 and getting demolished costs 0.05. Actual boost gained earns 0.00005 per unit up to 0.003 per decision. Spawn refills do not count.
- A landed wave dash or speed flip that gains speed without boost on a useful route earns 0.004. A dodge reaching supersonic on empty earns 0.002. These have a shared two-second cooldown.
- Advancing a controlled ground or air dribble earns 0.0005 or 0.001 per decision, up to 0.03. A flick, including a Musty, needs 160 units of follow-through toward the opposing end. That or an airborne bump ahead of a goal-bound ball after an air dribble earns 0.02. The combined limit is 0.05 per involvement. A verified mechanic can increase positive touch, entry, speed, challenge, 50/50, save and skill rewards by 10% once. It never multiplies team points or penalties.
- Staying more than 120 units ahead of the ball for over 0.4 seconds gradually costs up to 0.0075 per second, except in the car's defensive quarter. In team modes an empty, beaten car that retreats into cover earns 0.015. Cutting across a committed teammate costs 0.024. Crowding a higher-priority teammate within 600 units in the attacking half costs 0.006 per second after a grace period. Staying at least 850 units away and within supporting reach earns up to 0.006 when the leading teammate advances the ball.

- A teammate covering the next ball reduces the wrong-side cost by 25%, or 50% in a settled attack. They must be goal-side, within 1.6 seconds of the intercept and competitive with the opponent. A threat or opposing touch removes the discount. Solo games have no discount.
- Sitting grounded inside either net facing the back wall for three continuous seconds costs 0.015 per second beginning on decision 46. The car must remain within 60 units of its starting position and about 15 degrees of its heading, at no more than 75 units per second. Brief vibrations against the wall count as part of the hold. Turning to face the field, moving out, touching the ball, a car collision, a demolition or a kickoff interrupts the timer. Waiting in position facing the field is free. The reward panel shows recent penalized seconds across learner cars and their share of open play over up to 64 practice batches. The point ledger retains earlier totals.

### Attacking plays

The forecast compares the ball's flight after a touch with the flight it would have taken from the same position at its previous velocity. It uses the opening between the posts, distance to goal, and how soon each active car could reach the ball. The chance rating is an estimate. It has no direct influence on match results or champion selection.

- Creating a better chance can earn up to 0.15 after the ball actually moves at least 220 units closer to goal. A shot on target brings the combined credit to 0.15 per attack. The shooter needs a new goal path and at least 200 units of travel, a goal or a confirmed save. Forcing a confirmed save adds 0.05 to the shooter's credit.
- Keeping control past a closing defender earns 0.10. At their current velocities, the defender must be on course to get within 290 units of the ball in the next second. The same attacker must advance the ball at least 400 units and get both car and ball beyond that defender. A stationary or demolished defender cannot qualify.
- A completed pass earns the passer 0.08 after a directed flight of at least 500 units and a controlled advance or an on-target shot by another teammate. The shot check uses the same flight prediction as the shooter, including the posts and crossbar. If the receiver scores within 42 decisions of release without another player intervening, the passer earns 0.40 in total. Solo games have no passing or assist points.
- Recovering an attacking rebound after a block or backboard return earns 0.06. The next attacker must make a productive contact or gain control. Advancing with control in the attacking half earns up to 0.02 per second for four seconds. Repeating the same ground earns nothing.
- A run to receive a pass, a covered commitment or rebound read, finishing a mechanic, removing a defender in the ball's path or a fast return toward home can suspend the wrong-side cost for up to two seconds combined. The penalty timer keeps running. Cutting and crowding still count.

The dashboard totals points earned and deducted across learner seats since the reward upgrade. The eight offensive categories and the idle-in-net penalty each show when tracking began. Older checkpoints retain all existing totals. Brain shows every 15 Hz decision in the selected league clip. The map shows the situation at the start of the decision. The breakdown shows the actual credits applied at its end, including delayed results. Mechanic labels, clean touches and projected goal paths are estimates. Only actual goals change the scoreboard. Match results still decide promotions.

The trainer rotates modes every 128 tactical decisions per car at 15 decisions per second. These batches let the learner update during play. The same games continue across updates, including kickoffs after goals, five minutes of regulation, live play at zero and up to five minutes of sudden-death overtime. A tie at the cap counts as a draw.

## Precision control and movement memory

The learner can correct direct inputs every four physics ticks, up to 30 times per second. Halfway through each tactical decision it reads the new car and ball state, the previous command and the change in velocity. Both commands share one reward and one policy update constraint. Accepted timed launches and saved moves keep their original eight-tick duration. Nexto and legacy champions keep their original timing.

The driver tracks ball motion and spin changes, nearby cars' orientations and closest-approach estimates, and short and long trends in pressure and field position. The trends use two-second and thirty-second half-lives and clear on restarts. These inputs reuse empty previous-skill slots in the autonomous model. The upgrade starts their learned influence at zero and preserves it on future resumes. An older frozen driver continues to see its original observations.

The rolling library holds 128 short movement sequences. The trainer checks the outcome of shots, saves, aerial touches, challenges and recoveries before offering them again. It skips control changes that cannot be represented reliably at the movement library's original cadence. The learner can reject a proposal or modify its controls.

## What Norm remembers

In **Match training → Practice results**, select a team size and expand **What Norm remembers**. The practice checkpoint keeps up to three distinct examples per skill in each mode. The skills are saves, shots that scored, aerial touches, challenges, recoveries, passes in team games, close control and attacking pressure. A play keeps the update number of the driver that made it, even if that driver never becomes champion. Older checkpoints begin collecting examples on their first run with this feature.

Use **Inspect a generation** to compare a candidate with the champion it faced. The match record covers the first eight head-to-head games in the selected mode. The final promotion decision can include additional games. Fixed driving checks show hits and misses across the same scenarios regardless of mode. A score can remain available after the original driver and its inputs have expired.

The trainer verifies eight consecutive direct decisions and their consequences. For example, a pass requires a teammate to receive the ball and personal pass credit to reach the original player. A goal after somebody else's touch cannot certify a shot. The archive stores only the starting situation, controls, source update and evidence for ranking and retirement. It never uses exam footage or labels.

During GPU practice, similar situations can trigger a suggestion through the existing movement selector. Only new match outcomes contribute to learning. A hit can finish a sequence early after at least four consecutive commands if the same car produces the required result. Reusing an example cannot create another record. Repeating a result protects that example. When all three have repeated successfully, a new record in a distinct situation can compete for the weakest slot. Three confirmed personal failures without an intervening success retire that example. Declined, interrupted and unresolved attempts provide no success or failure evidence. The extra examples stay in practice. Frozen opponents, champion checks and LAN use their own exported libraries.

Skill trends compare the latest 64 practice batches against the same champion with the previous 64 for that mode. Each rate needs at least 30 opportunities in both periods for a comparison. A new champion clears these windows and keeps the saved plays. Practice trends help diagnose weaknesses. Promotion still depends on independent games.

## Adaptive practice

The league cycles through 1v1, 2v2, 1v1 and 3v3. Duels get half the practice batches. Each mode keeps its own fields and continues its games on its next turn. The rotation advances even if an update is rejected. The checkpoint remembers which mode comes next.

An optimization pass is one update attempt using the decisions in a batch of 128 simulation steps per field. The steering warmup uses one pass. After warmup, Norm can take two passes at half the scheduled direct control learning rate each. The second pass reuses the original actions, probabilities and rewards. The trainer limits cumulative policy change relative to the start of the batch. If the second pass fails the check, the first accepted pass survives. Each accepted batch adds one league update, regardless of its pass count.

On roughly half the fields against the champion, Norm makes smaller variations around his normal controls. These fields omit extended driving trials and practice-only movement suggestions. All eight controls remain available. Other fields retain the usual exploration. The dashboard compares the buttons pressed in practice with what the direct driver would choose given the same observations. It covers up to 64 recent batches per mode and excludes saved moves, kickoffs and restarts. Agreement alone can be high for buttons the driver rarely presses. Check the press counts too.

The Brain training replay follows a learner on a reserved champion field. This is exploratory practice. The independent promotion tests use frozen drivers, mirrored starts and fresh confirmation games. The LAN feed follows the active game.

The Brain training controls distinguish boost requests from simulator fuel use. Each decision contains two four-tick inputs. A held request can consume a pickup immediately, and minimum burn duration can continue after release. LAN and older clips show the request only. Under **Boost use in open play**, each mode summarizes up to 64 recent practice batches across all opponents. Dry presses use both inputs. Empty time uses the tank at the beginning of each decision. Quick spending counts pickups that started empty and burned fuel in that decision or the following one, with both windows present. The rate includes useful acceleration.

Holding boost on a straight ground run at the speed cap costs 0.0002 per actual unit spent. The car must maintain at least 2,290 uu/s forward speed at the start, midpoint and end. Kickoffs, restarts, jumps, turns, slides, pickups, bumps, touches and threats to the car's net are excluded. An empty request alone costs nothing. Norm keeps control of boost during practice and matches.

The raw controller explores jump timing more often near a reachable elevated ball or close race, during a rising jump and when a nearby flip could reach the ball. Both halves of each 15 Hz decision use their own observations. Training uses the same button probabilities for sampling and for the policy update. Evaluation and LAN play retain deterministic controls.

The trainer tracks actual takeoffs, contacts and useful outcomes at 30 Hz under `jumpPractice` from `jumpPracticeSince`. A takeoff requires an upward impulse followed by wheel separation. A useful example requires an uninterrupted flight to a productive first touch on an elevated ball within 1.2 seconds. A quick concession or opposing touch disqualifies it.

The checkpoint retains up to 192 diagnostic observations per category. These examples overrepresent successes and exclude most ordinary driving. They have no effect on the optimizer, exploration randomness, scoring or promotion. The raw driver learns jump timing from the outcomes of its actual choices during full matches, including misses.

During open play Norm compares some direct decisions with a reflection of the same situation. The reflection includes boost availability, earlier movement, predicted ball paths, spin and nearby cars. Steering, yaw and roll should switch sides. The penalty for inconsistent decisions is separate from the reward for the actual match. This exercise excludes kickoffs, where the left player takes a tied start. It never replays invented actions as match results.

Some ground decisions start a wider steering and throttle trial for up to six decisions (0.4 seconds). Each new command can correct the initial choice, with immediate full-range overrides. Contact, jumping, leaving the ground, a saved move or a restart can interrupt it. Shots threatening Norm's goal and close approaches are excluded at the main decision. The optimizer uses the actual sampling distribution. Retained examples use the controls sent to physics. Frozen opponents, champion checks and LAN drivers run without training exploration.

All eight outputs can vary during direct practice. Throttle spans braking, reverse and forward travel. Steering, pitch, yaw and roll are continuous. Jump, boost and powerslide are sampled button presses. The longer ground trials vary only the two ground axes so a button press or a change in attitude never has to wait for a steering trial to end.

## Learning from missed turns

The first 128 accepted steering updates include 512 unobstructed turns and five supervised steps per batch. These steps share the main update's rollback and divergence checks. The checkpoint stores the starting update. When warmup ends, the steering exercises, route comparisons and penalty for deviating from the champion end together. The champion remains a frozen opponent and promotion benchmark. The learner keeps its movements, previous progress and all eight controls.

Every fifth warmup update, a separate GPU field batch compares up to 128 missed ground opportunities. Norm replays the recorded inputs, straight driving, coasting and two alternative turns. An alternative must reach the ball earlier than the available challenge window and avoid a dangerous touch. The original, straight and coast runs must all miss within that window. The winning starting turn and its mirror supply training examples. No instructor controls the car during league matches or LAN play.

## Practice mix and variation

The direct policy starts with a learning rate of 0.000010. After the initial 256 updates, the league compares three practice windows. Each requires at least 64 accepted batches per mode and 24 completed games per mode against each of the champion and Nexto. It compares wins, draws and goal rates across modes. Repeated progress reduces the learning rate one step to consolidate gains. A plateau raises it one step and widens exploration. Persistent decline reduces both and mixed evidence holds both steady. The rate steps by 0.0000025 between 0.0000075 and 0.000015. Exploration varies from 0.18 to 0.36 in steps of 0.03. After a change each mode waits 40 batches before collecting fresh evidence. A new champion starts a fresh comparison at a reduced rate. The movement selector keeps its own optimizer.

Each practice opponent has its own baseline and scale for policy advantages. Scaling includes only eligible learner decisions and limits amplification of low-variance samples. This keeps repeated large losses against one opponent from setting the scale for close games against another. The value network still sees the original returns. Frozen evaluation scores stay outside the practice windows.

Choose a mode under **Practice results** to see the current and target field shares, share of learner decisions, recent changes and performance against each opponent. Self-play contributes twice as many learner decisions per field because both teams learn. When those decisions outnumber champion decisions, the policy update shifts some of their combined weight toward champion games until the two groups have equal total weight or a champion decision reaches twice its original weight. Raw decision counts, critic targets, history and Nexto weights stay unchanged.

Before reallocating champion fields to self-play for aerials, each of three self-play windows needs at least five airborne contacts. Their rate per team minute must exceed the champion rate by over 15% overall and in at least two windows. Merely flying above the field cannot justify that transfer.

| Practice partner | Starting fields | Allowed range |
| --- | ---: | ---: |
| Self-play | 40% | 30–50% |
| Champion | 30% | 20–45% |
| Nexto | 25% | 15–30% |
| Earlier Norm | 5% | 5–15% |

The trainer collects practice results between completed champion checks. An interval needs five simulated minutes per field and at least 12 completed games each for self-play and champion, eight for Nexto and one for earlier Norm. Short intervals carry over. Only practice measurements enter scheduling. The independent comparison uses the same opponents, seeds per pairing, scoring rules and number of games regardless of the mix.

After three qualifying intervals, the trainer can transfer five percentage points in a mode. Each field finishes its current match before changing opponents. Norm can prioritize a reachable champion, increase Nexto exposure as both touch share and defense improve, or reduce Nexto exposure when control stays scarce and defense stalls. Repeated declines in both self-play and champion games can bring back more historical opponents. Weak aerial contacts, recoveries or boost efficiency can earn additional self-play only when it provides more relevant opportunities per team minute.

The trainer checks the next three intervals against the previous three. It looks for improvement against the champion or Nexto in results, defense, touch share or sufficiently sampled skills. A substantial decline in results or defense vetoes a gain. A failed trial reverses the transfer and blocks an immediate repeat. A new champion resets comparison evidence while preserving the selected mix. The checkpoint saves the schedule and its history. Older checkpoints start at the default mix with fresh evidence.

The dashboard explains how each measurement is estimated. Acceleration during boost, projected shots, and contacts after an aerial launch are observable outcomes. They cannot establish intent. These measurements guide scheduling and leave the reward function and promotion criteria unchanged.

## Reading results and champion checks

**Practice results** shows completed games by opponent and mode. A game can span many learner updates. Use **Champion checks** to assess progress against fixed opponents. Update 0 is the original Stage 7 autonomous driver. A compatible former Competitive Academy candidate can appear as a historical opponent.

The first check requires 120 accepted updates and a finished game in each mode. Later candidates are at least 240 accepted updates apart, so the next check may start after a waiting period. While GPU training continues, CPU workers run full RocketSim games with both drivers frozen and exploration off. The initial round plays four starts on both colors in each mode. A candidate qualifies for confirmation with two more wins than losses against the champion, one more win with a positive goal difference, or an even record with at least four more goals than the champion.

| Pairing | Initial games | Additional games for confirmation |
| --- | ---: | ---: |
| Candidate against champion | 24 | 48 |
| Candidate against Nexto | 24 | 12 |
| Champion against Nexto | 24 | 12 |

Each CPU worker advances its own game independently of the GPU update clock. Longer matchups start first, and workers take another game as soon as they finish. Progress can arrive out of order. Each worker keeps its frozen drivers and match in memory between ten-second slices. During LAN play the trainer lowers the worker limit. Pausing waits for the current slice and any running diagnostics. When training resumes, completed scores still count and unfinished games restart from the original draw.

**Driving fundamentals** compares the champion, the learner at the start of this training change and subsequent candidates on 162 fixed RocketSim starts. The opponent stays parked. Each frozen driver has up to four seconds to touch the ball on 60 mirrored pairs of approaches and 18 overshoots. The same 24 incoming shots measure timely goal-side coverage and actual saves separately. A save requires contact, no goal against and no remaining imminent threat. The last 48 results plus the champion and baseline are kept in the checkpoint. The existing CPU workers run these diagnostics without changing the match draw, promotion rules or learning data.

Physics still runs at 120 Hz. The evaluator builds detailed car frames for the main decision and the four-tick correction, with full feedback at zero seconds for the exact ground contact. All candidate games used for skill records keep full event accounting. Other checks skip unused reward calculations. The dashboard shows active time for assessments started with this version. It excludes time spent paused.

Only the tested snapshot can replace the champion. Confirmation uses fresh starts and counts each mirrored pair once. To promote, the candidate needs at least four more wins than losses in the 48 fresh head-to-head games, positive goal differences in confirmation and overall, and consistent wins across fresh starts. The one-sided sign test requires at least six non-tied pairs and a tail probability at most 0.10. A mode with at least two more losses than wins in the initial eight direct games and at least four more losses in the next sixteen blocks promotion.

Nexto is a benchmark only. The older league schedule above still records both drivers against Nexto. The large network uses the separate 12-game benchmark described under **Large network training**. A failed head-to-head check leaves the champion in place and the learner keeps training.

**Strength against the champion** tracks the latest 96 tested updates using the same first 24 head-to-head games per candidate. Choose a champion to compare against a fixed opponent. Extra games cannot give successful candidates more weight. On migration, the trainer imports available past results and preserves any assessment in progress.

## Skill records and sparring partners

Each mode keeps six independent skill records from the first eight candidate games against Nexto. Each four-game half includes two starting draws played on both sides. A challenger must beat the pooled record and match or beat it in each half. Ties preserve the older holder. Only a finished test counts. Games played before skill counts were recorded cannot supply missing evidence.

| Measure | Qualifying opportunities in each half |
| --- | --- |
| Kickoff win rate | At least 16 settled kickoffs and two wins |
| Goals conceded per five minutes | Four complete games. Lower is better |
| Goals scored per five minutes | At least one goal |
| Verified shots per five minutes | At least two shots |
| Share of possession gains | At least 20 total possession gains and two by Norm |
| Tracked shot conversion | At least eight tracked shots and one goal from them |

Rates include overtime. A possession gain measures a distinct spell of exclusive contact. It does not measure the time spent in control. Records compare tested generations against the same reference opponent on varying starts. They cannot prove that one driver always performs better in live play.

The checkpoint keeps the full frozen driver behind each current record, including its controls and movement library. A single snapshot can hold multiple records and survives until its last record is beaten. In addition to the eight recent drivers, the trainer protects up to six strong overall or mode-specific policies. The historical opponent slot rotates across recent, retained and specialist versions. A driver that appears in several groups gets one place in the rotation. The current champion has a dedicated slot. Norm learns through new matches against these opponents. Test games supply no training examples or rewards.

## Saving and resuming

The autonomous league caps the trainer's private system memory at one third of installed RAM, rounded down to whole GiB with an 8 GiB minimum and a 16 GiB maximum. GPU memory is measured separately for field allocation. The league keeps the same 3 GiB physical RAM reserve, 8 GiB Windows commit reserve, additional startup space for new workers and 3 GiB per-worker limit. The dashboard shows the trainer's private usage and available system memory at the latest checkpoint.

Choose **Pause** and wait for the saved checkpoint before closing the trainer. **Resume league training** restores the learner, optimizer, champion, opponent history and saved comparison results from `competitive/league/training.pt`. GPU matches start fresh. Interrupted comparison games replay from the same seeds. An unexpected shutdown can lose work since the last save.

In that folder, `candidate.pt` is the latest saved learner, `champion.pt` is the frozen champion and `champion.npz` is its lightweight LAN export. The `champions` folder keeps prior champions. Keep the resumable checkpoint with these exports.
