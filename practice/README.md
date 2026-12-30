# Norm practice car

Norm drives its own car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

Run `npm run practice:setup-neural` once to install the neural trainer. The separate Python 3.11 environment contains the simulator and the CUDA 12.8 build of PyTorch. The earlier trainers support CPU training. Autonomous League requires CUDA. Run `npm run test:neural` to check learning, checkpoints and qualification. The car only needs the regular practice environment to drive an approved model.

## Autonomous League

**Autonomous League** is the Study dashboard home once the league is active. **Learning progress** tracks the large learner between champion checks. **Play on LAN** controls the game, **Brain** shows individual decisions and **Academy** keeps the original 84 lessons and their results.

**Champion history** lists the five latest completed checks, newest first. Each row shows the candidate update, the defending champion, the candidate’s wins, draws and losses across all modes, the rounds played and the decision. Active time excludes pauses. Older checks with shared or incomplete timers omit it. Nexto games stay in the separate benchmark.

For the large network, the home tab shows replay coverage, training pace over the last minute, completed self-play games and the replays left before the next candidate. Champion qualification and the Nexto benchmark have separate progress and records. The original opponent stays visible when a candidate takes the title. **Driving progress** compares the latest complete fixed test with the test 100 training replays earlier. A dash means the comparison is unavailable.

**Practice breakdown** opens by default. Input timing shows the percentage of recorded presses matched on the exact frame in fixed test replays and the change in percentage points over 1,000 training replays. Forecasts compare jump and boost prediction error against the observed start rate on recent test games. Aerial carries count simulated opportunities, attempts and completions. The memory card reports rehearsal activity and saved contenders. Open **All skills** for longer trends or **Training details** for the full tables. **How it’s measured** explains the calculations.

1. Complete Academy and enable match training. The first league start requires a ready Stage 7 autonomous driver in `match/training.pt`. Keep `academy/enabled` and `match/enabled` in the practice data folder.
2. Build the current CUDA simulator with `npm run practice:setup-gpu`. The league needs at least 5 GiB of free GPU memory at startup. Install the [verified Nexto files](TEACHER-PILOT.md) in `sparring/nexto` under the practice data folder.
3. Pause the previous trainer and wait for it to save. Choose **Start league training** in **Autonomous League**. [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) remembers the selected trainer. Training runs independently of Rocket League and never launches the game.

### Large network training

Pause the architecture search and wait until the trainer has saved. Keep `league/design.enabled` and the saved search in place. Add an empty `league/large.enabled` and resume from **Autonomous League**. The launcher and dashboard use the same trainer. To go back, pause, wait for the save and remove only `league/large.enabled`. Resuming the old search changes its checkpoint. The large run checks that file's fingerprint and will refuse to silently switch teachers.

The planning driver has 4,788,581 control parameters and 65,793 for the value estimator. It combines a 512-wide residual network with attention over cars and ball, all 34 boost pads, 32 previous 15 Hz motion samples per driver and four summaries of earlier play. Each of the eight button combinations has its own adjustment to the five analog controls. A new network starts with fresh weights. A frozen copy of the earlier residual driver helps with controls that agree with the replay, fading out over the first 20 million examples.

An existing large checkpoint keeps its learned controls, value estimate and optimizer histories. The new planning layer starts with zero influence on those controls. As it learns, its 48 estimates feed into the controller on both main and midpoint decisions. The estimates cover three button starts and releases at 100, 250, 500, 1,000 and 3,000 ms plus nine tactical outcomes at 2 and 5 seconds. Earlier champions still use their original networks.

Four additional attention heads read the driver's own movement and boost, the ball and team-level patterns in speed, support and pressure. Three summaries emphasize recent decisions with decay times of 2, 8 and 25 seconds. The fourth averages observed main decisions across the match, including overtime. These aggregates describe tendencies. They cannot identify individual opponents or reconstruct exact earlier plays. The extra projection starts at zero on upgrade and learns through imitation and self-play. Older rehearsal samples with no recorded summaries keep those inputs masked.

The two control opportunities in one interval share the same completed history. A goal clears the current play and keeps the match average. A new game or seat clears all memory. Simulated demolitions pause the match average until respawn. Unidentified replay gaps start fresh. Replays reconstruct the summaries in seat and time order before sampling. Future frames provide labels only.

* **Replays** resume at the search cursor and wrap to cover earlier games. The learner visits every seat, masks unknown controls and keeps validation games separate. During practice it also predicts controls at 100, 250, 500 and 1,000 ms and predicts other cars and the ball at 500 and 1,000 ms. The extra training heads receive future outcomes as targets. Live controls use only available observations and past motion.
* **Practice mix** schedules seven three-replay imitation blocks, seven ongoing game batches, four alternative decision batches and two targeted batches every 21 training replays. The 35/35/20/10 split describes scheduled blocks. Their durations and numbers of decisions differ. A replay without a safe approach still counts for imitation and ongoing play. The dashboard tracks unavailable practice starts separately.
* **GPU self-play** advances 576 cars together in five-minute games with overtime, cycling through 1v1, 2v2 and 3v3. Cars make 96 decisions at 15 Hz, with a second control opportunity halfway through each interval. The clock, positions and motion history carry across batches. Pending allocations survive restarts. Both sides learn from simulated results.
* **Alternative decisions** start from grounded approaches with each car's pre-action command and motion history. Four copies of a position run for up to 6.4 seconds. For the first second only the selected driver draws independent alternatives. The other cars use the same random draws across copies while reacting to their own observations. The selected driver joins them for the follow-up. The comparison uses the first two seconds of measured rewards, stopping at goals and demolitions. Only the first second can earn a policy adjustment, capped at 0.02 in either direction and subject to agreement with the value estimate. Ordinary PPO still learns from the entire simulation. The comparison changes no rewards, critic targets or promotion checks.
* **Targeted practice** alternates aerial setups with the weakest jump, boost or powerslide start F1 measured on training games. Other buttons still rotate in. When the previous input matches the recorded state, starts receive 2×, 4× and 3× the ordinary imitation weight respectively. Releases receive 2×, 3× and 2×. A substituted command that contradicts the previous state gets no transition bonus. Air attempts require an actual launch and climb toward the ball. Completion requires at least four consecutive controlled airborne observations and two contact readings. These counts describe simulated opportunities, including repeats of the same position. No extra points come from the choice to launch.
* **Checks** start after 384 training replays, then every 1,024. The frozen candidate plays the current champion in 24 games. Promising candidates play another 48 games against that champion on fresh mirrored starts. Only those direct games determine promotion. The decision is saved and any new LAN champion is published before the benchmark. GPU learning continues during checks up to the next review boundary.
* **Nexto** measures the same frozen candidate in 12 games, with two starts on both colors in each of 1v1, 2v2 and 3v3. Missing opponent files mark the benchmark unavailable. A saved combined exam resumes on its original draws, keeping all completed head-to-head games and the first two scheduled candidate draws per mode against Nexto. The original mixed scores remain in the review history. A pending Residual check proceeds directly to champion qualification.
* **GPU replay practice** reuses up to three additional CUDA graphs for partially filled simulations. Each graph samples exactly the occupied seats. Under memory pressure, smaller batches use ordinary policy calls. Training steps, random draws and rewards stay the same.
* **Recovery** uses `league/large-training.pt` for weights, optimizers, source position, deduplication, random states, candidate, champion and completed results. The trainer saves about once a minute, at stage transitions and on pause. After a restart, unfinished exam games replay on their original draws and in-progress GPU fields start fresh. Approved snapshots live under `league/champions/large-<update>.pt`. LAN loads `league/large-champion.npz` at match boundaries once approved. Earlier checkpoint and champion files remain separate.

**Button predictions** in **Training details** reports exact timing and a separate window of one replay frame on either side. Each recorded start counts at most once, with exact matches taking priority. A late match requires a continued hold and a second prediction with the previous press replaced by Norm's missed command. The comparison table also shows the same prediction with the player's press supplied. Only linked observations of the same seat within a replay chunk qualify. Both checks retain the recorded physics and cannot establish the actual delay in gameplay. Accuracy trends and the learning rate still use the original exact measurements. Neither timing metric decides promotion.

#### Learning progress

Choose a skill and compare it with exactly 100, 500 or 1,000 training replays earlier. Arrow keys on the graph inspect individual generations. Change is latest minus earlier, so a drop in error is an improvement. F1 balances precision and recall. A possible plateau requires a steady comparison and five consecutive scores within the display threshold. A player can imitate controls more closely without winning more games. Only independent match checks can promote a driver.

Every 100 trained replays the learner measures all seats from nine fixed held-out games, three per team size. It checks the exact decoded observations against saved fingerprints. These replays never supply gradients, rehearsal selection or promotion scores. Each checkpoint also sends a frozen copy to a low-priority CPU worker for the same 120 approaches, 18 recoveries and 24 defensive scenarios. These run alongside training, so their results may arrive later. The separate **Autonomous League** tab still shows rolling validation and the latest champion candidate.

The large learner checkpoint retains the latest 96 checks, up to 64 sampled older checks and each personal best since tracking began. Replay data stays in the original library. If the pinned games cannot be reproduced, a driving test is interrupted or the worker lacks memory, affected comparisons can be missing. No older or easier sample fills those gaps. The dashboard receives only aggregate scores.

#### How Norm is learning

Expand **Learning progress → How Norm is learning** to see the current replay rate, stored examples, rehearsal counts and teachers. New replays still get their normal pass and rank weighting. The learner keeps up to 16 labeled decisions per game, with extra sampling weight for contacts, setups, aerial control and button changes. Each rank and team size has space for 14 recent games and a random sample of 28 older ones. These 6,048 decisions at most add roughly 31 MiB to the local checkpoint. No raw replay is copied.

After a new training game, Norm can rehearse 128–256 distinct earlier examples at half the current rank-adjusted replay rate. Each added decision funds eight rows of rehearsal, with at most two batches of unused credit per group. This limits repeats from sparse ranks. Rehearsal has its own counters and adds nothing to the fresh replay count.

The adaptive rate uses nine additional development games, entirely separate from the fixed public benchmarks. It checks every 100 training replays. Five groups contribute equally to the development score — analog accuracy, changing direction or throttle, button F1, exact start F1 and forecast accuracy. Four stable, flat intervals raise the multiplier by five percentage points, up to 115% of the scheduled rate. Sustained improvement eases it toward 80%. Regressions or oscillations remove extra acceleration and lower the multiplier by ten points, down to 60%. A missed check suspends extra acceleration. The multiplier affects replay imitation and rehearsal only. Simulation policy updates keep their own optimizer and rate.

After all 72 head-to-head games of a confirmation, Norm can preserve a frozen driver even if it missed promotion. For each team size, it needs at least four more wins than losses, a positive goal difference and both advantages on the fresh head-to-head games. The same rule applies overall, with promoted drivers also eligible overall. The local archive under `league/contenders` keeps up to three overall leaders plus the leader for each mode. A mode leader can guide rehearsal only on recorded controls within 0.2 of the label and closer to it than the current learner. These teachers never change the LAN roster or promotion rules.

#### Reading the large network

**Brain** shows one car at a time. **Live pace** follows incoming completed GPU windows and finishes each clip before switching. Choose a fixed speed to slow down, or pause and scrub. The LAN feed follows the latest main controls when a compatible driver plays a balanced bot-only game. A LAN car still running the earlier champion will show that driver's own network.

Choose **Connections** for a grouped diagram or **Activation maps** for individual signals. The browser remembers the view. Select a node to highlight its inputs and outputs, or use the arrow keys and Enter. **Network first** moves the network above the pitch. Inputs, motion history, all sixteen attention heads on the memory driver, the four expansion and residual stages, planning, button-dependent axis adjustments and the value estimate refer to the same 15 Hz decision. Both views show the four memory summaries and their contribution when the selected driver has the extension. The lower attention maps can expand. Masked rows can have active keys and values even at zero attention. Training clips can also show 196 auxiliary output values that are omitted in LAN. All displayed activations are quantized. Arrows indicate information flow and the viewer receives no learned weights. Midpoint corrections remain separate from the displayed main pass.

**Autonomous League** compares throttle and steering on changes larger than 0.5 against repeating the previous command. Button timing reports the fraction of presses and releases predicted on the exact recorded frame. Early or late commands miss that test. Missing labels and discontinuities are excluded. Older validation games still count toward overall error and F1, and only comparable games contribute to timing.

The planning panel compares jump and boost onset forecasts against a constant event rate on the same exposed replay examples. Lower Brier error is better. Compare exact starts and the one-frame window with false starts, held-button F1 and independent match results. A high next-frame score after a player press can reflect copying a held button. The paired check after Norm's own miss helps measure that dependence.

### Comparing neural networks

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

### Learning from the replay library

For an existing league, pause at a saved checkpoint, create an empty `league/replay.enabled` file under the competitive data folder and start the league. The first run reads the existing learner and saves a separate `league/replay-training.pt`. This file becomes the resume point for the same dashboard and desktop controls. The original `league/training.pt` stays frozen. Only the normal independent promotion test can replace the champion that LAN uses.

The reader builds locally with Cargo when needed. It streams files from Replay Training and the directories in its Sources.txt. Keep those drives connected. Norm saves anonymous rank labels, replay fingerprints, progress, optimizer state and weights locally. It does not extract the collection or upload recordings. If the library changes, the scan starts again and skips previously processed games in the current pass. A complete pass starts another epoch.

For a separate neural replay library, put an optional `league/Sources.txt` under the competitive data folder. List one absolute directory per line. Lines beginning with `#` are ignored. While this file exists the trainer uses only those directories. The Discord bot keeps its own settings. An empty library on resume stops the trainer with the previous cursor intact.

The CPU handles archive I/O, replay decoding, checkpoint writes and independent RocketSim matches. Three reusable readers can feed the trainer while it processes earlier recordings. During replay study the number of concurrent evaluation games is limited to half the logical processors, subject to the usual memory and LAN limits. The game count and scoring stay the same. CUDA graphs reuse the work to build observations and supervision targets and to run gradient updates. Each short final batch keeps its original sample count. The GPU rejects nonfinite gradients before Adam can update the parameters.

After 15 seconds of progress the dashboard shows files and player examples per second over up to the last two minutes of elapsed time. The estimate covers the current pass over the library at that rate. Simulated practice, other programs and long overtime matches can change the pace.

The trainer uses each available seat at each usable timestamp in standard 1v1, 2v2 and 3v3 play. Replays are network recordings. Individual cars may repeat between updates. Nonplay, incomplete rosters and demolition gaps are excluded. Missing controls are masked. Pitch, yaw and roll are estimated only during clean airborne intervals. A training-only layer predicts motion over 0.25, 1 and 3 seconds, nearby players at one second, likely near-term touches and ball travel following contact. Future frames never enter the driving observations. Pro examples receive weight 1, confirmed all-SSL games 0.95 and other or uncertain examples 0.65.

#### Reading the play

Every usable player frame still contributes. If the car physics repeats and the recorded controls stay the same, its control loss carries less weight. Changes in inputs, approaches in the second before contact, and touches with favorable evidence get more weight. The adjustment applies to 40% of the control loss and is normalized within a batch. On clear late jump or dodge reports, Norm moves the target press back one decision to precede the measured impulse. The car's input history is always causal. A dodge flag alone supplies no stick direction.

The driver learns to predict its destination, speed and facing after 0.75 seconds. Other prediction targets cover starting a jump, dodge, boost or powerslide, closing distance, falling back, supporting the play and turning away after approaching. These movements provide evidence of possible intent. A recording cannot establish what a player was thinking.

Norm also predicts the next touch by itself, a teammate or a rival, the time and location of that contact, and the subsequent ball motion. After a clear personal touch, the trainer checks 0.35 seconds of uninterrupted travel, whether a ball coming toward the defensive end changed course, and which team made the next identifiable touch within 1.5 seconds. An ambiguous touch or cut masks the affected targets. Both prediction layers train the hidden layers of the actual driver. Only the driver and its existing movement choices run in a match.

The dashboard counts player frames, new car states, approaches, clear touches and uncontested outcomes once per processed occurrence. Categories overlap. Extra optimizer passes, duplicate games and validation examples do not add to those counters. On upgrade, the counters begin at the saved update. Earlier games receive the new lessons on the next library pass.

#### Ball touches in simulation

During a session, Norm collects one usable starting situation per held-out game, aiming for four per mode with both colors represented. The panel closes at 12 situations or after 64 held-out games. It stays in memory until the trainer stops. Each new candidate and the frozen pre-replay driver start from the same car and ball states with identical traffic policies. Other cars react through the starting driver. The controlled seat must start on its wheels because a replay cannot reliably establish a remaining flip in the air. The simulator approximates boost pad availability and other airborne cars' jump state.

The driver sees a short history before taking control. Only the scorer sees the recorded contact and exit. The car must move at least 200 units and make the first uncontested touch within 0.32 seconds of the recorded time. A direction match also requires a significant impulse within 60 degrees of the observed impulse and a ball path within about 37 degrees of the recorded exit, without interference. Treat the counts as a small paired execution test. They never supply gradients, rewards, or votes toward promotion. Compare versions within the same session since restarting selects a fresh panel.

About 10% of game keys are reserved for evaluation. Every seat stays in the same split. Match GUIDs take priority over replay IDs and file hashes. Older files without shared IDs can leave different recordings of one match undetected. The dashboard compares the changing learner and frozen starting driver over up to 32 recent held-out games. Each score averages normalized steering and throttle error scores with F1 for jump, boost and powerslide. Check the independent full-match results for evidence of stronger play.

The three comparisons measure imitation with different prior inputs. Recorded controls preserve missing data. Known air controls use neutral prior pitch, yaw and roll with the availability flag set as it would be in a match. This isolates the flag's effect without claiming to know the player's actual air inputs. The last comparison hides all previous controls. Training independently randomizes previous command swaps and air availability, so the flag cannot reveal which commands were swapped. Extra passes use the lower of the first two scores, averaged with the hidden-input score.

The candidate used for replay scores, exports and promotion checks averages the latest driver weights into the previous candidate at 2.5% per accepted learning wave. The optimizer keeps the full-rate weights separately. The checkpoint saves both together.

Before each new replay candidate enters a champion check, Norm verifies the frozen driver's weights, button biases and 30 Hz controls. When a recent replay batch is available, Norm also compares all eight outputs on a sample of its observations with the CPU driver used by the match workers. The exam's `handoff` report records the differences. Future motion targets train the same hidden layers as driving. Neither future frames nor optimizer state are available to the driver during games.

Norm also tries the learned kickoff from mirrored starting positions in 1v1, 2v2 and 3v3. For each team-relative spawn, the designated kicker must personally touch the ball within 150 ms of the first contact on every sampled start. The resulting play must be at least as favorable as the same driver's saved launch on each matched start. A miss or a worse result keeps the saved option for that spawn. These short checks are separate from the promotion draw and contribute no wins or learning updates. The exam freezes the resulting choices through restarts and confirmation. A promoted driver keeps them in LAN and as a practice opponent. Older snapshots keep their original launch behavior.

Replay learning takes all practice waves through the end of the first library pass. Independent champion checks continue. If replay study had already entered a mixed schedule, the saved split resumes automatically afterward. That stage needs three new comparisons before it can change again.

Blending requires at least 32 held-out games, three fresh comparisons per stage and a gain of at least three points on each of the three imitation measures. After 1,000 training games and at least 40% of available points against the champion, the replay share falls to 75%. After 5,000 and 50% it falls to 40%. After 20,000, 50% and a post-start promotion it falls to 10%. Draws count for half a point. These are shares of learner waves, independent of elapsed time or minibatch counts. Replay labels never enter the on-policy reward calculation.

### What Norm learns in full matches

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

#### Attacking plays

The forecast compares the ball's flight after a touch with the flight it would have taken from the same position at its previous velocity. It uses the opening between the posts, distance to goal, and how soon each active car could reach the ball. The chance rating is an estimate. It has no direct influence on match results or champion selection.

- Creating a better chance can earn up to 0.15 after the ball actually moves at least 220 units closer to goal. A shot on target brings the combined credit to 0.15 per attack. The shooter needs a new goal path and at least 200 units of travel, a goal or a confirmed save. Forcing a confirmed save adds 0.05 to the shooter's credit.
- Keeping control past a closing defender earns 0.10. At their current velocities, the defender must be on course to get within 290 units of the ball in the next second. The same attacker must advance the ball at least 400 units and get both car and ball beyond that defender. A stationary or demolished defender cannot qualify.
- A completed pass earns the passer 0.08 after a directed flight of at least 500 units and a controlled advance or an on-target shot by another teammate. The shot check uses the same flight prediction as the shooter, including the posts and crossbar. If the receiver scores within 42 decisions of release without another player intervening, the passer earns 0.40 in total. Solo games have no passing or assist points.
- Recovering an attacking rebound after a block or backboard return earns 0.06. The next attacker must make a productive contact or gain control. Advancing with control in the attacking half earns up to 0.02 per second for four seconds. Repeating the same ground earns nothing.
- A run to receive a pass, a covered commitment or rebound read, finishing a mechanic, removing a defender in the ball's path or a fast return toward home can suspend the wrong-side cost for up to two seconds combined. The penalty timer keeps running. Cutting and crowding still count.

The dashboard totals points earned and deducted across learner seats since the reward upgrade. The eight offensive categories and the idle-in-net penalty each show when tracking began. Older checkpoints retain all existing totals. Brain shows every 15 Hz decision in the selected league clip. The map shows the situation at the start of the decision. The breakdown shows the actual credits applied at its end, including delayed results. Mechanic labels, clean touches and projected goal paths are estimates. Only actual goals change the scoreboard. Match results still decide promotions.

The trainer rotates modes every 128 tactical decisions per car at 15 decisions per second. These batches let the learner update during play. The same games continue across updates, including kickoffs after goals, five minutes of regulation, live play at zero and up to five minutes of sudden-death overtime. A tie at the cap counts as a draw.

### Precision control and movement memory

The learner can correct direct inputs every four physics ticks, up to 30 times per second. Halfway through each tactical decision it reads the new car and ball state, the previous command and the change in velocity. Both commands share one reward and one policy update constraint. Accepted timed launches and saved moves keep their original eight-tick duration. Nexto and legacy champions keep their original timing.

The driver tracks ball motion and spin changes, nearby cars' orientations and closest-approach estimates, and short and long trends in pressure and field position. The trends use two-second and thirty-second half-lives and clear on restarts. These inputs reuse empty previous-skill slots in the autonomous model. The upgrade starts their learned influence at zero and preserves it on future resumes. An older frozen driver continues to see its original observations.

The rolling library holds 128 short movement sequences. The trainer checks the outcome of shots, saves, aerial touches, challenges and recoveries before offering them again. It skips control changes that cannot be represented reliably at the movement library's original cadence. The learner can reject a proposal or modify its controls.

### What Norm remembers

In **Match training → Practice results**, select a team size and expand **What Norm remembers**. The practice checkpoint keeps up to three distinct examples per skill in each mode. The skills are saves, shots that scored, aerial touches, challenges, recoveries, passes in team games, close control and attacking pressure. A play keeps the update number of the driver that made it, even if that driver never becomes champion. Older checkpoints begin collecting examples on their first run with this feature.

Use **Inspect a generation** to compare a candidate with the champion it faced. The match record covers the first eight head-to-head games in the selected mode. The final promotion decision can include additional games. Fixed driving checks show hits and misses across the same scenarios regardless of mode. A score can remain available after the original driver and its inputs have expired.

The trainer verifies eight consecutive direct decisions and their consequences. For example, a pass requires a teammate to receive the ball and personal pass credit to reach the original player. A goal after somebody else's touch cannot certify a shot. The archive stores only the starting situation, controls, source update and evidence for ranking and retirement. It never uses exam footage or labels.

During GPU practice, similar situations can trigger a suggestion through the existing movement selector. Only new match outcomes contribute to learning. A hit can finish a sequence early after at least four consecutive commands if the same car produces the required result. Reusing an example cannot create another record. Repeating a result protects that example. When all three have repeated successfully, a new record in a distinct situation can compete for the weakest slot. Three confirmed personal failures without an intervening success retire that example. Declined, interrupted and unresolved attempts provide no success or failure evidence. The extra examples stay in practice. Frozen opponents, champion checks and LAN use their own exported libraries.

Skill trends compare the latest 64 practice batches against the same champion with the previous 64 for that mode. Each rate needs at least 30 opportunities in both periods for a comparison. A new champion clears these windows and keeps the saved plays. Practice trends help diagnose weaknesses. Promotion still depends on independent games.

### Adaptive practice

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

### Learning from missed turns

The first 128 accepted steering updates include 512 unobstructed turns and five supervised steps per batch. These steps share the main update's rollback and divergence checks. The checkpoint stores the starting update. When warmup ends, the steering exercises, route comparisons and penalty for deviating from the champion end together. The champion remains a frozen opponent and promotion benchmark. The learner keeps its movements, previous progress and all eight controls.

Every fifth warmup update, a separate GPU field batch compares up to 128 missed ground opportunities. Norm replays the recorded inputs, straight driving, coasting and two alternative turns. An alternative must reach the ball earlier than the available challenge window and avoid a dangerous touch. The original, straight and coast runs must all miss within that window. The winning starting turn and its mirror supply training examples. No instructor controls the car during league matches or LAN play.

### Practice mix and variation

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

### Reading results and champion checks

The [December 29 comparison](LEAGUE_PASS_TRIAL_2026-12-29.md) covers two, three, four and adaptive passes, including results against two frozen opponents. Live training continues with two passes.

For a read-only GPU comparison, run `python league_pairing_probe.py --names champion candidate --pairs 30 --mode 1 --seed 84731` in the practice environment. It accepts 2 to 32 export names and an optional `--champion` path. Each driver plays both colors against the same frozen opponent with matching kickoff sequences. Regulation ties count as draws. Reused layouts limit the independent evidence. This diagnostic has no influence on the separate RocketSim promotion tests.

To compare optimization passes offline, pause the league and run `python league_pass_trial.py trial --seed 3884729 --waves 80` from the practice environment. The output directory must be new. Each run reloads the same checkpoint, including optimizer history. The trial holds the field mix and scheduled learning rate fixed. It measures elapsed training time after the first four batches and saves an export every four batches. Compare both the final drivers and the closest exports to a common elapsed time. Only the temporary directory receives trial data.

The fixed tests divide the direct learning rate by the number of passes and scale the movement selector's rate to keep the same total as two passes. The adaptive test starts with the three-pass rates and allows two to four attempts, subject to the same limits on policy changes. It skips another pass when the last one barely improved the clipped policy objective or when the next step would likely use at least 40% of the hard limit on cumulative change. These signals describe the training batch. Use frozen matches to judge playing strength.

For example, run `python league_pairing_probe.py --folder trial --names before 2-80 3-80 4-80 adaptive-80 --pairs 30 --mode 1 --seed 918341` to check the final exports. Leave the league paused during timing comparisons to avoid competing for GPU time. The trial never promotes a driver or resumes training.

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

### Skill records and sparring partners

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

### Saving and resuming

The autonomous league caps the trainer's private system memory at one third of installed RAM, rounded down to whole GiB with an 8 GiB minimum and a 16 GiB maximum. GPU memory is measured separately for field allocation. The league keeps the same 3 GiB physical RAM reserve, 8 GiB Windows commit reserve, additional startup space for new workers and 3 GiB per-worker limit. The dashboard shows the trainer's private usage and available system memory at the latest checkpoint.

Choose **Pause** and wait for the saved checkpoint before closing the trainer. **Resume league training** restores the learner, optimizer, champion, opponent history and saved comparison results from `competitive/league/training.pt`. GPU matches start fresh. Interrupted comparison games replay from the same seeds. An unexpected shutdown can lose work since the last save.

In that folder, `candidate.pt` is the latest saved learner, `champion.pt` is the frozen champion and `champion.npz` is its lightweight LAN export. The `champions` folder keeps prior champions. Keep the resumable checkpoint with these exports.

### Play on LAN

1. Sign in to Steam. Choose **Play Rocket League** on **Play on LAN** or use [Play Rocket League with Norm.cmd](../Play%20Rocket%20League%20with%20Norm.cmd). The launcher opens offline RLBot mode or reuses a compatible session.
2. In **LAN teams & driver settings**, choose Blue and Orange independently or select **Norm vs Nexto**. Choose a supported size and **Save for next match**.
3. Host LAN Soccar on this PC with built-in bots off. Join a team for a single Norm in an open slot on the less populated side. To watch the selected lineup, spectate with both teams empty for 30 seconds. Humans have priority when joining.
4. **Stop watcher** ends automatic joining and leaves the game and trainer running. The command launcher accepts `--stop` and a read-only `--check`.

**Latest league champion** is the default when published, unless another driver was explicitly selected. All Norm seats keep the same version through the match. A newly promoted champion becomes available at the next match or rematch. An invalid champion export blocks that selection. **Legacy match learner**, **Protected** and **Standard** remain available. LAN results never train the league learner or count toward promotion.

### Watching Norm's brain

Open **Brain** and choose a source. Use **Pause**, the arrow buttons or the timeline to inspect the field, network and controller together. Point to a square for its group and value. Click to pin it and click again to release.

- **Training** samples a learner in one GPU game against Nexto per policy update while watched. The decisions come from the weights used before that update. Each clip plays through its last frame before the newest available clip starts. Intermediate clips are skipped. Pausing or scrubbing holds the current clip. Playback speed affects only the display.
- **LAN** follows the league champion or a legacy learner in a balanced, all-bot game. With auto-refresh on, it shows up to 15 decisions per second. Busy frames may be skipped. Goal replays and demolitions pause new decisions. Commands appear before individual brake pulses. LAN play has no training reward.
- Norm is mint, defends left and attacks right. The top of the map is the driver's left facing upfield. Mint network values are positive and purple values are negative. Activations show network activity and cannot establish intent.

## Legacy Phase 2 match training

The **Match training** tab, Stage 7 branches, performance reports and approval rules below apply only to the earlier match trainer. The Autonomous League uses the full-game schedule and champion checks above. The original **Academy** remains available separately.

### Reading the Match training tab

**Performance trends** opens on Autonomous versus Nexto over 20 completed training games. Choose the learner, opponent, mode, metric and a rolling window of 5, 10, 20 or 50 games. Hover over the chart or focus it and use the arrow keys to inspect a recorded generation. The automatic comparison uses the latest earlier window that shares no games with the current one. Choose another eligible generation under **Compare with**. Percentage changes are in percentage points. Changing the mix of opponents or team sizes can change the result.

A training game can span multiple updates. Its generation marks the update that recorded the final score. Two games ending together both count toward the average. The checkpoint keeps the latest 1,200 detailed results per learner and up to 64 snapshots of Nexto scores. An optional local `match/performance-baselines.json` provides earlier observations of the same run. Those snapshots contain the last 20 score pairs and the total number of Nexto games at the time. They only apply to score metrics against Nexto across all modes. A gap between snapshots supplies no additional games. The chart spaces observations evenly and uses a dashed line across missing history.

Possession share counts stretches of control by either side, available for Autonomous. Kickoff win rate uses judged openings. Shot conversion counts confirmed open-play shots that score without another touch. A missing measurement or a rate with no opportunities shows a dash. **Results by opponent** uses the selected learner, mode and window, with goals averaged per game.

**LAN champion comparison** tracks the independent evaluation. It only compares games once both frozen drivers finish the same matchup. **Paired results by mode** groups those scores by team size and opponent. **Completed comparisons** keeps the latest 32 verdicts across trainer restarts. Training filters leave these results unchanged.

The top row shows the current LAN player separately from the trainer's newest generation. In Stage 7, **Full matches** shows each learner's running games at the last update, its share of decisions played in full matches and the record of finished games. The review line tracks Autonomous. An improved retry means that attempt met its specific recovery criteria. It does not establish a lasting improvement. **Short tests** compares Assisted, Autonomous and Protected on identical unseen starts, each played on both colors with exploration off. The right table shows six 12-second tests against the protected driver. The Nexto table combines up to nine recent pairs of eight-second tests, rotating modes and generations. A tied score counts as a draw even if neither car touched the ball. Check the touches and sample size alongside the goal difference. The short checks never supply training examples. Standard has its own approval process.

The first upgrade freezes the current learner as LAN champion. Every 32 learner updates, six short starts against Protected and, when available, two against Nexto determine who challenges. Changing the nominated branch requires a second win on 12 fresh starts and a kickoff regression check. Either branch can challenge with newer weights. A nomination alone never changes the published driver.

The trainer freezes the challenger and compares both snapshots in five-minute games from the same seeds, as Blue and Orange in 1v1, 2v2 and 3v3 against Protected and, when available, Nexto. Both snapshots include their movement libraries. Each takes 12 games with both opponents or six with Protected alone. The trainer advances one exam game by up to 180 decisions per car per update. This evaluation uses deterministic controls with no training examples, retries or rewards fed to either learner. Completed games and both drivers persist across restarts. An interrupted game restarts on the same seed. A changed opponent lineup starts a new comparison.

Rank each driver by wins minus losses, breaking ties by goal difference. To earn the next LAN slot, the challenger must improve overall, improve in at least two modes and hold or improve its aggregate result against Nexto when available. Ties keep the champion. The live player changes only at a match boundary. The control export keeps the publication generation in the header and the champion generation in the archive comment. Older clients can load the same arrays but show the publication number until the bot process restarts.

Expand **Learner controls** for sources, example uses, shots, saves and button differences. Button differences compare Assisted to its protected proposal on the very same frame. They exclude analog adjustments. **Standard performance** holds the separate approval tests. The remaining sections cover recent games, planning, full-speed opponents, skill selection and replay samples.

For a read-only comparison of the published learner, Protected and Standard, run `python match_learner_probe.py --sizes 1 2 3 --seconds 10` in the neural environment from the practice directory. Use the same seed and openings for repeat comparisons and fresh seeds for confirmation.

### Stage 7 control learning

#### Assisted

- Assisted can change every analog axis and all three buttons. The protected driver supplies a proposed command and remains frozen. Only fresh simulation trajectories update the learner through reinforcement learning.
- During initial collection, brief generated games and eligible replay or LAN starts can provide practice. After initial collection, both learners use the full-match schedule below.
- Successful plays against Assisted during initial collection and retries can supply additional examples. The learner sees the field, control history and protected proposal as they were at decision time. Later outcomes qualify the example. Unavailable inputs are masked for imitation. Each update can reuse up to 32 examples from Nexto and 16 from Standard.
- Standard can receive up to eight tactical labels per update from successful learner plays that took a different action. It never copies exploratory steering or treats the learner's trajectory as its own. Several decisions can come from one play. A count of examples measures practice volume. Use the paired scores to assess improvement.
- The independent weights, optimizer, protected foundation, counters and recent Nexto test history resume with the match checkpoint. Its two banks of 192 examples and queue of 12 mistakes stay in memory and refill after a restart.

#### Autonomous

The autonomous network starts with 6,144 examples of the protected driver's decisions. Training collects these from ordinary assisted simulations and removes the proposal and previous tactic from the input. If practice stops during this initial collection, the examples are collected again. The first fit runs once. Subsequent saves retain the separate weights, optimizer and progress.

Autonomous chooses throttle including reverse and braking, steering, pitch, yaw, roll, jump, boost and powerslide directly at 15 Hz. It holds the decision over eight physics ticks with fractional braking. The network can observe predictions, roles, other cars, the clock and score. At each step a small neural network can choose an available movement, correct all eight inputs, interrupt it or let the original policy drive independently. Training samples the choice and corrections. Tests and LAN play use deterministic actions. The Brain panel shows the original network's hidden layers and the selected controller's final command and conditional probabilities.

Initial instruction fades over 256 updates. A separate library holds up to 64 verified eight-decision sequences. It records the approach to a shot, save, completed pass, controlled advance or pressure win. Up to three consecutive sequences can come from one successful play. Eligibility checks exclude failed outcomes and kickoff run-ups. Controls retain their original precision. A new ball contact, unexpected change in trajectory or a decision to drive independently can cancel the rest of a sequence.

- Sources include Autonomous, Assisted, successful protected retakes and observed Nexto plays from regulation training. Evaluation games supply no examples. Replay and LAN positions supply physical starting states. Their recorded players' buttons are never inferred from the outcome.
- Up to 128 saved labels per update teach fine controls. Guidance fades by a quarter after each successful matched assessment against Assisted. The comparison checks match result, concessions, touches and productive actions. Regression restores instruction. The movement library remains available at any guidance weight. A sequence needs a close match on car state and ball motion. When no sequence fits in open play, the frozen Academy driver can propose a move for the current situation. The neural selector can accept, adjust or decline it. The dashboard counts these Academy decisions separately from saved sequences and independent controls.
- PPO credits the choice and the controls actually sampled on that branch. It checks the joint probability change over the whole batch, opening decisions and movement opportunities. Demonstrations never count as independent wins or as the learner's own actions. The selector, optimizer and verified library resume with the match checkpoint. Older checkpoints acquire the new branch without resetting the existing policy.
- The selector favors continuing an active move for four decisions, or through a timed mechanic. Contact, a changed trajectory, a new threat or a role change can reopen the decision. The learner can interrupt at any step. When it skips a jump or replaces a timed plan the Academy replans from the actual controls. Small corrections stay precise and the full range is still available. Conditional exploration cannot favor one branch solely because its analog commands have greater variance.
- Retrieval compares ball and intercept geometry relative to the car, momentum, opponent pressure, field boundaries and role. Within each source and outcome group the bank replaces repeated situations before uncommon ones.
- **Learner controls** separates saved sequences offered, started, finished and interrupted from individual decisions. Direct control lessons give extra weight to rare button presses and releases using the last executed command. The timing table checks independent presses, releases and extra presses against the current verified examples, without the selector. These are training diagnostics. Only separate full games can earn the LAN spot.

Both learners have continuous signed throttle, steering, pitch, yaw and roll. Negative throttle brakes while moving forward and can reverse the car. The physics controller pulses partial braking over 120 Hz ticks. Jump, boost and powerslide are independent on/off controls. Fine input resolution and the ability to choose good inputs in a game are measured separately.

#### Autonomous match priorities

Autonomous learns to protect its goal, deny opponents the ball and score or set up goals. These incentives apply to both live training fields and retries. All seats receive -5 for a concession and +4.5 for a team goal. The final match result adds +2 for a win or -2 for a loss. An eight-second retry never awards a match win. Team credit continues through a demolition. Autonomous has no standalone payment for a boost pickup, landing or raw touch.

- When a ball is on course for the net, the team sees the time to goal and the best available intercept through the reward for changing danger. Holding the same position pays nothing repeatedly. A confirmed save earns the blocking decision +0.65. Steering the ball onto one's own net cannot set up this bonus.
- A new opponent possession costs the team 0.18 once. A simultaneous contest or a block within two more decisions does not concede possession. A pressure win or verified recovery can earn +0.12 once per possession. A recovery requires control for three decisions or a verified shot, save or pass.
- The first confirmed shot and completed pass per possession pay +0.24 and +0.09. When a verified shot scores, the shooter and the teammate who supplied the final directed pass can each earn +0.55 at the original decisions. A solo setup or interrupted pass cannot claim an assist. Individual credit reaches back up to 42 decisions (2.8 seconds).
- **Learner controls** shows these team results for Autonomous from the generation where tracking began, including games in progress. This excludes tests, retries and older games.

#### Ball prediction

Every Assisted and Autonomous decision in simulation and LAN play uses a fresh three-second RocketSim prediction from observed ball position, velocity and spin. The path includes floor, wall and backboard collisions. Cars on the same field share up to 90 positions at 30 Hz, stopping on a goal. A changed ball state replaces the trajectory at the next decision (15 Hz). The network gets four time samples and per-car intercepts. Pressure estimates and possible post-contact paths stay separate because the future controls of the other cars are unknown.

#### Learner kickoffs

Both learners see their rank by spawn distance, with team-relative left breaking ties. Autonomous can use five launch sequences from the protected Academy driver. Before any can be offered, all five must reach a stationary ball within three seconds and send it upfield in simulation at the learner's control rate. Only the designated taker gets a launch proposal. It expires on contact or interruption. Assisted uses fine analog corrections around the Academy run-up for the first car. The full range and all three buttons remain available. The optimizer separately checks how much the policy changes on those opening decisions so open-play samples cannot dilute the check.

Full games and Nexto tests use unmodified opponents. When retrying a kickoff against Standard or Protected, the opposing taker can launch up to seven physics ticks later and vary its diagonal approach. During the approach, pad pickups, landings and empty boost presses carry no separate reward. The opening decision receives feedback from the actual goal or, after 1.2 seconds, shot danger, possession, field position and the predicted next contest. A poor outcome after going unchallenged costs the taker more the farther they were from the ball. The team shares a smaller outcome signal. Touching first earns no bonus.

**Learner controls** shows a separate check against simulated Nexto on six fresh kickoffs per driver, one spawn in each mode on both colors. First touches use the physics clock. Unanswered means Nexto hit first and Norm's team had no contact within 150 ms. The advantage counts are estimates of the resulting play, separate from match wins. A confirmed LAN switch is held back if the challenger has at least four more disadvantages and four more unanswered kickoffs than the current driver on that same check. Both keep learning. This check compares the two drivers at selection time and does not freeze updates within one driver.

#### Full matches

Once Autonomous starts playing, each learner spends at least 85% of its training decisions in continuous five-minute games. A decision is one car acting at 15 Hz. This share is tracked separately for each learner. Standard has its own shorter tactical training schedule, replay samples and approval tests.

Each learner runs two games at once with six or more available workers, otherwise one. Games rotate through 1v1, 2v2 and 3v3 on both colors against a frozen copy of the learner, Protected, Standard and full-speed Nexto when available. An opponent keeps the same weights until the final whistle. The learner updates during the game. Training scores, including the rolling record of up to 20 completed games against Nexto, stay separate from the tests that select the LAN driver.

Updates normally collect about 18 simulated seconds at a time, waiting for unresolved contacts and kickoffs. The arena, score, clock, car histories and opponents continue across updates. The value estimate for the next state carries future credit across a boundary. A goal, overtime restart or final whistle ends the trajectory. A demolition also ends the affected Assisted trajectory. A checkpoint retains learned weights, optimizer state, decision counts and finished scores. Unfinished arenas and retry queues live in memory and start fresh after a trainer restart.

Each learner can retry at most one of its own problems per update, for up to eight seconds, within the remaining 15% budget. A lost kickoff restores the spawn. A giveaway, own goal or concession can rewind one to three seconds before the relevant play. A rare, fast change of ball direction near a learner can also trigger review even without a goal. Rarity uses recent ball position, height, direction, speed and team size. Both sides choose new actions from the original physical situation, score and clock against the same type of opponent. Retries cannot generate more retries.

Missed attacks include a reachable chance that Norm drives past and a shot sent wide. When both kinds are queued, one in three available retries prioritizes missed attacks. An attack retry needs a verified open-play shot in the first three seconds without a giveaway, own goal or concession. The dashboard counts these within total retries. Creating a threat against one's own team and then blocking it cannot earn a save demonstration.

On the first failed retry against an external opponent, the protected driver can try the same start and opponent. Only a verified improvement can supply examples. The original failure stays in the review queue until Norm solves it or it expires. A stalled kickoff also enters review. Every eighth update can use the short practice slot for a fresh LAN or replay position, alternating sources when available. A higher replay weight increases the chance of selection.

A kickoff retry must win an advantage with a real touch. Other recoveries need a save, a pressure win, possession, a completed pass, a shot or a goal with open-play contact. A concession, own-goal touch or giveaway disqualifies the attempt. Success retires the position. Each queue holds up to 32 problems, with at most three tries per entry and expiry after 64 updates.

The 5:00 clock waits for kickoff contact. Goals update the score and lead to new kickoffs. At zero the ball stays live until a goal or ground contact. A tie starts sudden-death overtime. To bound simulation time, the clock unfreezes after 15 seconds on an untouched kickoff or 120 seconds of combined kickoff waits. The final airborne play can extend regulation by up to 60 seconds, and overtime ends in a draw after five minutes without a goal. The dashboard flags a clock limit when one is reached.

### How Norm learns

- On startup, Norm validates all 84 level-seven certificates and checks a shared read-only motor export against the source weights. Any mismatch stops the run. The export stays under `match/skills`. The trainer never rewrites Academy files.
- Each car gets a separate history and motor controller. The current model has 865 inputs. It combines the original 197 features, 608 field observations, 16 team rotation signals, 32 estimates of available plays and 12 boost route features. These describe a small and a large pad by availability, relative position, alignment, detour cost and distance. Norm can reconsider a route as soon as a car takes the pad. Rotation inputs are zero during kickoffs and solo play. Together the inputs cover all 34 boost pads, ball spin, the full pose and angular velocity of every car, estimated arrival points and times, pressure and possible post-contact paths. The unopposed ball forecast samples 0.4, 0.9, 1.6 and 2.6 seconds ahead when play permits. It has no drill key or scripted solution. It normally chooses every four or five motor frames. Near a challenge it can choose again after two frames. Touches, threats and handoffs can interrupt the wait. At kickoff the closest teammate goes, with team-relative left breaking ties.
- The selector observes each car at 15 Hz, including between choices. Six time intervals summarize up to 15 seconds of the current play. Anonymous tendencies such as pressure, retreat, boost use and time in the air follow each player through changes in arrival order. Goals clear the play sequence and preserve player tendencies until the game ends. Replays use only available earlier frames from the same clip. **What Norm could see** reports input coverage, which measures what was available to the model. Separate benchmarks measure results.
- On resume, older checkpoints keep their match weights, optimizer history, Academy certificates, generation, stage, replay cursor and frozen opponents. The trainer stores the last pre-upgrade model inside the checkpoint for direct comparisons. New projection weights start at zero. Planning changes choices and targets immediately. The rolling practice sample restarts with the new scoring rules. The Stage 6 pass count restarts only when upgrading from the original proximity measure.
- At 15 Hz the cars use the same visible field to choose who should challenge. A car in control keeps priority. Small arrival-time changes preserve a credible approach, and a turn away, a deflection or an urgent save can free the next car to go. The second car looks for an open pass with cover behind it. The third protects against a counterattack. In doubles the second car covers both responsibilities. A handoff interrupts a held tactic and can trigger braking or a wide exit after any active jump sequence. The current model learns from these rotation signals. Older frozen opponents keep their own controls.
- Before picking a skill, Norm compares possible shots, controlled touches, passes, clears and boost detours. He estimates how long the ball would travel and whether other cars could intercept the route. The selector and value estimator now learn from the same 32 lane features as the execution layer. Replay examples reconstruct the lanes from the decision frame. In 1v1 and 2v2 the first car can account for crossing velocity, hold a goal-side position for a likely return and pick up boost along a long approach. A diagonal travel dodge requires enough space to land. In 3v3 the first car keeps a more conservative approach while checking whether a cross will drop into a clear shooting lane. All modes reconsider the choice when a reachable low touch, aerial or lost race changes the play. A player with close control, time and a safe carry lane gets extra encouragement to keep possession when a defender covers the shot. All modes learn the lane projection and use verified outcomes. They use only visible information and approximate trajectories. A selection reflects an attempt.
- Norm compares arrival times before taking a position. When a grounded driver has a clear run, he tests one possible touch in a separate RocketSim field. He checks the resulting shot angle, pass arrival and crossing defenders. The network gets the threat estimate in its existing defensive pressure input. Turning away, missing or losing the race changes the read. A forecast can prompt early positioning. The ball must actually be heading in before the emergency save takes priority.
- The keeper checks the ball’s path with spin and bounces up to three seconds ahead. One defender gets the assignment based on the time and space available to turn, drive and jump. Close to goal, that car tests short sequences including braking, reversing, jumping and dodging. A simulated touch that still goes in fails the check. The other cars keep their support assignments. These trials assume no intervening hits, so a change in trajectory triggers a fresh decision.
- A supporting car can brake and wait in its lane. With low boost Norm checks available pads on the way and can link travel dodges after landing on a clear stretch. At kickoff he uses the calibrated timing for his spawn and releases the opening controls once the ball moves.
- To test saves with the current export, run `python match_save_probe.py --count 144 --seed 684610` in the practice environment. Add `--approach` to start before the shooter touches the ball. Each group of six covers both teams in singles, doubles and triples. The shot must score on an unguarded net. A save requires a touch and a clear goal through three more seconds after the expected scoring time. This probe measures specific situations separately from match results.
- Normal and fast aerials overlap in the selector, including when a teacher's shot is labeled as a normal aerial. Before launching for a high ball, the car checks its runway, fuel and the closest opponent's arrival. It tracks the chosen contact through the jump, release and second press, accounting for the impulses still to come. A touch, substantial deflection, new threat or unreachable path can end the climb.
- A learned execution layer uses the tactical state, chosen skill and 32 plan features to adjust lateral aim, ball lead, approach speed, steering, takeoff or dodge timing, pitch, yaw, roll and boost timing. During practice Norm tries bounded variations and learns from the joint probability of the skill and corrections. Benchmarks use deterministic actions. Corrections start from the original motor command on every tick, protecting kickoff assignments and jump sequences. Frozen models from before this upgrade keep their original behavior. Academy certificates remain read-only.
- A direct connection from 16 car-relative motion features to the nine execution controls learns from timing, speed, lateral drift and the size of a projected miss. It starts at zero on upgrade. A first car can time a jump and optional second press for a low airborne contact. Long, clear runs can use a forward dodge when boost is low. This is a straight travel dodge, distinct from a diagonal speed flip. Committed sequences recheck the play at 120 Hz. Previous champions keep their original controller.
- **First touches** tests short approaches in an isolated RocketSim field. On a low ball, the first car can check a grounded contact or an imminent jump and dodge. When two steering choices miss on opposite sides, Norm can test up to three intermediate angles. The controller keeps checking the actual play at 15 Hz. It never replays another driver's inputs.
- After each candidate hit, Norm projects the other cars forward and estimates who can reach the outgoing ball. He checks the next shooting angle from the center and both sides of goal. Carry and pass estimates include the next opening and the momentum of a closing defender. With cover behind, the second car in triples may run to the far side for a cross. Other cars can change their minds or block an attempt. These estimates help choose actions and never count as successful touches.
- For a matched comparison in the neural environment run `python match_attack_probe.py --baseline 34817c7 --rounds 2 --seconds 8 --seed 871005` from the practice directory. This freezes the latest weights for both controllers, uses full-speed Nexto and ends each window on the first goal. Open play and contested finishes are reported separately. Two touches in one attacking possession can qualify as a continued attack even if the outcome rules find no controlled pass or setup. These local tests never update the training checkpoint or decide promotion.
- The new ranking layer starts at zero. Only an observed impact during the selected command can supply a training example. A verified shot, sustained carry or controlled directional setup counts once. An unsuccessful touch expires after 42 motor intervals or a goal. Unresolved examples at the simulation time limit are discarded. The dashboard separates virtual trials from actual outcomes. The cumulative example count includes training rehearsals. Evaluation games never train the model.
- A normal update schedules twelve practice games. The trainer runs up to twelve simulation workers and limits them to nine during confirmed LAN play, including matches between two other bots. In-flight games finish normally and the Nexto teacher stays in the parent process. The memory check can start a smaller pool and restore the full pool between updates once enough memory is available outside LAN play. Concurrency changes leave the training and evaluation schedules intact. The dashboard shows the current limit. Norm's Academy motor models read the game 15 times per second. Steering, pedals, jump timing and aerial alignment can be corrected at each of the 120 physics ticks per second. A 25% brake request uses two brake pulses per eight ticks while the car is moving against the pedal. At rest, the pedal controls forward or reverse thrust directly. All Norm cars share this behavior, including frozen opponents. The dashboard reports model inference time and actual brake pulses separately. PyTorch updates the selector, execution layer and value estimate on CUDA when available. One generation means one batch of games and four optimizer steps. G0 is the original match baseline. Match generations start separately from Academy generations.
- Rewards emphasize goals, concessions and final score. Smaller terms cover territorial progress, races, possession, recovery, double commits and boost. Open-play shot credit requires the ball to travel toward the net for at least 300 field units along the pitch or to score. Saves require the threat to stay cleared. A controlled carry or useful follow-up earns possession credit. A directional transfer to a teammate can earn pass credit. The dashboard tracks shots from a setup, carry or pass. The preceding touch earns extra credit only after a verified shot. A turnover that creates a countershot costs more than a routine giveaway. A useful reception also credits the receiver’s supporting decision when the ball was released. Giving the ball straight to an opponent can cost points. Shot, save and pass classifications are estimates. Goals come from RocketSim. Kickoff shots count separately after an untouched goal or at least three clean motor intervals and 1,000 units of forward travel while still aimed at goal. Delayed outcomes within 42 motor steps go to the original touch, and later frames never enter that decision's observation.
- From stage 2, two of twelve practice fields start with a cross or cutback against live opponents. Headings are screened to discourage scoring by coasting or boosting straight ahead. The game then continues normally. The dashboard counts at most one attacking touch, verified shot and goal per start in the first five seconds. The chance ends on opponent contact, a goal or a restart. In Stage 7 roughly 30% of the Nexto practice games swap starts with a finishing field. These games provide learning examples and count toward practice volume. They stay out of approval, stage and difficulty tests.
- In Stage 7 another two of the twelve fields practice building an attack from midfield, drawing a defender or entering from the wing. Before starting, the simulator rejects accidental touches from coasting or driving straight and shots that score on an empty field. About 20% of Nexto practice windows start with one of these situations. They count toward practice only. The regular five-minute games, difficulty tests and promotion checks keep their original starts.
- A verified shot can credit one earlier setup in addition to the final setup. Norm can also earn a small bonus for beating a closing defender and retaining control or taking a verified shot, or for maintaining control into scoring range. The last two outcomes share one bonus per possession. The dashboard shows these outcomes separately and splits full-speed Nexto results at the first checkpoint with the new attack rules.
- Each team size has seven Nexto practice tiers. Added control delay starts at 400 ms and decreases by one motor interval per tier to zero. Norm moves up with at least six wins, two more wins than losses and a positive goal difference over 24 games at that tier. Eight more losses than wins with a negative goal difference move him down. One in five scheduled encounters uses full speed in stages 1 to 6. In Stage 7 the share rises to two in five on the same worker. Full-speed games only count toward tier changes at the highest difficulty. All Nexto benchmarks run at full speed.
- **Learning from Nexto** counts examples collected in full-speed practice only. A pressure win, controlled possession, shot, pass, pad pickup or save can supply several decisions leading up to the result. The tactical labels are estimates. The learner sees only information available at the decision. It ignores kickoffs, unavailable choices and mismatched boost routes. It can also learn small, feasible steering and throttle corrections on the ground. No opponent weights enter Norm's model.
- The checkpoint keeps up to 4,096 numeric examples, with no raw games. Each update draws up to 64, giving less common skills and modes extra weight. The main reinforcement update still learns from match outcomes. Forced orders with no adjustable controls train the value estimate only. Human and Nexto examples use the same available actions and tactical preferences as the live policy.
- **Playing the same situation** gives Norm an earlier position from a successful full-speed practice play. He takes over Nexto's side 0.8 to 1.2 seconds before the touch, with the original ball motion, car states and pad timers. All cars make fresh decisions. The opponent alternates among a rushing controller, the champion and the current match model. The worker pool runs up to three extra four-second attempts per update. Their actions and real outcomes enter the training update. They stay out of ordinary game counts, difficulty changes and approval. The dashboard counts each outcome once per attempt. Up to 12 pending positions per mode live only in memory and expire when the trainer stops.
- A follow-up requires a controlled second contact after at least 350 units of forward travel and another 120 units of progress while maintaining control. It shares a capped reward with pressure and possession. An opponent who settles a loose ball or turns a deflection into a countershot within eight intervals can confirm a delayed giveaway.
- A pressure win needs an active approach against a nearby rival, added forward speed and over 250 units of progress after five clear motor intervals. A retouch or goal cancels the pressure bonus. A later possession award only pays the difference. Shots and saves have their own outcome checks.
- **Pressure practice** revisits one successful Nexto approach from both sides in Stage 7 when a full-speed field has a prior scene available. Each role gets up to four seconds against fresh full-speed decisions. These attempts train the policy and stay separate from ordinary results, promotion and difficulty. The dashboard reports verified outcomes once per attempt. The last batch's action-selection weights target a 20% share for full-speed Nexto or 13% for delayed Nexto. Larger natural shares stay intact. Weighting requires 24 trainable decisions and caps relative weight at four times a normal decision. Forced actions receive no policy weight.
- **Against full-speed Nexto** reports the latest 12 ordinary Stage 7 checks by mode, split at the latest training update baseline. Each check contains four 45-second games. Practice, approval matches and paired tests stay separate. The dashboard distinguishes new examples from repeated training samples.
- Anonymous replay windows provide additional inferred tactical examples. A small local cache is supplemented by on-demand reading of the configured replay archives. The selected frame and its available history supply the observation. Later frames only help label the play. Pro, SSL and other elite examples carry weights of 1, 0.95 and 0.65. Unknown ranks use the lower weight. Held-out recordings stay outside learning. Sample counts include repeats and the archive cursor counts entries, including repeated passes. No replay files are copied into the checkpoint or uploaded.
- `match/training.pt` contains the online policy, optimizer, frozen champion, up to four earlier champions, replay cursor and bounded metrics. A completed generation or evaluation replaces it atomically. **Stop training** finishes the in-flight batch or evaluation. **Start training** restores the checkpoint. If the process fails, inspect `logs/match.log` and resume after fixing the cause.

### What counts as progress

Every 32 updates, a deterministic candidate faces the frozen champion and a rotating scripted opponent in 24 fresh short tests with side swaps. Norm needs two consecutive passes, at least an even win-loss record and goal difference against the champion, at most 1% of control intervals with an update over 8.33 ms, and a successful rotating Academy spot check. That check uses 18 new starts and a fresh 108-start recheck after any miss, with a 98% threshold. Tests never enter training batches. Benchmark physics disables demolitions to keep respawns from changing the comparison. Training permits them.

| Stage | Mode | Additional requirement |
| --- | --- | --- |
| 1. Reading the play | 1v1 | Touch the ball outside kickoff in at least 12 of 24 games |
| 2. Deciding under pressure | 1v1 | Make a shot or save in at least 8 games |
| 3. Linking skills | 1v1 | Link touches with a change of skill before an opposing touch in at least 4 games |
| 4. Competitive play | 1v1 | Win at least 8 games and finish with a positive goal difference |
| 5. Teamwork | 2v2 | Link touches between teammates in at least 4 games and finish at least even on goals |
| 6. Rotations | 3v3 | Meet the team requirement and limit simultaneous challenges for the same ball to at most 1% of open play |
| 7. Continuous competition | All three | Change mode every 32 updates and keep evaluating |

The **Team rotations** panel measures proximity and double commits separately. One sample covers a whole team at a motor update outside kickoff. Proximity means at least two active teammates within 730 units of the ball. Double commits additionally require overlapping attempts at the same reachable contact, estimated from possession, closing speed, alignment, predicted impact positions and arrival times. Only the extra challengers receive the cost on their preceding actions. Goals and concessions remain shared. Stage 6 combines the 12 frozen and 12 scripted test games by open-play sample count. Older proximity-only tests stay outside this calculation.

Short scrimmages last 12 to 45 seconds. From stage 4, every sixteenth update includes a five-minute game from kickoff with score and clock carried through restarts. The dashboard separates practice from held-out tests.

A new champion also needs a positive goal difference and at least two more wins than losses in both 12 head-to-head tests and 24 fresh confirmation tests. Candidate and incumbent then face 24 identical Nexto starts of 16 seconds each, with no regression in goal difference or wins minus losses. In Stage 7, confirmation and paired Nexto tests each include eight games per mode. A candidate must also stay within one goal of goal difference and one net win in each mode, measured head-to-head in confirmation and relative to the champion on matched Nexto starts. The ordinary four-game Nexto screen is informational. Its opening situations and the scripted opponents rotate within each mode. The original G0 weights remain in the checkpoint. Approvals from the shorter screen stay available as sparring opponents until replaced. Approval stays on hold if the verified local Nexto opponent is unavailable. These small tests guide training and cannot establish competitive rank or guarantee improvement over stronger opponents.

## Norm Academy

Academy mode starts with a randomly initialized driving network and uses its own `academy` folder inside the practice data directory. It never imports weights from the old match policy or replay library. The dashboard's **Training roadmap** lists all 84 skills, their measurements and the current position in the sequence. Ground driving comes first. The other 83 exercises unlock one at a time. These policies are for offline practice. Completing isolated exercises does not establish match performance.

When `academy/enabled` exists, **Start Norm Practice** opens the dashboard and resumes an unfinished lesson. It leaves replay processing, the old trainer, match evaluation and automatic LAN joins paused. **Stop training** lets the current driving generation finish. During later skills it can discard a partial batch and resume the last complete checkpoint. **Start training** resumes the same run. After all skills pass, the launcher opens the dashboard and leaves the trainer idle unless match training is enabled. Earlier player reports, replays and model files stay on disk.

### Practice rewards

**Average practice reward** describes the unmodified policy on the latest practice starts before the weight update. The same starts are repeated with alternative decisions. Only the first run can advance practice difficulty. Neither run counts as an exam.

| Component | Usual maximum | Final driving maximum | Measurement |
| --- | ---: | ---: | --- |
| Completion | 40 | 60 | Full maneuver inside the current limits |
| Precision | 30 | 5 | `maximum × exp(−slope × error / current tolerance)` |
| Speed | 15 | 15 | 12 points at instructor pace in driving or at the drill deadline in mechanics, up to 3 extra for faster execution |
| Efficiency | 10 | 10 | Progress along the driving route or distance relative to boost spent |
| Stability | 5 | 10 | Speed margin across the hold or smoothness of rotation. Final driving adds 5 points for an uninterrupted first hold on a passing stop. |

Slope rises from 1 to 2 across seven levels. A failure can receive only a quarter of the precision and efficiency points, at most 3.75 points in final driving and 10 elsewhere. Mechanic attempts without active progress receive zero. A valid execution always scores higher than a failure. Reward guides updates while independent physical tests control advancement. Compare practice rewards only within the same scoring profile.

Every qualifying attempt must meet **completion, precision, speed, efficiency and stability together**. The dashboard reports each requirement on completed maneuvers as a count out of all starts. A result of 98% in each column can still fall short if different attempts miss different requirements. Only joint passes count toward practice progress, development, exams, retests and graduation. On resume, an unfinished level with older scores keeps its weights, optimizer, practice count and completed levels. Norm measures the current policy again before taking fresh exams.

**Training emphasis** shows the relative priorities Norm uses when comparing practice plays. Norm divides each component by its own maximum, including the separate final driving limits. Each category starts with 10% of the priority. The other 50% follows the distance to each maximum, with a small allowance for nearly perfect batches. Each update blends one eighth of the new estimate with seven eighths of the previous priorities. A new level starts fresh. Only Norm's original practice attempts set priorities. Alternatives, demonstrations and test results cannot set their own weights.

The same emphasis applies to every alternative for that batch. A full pass always wins over a miss. Among passing plays, improving a weaker category counts more than the same incremental gain near its ceiling. Mechanics compare the full range of the three bonus speed points after the deadline check. Stronger verified repairs of Norm's own misses receive more sampling weight. These percentages describe the comparison. The number of examples and optimizer steps depends on the available evidence. The scorecard still reports actual points and the number of retries that earned more points.

When an instructor or learner regularly completes a mechanic but falls short on precision, practice can try up to four small corrections to the steering or yaw before contact. This requires at least four batches of recent evidence at the same level and either a stall or a completed practice quota. The trainer can test Norm's own line on up to six fresh starts per batch. A successful correction teaches one control and gives no extra practice credit.

### Execution quality

The card follows the most recent development assessment and identifies its generation. Its thresholds are the level's test limits. The practice replay can come from another generation and may use a wider tolerance while the level is still tightening.

**Trajectory reads** requires moving toward the side wall before the ball reverses, reaching the rebound within 2.3 seconds and sending it upfield above 350 uu/s. The ball must move at least 175 uu upfield in two thirds of a second and keep moving forward. Precision measures the return angle toward goal center at impact. A goal is optional in this defensive drill.

Norm learns the approach, steering response and jump timing from at least 24 distinct, qualifying first-choice demonstrations. The instructor and learner use the same physics to preview candidate contacts on a separate field. Norm starts from his own saved estimates, steers from the observed bounce and can slow down for a high return off the curved wall. Assessment freezes those estimates. Only the real play with the other cars present earns credit.

**Wave dash** splits each 24-start practice batch into 12 rolling ground starts and 12 airborne descents. From the ground, Norm must jump within 0.55 seconds and release the button in flight. Both starts require an active nose lift, a forward dodge just before touchdown, a speed gain and a stable landing. The simulator measures travel direction after landing. The instructor supplies examples during practice. Norm chooses all inputs on his own assessment runs.

Execution quality and exam results show ground and airborne passes separately. Both must reach the level's overall pass rate in each assessment. At the final standard that means at least 147 of 150 per start type in development and retests, and 294 of 300 per type in each mastery and randomized graduation exam. The existing difficulty and precision requirements still apply.

**Speed flip** requires a diagonal dodge, a prompt pitch cancel and a supersonic run. Norm must then stay on the wheels for seven consecutive samples at 1,800 uu/s or faster upfield. After the first tire contact, the largest travel angle away from upfield counts against the precision limit. A late swerve can fail a run that looked straight at touchdown.

The Speed Flip policy learns how much to steer from heading and turn rate, how long to accelerate from entry speed, and how to control the car in flight and through landing from its observed motion. This calibration uses successful practice demonstrations that meet the current quality limits. It activates after 48 qualifying examples and stays with the saved skill. The base network handles unfamiliar motions. Fresh Level 7 practice also revisits faster approaches from earlier levels. Exams never provide calibration examples.

**Kickoff** trains the closest player, with team-relative left breaking ties. Norm learns the approach for each legal spawn from verified practice. The learned controls apply to familiar car positions, orientations and velocities while the ball is waiting at center. The base network handles unfamiliar states and the play after contact. Higher difficulty increases the chance of an immediate challenge. The grader checks first-touch order within a decision, measures direction on the opening hit and follows the opponent's reply for 0.39 seconds. A teammate cannot rescue a failed kickoff.

**Boost management** varies initial fuel and speed. Norm must turn toward the ball, accelerate with boost, stop burning before contact, spend at most 13 points and retain at least 18. Verified practice teaches continuous steering, burst duration and a reserve limit. The network decides when to boost. A pickup does not extend the original spending allowance.

**Small boost pads** alternates between two starting sections of the central route, varying entry speed, offset and heading. Norm must steer inward, collect two or three assigned pads in order on the ground, avoid large pads and finish moving upfield with fuel left. A shove invalidates the run. The precision measurement uses the approach line at the final assigned pickup only.

**Pacing and Ball control** learn separate steering responses and closing speeds before and after an actual touch. The instructor matches the ball's lateral motion and meters braking as the gap closes. Norm calibrates these controls from qualifying practice only. Each car tracks its own contacts when several arenas run together. An overly hard first touch appears as a failed measurement in Execution Quality.

**Ground shooting** aims for the center of the opponent's goal. Norm learns how to steer into a rolling ball from qualifying practice. A physics planner uses his observed position, speed and ball motion to compare approaches. In the actual attempt he has to beat the other cars to the ball, adjust his steering and drive through contact without jumping. The grader tracks the ball with spin for up to six seconds in an empty arena. The whole ball must cross the line directly. Floor bounces count, while banks off the walls, posts or crossbar do not.

The practice replay marks the attacking goal. At contact, the car and input recording ends and the replay continues with the same unopposed ball flight used for grading. “Would score” describes the ball's path. The drill also checks the approach, speed, precision, efficiency and stability. A disqualified finish includes the reason for the miss.

**Ball outcomes throughout the Academy.** Every lesson has an explicit outcome policy in `academy_ball.py`. A regression test checks that the policies cover the curriculum exactly once. The same episode code grades learner attempts, instructor demonstrations, practice retries and frozen tests. The car must perform the required maneuver and the ball must achieve the intended result.

- **Shooting** requires Norm to drive or fly into the finish at ≥600 uu/s and change the horizontal ball velocity by ≥500 uu/s, except for the chip follow-up below. Every scoring mechanic also checks who made contact. Another car touching the shot invalidates it. For scoring mechanics outside the Shooting section the corresponding minimums are 350 and 250 uu/s. Each drill keeps its own movement, contact and ball-speed requirements.
- **Hit direction** targets the open 30° lane opposite the defender. Norm must send the ball more than 750 uu/s upfield. The grade measures the angle at 1,200 uu of actual travel upfield, then follows the same shot into the open half of the net.
- **Shot placement** targets a point 550 uu to the open side of goal center. Placement, power, flip and hook shots require at least 1,000 uu/s of goalward ball speed, a clean trajectory through the opening and an actual goal with other cars present. A later rebound off the post or crossbar cannot rescue a miss.
- **Chip and Shoot** starts wide of goal. A first pop that would score on its own within six seconds, including rebounds, fails. Norm must chase the ball and change its velocity by ≥350 uu/s on a separate hit, including ≥220 uu/s of horizontal change. The shot must travel forward at over 1,150 uu/s and score directly.
- **Rebounds and redirects** require the prescribed sequence before a goal can count. The grader simulates the final strike with spin and checks the full goal opening. Wall and backboard maneuvers keep their required setup contacts.
- **Launches, challenges and clearances** require the ball to travel the specified distance. A save checks that the incoming shot would have scored and that the intervention leaves the goal safe. Passes require a real reception or a completed solo bank and follow-up.
- **Possession** uses the observed carry or hold. For airborne exits, bounce dribbles and resets the grader also tests whether the free ball stays within reach of the car’s unaccelerated path over 0.2 seconds. This is an estimate of reachability. There is no simulated extra touch.

When the drill ends at impact the dashboard identifies the unopposed continuation and stops showing car inputs. These ball-only checks isolate the effect of a touch. The full-field drills continue showing all cars. Skills such as wave dashes and recoveries have no scoring touch and keep their own movement requirements.

**Learning the shot.** In single-strike goal drills, practice retries and imitation learning use the approach through the input that struck the ball. The full field still runs until the outcome is known. Multi-touch sequences, team plays and air dribble bumps retain their follow-through. If the instructor consistently outperforms Norm after a mechanics practice quota, training gives extra weight to a single differing control when both cars faced the same observation and the demonstration passed.

Power, flip and hook shots learn separate steering fits for different turning, boost and jump timings. Chip and Shoot learns how to pop the ball and chase it for a separate strike. These planners need at least 24 distinct qualifying first-choice demonstrations per lesson. They forecast their own controls in isolated physics from the observed start. The forecasts omit defenders. The real attempt still determines the grade, including blocks, missed finishes, speed, efficiency, stability and precision. Assessment runs freeze these fits and never supply demonstrations.

**Defense, Save and Low boost save** teach Norm to intercept an incoming shot and clear toward the nearer wing at 45°. The target side depends on the ball's position just before the hit. Academy varies the launch distance and defender's lateral run to leave space to turn into the shot. The learner fits separate steering estimates for steady turns, straightening and countersteering. It starts forecasting these approaches after 24 distinct first-choice demonstrations per lesson that meet the practice requirements and land within 2° of the outlet. Save also learns when to jump and requires at least 0.38 seconds of safe play. Low boost save disallows boost pickups. The actual attempt must stop a shot that would have scored within three seconds of the intervention. The grader follows the spinning ball for another three seconds to reject own goals and dangerous returns across the goal mouth.

**Passing and challenges** require the other cars to play their assigned roles. In a team passing drill the designated receiver approaches the pass and can jump for a rising ball. The receiver must take the next touch after the ball has traveled more than 600 uu. In solo practice the passer must read a real rebound, adjust the approach and touch the ball again. A 50/50 opponent can remain committed across several decisions during the contest. Assessments use the learner's saved timing and steering estimates and the visible cars.

**Aerials and pinches** use practice examples and isolated physics forecasts to refine the approach. The full arena determines whether the intended contact happened and whether a required goal actually scored. A defender can still block a well-aimed shot. See the [curriculum audit](ACADEMY_AUDIT_2026-12-24.md) for the limits of the current instructors.

Pacing requires a first touch within 450 uu/s of the ball's horizontal velocity. Keep the ball close and advance it over 165 uu in a continuous hold of at least 0.45 seconds before 2.3 seconds. Provide at least 0.12 seconds of active drive, adjust the pedal by over 0.1 unless speed stayed matched throughout, and finish two consecutive decisions within 40 uu/s. Level 7 also limits final horizontal velocity mismatch to 2% of car speed. Ball control requires a longer carry with a playable next touch and measures the angle between travel directions.

**Catching, Ground dribble and Bounce dribble** use the car's orientation and the ball's lateral velocity. A catch requires a separate return touch, two active slip corrections and six consecutive matched steps. Corrections must remove more than a quarter of the remaining slip, with the required reduction bounded between 1 and 10 uu/s. A hood carry must rebalance through a new contact. The bounce drill requires a powered ground follow-up between the pop and the next hit.

**Extra practice when examples are scarce** can draw nine fresh starts from earlier levels every third update when fewer than one in six recent starts supplied a verified play and the current batch supplied at most one. All regular starts remain in place. Each extra demonstration has to meet today's full criteria. The learner can take one additional optimization step. The reviews supply no credit, calibration data, replay or stored rehearsal and never run during exams or focused retest practice.

During development, the simulator observes the steps of each maneuver at 15 Hz. Recovery also checks the landing between decisions at 120 Hz. A step counts at most once per start. For example, Pathing checks first contact, ground steering, forward ball speed, route length and the intercept deadline. The card distinguishes an observed miss from a later step Norm never reached. A play can miss several steps, or achieve them at different times without completing the sequence. Only the native scorer decides completion.

Precision, time, efficiency and stability rates in this card use **completed** attempts as the denominator. The development test table uses **all** starts. The joint grade requires every criterion on the same start, including the full maneuver, and still applies the group, median and tail limits. Averages on misses cover only the completed attempts that missed that particular requirement. Only aggregate counts, reasons and measurements leave the simulator for this view. These diagnostics do not train the policy or decide qualification.

### Workers and memory

All 84 skills use 12 dedicated CPU workers by default, including single-generation runs. The workers simulate complete attempts and one GPU learner updates the network. For a manual run in the trainer process, use `python academy_train.py --workers 1`.

**Training workload** shows how many workers participated and their private memory use. For driving and mechanics, it reports generation time, generations per minute, learning time and updates kept over up to 30 recent generations. Generation time includes simulation, verification, development checks and checkpoint writing. The first window includes worker startup. The GPU examples rate measures training batches only.

For mechanics, compare **practice starts per minute** over several full assessment cycles. A generation with a 300-start assessment takes longer than a practice-only generation. The dashboard labels the live generation separately from the latest generation that received a full assessment. The score history contains only measured results.

If a worker reaches 3 GiB of private memory, Academy replaces the whole pool between simulation batches. Training pauses at the last saved checkpoint if a replacement immediately reaches that limit, the trainer reaches 8 GiB of private memory, or Windows runs low on available RAM or approaches its commit limit. Free up memory, then select **Start training** to resume.

### Ground driving

The car steers, accelerates and brakes to stop at a specified point. The policy only sees the target and velocity relative to the car plus yaw rate. A geometric instructor labels practice states. Half of each batch comes from simulation and half covers random approaches, close braking and turns. When the two attempts differ in reward, up to one eighth of the batch trains on successful winners' actual controls, weighted by the reward advantage. Practice revisits missed approaches and interrupted holds, including the first decision to stay still. Repeated stationary frames carry no extra weight. PyTorch uses CUDA for example generation, labeling and weight updates. The GPU examples rate counts sampled training examples, which can reuse observations.

At the last level the instructor drives straight to open space when the target sits inside the car's turning circle. The learner tests turn clearance and low-speed pedal release independently on matched practice starts. These two settings begin disabled, are stored with the network, and use only the car's own observations during evaluation. The pedal head also learns the selected release point. No instructor actions are substituted in exams.

At high completion rates the trainer repeats the practice starts after each update and restores the weights and optimizer if the candidate falls short. Final driving protects the pass count, weakest direction and practice accuracy limits. Ties favor more passes on the first uninterrupted hold, then higher mean quality using the original batch's priorities. A rolled-back driver retains any failed exams until its controls change. The dashboard counts interrupted holds across all starts separately from unfinished holds still in progress at the deadline. These counts can overlap.

The car must stay inside the required radius and below the speed limit for 120 consecutive physics ticks, one full second, before the deadline. The dashboard shows a recorded drive at 15 decisions per second. The speed limit applies throughout the hold. Median and 95th percentile (P95) measure the final distance to center across successful stops. Each failed stop counts against the overall and per-direction rates.

The trainer reassembles the workers' driving decisions in the original order. Original and alternate runs share the same spawn, redirects and deadline. Once the final practice limits have stopped changing, the CPU can prepare the next reference drives during the current GPU update. If verification rejects an update and restores exactly the previous driver, the trainer keeps that driver's score and replay on the unchanged development course. Qualification and graduation exams still run independently.

| Level | Radius | Median | P95 | Hold speed | Extra time per start | Required stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Controlled stops | 170 | 100 | 135 | 20 | Based on length and angle | 600 |
| Speed and turning | 115 | 85 | 100 | 20 | 0.80 s | 1,200 |
| Momentum and redirects | 78 | 55 | 67 | 20 | 0.55 s | 1,800 |
| Precision at speed | 48 | 30 | 40 | 20 | 0.33 s | 2,400 |
| Fine braking | 24 | 13 | 18 | 8 | 0.26 s | 3,600 |
| Center accuracy | 12 | 5 | 8 | 2 | 0.20 s | 4,800 |
| Two-unit precision | 2 | 1.6 | 1.95 | 2 | 0.13 s | 6,000 |

Distances are game units and speeds are game units per second. After the first level, an independent reference drive sets the deadline on each start. Allowances round up to the next control frame. A reference miss keeps its original 12-second timeout. Every successful attempt from a batch meeting both error limits tightens the next batch's requirements toward the current exam limits. Failing cannot earn easier conditions. The instructor supplies a feasible timing benchmark, without establishing a theoretical optimum.

In addition to the absolute deadline, Norm must approach within the level's time margin of the instructor on the identical start, excluding the one-second hold. The margin ranges from 10% to 3%, rounded up to a 15 Hz decision frame. Matching pace earns 12 speed points and beating it by one margin earns 15. A slower pass loses points in proportion to the delay. If the instructor misses the stop, the first grounded approach within 12 units at up to 20 units per second provides a fallback time. With neither measurement, the timeout still applies and there is no early-finish bonus. Route efficiency must reach the instructor's efficiency divided by the level time multiplier. Hold stability must reach the reciprocal of that multiplier, about 97.1% at the last level.

Practice varies speed, distance, heading, slip, spin and late changes of destination. Each level keeps 300 fixed development starts separate for comparing generations against the untrained network, fixed pedal inputs and the instructor. Three fresh exams of 600 attempts each cover standard, high-speed and redirected approaches. Later levels change the destination twice. A single frozen candidate must pass every exam and repeat a 300-attempt check of each earlier level. Passing saves `ground.pt` for the first level and `ground-<level>.pt` thereafter. Each certificate is kept as its own snapshot. Levels 1–4 require 95% overall and 90% in each direction. Levels 5–6 require 98% and 95%. Level 7 requires 98% overall and in every direction at the two-unit standard. Development and each earlier-course retest require at least 294/300 with 98/100 per direction. Each exam requires at least 588/600 with 196/200 per direction. Median completion time may exceed the instructor's by at most 10% initially and 3% at the final level. The precision network learns when to release the pedal separately from steering and braking.

After qualification, graduation draws three more independent sets of 600 with new random seeds. They include high-speed starts combined with two changes of target. Each set and each direction must reach 98%, with the same physical, error and timing limits. A failure blocks the next skill. Normal randomized practice continues after a failed exam. A failed graduation attempt also sends the scored sets' retired observations into the next training update and prioritizes the failed family on fresh starts. No weight changes occur during grading. Successful graduation preserves the exact model that passed. No finite exam guarantees success on every possible future start.

### Mechanics and team play

The Academy uses the existing RocketSim exercises for driving and recovery, possession and boost, shooting, defense, pressure, passing, aerials, walls, flicks, resets, pinches and freestyle. `academy_suite.py` defines the sequence. Every exercise needs its original event sequence and a separate physical precision measurement in `academy_metrics.py`. The last level limits error to two of the displayed units. For example, shooting can use angular error, carrying uses sideways drift, and reaction training measures decisions of delay. The exercise clock is five seconds for core drills, six for specialists and up to eight for coordinated passes. New starts vary conditions, team size and opponents. Coordinated passing requires a teammate, so it uses doubles and triples.

The required event timing and follow-through still apply. Finishing early earns up to three extra points proportional to the time left. The efficiency and stability minimum rises from 0.25 to 0.50 across levels. At the last level this requires at least 15 units of travel per boost point and limits abrupt reversals to half of measured rotation. Small angular movements below 0.1 radians per second on each axis are ignored. Sustained spins are allowed. Coordinated passing uses the weakest controlled car for each motion measurement.

The eight-control network receives two observations and the certified driving network's steering and throttle suggestions on the ground. It chooses all inputs itself, including the receiver's decisions in coordinated passing. Each new skill inherits the previous network, with a fresh optimizer and separate checkpoints. Skills are preserved as individually certified policies. The latest policy is only certified for the exercises it actually passed.

Throttle, steering, pitch, yaw and roll accept fractional inputs from the first decision in every mechanics lesson. The policy can blend neutral with one direction on each axis. It preserves decisive full inputs and rejects ambiguous mixtures of opposite directions. Instructors, retries and assessments use the same range. Jump, boost and handbrake are buttons.

The signed pedal controls forward and reverse. When a grounded car is moving against the requested direction, RocketSim can apply full braking even for light input. Academy pulses the brake over the eight physics ticks per decision and carries fractional ticks into the next braking decision. At 25 units per second or slower the simulator already responds proportionally. Jump, boost and handbrake retain their native interactions with the pedal. Practice replay shows the requested inputs and estimates braking or reverse from the car's heading and movement.

Standalone playback of a frozen version 1 Driving certificate preserves the original brake response for both the driver and the timed reference. New or resumed Driving practice uses fractional braking without a pedal dead zone. Mechanics always use the new controls, even when the driving advice comes from an older certificate.

Each mechanics update splits 24 practice starts evenly across the 12 default workers, two per worker. Norm repeats each play with a single input changed at one decision. The instructor tries up to two approaches to the same start. If fewer than half of recent starts have passing demonstrations, or development stalls for 30 generations below qualification, it can try a third. The field, other players' strategies and time limits stay the same. Opponents can respond to the different play.

One practice cycle normally covers 192 starts. The trainer updates the policy, tightens requirements and saves progress after each group of 24. It checks all 300 development starts on entry and at most eight updates apart. Reaching the practice minimum and the first update after a failed exam trigger an earlier assessment. After two failed exam attempts at the same level, the trainer returns to full practice cycles between assessments. All exams and certificate checks still require an assessment of the exact current generation. A peak between assessments may go unrecorded.

The dashboard’s **Practice replay** shows up to one pass and one miss for the current skill and level. Each clip records Norm’s first attempt at a fresh practice start at 15 frames per second. The generation identifies the policy that drove the car before that update. Switch between close, full-field and side views, scrub the timeline or choose **First touch** to inspect the controls at contact. The speed graph highlights when Norm held boost. Pausing holds the selected attempt across refreshes until you load a newer clip or the lesson changes.

Clips are temporary status data. The recorder skips retries, demonstrations and exam starts. The trainer saves the most recent mastery exam scores and their original requirements in the checkpoint for display until the next exam begins. Previous results cannot qualify a new generation or change its practice targets.

Each worker batches policy decisions across independent RocketSim arenas. A retry can reuse an earlier decision only while the observed state matches exactly, up to the selected control change. Every replay still runs the full physics. Large assessment batches use one full-precision CUDA policy in the trainer. Workers recheck close choices on the CPU with the original team size. If the CUDA check fails, assessments continue on CPU. Small practice predictions stay with each worker. The GPU performs the weight updates. The live status file reports the trainer's cumulative CUDA assessment calls and observation rows under `assessmentInference`.

Only a maneuver meeting all five current practice requirements can supply a full example. The learner can supply a better example than its instructor. Each start contributes at most one sequence. Up to 48 recent verified sequences, capped at 8,192 decisions, remain in memory for rehearsal. Tightening the tolerance removes ineligible examples. Advancing a level or resuming clears this memory.

When a passing retry wins by a measurable margin, its single changed input at the identical state gets extra weight in that update. The extra hint earns no additional credit and stays out of rehearsal. Once the practice quota is met, the trainer takes smaller steps when more than 75% of original starts pass all requirements together. It scales the learning rate to four times the miss fraction, bounded between 25% and 100% of the base rate. This resets each batch, so a harder batch can immediately restore the full rate.

When fewer than one in six recent starts supplied a verified example from either Norm or the instructor, the instructor can run up to four extra simulations per unresolved start. Each changes one control at one decision and replays the other inputs. It keeps a change only after a pass, more progress through the maneuver, or a clear improvement in a completed maneuver. When two attempts both execute the maneuver but miss the combined standard, a correction must improve precision, speed, efficiency or stability without a meaningful loss elsewhere or breaking an already met requirement. When every edit fails to improve the attempt, the original input can still supply a single target if replacing it measurably worsened the result. Ties supply no correction.

When neither play passes, a measurable improvement can teach the single changed control. The other seven controls receive no training target from that correction. The learner's own comparisons take priority. A batch with only these corrections receives at most one optimizer step. If the combined sampling weight is under 0.1, the learning rate scales down in proportion to the evidence. This keeps a single slight improvement from receiving a full update. A batch with no evidence receives none and retains any failed exams. The dashboard shows coverage over the last 30 practice batches, how many starts needed an alternate demonstration, and when development has stalled.

The fixed development set and every exam run without demonstrations, exploration or updates. The three exams cover open, competitive and full-field play, each split into standard, varied and pressure starts. The same count, precision, retention and graduation requirements apply as in driving. Six starts from a failed random graduation set can return for practice once that test is retired. No exam is certified through a practice score.

For Car control, Norm learns how much to steer from pairs of consecutive observations during practice. The model fits the steering input that produced the observed sideways displacement, accounting for speed, lateral slip, yaw and distance. It stores nine coefficients and a small matrix of running statistics with the policy. A missed play can teach how the wheels responded without earning a pass. An older checkpoint keeps its original steering until practice provides enough turning evidence.

On a fast, grounded approach within 650 units of a rolling ball, the calibrated policy estimates the time remaining and requests a heading that leads the ball up to the last decision before contact. It can apply a fraction of a full turn. The simulator, state history and retry use the actual input. The network also learns from the fractional steering of verified examples.

The practice instructor projects the rolling ball's position, accounts for the car's current turn rate and releases the steering before impact. If the learner misses a maneuver and its initial prediction favored the opponent by at least 0.16 seconds, the instructor tests earlier boost on the learner's own line. If that fails, it tests a tighter turn before boosting. Only a verified pass may supply that example. The learner takes every assessment without instructor input or calibration updates. Heading is still measured before contact, and a touch fails if the car is still turning at 2.6 radians per second or faster.

When a verified earlier burn wins on a fresh practice start, Norm can rehearse the first changed boost decision. The observations must match exactly and boost must be the only changed input at that moment. The trainer holds at most eight such decisions for up to 16 updates, reducing their weight by 10% each update. Rehearsal requires fresh verified examples, earns no practice credit and ends when the original result no longer meets the precision limit.

### Corrective training

During graduation for any Academy skill, two consecutive misses on the same earlier-level retest start corrective training. Norm keeps his learned weights and completed levels. Passing that retest clears a prior miss. Passing earlier tests on the way to it does not. The trainer saves the missed level, practice counts and latest readiness score in the checkpoint.

For mechanics, each batch contains 12 fresh starts from the missed level, six from other earlier levels and six from the final level. All 24 use the final limits. For ground driving, one 192-start batch from the missed course alternates with a full batch from the final course. The **Graduation tests** panel shows both practice counts and the last exam separately.

After at least 96 focused and 96 mixed starts for mechanics, or 192 of each for driving, a changed candidate must pass development before attempting a fresh 300-start readiness check. Learning stays off during this check. A pass requires 294/300 overall, 98/100 in each group and all final skill, error and timing limits. A miss starts another practice cycle. A pass sends the same frozen model through all three qualification exams, every earlier retest and the three random batches from the beginning. Readiness and retest starts never enter the training queue.

### Pathing starts

Pathing requires a clean first touch on a ball moving across the field. A simultaneous touch also fails. After varying the field, the setup estimates the intercept of a boosted car starting at 960 units per second, allowing for acceleration, the initial turn and the rolling ball slowing down. An approaching rival that can arrive before that estimate plus one decision frame may start farther back in its lane, subject to arena and boost pad clearance. The estimate is independent of the learner and does not guarantee first touch. A slow route can still lose the race.

When the revised setup first loads on an unfinished Pathing level, Norm remeasures the idle baseline and current development set. The old score history, best score and pending exam grades for that level are no longer comparable. Weights, optimizer, practice credit, completed level certificates and the last displayed exam are retained.

### Powerslide

Norm enters at 1,100–1,300 units per second with the ball more than 84.26° off his heading. He must hold the handbrake and steer toward the ball for at least 0.12 seconds above 600 units per second with yaw speed above 0.6 radians per second in the intended direction. During that loss of grip, his sideways speed must reach 250 units per second and his nose must point at least 15° away from his direction of travel for 0.12 consecutive seconds. Slip can peak after he releases the button.

Before the tires regain grip, the car must redirect its velocity by at least 90° from both the initial approach and slide entry, turn its nose at least 90° from slide entry and move at least 600 units per second toward the intended side. Until then, the car must stay within 350 units sideways and 600 units along its original line from spawn. The limits apply throughout the approach. Driving a wide arc, tapping the handbrake twice, spinning in place, or getting knocked sideways at contact cannot complete the pivot.

Norm must recover grip on the ground before contact. At the first uncontested touch he must have turned more than 84.26° from both his starting heading and his heading at slide entry. The original hit requirements still apply, including the 2.8-second deadline, facing the ball, controlling yaw, driving forward above 740 units per second and sending the ball upfield above 450 units per second. Another car touching in the same 1/15-second interval fails the attempt.

The setup estimates arrival from the entry speed, starting angle, speed lost in an unopposed compact pivot and the rolling ball's motion. As in Pathing, only approaching rivals inside the estimated clearance may move back along their lanes. Slow exits can still lose. Loading an unfinished Powerslide lesson refreshes the same assessment data as Pathing and preserves training progress.

The overhead practice replay shows where the nose points in green and estimates travel direction from neighboring positions in dashed purple. Blue bands on the speed plot mark handbrake input. The angle on screen is an estimate. The scorer uses RocketSim velocity, heading and remaining handbrake effect directly at each decision.

During practice, a miss can trigger a retry on the same field using Norm's frozen model. The trainer changes one decision, either accelerating one step earlier after releasing the handbrake or steering differently shortly before an inaccurate contact. Norm reacts to the resulting trajectory. Only a retry meeting every requirement can become a demonstration. The original miss stands and exams always run independently.

### Speed training

Speed grades the approach immediately before the first impact. Norm must turn, accelerate, reach the rolling ball on time and hit it forward. A competing touch in the same 1/15-second frame still fails. After varying the field, the simulator estimates where a fully boosted car starting at 820 units per second can first reach the rolling ball. If an approaching challenger starts inside the distance it could cover by then plus one frame, the setup moves its starting depth back along its lane. This estimate uses straight-line RocketSim acceleration and preserves the challenger's heading, velocity, boost and controls. It does not guarantee a win.

The final level checks shorter approaches at the same 2% speed tolerance as long runs. Outside corrective training, six of 24 practice starts revisit earlier sprints with fresh seeds and the current precision limits. The instructor tries a forward dodge first on short sprints. A verified sequence gives its jump and pitch inputs extra training weight around takeoff, release and recovery. These samples earn no additional credit. Exams always run the frozen learner independently.

When an unfinished Speed checkpoint first loads with the revised race setup, the trainer rechecks the idle baseline and development set. The current level's old assessment history and pending qualification scores are cleared. Learned weights, optimizer, practice progress, completed certificates and the previous exam display are preserved.

### Recovery

Norm projects his touchdown point, the moving ball and possible challenges by nearby teammates and opponents. When a collision looks likely, he can turn sideways in the air, briefly boost into open space and realign with his new momentum. He converts the desired turn into pitch and yaw as the car rolls. The maneuver ends early enough to settle the car before landing. Short descents, flights with no boost and very long descents keep the direct recovery.

Verified demonstrations calibrate pitch, yaw and roll against orientation and spin. On a direct recovery a small network learns when to boost across the ball's path. Until that network has seen 240 qualifying flights and at least 32 examples each of boosting and coasting, the main policy chooses boost on that route.

Every fourth practice update compares both routes on eligible fresh starts. Norm repeats the same initial conditions with the same players. Only the first flight earns practice credit. A route earns a win only when it passes every requirement and the other route fails. Norm saves these counts by estimated flight duration and collision risk. A lead of at least four wins overrides the initial geometric preference. Development and exams run the frozen policy once per start without updating these counts.

The scorer measures airborne stability on the final free-flight tick before the first wheel reaches the floor. This separates airborne spin from the impulse as the suspension compresses. A roof strike or bounce between decisions still fails. Norm must actively right the car, land within the tilt limits, stay grounded for 0.13 seconds and drive out under control. The dashboard flags ball contact, car collisions and demolitions on failed landings. Contact by itself does not change the grade.

Loading an unfinished Recovery checkpoint from before the route change rechecks the current level. The trainer retains the model, practice credit and completed certificates.

### Checking instructors

Run `python -m unittest neural_academy_execution_test neural_ground_test neural_variation_test` in the neural environment to check the scoring rules. Five blind input patterns run on three varied fields per mechanic. Powerslide also tests removing the handbrake, separating the taps, releasing late, turning without sideways slip and losing a race after delaying acceleration. These checks cover specific shortcuts. A passing test does not demonstrate that a trained player can perform the skill in open play.

See the [instructor audit](ACADEMY_INSTRUCTOR_AUDIT.md) for sampled results across all 82 lessons after Car control. From this directory in the neural environment, run `python academy_audit.py --output results.jsonl` with a new output filename. This runs independent simulations and saves aggregate scores only. It never opens a live checkpoint or advances a lesson. Choose a new `--seed` for independent samples. The `--count` must be a multiple of nine to cover the three pressure groups across field sizes. Use `--candidates 1` to isolate the primary instructor or `--refine` to test the extra simulations on unresolved starts.

### Adding a skill

Define a `Skill` in `academy_curriculum.py` with meaningful error units, at least three distinct scenario groups, three separate exams and progressively tighter `Standard` entries. Use task-specific measures, such as miss distance at goal crossing for shooting. Make success depend on an action the car caused. Test the scorer with idle, fixed and replayed inputs. Randomize the setup and hold back changes that demand a different response. Avoid using the instructor to drive the learner during evaluation.

Use `proficiency`, `Skill.rewards`, `practice_credit`, `tighten`, `passes`, `graduation_passes` and `can_advance` for the lesson. Register its course, physical metric, simulator and dashboard ID. Separate training, development, exam, retention and random graduation seeds. Keep development, exam and retention states out of updates. Missing proficiency evidence, a poor starting group, an easy blind baseline or a failed retention check must block certification. Require 98% overall and in each group at the two-unit standard before drawing the three independent 98% graduation sets. Store skill-specific evidence and weights separately. Add a regression test for accidental credit and report both successes and misses on the dashboard.

Use `npm run practice -- status` to inspect progress. Files in `academy` include the resumable weights and optimizer in `training.pt`, the strongest development candidate in `best.pt`, and dashboard measurements in `status.json`. A driving generation is 192 paired starts and 32 CUDA updates of 16,384 examples each. Later skills store their checkpoints under `mechanics/<skill>/`, including the certified `level-<number>.pt` files. Use the neural environment to run `python -m unittest academy_drive_test academy_workers_test neural_academy_feedback_test neural_academy_test neural_academy_suite_test neural_academy_episode_test neural_academy_metrics_test neural_academy_batch_test neural_academy_inference_test neural_academy_steering_test neural_academy_replay_test` from this directory.

### Switching modes

To opt in on another PC, install both practice environments, stop the existing trainer, wait for its checkpoint, and run `npm run practice -- stop-host`. Create the empty marker file `academy/enabled` under `%LOCALAPPDATA%\Norm Practice` and restart the study watcher with **Start Norm Practice**. The launcher keeps the old pause markers in place. To restore match training, stop Academy and the study watcher, move only the `enabled` marker out of the folder and use the legacy launcher. The two sets of checkpoints remain independent.

## Legacy match training

The remaining instructions apply when Academy is disabled.

### After a restart

Double-click [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) in the project folder. A desktop shortcut can point to that file. The launcher starts or reuses the verified RLBot server, LAN watcher, neural training supervisor and local study watcher. It opens **Practice AI** once the dashboard is ready. Repeating the command reuses running workers. It leaves Windows startup, the Discord bot, Companion and Rocket League alone.

Open Rocket League in its [offline mods mode](https://www.epicgames.com/help/c-37599050/c-42869540/how-to-enable-easy-anti-cheat-for-rocket-league-a16737879) with RLBot connected to the local controller on port 23233, then host the LAN game yourself. The new desktop **Play Rocket League with Norm** launcher requires Phase 2. Its offline launch follows [RLBot's Windows Steam launch procedure](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/LaunchManager/Steam.Windows.cs). It leaves the normal Steam launch preferences alone. Replay and simulation training can continue while the game is closed.

The watcher checks the current game log for the offline mode and controller endpoint before subscribing and again before changing a lineup. A socket connection alone can be misleading. [RLBot can change a join into a match restart](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L72-L100) if it cannot recognize the running game. When the launcher reports that the game is already open, finish the current game, exit and use the desktop launcher again.

The launcher remembers the folder containing the botâ€™s existing configuration in `%LOCALAPPDATA%\Norm Practice\bot-home.txt`. It saves only the folder path. If the installation moves, put the new folder on one line in that file or set `NORM_HOME`. See `%LOCALAPPDATA%\Norm Practice\logs` for worker logs.

### Watch Norm attempt a drill

Open **Watch Norm** in the local study dashboard. Search the six core skills, 76 advanced drills and coordinated passing. Choose 1v1, 2v2 or 3v3. Coordinated passing needs a teammate.

* **Preview here** runs a new attempt and shows the field from above and from the side. Scrub, loop or slow it down to check a touch. The controller readout shows the commands sent to RocketSim at that point. Some commands have no effect in the current position, such as steering while airborne. This works during a LAN match and while training is paused.
* **Watch in Rocket League** plays ten new attempts in a private offline spectator exhibition. Start at the offline RLBot main menu or close the game and sign in to Steam so the dashboard can launch it. Stay at the menu until the exhibition loads. Follow **Norm Watch** with the spectator camera. Short plays run in slow motion. **Stop watching** ends playback early. Return to the main menu before choosing another session.

Each attempt uses RocketSim and a saved Neural Norm controller. Blue uses the newest compatible exhibition candidate or falls back to an approved controller. Orange uses practice opponents and drill-specific behavior. Difficulty follows the trainer's published levels when available, with easier starts if the report is missing. Attempts include misses. Watching never updates the neural model, qualification results or drill counters.

The game view uses [RLBot game state](https://wiki.rlbot.org/v5/botmaking/manipulating-game-state/) to reproduce the simulated ball and car movement. Rocket League handles camera movement, collisions and visual effects, which can differ from the simulation. The dashboard reports the simulator's result. The controller checks the offline menu before requesting a new game, then checks the arena, connection and session-specific roster before playback. A blocked request expires immediately. It will never start automatically after a LAN match. The dashboard watcher owns the controller, which exits when the watcher closes.

### Start and stop training

Use **Practice AI â†’ Stop training** to request a checkpoint and pause Neural Norm, its evaluator, replay sampling and the local study. The current match keeps running. The trainer saves completed generations, optimizer state and replay position. The evaluator saves the candidate, opponents, starting situations and completed tests. An interrupted test can run again.

**Start training** and the Windows launcher resume neural training and the local study. The training supervisor never starts a second learner for the old driver, even if CUDA or the neural environment is missing. Training needs the neural setup above. The dashboard uses a loopback connection and a per-session token. A standalone HTML copy cannot control training. Neither dashboard button changes the LAN host, Discord bot or Companion.

| Command | What happens |
| --- | --- |
| `npm run practice -- status` | Read the latest neural report, replay progress and approved generations. |
| `npm run practice:replays -- --bot-home "<running bot folder>" --watch --train` | Refresh neural replay samples and train continuously. |
| `npm run practice:replays -- --status` | Check the supervisor. Use `--stop` to stop after its current work. |
| `npm run practice -- train --episodes 1000` | Train through at least 1,000 more neural episodes in RocketSim. |
| `npm run practice -- train --episodes 1000 --workers 1` | Limit a manual run to one worker. The optional manual limit accepts 1 to 6. |
| `npm run practice -- play` | Start a five-minute 1v1 against a built-in All-Star bot. |
| `npm run practice -- server` | Start or verify the local RLBot server without launching a game. |
| `npm run practice -- host` | Wait for your hosted LAN Soccar games and add Norm to an open slot. |
| `npm run practice -- stop-host` | Stop automatic joins and leave the current game open. |

Only `play` launches an exhibition. It uses Steam by default. Append `--epic` to `play` for the Epic launcher.

## Playing on a LAN

1. Run the host command once for the session. If the local RLBot server exits while Rocket League is running in verified offline practice mode, the watcher can restart the pinned server. It waits for the game to reconnect and checks the current roster before considering a join. Repeated failures increase the retry interval up to 30 seconds. The watcher leaves the game, menus and other servers alone. A normal game session without an RLBot connection cannot accept Norm.
2. Host LAN Soccar on this PC with stock bots off and join a team. The watcher checks the local login, map, team capacity and LAN socket, then waits for the same lineup on advancing frames. It includes the local host on their existing team in the [RLBot spawn request](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L431-L452). Other LAN players keep their existing connections.
3. Norm chooses the less populated side, with Blue preferred on a tie. A full room, an unverified host, unknown capacity or an existing bot prevents a request. The watcher rechecks the room and all occupied slots immediately before asking for **Continue and Spawn**. A single-car confirmation requires agreement between Rocket League's Stats API and RLBot on the current roster. A cached packet from a previous map cannot confirm the old car when the teams differ. The check and RLBot spawn are separate operations, so a simultaneous join is still possible.
4. To watch self-play, spectate and leave both teams free of human players for **30 continuous seconds**. Staying on the team picker that long has the same effect. The watcher fills both sides up to 3v3. A 4v4 room keeps one spare slot on each team. A lone verified Norm can stay on its original side. The local Stats API must be available. A missing packet, replay or disconnected feed cannot establish that a room is empty.
5. A player joining either team ends self-play. Norm keeps one car on the less populated side if there is room and a compatible controller. When the LAN host reports a guest connecting before team selection, Norm can clear its slots first so the guest can pick either side. After the last person leaves the teams, another 30-second wait applies. This depends on the game reporting a login or roster change. The watcher cannot admit a connection that the game itself rejects.

Every Norm on LAN uses the neural driver. Each car maintains independent controls and movement history. Norms on the same team share frozen weights and report goals to the dashboard. A self-play goal counts once across the fleet. LAN play leaves the old tactical values and training counts unchanged.

Use `stop-host` to stop watching without changing the match. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) explains host requirements. Follow [Rocket Leagueâ€™s mod rules](https://www.rocketleague.com/code-of-conduct).

### Choosing teams in the study dashboard

In **Play on LAN**, expand **LAN teams & driver settings**. Select a bot for each side and choose **Save for next match**. **Norm vs Nexto** sets up Blue Norm and Orange Nexto. You can also compare two pack bots. The dashboard saves these choices separately in `match/lan-teams.json`. Only the legacy dashboard supports comparing two archived Norm generations. Saving the lineup leaves the current game alone. The LAN watcher reads it at the next spectator fill and rechecks that the room is still clear. If either choice is unavailable for the room size, it leaves the slots open. Use **Refresh bots** to see the current status. Joining a team returns the room to the human-player rules above.

For a new installation, run `practice\.local\test311\Scripts\python.exe practice\install_botpack.py` from the repository root to install the [Windows RLBot pack](https://github.com/RLBot/botpack/releases/tag/r-63) and its [shared Torch runtime](https://github.com/VirxEC/pytorch-archive/releases/tag/r-1). The installer verifies both archives. To add a trusted native v5 bot, place its complete folder in **LAN Bots** inside Norm's AI data folder, then refresh. The watcher reads `bot.toml` and `*.bot.toml` one folder deep. Use a relative Windows executable inside that folder with no shell arguments. Install its dependencies first. Bots run as local programs. Only use software you trust. The picker uses mode tags to filter choices for Soccar.

### Legacy Neural Norm on LAN

**Latest generation** is the default. At spectator match start each Norm team loads the newest compatible exhibition export unless you picked a specific generation. A team keeps that snapshot through goals and demolitions. The driver checks assigned IDs, sides and names against the RLBot configuration. A lone Norm joining a human team also prefers the latest export. With previews disabled or unavailable the driver can use a mode-specific or global approval. A selected historical generation never falls back to a different generation.

The picker lists compatible snapshots available on this PC. The trainer retains the latest 96 milestones, one every 2,500 generations and at training revision starts. Recent snapshots rotate. Saving a generation explicitly keeps its inference weights under `neural/lan/pins` even after rotation. A snapshot missing from disk cannot be reconstructed from its generation number. Choosing a generation for play leaves the trainer, optimizer and qualification results alone.

The trainer refreshes `exhibition.v8.npz` every 25 generations. A candidate stays separate from formal approvals. To require approved models only, run `practice\.local\neural311\Scripts\python.exe practice\neural_train.py --exhibition off` from the project folder. Use `--exhibition on` to restore the default. These commands persist locally and leave the running game and roster alone.

## Neural training

Neural Norm is the only learner. The local replay worker refreshes anonymous starts and continuous play sequences from **Replay Training** and the directories in **Sources.txt**. It reads ZIP members in place and checks the recordings against the imported library. The rotating `replay-scenes.json` cache holds up to 512 starts per mode from the training split. These starts include ball and car motion, orientation and boost. RocketSim plays them forward using the learner's actions. When sources are unavailable, training can continue using cached and generated situations.

Frozen scripts provide reference opponents and examples during neural practice. They do not run their own training jobs or occupy LAN seats. The previous learner's saved files remain on disk. Training uses recent neural opponents, a longer-term archive and independently approved neural checkpoints. It samples opponents more often when results against them have been weak in that mode. Qualification games stay separate from this selection.

### Training focus

From the project folder, run `practice/.local/neural311/Scripts/python.exe practice/neural_train.py --focus retention`, use `--focus gameplay` for the gameplay schedule or `--focus balanced` to restore the original schedule. The setting takes effect at the next training start and persists on this PC. Changing it leaves weights, optimizer history, demonstration archives, scores and replay progress intact. The local dashboard shows the active field counts. A new installation starts balanced.

**Retention** (revision 26) keeps six full matches on the twelve-field layout. Each short field budgets the time spent in ordinary situations, mechanics and Nexto retries across complete plays. Together the fields target 80% gameplay, 15% mechanics and 5% retries by learner decisions. Shorter goals count for fewer decisions. If retries are unavailable, ordinary play takes their share. The dashboard reports the actual shares accumulated across runs of this schedule, including every learning teammate. The shares can fluctuate, especially after restarting.

Mechanics starts split time 2:1:1 between recoveries, aerials and wall plays. A randomly chosen car must meet the strict execution criteria on varied starts without a task cue. Only that car receives the one-time skill bonus. The whole team keeps playing for up to five seconds, with normal goals and consequences. A failed recovery costs a small amount. Declining an aerial or wall challenge has no automatic penalty. The older isolated drills stay paused.

When a fresh short play against Nexto ends in a concession, the field can keep up to three distinct snapshots from 1.6 to 4 seconds before the goal. Up to nine per field stay in memory. Each replayed snapshot runs once for up to seven seconds with new decisions by both sides. When the queue is empty, every second eligible fresh short play uses Nexto if available. A retry held means the team avoided conceding during that window. It can include scoring or running out the clock.

One additional correction check per generation rotates through modes with approved drivers. Only a learner failure followed by a strict approved success on the same fresh training start can supply controls. An idle success excludes the start. The in-memory bank needs eight different starts and at least 48 differing decisions before sampling. Each optimizer minibatch can use up to eight rows. Matching controls are masked again when sampled. The dashboard separates checks, verified corrections and optimizer rows, which can include repeats. Neither these checks nor the field practice results grant approval. Separate evaluations still decide promotions.

Revision 27 gives a mode one extra turn for a particular skill if three of the last eight checks produced verified corrections. Each mode still gets a regular turn. Sampling within that skill uses the same weighting, and a new approved driver clears the old evidence for that mode.

**Focused attacks** use a third of ordinary short gameplay time, about 10% of all learner decisions in the twelve-field retention layout. These starts remain part of the 80% gameplay target. Two thirds of selections try up to twelve training replay snapshots. The learning team needs a plausible approach in 0.12 to 1.25 seconds, within 80 milliseconds of the fastest car, with room to advance and a defender in play. A ball-only simulation rejects snapshots that would score unattended during the longest allowed play. Other starts use varied attack setups, including short, long, backward and wall passing options. Both teams choose their own actions for 9 to 16 seconds or until a goal.

In **Practice AI → Training quality**, focused attack rates count completed situations with each outcome. A created shot requires an active approach, a clear individual hit and a fresh scoring trajectory checked with RocketSim over three seconds. A goal counts only when that shot scores without a later touch. Full matches and ordinary short plays also supply examples of successful finishes, confirmed pass releases and controlled advances. A first-time finish can earn the individual bonus without a prior carry. These examples use only the learning side's observations and controls from before each action. They never supply opponent controls or replace live inputs.

Each worker forwards at most one example per outcome per play. The trainer retains up to 32 in memory for each outcome and mode. Sampling starts after eight examples and uses up to six rows per optimizer minibatch, masking controls the current policy already gets right. The dashboard counts accepted examples separately from sampled rows, which can repeat across generations. These training totals begin with revision 27 and are independent of the approval benchmarks.

**Gameplay** runs two full matches and two shorter team situations per mode. Across all twelve fields, 24 learning cars contribute 3,072 decisions per generation. Six full games and six shorter games run concurrently. Short starts use recordings from the training split, including professional and SSL situations when available. Only the starting geometry is used. All cars act independently for 9 to 16 seconds or until the first goal. Missing recordings use generated attack, defense or midfield starts. Short losses to Nexto can still receive a seven-second retry. More decisions per generation may increase the time each generation takes.

This schedule pauses isolated drills, their background instructors, specialist demonstration sampling and repair searches. Their historical totals stay visible. Match-derived ground races, aerial challenges and defensive reviews continue alongside replay learning, GPU searches and regular match rewards. A smaller imitation weight prevents a few corrections from dominating the update. Independent skill tests and approval checks continue, and Watch Norm remains available.

**Balanced** uses twelve RocketSim fields spread across 1v1, 2v2 and 3v3. Each mode gets four fields. One practices ground shots, defense and recoveries. A second practices aerials, wall touches and kickoffs. A third plays from recorded and generated situations. A fourth runs five-minute games. This keeps full games from crowding out mechanics. The drill fields revisit easier starts and give weaker skills more attempts. Partners and opponents include older neural versions. Individual success counts describe the drills attempted, whose difficulty changes during training.

The situation and match fields run one complete learning team, with one independent input history and reward trace for each car. The same network controls all of them. The nearest viable challenger pressures, a second car can support and the deepest remaining car covers. Shared goals, completed passes, spacing and coverage at dangerous moments complement individual credit for shots and saves. Each balanced generation gathers 2,304 RocketSim decisions from 18 learning seats over 128 steps. This includes 1,280 decisions from the full 2v2 and 3v3 learning teams.

### Network checks

Starting in revision 25, open **Practice AI → Training quality → All modes** to see the most recent network check. At startup and every 100 generations the trainer samples up to 96 decisions from the current rollout. It compares the greedy controls from the learner, the simulator workers and the LAN inference code using identical observations and weights. Exploration, live kickoff coordination, packet timing and any different generation assigned to a LAN game are outside this check.

The panel also counts hidden units with varying output in the sample and checks for parameter changes in the shared layers, memory, controller, value estimate and forecast after the update. A quiet unit in one sample can still respond to another situation. Parameter movement can include optimizer momentum. Use held-out results and matches against strong opponents to judge improvement. The trainer checks for nonfinite weights or Adam moments and negative second moments before saving a new generation.

Gameplay updates give additional weight to steering and boost labels on open ground runs when they agree with the predicted intercept or support route. This includes straightening the steering wheel after a turn and releasing boost. Close touches, jumps, powerslides, kickoffs and incompatible turns skip this extra loss. Empty rows in the correction batches no longer increase the influence of the remaining examples.

### Reading a play

Controller format 8 adds 240 observations per time slice, for two slices of 640 values each. These include the observed positions, sizes and respawn timers of up to 34 pads, predicted ball movement around 0.4, 0.9, 1.6 and 2.6 seconds, the projected first reachable touch of each active car, likely contact directions, threats to goal and viable detours. A forecast describes one possible path given the current play. Intervening contact can change it immediately.

The model also estimates the next contact within two seconds. It assigns probabilities to this car, a teammate, an opponent, multiple simultaneous touches or no touch. The controller sees the prediction. Only the training loss receives the outcome after the simulation advances. Kickoffs, missing data and incomplete windows without a known outcome are excluded. Counts of examples measure exposure, not accuracy. The same observations and prediction weights are available to new LAN drivers.

Controller format 7 adds 32 observations to each of the two time slices. The network sees its rotation role, arrival margins to teammates and opponents, whether teammates are behind the ball, the expected contact point and the route to support or cover. It can compare those routes to the nearest small and large boost pads. The angles follow the car's current heading and turn rate. The same calculations run on replay data, in simulation and for a live seat. No practice task or future result enters these features. Old controllers start with zero weights on the new observations. The trainer expands both the learner and its playing average, preserves Adam's history and loads older demonstration frames with missing route information masked.

A clear first arrival on a moving ground ball can supersede an instruction to yield based on current distance. Training then labels throttle, steering and powerslide only. The car remains in control of whether to boost or jump.

After a team concedes, the trainer can revisit the last defender's approach. A keeper inside the defensive end can be deepest even when the role estimator calls that car first to the shot. The trainer tests a deeper cover line and an earlier interception against the other cars' recorded inputs. A correction requires a clean touch that changes the ball's direction or speed, a safe clearance and a missed goal in the simulation. The original inputs and a coasting defender must both concede. For a late save the simulator holds the other cars' final inputs for up to 0.4 seconds to test the rebound. This cannot predict how those cars might react differently. The dashboard separates successful corrections from match results.

Run `practice/.local/neural311/Scripts/python.exe practice/neural_defense_probe.py --pairs 12` for six-second attacks from the local Nexto model. Add `--baseline` with a saved all-mode export to compare the same starts. Both sides play each starting position. The two colors are a pair. This checks a narrow defensive situation separately from full-match performance.

Training revision 5 added 32 inputs per observation. Both observations keep the previous weights and optimizer history. New columns start at zero. The live neural driver, replay sampler, learner and evaluation use the same feature calculations. The driver reads positions, motion, orientation, boost and wheel contact for each car. It estimates time to the moving ball and compares each team's earliest arrival over a three-second horizon. A difference of 0.14 seconds or less is treated as a contested play. If no one can reach the ball in time the prediction has no winner.

The forecast compares a central touch and two angled touches. It estimates which could threaten the goal and where a covering player could get in the way. If the first player is beaten, the teacher can suggest cutting the angle while the last player covers deeper. A contested ball alone does not tell the first player to retreat. These are estimates from current physics.

The controller also predicts whether each other car will move toward the play, hold or move laterally, or peel away over the next half second. It starts from current velocity, accounts for the turn rate of grounded cars and learns corrections from replay clips. Turning in midair alone does not redirect momentum. Each observed slot follows the same car through the target interval, even when the nearest players change. Labels measure the car's displacement along the initial line to the ball. They require at least 150 units and 40% of total displacement toward or away, with the remaining movements in the middle category. The training loss ignores empty slots and observations with less than half a second of remaining footage.

These predicted probabilities feed the controls alongside the network's other observations. Only the replay training loss sees the actual future movements. The study dashboard compares prediction accuracy with keeping a constant velocity on the same held-out observations, separately for teammates and opponents. Multiple observations can cover the same player. The figures measure movement predictions and do not establish a player's intended tactic.

While carrying a low ball, the learner compares continuing straight, easing off, accelerating and cutting to either side over 0.9 seconds. It considers crossing challenges, retreating defenders, secondary challengers and crowded escape routes. The suggested escape only becomes a training target if there is a clear safer option. The learner gets limited credit for retaining the ball through the challenge. Neither the defensive nor the possession teaching targets override the deployed network's controls.

In balanced training, the situation fields mix replay starts with short contested possessions and incoming attacks. The extra starts include similar approaches where the defender turns away. Passing support, goal coverage and double commits are judged in context. Boost feedback considers whether the car could still reach the ball, and first touches and carries require sustained progress. Every fourth advanced fundamentals slot revisits control, ground dribbling, boost or passing. Extra demonstrations of those four skills must succeed in RocketSim before entering the training buffer.

### Advanced drills and freestyle

In balanced training, the two drill fields in each mode alternate six core skills with 76 focused drills. Full matches and replay situations continue on separate fields. The same network learns from all these plays. Starting with training revision 12, guided drills and Watch Norm identify the skill family and specific task. A coordinated pass distinguishes the sender, receiver and supporting car. On fresh attempts, the trainer hides those instructions for the whole play 20% to 70% of the time as recent results improve. Freestyle drills use half that rate. Coordinated passes use 40% for the entire team. Matched retries and delayed reviews always withhold instructions. Match play, qualification and ordinary replays receive no task cue.

Fresh starts vary the time remaining, difficulty and physical setup. Where the exercise permits it, the trainer changes boost, approach angles and the position, speed and heading of other cars. It protects the required contact geometry, critical players and limited boost budgets. Kickoffs use legal game spawns. Watch Norm also varies the physical setup and can reproduce a start from its seed and difficulty. A retry recreates the same start so the trainer can isolate changes in Norm's decisions. After a successful retry, up to six decisions that differed from the failed attempt can become examples. The original actions and rewards stay intact.

Training revision 13 archives prior mechanics counters in the checkpoint. A trainer upgraded from the revision 8 scoring rules stores them under `legacy8_` and keeps any older `legacy7_` counters. Model weights, optimizer, lifetime training totals, replay position and approved controllers carry forward. Drill rates, transfer counts, difficulty and saved drill starts begin fresh. RocketSim rebuilds the two small teaching caches with newly verified examples. A paused qualification finishes under its frozen skill rules.

Individual exercises check what the learner actually did. A recovery requires the car to be upright with its rotation settling before contact. Ground shooting follows the struck ball with spin in a separate empty RocketSim arena. A teammate cannot finish the taker's kickoff. On 40% of new aerial and wall setups, the car starts on the floor and has to read the approach. Other starts isolate a phase of the maneuver. The trainer can reward steps along the way. At the end of an unsuccessful individual drill it accounts for earlier bonuses with the same discount used in training. Coming close earns a smaller loss than making no progress. A failed drill cannot pay a positive discounted return.

For a repeatable shortcut check, run `practice\.local\test311\Scripts\python.exe practice\drill_audit.py --samples 3 --levels 0 .5 1 --extended`. The short audit tests six simple control patterns. The extended audit adds 17 patterns including timed jumps, roll reversals, pulsed throttle and repeated steering. It prints a reproducible team size, seed and difficulty for each skill and input that completes a drill. Review these outcomes in context. A timed input can execute a real mechanic on a favorable start. Compare against deliberate attempts and performance without instructions on fresh starts.

The adaptive schedule adjusts practice separately in 1v1, 2v2 and 3v3. After 20 fresh starts per skill and mode, the scheduler compares recent success with a slower moving average. A drop of more than 12 percentage points or repeated losses on previously solved starts earns extra practice. One in three advanced slots uses these priorities. Shuffled rounds and targeted work on possession, passing and boost continue. An exercise with no successes after 90 attempts keeps its rotation while the instructor works on prerequisite examples.

On selected failed drills the learner tries the same physical start again. Opposing and supporting policies stay fixed for the pair and can react to different inputs. A changed start is excluded from paired results. For retention, the trainer saves setup seeds and difficulty with the optimizer. After a delay of at least 50 generations, it can revisit a previously solved setup with new opposition. **Practice AI â†’ Training quality** counts a solution when the car completes the exercise without conceding. The raw drill table counts a mechanical completion even if the team concedes later. Retries and reviews are excluded from fresh attempts and from qualification.

In **Practice AI â†’ Advanced drills**, choose a category and a team size. Completions and attempts accumulate under the current scoring rules. Each fresh training episode adds one attempt and at most one success. Reviews and immediate retries have separate counters. Each mode adapts its difficulty using roughly 40 recent attempts. On fresh starts 30% of draws resample the full difficulty range, in addition to each exercise's usual mix of targeted and random practice. A falling percentage can reflect harder starts. Use independent match results to judge whether play has improved. Resuming a checkpoint retains the counters and optimizer state.

The exercises follow the [Rocket League Help mechanics guide](https://www.rocketleague-help.com/mechanics-by-rank). Some cover a particular phase of a longer play.

* Ground control requires sustained possession and progress after contact. A flick needs a carry, jump, dodge and a new touch that launches the ball. Angled and delayed variants check the yaw change or timing of the dodge.
* A save begins with a threat on goal. Shot placement needs a goal on the open side. Team passes require a teammate to receive the ball. Solo passing practices a self-pass off the wall. The Squishy save starts inside the goal on the ceiling.
* Air dribbles require separated controlled contacts in flight. Double, triple and quadruple touches end in a backboard read and redirect. A flip reset requires a new airborne flip confirmed by the simulator. Demolitions, bumps and boost pickups use events attributed to the car.
* The 11 freestyle drills include stalls, pogos, dashes, ceiling work and other tricks. Their smaller bonuses apply only during dedicated practice. Partial progress can earn a reward without a completion. A successful exercise can still start partway into a maneuver. The driver chooses inputs at 15 Hz, which limits fine timing, and some sequences have only been verified in parts.

The trainer proposes timed control sequences for advanced drills, including all six staged freestyle exercises. RocketSim verifies them on separate starts. Successful proposals enter the demonstration buffer and never increase the learner's drill totals. A share of practice replays short sequences around jumps, directional dodges, boost and ground powerslides, including button releases. During a drill, the exercise judges the outcome. A generic chase, unrelated goal or accidental first touch earns no match bonus. Ground and team search proposals exclude observations carrying a drill instruction.

### Choosing mechanics during play

In each mode, 15% of starts on the situation fields mix in plays such as a rising ball, a ball rolling up the wall, a low ball or a defensive read. Norm plays for a good match outcome without being told which move to use. The replay library and full match fields continue separately. In parallel, the instructor tries a ground approach and a jump or climb against moving defenders. It repeats the comparison with only the ball velocity changed. Clear successes can become examples of when to leave the ground or stay low.

**Practice AI â†’ Training quality** separates these instructor comparisons from Norm's own attempts. Aerial and side-wall counts come from full simulated matches. They count at most one high touch per jump or climb. The extra reward requires a clean forward touch followed by progress or a scoring threat, or a goal. Jumping or climbing alone earns none of that bonus.

The same section compares the candidate with and without instructions on 120 fixed pairs across six skills in doubles and standard. Aerial and wall tests start on the floor. The evaluation worker checks at startup and after full evaluations, with at least 1,000 generations between reports. These fixtures stay out of training and qualification. To compare a candidate with a saved export, run `practice/.local/test311/Scripts/python.exe practice/neural_transfer_probe.py --skills aerial wall joint_pass powerslide ground_dribble air_dribble --pairs 10` and append `--previous` followed by the older `.npz` path.

### Keeping match skills across updates

Training revision 19 keeps two sets of weights in the same resumable checkpoint. The optimizer and field workers use the learner. The latest LAN export, generation catalog, quality panels and qualification candidate all use its moving average. After the first 10,000 generations each new update contributes to the average with a half-life of 3,500 updates. When upgrading an older mature checkpoint, the trainer can start that average from the last five consecutive 2,500-generation milestones within its training revision. If any are missing it starts from the learner. Pausing preserves both models and the optimizer.

The learning rate falls from 0.0002 to 0.00005 between generations 10,000 and 100,000. Full matches and situation practice sample closer to the actions the LAN driver would choose. Drill exploration remains unchanged. PPO uses the same sampling probabilities as the field workers. Ordinary replay starts have their own place alongside passing and pro replay starts. A low-boost support player can earn a small reward once per play for collecting an available small pad on the way back to cover.

Every sixth generation the trainer tries a fresh ground, wall or recovery situation. When the learner fails, the approved driver for that mode gets the same start. Only a verified success with different relevant controls contributes examples. The trainer uses each decision at most once per generation and ignores controls the learner already gets right. The recent examples live in memory and refill after restart.

In **Practice AI**, the training rules line shows how many missed attempts the approved drivers could correct. A single successful attempt can supply several decisions, and each can be used again in later generations. The dashboard counts these repeated uses separately. The `stability` section of `neural/status.json` also tracks how many corrective decisions have been collected. Qualification matches and skill checks stay separate.

Run `practice/.local/neural311/Scripts/python.exe practice/neural_match_probe.py --pairs 4 --seconds 120 --clock 300` from the repository root to compare the latest export against each approved driver. Each start runs once per color. Use `--export` and `--opponent` with saved all-mode exports to compare two particular generations. The clock controls what the players see. The duration determines the scoring cutoff, with draws allowed. Use 300 seconds for both to play full regulation. Goals and wins are the main results. Useful touches include saves, shots and forward progress and provide additional context. This diagnostic never promotes a model.

### Playing stronger opponents

Training revision 22 adds optional local Nexto sparring to 1v1, 2v2 and 3v3. The frozen opponent acts only for the other side in RocketSim. Norm still chooses every training input, including at kickoff. The same reinforcement learning update scores his actual decisions. No opponent weights or controls become imitation targets. LAN selection and approval tests remain independent.

To enable this on another PC, follow the [pinned source instructions](TEACHER-PILOT.md) for Nexto only. Put the three verified files directly under `sparring/nexto` in Norm's AI data directory. The opponent runs locally on CPU. A missing or unrecognized installation leaves the usual league in place. A file named `disabled` in that folder switches sparring off at the next training start. The trainer never downloads a model or launches Rocket League.

* Each full-match field plays Nexto once every five duels, four doubles matches or three standard matches. Ordinary short situations use the same rotation. Individual drills, coordinated passing exercises and replay outcome tests keep their existing opponents.
* When a short situation ends in a concession, Norm can revisit one snapshot from 1.6 to 4 seconds before that goal. The simulator restores the cars, ball, boost pads and clock. Both teams make fresh decisions for up to seven seconds. The retry ends on a goal and cannot schedule another retry. The original loss remains on record. No snapshot is written to disk.
* **Practice AI → Training quality** shows completed five-minute training matches separately from short situations. A retry counts as held if Norm scores first or reaches the time limit without conceding. These cumulative training totals include exploration and span different generations. A failed opponent session falls back to the ordinary league and contributes no Nexto result.

For a repeatable comparison run `practice/.local/neural311/Scripts/python.exe practice/neural_match_probe.py --nexto --sizes 3 --pairs 4 --seconds 45 --clock 300`. Add `--export` with a saved all-mode model to compare generations on the same starts. Use 300 seconds for full matches. By default both teams choose every input. Add `--lan-kickoff` to apply Norm's LAN team kickoff rule to the candidate in doubles and standard. Use the same setting on both runs. This remains an offline comparison against the local RLGym model. The native LAN build can behave differently.

The match probe reports sole first contacts at kickoff separately. Each team's `openPlay` results exclude kickoff decisions through the first touch. The simulator records small and large pad pickups directly, including partial refills. Speed, boost remaining, time below one boost and boost use cover active cars. Steering frequency covers cars on the floor. Compare these alongside goals and wins. Driving faster alone can leave the net exposed.

### Ground races and boost

Training revision 23 adds two kinds of feedback. The live driver continues to make its own open-play decisions.

* **Earlier touches** start with a loose ball in a simulated match or short situation. When a rival gets there first, the trainer rewinds a copy of the play. The challenger tries a direct line and, if needed, an approach from behind the ball. The other cars repeat their original inputs for up to 35 decisions. The correction must beat the rival by at least 0.2 seconds, send the ball upfield and keep it moving forward through seven more decisions or score. A passive first touch, collision, immediate danger or intervening touch disqualifies the route. The line has to work twice. For the same approach the trainer prefers winning without spending boost. These trials test the recorded responses over a short interval. Opponents in a new game may react differently.
* **Boost routes** give the learner first try at changing doubles and standard plays with active teammates and rivals. Only a nearby available pad on a short detour qualifies. A simulator event must show the correct car collecting it. That car must carry speed back toward the support position for its role, keep a useful boost gain and remain behind the play. The target updates with the ball and teammates. If the defender becomes first man or the goal comes under immediate threat, the route no longer qualifies. Coasting into the pickup cannot earn credit. A missed route supplies training examples only after the instructor completes it.

In **Practice AI → Training quality → All modes**, the first-try rate measures Norm's own boost routes. Verified corrections count successful teaching examples. Frames count the decisions they supplied, and uses include repeat samples. The trainer keeps at most 160 race corrections and 128 boost routes in memory. Each source needs eight verified examples and eight successful low saves before it can join the training batches. The trainer mixes in those saves to rehearse defense. The pools refill after a restart. Cumulative counts persist with the checkpoint. These lessons leave match scores, rewards and approval tests unchanged.

### Competitive gameplay

Open **Practice AI ? Neural training ? Training quality ? Competitive gameplay**. Revision 28 trains the main model directly. The dashboard follows the current trainer. It shows the current generation and the generation of the latest completed comparison separately. The check against Nexto measures strength independently of the normal approval matches. It cannot approve a model or change the LAN roster.

The gameplay schedule uses a longer advantage trace. At 15 decisions per second, a discount of 0.995 and trace decay of 0.986 give about 2.4 seconds of direct reward half-life within the rollout. The earlier decay of 0.96 gave about one second. The critic still estimates later consequences. During each update two additional refueling practice draws can contribute verified examples. The counters for these examples include prior training and repeated uses.

With gameplay and skill retention enabled, the trainer follows approaches from a distance through possession, passes and shots. A clean approach requires active movement, a single touch and cover in team games. Further credit depends on sustained control and progress or a verified shot. A fast run or a productive landing can contribute when that sequence succeeds. A double commit, opponent touch, unsafe coverage or timeout stops the sequence. These counts describe qualifying sequences in training and exclude other shots and goals.

Fresh short situations against Nexto start at a level where the opponent holds a move for nine decisions. Harder levels hold moves for five, three, two and finally one decision. Over a window of 24 plays, at least two goals created by Norm and at least as many as conceded earn the next level. Conceding four more than Norm created drops one level. Each mode has its own level that persists across restarts. A partial window starts over on resume. Retries, full matches and benchmarks use full-strength Nexto whenever facing it.

The trainer freezes the original playing policy once in `neural/competitive-base.pt`. A low-priority evaluator checks the main playing average after the upgrade and every 1,500 generations thereafter. It compares each model against full-strength Nexto in eight 45-second 3v3 games per set. Each set includes kickoff, midfield, attack and defense on both colors. Norm uses the LAN kickoff rule. The simulator uses reproducible pickup ordering for ties.

* **Fixed starts** show progress against the same four situations over time. Compare wins and goals first. Extra touches and faster driving can come at the cost of defense.
* **Fresh starts** give both generations the same new situations each time. Combining the two sets gives 16 short games per generation. Small changes in a single comparison can come from a few plays.
* **Open play** compares Norm directly with Nexto in the fixed games. Closest-to-ball share splits ties. The recovery metric counts landings after flights above 250 units that return to the floor moving forward at least 900 units per second, aligned with at least 80% of the horizontal speed.

The trainer publishes `neural/gameplay.json`. The evaluator uses `neural/competitive-pending.pt` to resume interrupted comparisons and publishes `neural/competitive.json` with up to 64 completed fixed results. Only complete paired sets appear on the dashboard. Evaluation games supply no optimizer updates. The former route-only learner is retired. Its archived files are outside the main training and approval paths.

### Learning from missed plays

Training revision 21 adds high aerials to the existing match lessons. The simulator tests alternatives during training. The live neural driver uses the team kickoff rule below for standard team spawns.

* **Earlier aerial** starts from a copy of an actual simulated play, including the challenger's recent actions and match history. Other cars repeat their recorded controls for up to 25 decisions on short challenges or up to 41 on long climbs. The trainer tests up to five combinations of takeoff timing and pitch. A clean airborne touch must beat the original play and a grounded pursuit, move the ball forward and survive a follow-up check. Touches above 1,000 units must also repeat after resetting the simulation. Other cars can react differently in a real match, so these short comparisons only establish what worked against the recorded movements.
* **Aerial race** uses varied starts with active opponents. A grounded retry must lose to a rival. The airborne attempt must win the ball and produce a useful result. Low-boost examples include traveling on momentum and using a second jump without boost.
* **Lower aerial practice** also lets the learner make its own attempt at each verified race. The trainer keeps successful flights and pairs their controls with high aerial practice in each update. After a restart it collects at least eight successful lower flights before adding high aerial examples to the optimizer.
* **High aerials** test minimum ball heights of 800, 1,000, 1,300 and 1,600 units in 1v1 through 3v3. The ceiling is 2,048 units high. Each setup has one target. A pilot first proves that a useful interception is possible. The learner gets the same approach, takes control before the jump and sees ordinary match observations. A useful touch requires a boosted flight from the floor, sole first contact at height, and a strong upfield hit that survives the follow-up. The ball must clear the target immediately before and after the collision. The instructor teaches airborne steering and boost on misses. The trainer can keep the learner's takeoff and try a midair correction, which must succeed before it contributes an example. To test timing it can withhold one jump input and let the learner play on. It pairs examples where waiting saved the touch with examples where waiting cost the touch.
* **High saves** start with a verified incoming shot, varying the angle, speed, height and approaching attackers. After a concession the trainer can test up to three alternative jumps from Norm's own approach. A correction qualifies only when the idle keeper also concedes, the keeper makes the sole airborne interception and the ball stays safe through a one-second follow-up. The trainer pairs these lessons with successful low and cross-post saves so Norm also practices staying low. Each pool needs eight examples before high-save rehearsal begins. Only the original high-shot attempt counts toward the dashboard save rate.
* **Wide shot** replays a missed ground shot from the same start. The trainer changes one steering decision and checks that the resulting first strike is on target and clears nearby traffic. It excludes likely passes. A narrow boost-release check also covers support players who can conserve fuel without giving up a race or leaving a threat uncovered.

In **Practice AI → Training quality → All modes**, the high aerials table shows the learner's first attempts on verified setups, accumulated across generations. A successful correction never changes those scores. The corrections table counts verified examples and decisions used for training. A single example can supply several decisions. Uses include later repetitions. The example pools refill after a restart. Each pool samples without repeating a decision within one update, and padding contributes no training signal. The trainer keeps the real actions, returns and rewards separate from these examples. The approval tests are unchanged.

Run these diagnostics from the repository root with the neural Python environment. Each reads the latest export by default and accepts `--export` for a saved model.

* `practice/neural_air_probe.py --cases 24` checks 72 separate, repeatable races across the three modes. It gives the model control before the takeoff decision and measures contact and follow-through. The reference pilot can win every selected start, so these results measure execution on known opportunities.
* `practice/neural_air_probe.py --high --cases 24` checks 288 held-out opportunities across all four minimum heights and all three modes. Use `--heights 1300 1600` to focus on the highest balls. Compare exports with the same seed and case count. These tests measure the ability to execute a reachable high challenge. A grounded retry need not lose, so the results cannot establish whether jumping was the best tactical choice.
* `practice/neural_ground_probe.py --cases 96` checks shot placement on 288 uncued starts at different clock times. The on-target count measures first strikes. Wide counts clear misses suitable for a steering correction. Other covers the remaining attempts, including blocks and lost races. No retries change the score.
* `practice/neural_race_probe.py --refuel` tests 96 fixed boost routes outside the training seeds, split evenly across doubles and standard, both colors and three pad types. A reference driver must solve each route and a coasting car must miss the pickup. Norm gets one attempt on each selected route. Compare the same number of starts with each export. This test measures execution when a route is available. Use the open-play match results to check whether Norm chooses those routes at useful times.
* `practice/neural_opportunity_probe.py --pairs 3 --seconds 60` checks how often either team launches and wins first contact in ordinary side-swapped simulations. Its estimated opportunities can include unreachable balls. The jump label count covers the existing race instructor. Alternatives verified later on a copy of a play are counted separately.

### First touches and acceleration

Training revision 15 adds loose-ball races to another 9% of situation starts. The training coach compares predicted intercepts for both teams, allows space for an airborne teammate and looks for a powered takeoff or an early run-up. It leaves the controls to the neural network. Short examples include the approach to a bounce, earlier inputs, and decisions to hold back. Jumping, spending boost and reaching supersonic speed earn no points by themselves.

In a close ground race the first car can earn the same once-per-play bonus as a high challenge. It has to close the gap, arrive within the original forecast window and make the first useful touch. An opposing touch, a double commit, danger to the home net or a stalled follow-through can cancel the bonus. On short rolling approaches, the coach teaches acceleration with the wheels down.

The instructor also tries alternate routes from identical starts. A high challenge must beat staying on the ground. An accelerated ground run must beat throttle alone. A speed flip, wavedash or linked pair of ground dashes must yield a stable landing and a measurable lead over ordinary driving with the available boost. Each accepted route needs a clean, productive first touch. The trainer records these examples under `quality.races[].lessons` in its status file. The adjacent `match` counts describe sampled decisions in full simulation games, excluding kickoffs. Multiple decisions can occur during one race.

Run the following checks from the repository root. Each reads a frozen export without affecting training or qualification. Supply `--export` with the path to a saved model for comparisons.

```text
practice/.local/neural311/Scripts/python.exe practice/neural_race_probe.py
practice/.local/neural311/Scripts/python.exe practice/neural_race_probe.py --rolling --pairs 48
practice/.local/neural311/Scripts/python.exe practice/neural_race_probe.py --acceleration
```

The first check pairs open races with already-beaten and teammate-led starts. The second watches continuous self-play after two seconds of buildup. Models can create different opportunities from the same starting positions, so compare rates and sample sizes together. The last check counts a verified maneuver separately from winning a first touch or reaching supersonic speed.

### Core practice and examples

**Closest goes, left breaks a tie.** At standard 2v2 and 3v3 LAN kickoffs, Norm picks the closest teammate to the ball at spawn. For mirrored spawns, left means the player's left facing midfield, positive X for Blue and negative X for Orange. Human teammates count. A right diagonal still beats a left offset. Norm keeps that assignment as the cars move. The taker drives and flips toward center, the next car trails and the third covers. The opening ends as soon as the kickoff ends or the ball moves, with a three-second limit. This applies to every selected generation and leaves 1v1 unchanged.

Kickoff practice uses the same spawn order. The instructor rehearses the initial steering, boost, jump, release and forward flip. A successful example also has to keep the ball forward through the initial reply. Training scores the actions the learner actually chose. Standalone drills and qualification measure the unassisted model.

A second GPU simulation runs 49,152 short, parallel 2v2 and 3v3 ground plays per batch once enough suitable training starts are available. It simulates car motion, boost consumption, contact, ball travel and rebounds over 1.6 seconds. Aerials, wall driving and car collisions need the full simulator. Proposals with a consistent advantage face paired RocketSim checks before any control targets enter training. The dashboard counts these approximate plays separately from RocketSim decisions. GPU simulations overlap CPU work, so the duration of CPU collection includes time when the GPU is busy.

The network sees the current observation and one from roughly 130 ms earlier, including ball motion, nearby pads, car orientation and motion, teams, score and time where available. It chooses five three-position axes and three buttons at 15 Hz. PPO updates the policy and its value estimates from simulated play. A separate training objective forecasts movement a quarter second ahead. The car only sees past and present information.

Each observation retains the 27 history measurements introduced in format 4. Each car tracks up to half a second of ball and car movement, its own velocity changes and the progress of up to five other cars toward the ball. It tracks cars by identity even as their distance order changes. The network also sees the previous command and how long jump has been held or released. Replays provide only previously recorded controls, with missing channels marked unknown. Short movement history resets between plays, respawns, recording windows and gaps in the input stream.

Training revision 9 uses controller format 6. A gated recurrent layer reads six time-weighted summaries of the past 15 seconds, oldest first. The age boundaries are 15, 10, 6, 3, 1.5, 0.5 and 0 seconds. Each summary includes ball movement, the driver's motion, pressure, support, likely possession and evidence of a transfer. Missing periods are masked. Each training example carries its own history so shuffling examples cannot transfer memory between plays. The policy and value estimate use the same context.

Player attention weighs teammates and opponents separately using their current movement and anonymous tendencies. These track closing speed, pursuit, retreat, withdrawing from a challenge, positioning behind the ball, observed boost use and time airborne. A withdrawal or likely pass is only a motion cue. Tendencies survive goals but reset for a new match or changed LAN lineup. The model learns across games through its weights. It keeps no named player profiles.

The trainer preserves both observations, policy weights and Adam history when upgrading older checkpoints. Added input columns and the output of the new memory branch start at zero. Earlier demonstrations retain their original observations with absent history masked. The memory counters in `neural/status.json` count simulated decisions with measured play history beyond 3 and 10 seconds and decisions with more than 2 seconds of player observations. They measure training exposure.

Run `practice\.local\neural311\Scripts\python.exe practice\neural_memory_probe.py` from the repository root for a read-only diagnostic. Both teams use the same frozen weights, one with long history and tendencies masked. The test swaps sides in 2v2 and 3v3 and counts how often the extra information changes a command on the same state. Qualification still requires the independent matches and skill checks.

Each goal counts for three reward points and the final match result counts for four. Smaller rewards recognize successful drills, approaching a new closest distance in interception drills, sending shots on target, reducing danger and directing the ball toward an open teammate. The trainer estimates a direct shot from ball velocity, goal width and height. These estimates can miss bounces and interceptions. Positive touch credit has a cap of 0.65 per play. The first eligible teammate contact in a game situation also checks for available cover or crowding. The independent tests still use actual match scores and the six existing skill checks.

Training revision 6 follows eligible touches for up to two seconds, ending early on a goal or reset. Repeated touches cannot restart the clock. The outcome includes attacking progress, sustained possession, passes, danger, recoveries and costly turnovers. Outcome bonuses share the play's touch budget. Penalties also have a limit. Contested touches and incomplete plays do not automatically count as losses.

### Building an attack

Starting with training revision 10, 24% of situation starts in each mode are dedicated to building an attack. Norm approaches a moving ball with space to carry, pass or shoot. The defenders act throughout, including counterattacks where they start out of position. The same controller drives the entire learning team without a drill cue. Pressure increases separately by mode based on successful plays. Full matches, other situations and independent qualification continue.

**Building an attack** on the Practice AI dashboard counts each dedicated start at most once per stage. A controlled carry needs a deliberate touch and five consecutive controlled observations. Advancement requires moving the ball more than 420 game units closer to goal with control, or completing a directed pass to an active teammate. A shot must follow an advance and improve the projected path toward goal. A one-touch finish can advance and shoot at once. A goal requires an actual score from a qualifying shot. An opponent touch or simultaneous contacts end the sequence. A useful first-time shot can still earn ordinary goal credit without counting as a constructed attack.

The trainer also follows these sequences in normal simulated games. Each stage pays once per play, with credit for the passer as well as the finisher. Successful touches can supply throttle, steering and boost examples from up to four prior decisions in the same rollout. These examples only affect imitation targets. The original actions, probabilities and match results stay intact.

Starting with revision 11, two thirds of team attack starts draw from four setups. They offer a short pass, a longer lead pass, a diagonal pass back or a side-wall pass. The remaining third use the original loose-ball starts. The instructor considers an open shot first and checks the projected receiving point and moving opponents along each passing lane. A back pass needs a safe angle away from our goal and either incoming pressure or a car already approaching from upfield. In standard, the covering player stays central and drops deeper as a challenge approaches. These are training examples. The neural policy chooses the actual controls.

**Teamwork in attack** counts each tracked 2v2 or 3v3 start once per row. Earlier starts still contribute to **Building an attack**. A safe option is a projected lane during control. A teammate earns creation credit only after active movement opens a lane that coasting would have missed. Cover requires a moving third car to remain goal-side through an advance. Pass attempts are inferred from the ball separating from the sender toward a reachable teammate and can include first touches. The first completed pass in a start determines its type. A wall pass requires an observed side-wall rebound. A direct pass back travels more than 250 units downfield toward the team's own end. Other direct passes longer than 1,950 units count as long. An active reception must control or redirect the ball forward. It earns a separate bonus even after a carry.

One in eleven demonstration rows is reserved for verified save and kickoff sequences once enough distinct examples exist. Each skill gets half of those rows. Recent performance and retention steer practice toward the modes losing ground. Fresh drills still cycle through every core skill. Qualification continues to use separate scenarios and the same promotion requirements.

In doubles and standard, **Coordinated passing** follows a clean reception for up to three more seconds. The receiver can cushion the first touch, carry upfield, play a second pass or shoot immediately. The dashboard separates these overlapping actions from confirmed goals. The comparable retention rate still measures receiver control 0.8 seconds after the reception, among passes with a clear follow-up. A quick shot can succeed without counting as retained possession. Each mode adjusts difficulty independently. Instructor examples for both roles must end with the intended receiver controlling the ball.

Training opponents include mixed teams with an aggressive challenger, a partner using another playstyle and, in standard, a third car. An off-ball rival can take a lane to a bump or steal boost. After a turnover, dangerous touch or concession in simulated game play, the trainer can reconstruct a recent ground approach from that same rollout. It compares alternative steering and boost against the original inputs in RocketSim for initial holds of 8 and 16 physics ticks with the same follow-up policies. Only a consistent advantage at both durations can change auxiliary control labels. The sampled actions, rewards and returns stay intact.

The trainer rehearses successful examples from separate RocketSim starts. It runs the proposed inputs through the simulator, keeps controls through the successful move and discards failed attempts. Occasionally it hides the clock, pad and flip information absent from replay clips. The trainer makes a short round of supervised updates at initial calibration, then keeps a mix of demonstrations, replay examples, ground driving and recovery guidance in the regular updates. It refills a temporary buffer of up to 8,192 decisions after restarts. Once the buffer contains at least 24 takeoff decisions, about one in eleven demonstration samples specifically rehearses the first six decisions of successful aerial launches, including the release before the second jump. A quarter of demonstration samples also hide the objective in both observations to practice carrying the same skills into ordinary play.

In **Practice AI**, open **Training time, skills, replay examples and offline tests** to compare the last independently tested challenger with its baseline. Select a mode to see successful attempts out of the same number of starts. The dashboard identifies tests from before the current training revision. The practice table covers fresh attempts since the last mechanics scoring change.

For a smaller repeatable diagnostic run `practice\.local\neural311\Scripts\python.exe practice\neural_probe.py --trials 12` from the repository root. This reads the latest training checkpoint and compares 12 starts per skill in each mode with the current scripted driver. It prints the scripted snapshot fingerprint, personal contacts, approach controls and separate aerial results for midair starts and ground launches. The ground check measures a projected shot on target. These diagnostics use their own seeds, leave training files untouched and cannot approve a driver.

On a CUDA system with at least eight physical cores, ten available logical processors and 18 GiB of available memory at launch, the neural trainer divides its twelve fields among six CPU workers. In gameplay each worker runs one situation and one match. In balanced training it pairs one drill field with a situation or match field. Smaller hosts use up to four workers according to cores, available processors and memory. CPU-only training keeps one worker. In multi-worker CUDA training a separate trainer owns the GPU and runs the searches while the workers advance the fields. A worker failure leaves the last complete checkpoint intact.

RocketSim still advances the cars and ball. At startup the trainer looks for a compiled copy of the ball forecast and car arrival calculations. It builds one locally with Rust if available, and falls back to the Python estimates if the build is unavailable. The `nativeInterceptions` field in `neural/status.json` shows which path is active. Live ball predictions supplied by the game take precedence. Workers share buffers for policy weights, opponents, exploration noise and simulation results. Each worker writes its own section and the trainer waits for all sections before using them.

Each generation uses one frozen policy. The GPU draws independent exploration noise for every car and tick in one batch. CPU workers pick controls locally using that noise and report the original action scores, observations, rewards and resets. Before changing any weights, the GPU evaluates the critic for the whole generation, computes the original action probabilities and assigns credit independently for each seat up to the next reset. A continuing play uses its own final observation for the remaining value estimate. The trainer normalizes credit once across all fields and updates a single model.

Open the neural details in **Practice AI** to compare simulation time, model update and validation time, and overhead for the last generation. The GPU updates weights in bursts between CPU simulations. These timings show elapsed time, including data transfers. Use simulated decisions per second across several warmed-up generations to compare training speed. Startup, replay refreshes and saving candidate models add occasional delays.

Training keeps full precision. To compare CUDA precision on a copy of the current model, run `practice\.local\neural311\Scripts\python.exe practice\neural_precision.py` from the repository root. This checks gradient time, gradient agreement, control choices and policy drift on the same replay observations with synthetic advantages. It saves no weights and does not measure playing strength.

### Choosing a worker count

Automatic selection uses at most six simulation workers. For a local override, put a whole number from 1 to 12 in `neural/workers.txt` in the AI data folder. Both the dashboard and the launcher read it on the next training start. Write `auto` to restore automatic selection. For a single manual run, `run.py train --workers 12` takes precedence over the file.

On a CUDA machine eligible for six workers, each extra worker requires another logical processor and another GiB of available memory at launch. Twelve workers require 16 available logical processors and 24 GiB free. CPU-only training stays at one worker. The simulation still has twelve fields and the same decisions per generation. With twelve workers, each runs one field and the trainer waits for the slowest field. Compare sustained decisions per second while a match is running.

### GPU ground interception practice

While the CPU simulates full plays, a separate CUDA stream searches for better steering and boost choices in short ground approaches. Gameplay mode keeps up to 768 distinct eligible observations from previous rollouts and training clips. The search waits for at least 96 before starting. Only balanced mode fills gaps with generated ground drills. The search skips crowded approaches, jumps, kickoffs and other situations outside its simplified model. It leaves held-out recordings and evaluation starts alone.

Each batch tests 96 starts with six initial choices, 256 follow-up plans and 16 variations in movement and traction. Each path looks ahead up to 1.2 seconds. Repeated batches vary the plans and conditions. The trainer adapts the number of batches to the time available during CPU simulation. The first generation takes longer to prepare the CUDA graph. CPU-only trainers skip this search.

The search proposes a short list of actions. RocketSim runs up to 16 paired checks per generation, using the proposal and current model's choice from the same start with the same follow-up controller. Only examples where the model already chose forward throttle without a jump or slide qualify. Each proposal changes exactly one input, either steering or boost. Team proposals must improve both when held for three decisions and when applied for a single decision. The original actions and rewards remain intact. Practice AI counts these possible paths, verified training examples and full simulation decisions separately. The batch time overlaps CPU simulation and is an average for the latest generation. Qualification still uses the full match and mechanics tests.

The GPU ranks six steering and boost choices across the same 64 variations of each team start. A batch covers 128 starts. The CPU workers receive the frozen policy first. The trainer runs searches and verifies proposals while the workers simulate games. It uses their completion times to estimate how much time remains after ground searches. It can grow from one to five team batches per generation and reduces the budget when searches delay learning. It draws from 2v2 and 3v3 games, keeping the modes balanced while both are available. Extra batches require enough distinct eligible starts.

RocketSim checks the top four distinct proposals in a single batch, or up to eight across multiple batches. The dashboard counts the short plays separately from verified examples used for training. The trainer reuses separate CUDA graphs for regular updates and batches with up to 24 verified examples. Padding carries no supervision and only actual examples determine the weight. Each update still checks the loss, gradient norm and policy change before stepping the optimizer. CPU runs and unsupported batch shapes use the ordinary update path.

The sampler also produces anonymous sequences in `neural-replays.json`. It reads the original archives in place and separates training and held-out games before extracting clips. The cache rotates within a 32 MB limit with separate frame budgets for each mode and split. Both older short clips and continuous sequences of up to 128 samples at 8 Hz are supported. The last two samples supply future targets, leaving up to 15 seconds of history for the controller. A cut, gap, missing car or teleport breaks the sequence. Cached clips start with empty player histories because they contain no game identifiers. Steering, throttle and replicated button states can provide partial examples. Unknown controls are masked, including aerial axes absent from the replay. Replay agreement counts individual known controls, including common actions such as leaving jump released. A high percentage alone says little about match strength. Example totals include repeated sampling of clips.

### Replay library passes

The trainer loads the rotating cache at startup. A background process prepares subsequent versions while training continues with the last complete set. A failed refresh leaves those examples available.

Alongside the rotating cache, the trainer walks the configured Replay Training folders and ZIP archives in order. It checks each recording against the imported library by file hash and reads up to 256 samples per game. It picks one extended sequence when available and spreads shorter, nonoverlapping windows across the rest of the match. The reader follows the same anonymous seats in chronological order. It can carry player tendencies between windows of this game, resets movement history at each gap and clears all profiles between games. It mixes training rows after computing each observation from the available history. Roughly four games in five supply training examples. The remaining games measure agreement with recorded controls and never supply gradients. Duplicate games, unmatched files and invalid recordings are counted separately. A fresh pass samples different windows and includes new files.

The CPU decodes recordings, checks continuity and assembles observations. The GPU trains on recorded controls, future velocity and other cars' movements. Each professional example receives full weight, SSL receives 95% and the remaining high-level group, including GC and games without a verified rank, receives 65%. These are per-example loss weights. The larger sources can still contribute more examples overall. When the random cache is available it keeps at least half of each replay minibatch for a mix of modes and sources.

The trainer checks the next quarter to half second of recorded play for signs of avoidable mistakes. It can reduce imitation weight while retaining the forecast targets. A small subset of rotating training clips also gets a paired RocketSim test from the same start. Only consistent advantages at both horizons change steering or boost labels. These approximations cannot establish the best possible action. Dashboard replay checks count repeated uses of examples, whereas library progress counts completed games.

The library keeps two decoders running when the host has at least 12 available threads and 8 GiB of free memory. It uses one on smaller hosts. Set `NORM_REPLAY_WORKERS=1` before launch to limit decoding to one worker. Results return in archive order. A generation can draw from several fresh games without waiting for the next recording to finish decoding. If an update stops early, the next generation resumes at the first unused row.

The **Replay library** section in **Practice AI** tracks the current pass. A game counts as trained once all its usable sampled rows have reached completed optimizer steps. The position within a game is saved with the model in `training.pt`. A small local `library.keys` index contains only one opaque digest per recognized game for deduplication. Keep it with the checkpoint. Reading ahead never advances the saved position. Pausing training also stops this reader. If a source drive or database becomes unavailable the trainer retries from the last acknowledged position and continues its other practice.

Advanced exercises end when their scorer records a final outcome. Partial progress contributes to learning without counting as completion. Some difficult exercises have two prerequisite stages. A prerequisite alone cannot complete the full drill. The trainer rotates specialist demonstration attempts every three generations and keeps up to three distinct verified sequences per skill and setup in `specialist-demonstrations.bin` across restarts. Once four skills have sequences, about one in eleven demonstration rows rehearses those skills with equal sampling by skill. Instructor successes and the policy's own drill success counts remain separate.

### Qualifying for approval

The background evaluator can advance up to twelve matches at once, grouping decisions by frozen policy. Each field has its own RocketSim physics, clock, car histories and score. CUDA graphs use full precision and check the first batch against the CPU. Decisions with nearly tied controls get a CPU recheck. If acceleration fails the evaluator continues on CPU. Running the trainer with `--cpu` also keeps evaluation on CPU. Skill trials stay separate.

The dashboard shows the number of matches in progress, their approximate elapsed game time and which device makes the decisions. Only complete groups enter the saved results, in the original schedule order. Stopping midway through a group repeats that group on resume. Existing completed results and frozen opponents stay in place.

For newly started assessments, each match verifies a seeded priority for cars reaching the same boost pad in one physics tick. The priority varies across starts. If the installed simulator cannot verify the order, the evaluator warns and uses ordinary reference physics. Tiny differences during collisions can still produce different outcomes on repeated runs. Separately, cars choosing between equally close pads prefer a ready pad and break remaining ties relative to their own team. Paused assessments finish using the pad rules they started with.

Starting with generation 2, the trainer publishes a candidate every 25 generations. The evaluator freezes the newest available candidate after each completed assessment. Both the incumbent and candidate play the same two scripted opponents from 16 starting situations per mode on both colors. They also play each other from those same starts on each color. Each assessment covers 384 reference games, 96 direct games and 1,152 skill trials across three modes. Regulation lasts five minutes with up to one minute of sudden-death overtime. The study dashboard separates the reference and head-to-head records. These simulated tests cannot establish a human rank.

Each mode qualifies independently after the complete assessment. The incumbent starts as the original driver or an existing global champion. A promotion in doubles changes only the doubles incumbent. A paused assessment from the previous format finishes with its original schedule and rules.

Under approval rules v4, a win earns one point and a draw earns half a point. The candidate must gain points overall and at least tie the incumbent head-to-head. Against each scripted opponent it can give up at most two points per 32 games. Its overall goal difference per game can fall by at most 0.25.

Each starting situation contributes one comparison across both colors and all opponents. The one-sided paired sign test excludes tied starts. A result of p â‰¤ 0.02 clears the match evidence requirement immediately. If the candidate meets the match safeguards and 0.02 < p â‰¤ 0.20, it gets one confirmation round of 16 fresh starts (160 games) in that mode. It must gain points in the new round, meet the safeguards across both rounds and achieve a combined p â‰¤ 0.03. Splitting the 5% threshold between these two tests limits the risk of a false positive for a single assessment in one mode. That limit does not apply across generations.

For each skill, both controllers get 32 attempts from identical setups. A net loss of more than two successes triggers another 32 paired attempts for that skill. If losses across skills add up to more than six, every declining skill gets a retest. The final check combines both rounds, scales each deficit to 32 attempts and applies the same limits. Improvements in other skills cannot cancel a deficit.

The dashboard shows extra matches and skill retests as they run. Under **Practice AI â†’ Approval decisions**, the most recent completed assessment shows the change in match points for each mode, improved, worse and tied starts, any allowed declines, and what held a candidate back. Match tables cover the initial games. The approval decision uses all scheduled evidence.

The local `neural` directory contains the resumable `training.pt`, rotating opponents, assessment progress, the latest completed result and passing models with their test records. The atomic `mode-champions.json` index identifies the approved generation and receipt digest for each mode. After checking the assessment and archived weights, the trainer atomically publishes `approved-1.v8.npz`, `approved-2.v8.npz` or `approved-3.v8.npz` with the team size embedded. A global `approved.v8.npz` can cover a missing per-mode file. Running drivers can finish with their existing exports. A newly launched driver prefers version 8 and can fall back to version 7, version 6, version 5, version 4 or original exports. When humans are playing, the driver checks for a compatible model at spawn, at play boundaries and when team sizes change. All cars share the selection for that play. No training runtime loads in the game process.

### Checking progress

Open **Practice AI** in the [local study dashboard](../companion/README.md#studying-successive-matches-on-one-windows-pc). It checks for updates every second by default. A live generation needs a report from the driving process. Training, testing, approved and currently driving generations can differ.

The repeatable quality check uses six starts for each of five situations in each mode, 90 starts in all. The evaluator compares first contact and the following play with the previous measured generation. It runs this check between assessments when at least 1,000 generations have elapsed. Qualification still depends on full matches and skill trials.

Held-out replay timing uses the model's own previous button predictions alongside recorded physics. Each jump, boost or grounded powerslide press can match once, first exactly and then within one adjacent replay sample (125 ms). Extra presses are reported separately. These counts measure input agreement. They cannot establish whether an actual maneuver succeeded. Training gives extra weight to observed transitions in both directions and ignores airborne powerslide labels that can represent air roll.

### Storage

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. If this folder is a Windows directory junction, practice writes to its physical target. Run `npm run practice -- status` to see the storage location. The study dashboard and its separate replay study stay under `%LOCALAPPDATA%\Norm Replay Study`.

### Optional GPU self-play

Run `npm run practice:gpu` from the repository root to benchmark a copy of
the current stage 7 autonomous driver. The default benchmark runs three PPO
updates in memory and exits. It leaves the live trainer, Academy, dashboard
and LAN lineup alone. The first update includes initialization overhead.
The printed rates include rollout collection and learning. They exclude
startup, saving and CPU validation.

For a fresh Windows machine, use `npm run practice:setup-neural` first. The
native build needs an NVIDIA GPU supported by CUDA 12.8, a compatible driver,
Git and Visual Studio 2022 with C++ and CMake tools. Run
`npm run practice:setup-gpu` once. It fetches the pinned
[RocketGPU v1.4.1](https://github.com/thecosmicskye/RocketGPU/tree/v1.4.1)
source and checksum-verified NVIDIA compiler packages into the ignored
practice build directory. RocketGPU is an unofficial RocketSim derivative.
Its MIT license and notices stay in the source checkout. The simulator uses
the same generated practice field as the CPU trainer.

```powershell
npm run practice:gpu -- --team-size 3 --fields 128 --window 128 --updates 6
npm run practice:gpu -- --run trial --updates 92
npm run practice:gpu -- --run trial --resume --updates 92
npm run practice:gpu -- --run league-trial --rival league --updates 92
```

Only named runs save files. The physical practice directory contains
`gpu-selfplay/<name>/parent.pt`, `candidate.pt` and `status.json`. A resume
restores the candidate and Adam state and opens fresh matches. To repeat a
trial from the same weights, supply `--parent` with that run's `parent.pt`
and use a fresh run name. A new run starts with fresh Adam moments and a
learning rate capped at 0.00003. The loss penalizes cumulative changes in
the action distribution relative to the frozen parent. The report shows
this divergence as `parentKL` and the change within each update as `kl`.
Neither metric measures playing strength. Use one process per run.
Each update consumes `fields × 2 × team-size × window`
car decisions, capped at 524,288. Decrease the field count if GPU memory
is tight. Use 1, 2 or 3 cars per team. Each field plays through successive
updates until regulation, a live ball at zero and any overtime resolve.
An overtime still tied after five minutes counts as a draw. At the default
window size, 92 consecutive updates cover even a game with maximum kickoff
pauses, extended play at zero and maximum overtime. Three updates cover
only 25.6 simulated seconds per field.

Eight 120 Hz physics ticks run per 15 Hz decision. Positions, pad timers,
contacts, history, predictions, controls and rewards stay on the GPU between
decisions. The CPU coordinates launches, update checks, logging and storage.
The direct driver has five independent axes, three buttons and pulsed braking.
The policy sees rotation assignments, ball projections and boost route
estimates. Exploration scales down from 0.40 to 0.18 over 256 updates.
The scale affects training only. The same probability law is used to collect
actions and measure policy changes.

Choose the opponent mix with `--rival`. The default `mixed` splits the fields
between self-play and the frozen starting driver. With 128 fields, `league`
runs 64 self-play fields, 32 against that frozen driver and 32 against
Nexto. Each opponent plays both colors. Use `self`, `parent` or `nexto`
for a single opponent. Nexto requires the existing verified local sparring
installation. Its observations and inference also run on the GPU. Keep
the opponent mix when resuming a run. A new mix needs a new run name.

When available, Norm uses the frozen launch and retained movement selector.
Only controls sampled by the learner contribute to its policy gradient.
The critic also sees the consequences of selected movements. Opponent rows
are excluded from both. The learner separately rehearses up to 512 saved
control examples. Retention scores describe those same examples. They
cannot establish that a move works in play.

Rewards include goals, results, opponent possessions and changes in ball
territory and team proximity. The GPU counts first contact per 15 Hz
interval. A contact on both sides in one interval is reported separately.
Contact alone earns no bonus. Training totals include games in progress
for touches and goals. Only finished games contribute wins and losses.

The GPU omits the full Academy fallback used during LAN play. Forecasts,
roles, collisions, reward shaping and the last bounce at zero can differ
from the CPU trainer. Use independent RocketSim checks before judging a
candidate. These checks leave the current driver and Academy records intact.

```powershell
$run = Join-Path $env:LOCALAPPDATA 'Norm Practice\gpu-selfplay\trial'
$python = 'practice\.local\neural311\Scripts\python.exe'
& $python practice/gpu_compare.py
& $python practice/gpu_parity.py --candidate "$run\candidate.pt" --parent "$run\parent.pt"
& $python practice/gpu_validate.py --candidate "$run\candidate.pt" --parent "$run\parent.pt" --team-size 3 --seeds 36 --seconds 30
& $python practice/gpu_validate.py --candidate "$run\candidate.pt" --parent "$run\parent.pt" --controller academy --team-size 3 --seeds 36 --seconds 30
& $python practice/gpu_sparring.py --candidate "$run\candidate.pt" --parent "$run\parent.pt" --team-size 3 --kickoffs --seeds 20
& $python practice/gpu_sparring.py --candidate "$run\candidate.pt" --parent "$run\parent.pt" --team-size 3 --seconds 300 --seeds 2
```

`gpu_compare.py` checks physics on identical starts, including jumps and shots.
`gpu_parity.py` compares raw driver outputs from the same RocketSim frames.
`gpu_validate.py` swaps colors for paired plays ending at the first goal
or time limit. Its default uses saved movements when available. Use
`--controller raw` for independent controls alone or `--controller academy`
to also enable the frozen Academy fallback.

`gpu_sparring.py` uses the Academy fallback for both drivers against the
same full-speed Nexto opponent. The kickoff check separates first touch
from advantage 1.2 seconds later or at a goal. Its wins and losses refer
to that follow-up estimate. Use `--seconds 300` to play entire matches
on each color, including overtime. The optional `--opponent protected`
works for matches and short probes. Repeat with fresh seeds after tuning.
No test promotes a candidate or changes Academy graduation requirements.

### Pro replay outcome chains

Some situation rollouts start just before a contested first touch or defensive recovery
in a verified pro or all-Supersonic Legend (SSL) replay. The extractor uses consecutive
physical samples and rejects
ambiguous impacts, missing follow-through, and passive landings. The original trajectory
is evidence for selecting a start, not a ghost driver or a prediction shown to Norm.
Both teams react in RocketSim. A contested touch alone earns nothing: Norm must make a
clean touch, avoid a turnover, establish possession for his side, then actively make the
next play. A recovery requires getting back to cover, landing under control and moving
on from it. A small progress reward requires sustained active control; only the completed chain
is counted as success. The terminal reward is bounded and separate from match shaping,
which is unchanged for other lanes. No specific flip, aerial or button sequence is required.

The trainer uses the existing whole-match training split. A bounded pool grows as
verified pro and SSL examples arrive from the replay stream, at most one per kind from
a match. Useful starts from the rotating cache also remain available in memory.
A bucket needs at least four distinct starts before it displaces regular situations. On these starts the trainer reports attempts,
first stages and complete chains separately, with counts by source. Evaluate uncued transfer with
`neural_pro_replay_probe.py --clips <frozen-split-file> --checkpoint <checkpoint.pt>`.
Use the same frozen snapshot and opponents for comparisons. It reads only held-out clips
and runs the policy and an idle-actor control on the same starts. A zero-start row is
missing coverage, not failure. This probe does not change the match approval criteria.
