# Norm practice car

Norm drives its own car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

Run `npm run practice:setup-neural` once to install the neural trainer. The separate Python 3.11 environment contains the simulator and the CUDA 12.8 build of PyTorch. It uses CUDA when available and can train on CPU. Run `npm run test:neural` to check learning, checkpoints and qualification. The car only needs the regular practice environment to drive an approved model.

### After a restart

Double-click [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) in the project folder. A desktop shortcut can point to that file. The launcher starts or reuses the verified RLBot server, LAN watcher, replay learner with simulation training, and local study watcher. It opens **Practice AI** once the dashboard is ready. Repeating the command reuses running workers. It leaves Windows startup, the Discord bot, Companion and Rocket League alone.

Open Rocket League in its [offline mods mode](https://www.epicgames.com/help/c-37599050/c-42869540/how-to-enable-easy-anti-cheat-for-rocket-league-a16737879) with RLBot connected to the local controller on port 23233, then host the LAN game yourself. The desktop **Play Rocket League with Norm** launcher on the training PC does both startup steps. Use it with the game closed. It follows [RLBot's Windows Steam launch procedure](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/LaunchManager/Steam.Windows.cs). It leaves the normal Steam launch preferences alone. Replay and simulation training can continue while the game is closed.

The watcher checks the current game log for the offline mode and controller endpoint before subscribing and again before changing a lineup. A socket connection alone can be misleading. [RLBot can change a join into a match restart](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L72-L100) if it cannot recognize the running game. When the launcher reports that the game is already open, finish the current game, exit and use the desktop launcher again.

The launcher remembers the folder containing the bot’s existing configuration in `%LOCALAPPDATA%\Norm Practice\bot-home.txt`. It saves only the folder path. If the installation moves, put the new folder on one line in that file or set `NORM_HOME`. See `%LOCALAPPDATA%\Norm Practice\logs` for worker logs.

### Start and stop training

Use **Practice AI → Stop training** on the local study dashboard. The trainer saves completed work at its next checkpoint, normally within ten drills. A partial generation does not enter the comparison chart or replace the live policy. Replay sampling and local study collection pause too. The dashboard stays open. Cars running the updated driver continue driving with learning and random exploration paused. Older cars need to spawn again to pick up that control.

**Start training** launches the replay learner, simulator and installed neural trainer and resumes the local study. The neural evaluator starts with the trainer. **Stop training** also pauses both neural processes. The trainer keeps completed generations and optimizer state. The evaluator keeps the frozen candidate, opponents, starting situations and completed tests. An interrupted match can run again. Neither button changes the match, RLBot host, Discord bot or Companion. The full Windows launcher also resumes continuous training. These controls require the study watcher and use a loopback connection with a per-session token. A standalone copy of the HTML cannot operate the trainer.

| Command | What happens |
| --- | --- |
| `npm run practice -- status` | Read the saved training and match totals. |
| `npm run practice:replays -- --bot-home "<running bot folder>" --watch --train` | Read accepted replay summaries, keep up with new matches and run simulation batches alongside the driver. |
| `npm run practice:replays -- --status` | Check the replay learner. Use `--stop` to stop after its current work. |
| `npm run practice -- train --episodes 1000` | Practice in RocketSim, then compare with the current version. |
| `npm run practice -- train --episodes 1000 --workers 1` | Run one generation on a single worker. The optional manual limit accepts 1 to 6. |
| `npm run practice -- play` | Start a five-minute 1v1 against a built-in All-Star bot. |
| `npm run practice -- server` | Start or verify the local RLBot server without launching a game. |
| `npm run practice -- host` | Wait for your hosted LAN Soccar games and add Norm to an open slot. |
| `npm run practice -- stop-host` | Stop automatic joins and leave the current game open. |

Only `play` launches an exhibition. It uses Steam by default. Append `--epic` to `play` for the Epic launcher.

## Playing on a LAN

1. Run the host command once for the session. If the local RLBot server exits while Rocket League is running in verified offline practice mode, the watcher can restart the pinned server. It waits for the game to reconnect and checks the current roster before considering a join. Repeated failures increase the retry interval up to 30 seconds. The watcher leaves the game, menus and other servers alone. A normal game session without an RLBot connection cannot accept Norm.
2. Host LAN Soccar on this PC with stock bots off and join a team. The watcher checks the local login, map, team capacity and LAN socket, then waits for the same lineup on advancing frames. It includes the local host on their existing team in the [RLBot spawn request](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L431-L452). Other LAN players keep their existing connections.
3. Norm chooses the less populated side, with Blue preferred on a tie. A full room, an unverified host, unknown capacity or an existing bot prevents a request. The watcher rechecks the room and all occupied slots immediately before asking for **Continue and Spawn**. A single-car confirmation requires agreement between Rocket League's Stats API and RLBot on the current roster. A cached packet from a previous map cannot confirm the old car when the teams differ. The check and RLBot spawn are separate operations, so a simultaneous join is still possible.
4. To watch self-play, spectate and leave both teams free of human players for **30 continuous seconds**. Staying on the team picker that long has the same effect. The watcher fills both sides to the configured size, from 1v1 to 4v4. A lone verified Norm can stay on its original side. The local Stats API must be available. A missing packet, replay or disconnected feed cannot establish that a room is empty.
5. A player joining either team ends self-play. Norm keeps one car on the less populated side if there is room. When the LAN host reports a guest connecting before team selection, Norm can clear its slots first so the guest can pick either side. After the last person leaves the teams, another 30-second wait applies. This depends on the game reporting a login or roster change. The watcher cannot admit a connection that the game itself rejects.

Each car has its own controls, tactical history and rewards. All drivers update one shared live model in turn, so other cars can use the results during the match. A movement observation shared by several cars is sampled once per decision interval. Each scored goal counts once in **Self-play**, separate from goals for and against in ordinary play. The dashboard lists active drivers on Blue and Orange when it has a fresh report.

Use `stop-host` to stop watching without changing the match. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) explains host requirements. Follow [Rocket League’s mod rules](https://www.rocketleague.com/code-of-conduct).

### Mixed LAN exhibition

Spectators can opt into a six-car exhibition. Run `practice\.local\neural311\Scripts\python.exe practice\neural_train.py --exhibition on` in the project folder. Use `--exhibition off` to return to normal selection for future matches. This setting persists locally. Keep hosting the existing LAN room as usual. Neither command opens the game or changes the roster.

The driver checks that all six slots belong to Norm, with three on each side. It picks three player IDs at random to drive with the candidate. The other three use the original controller. The draw can split either way across the two teams. In **Practice AI**, the LAN exhibition roster identifies each car by name, team and controller. Assignments and weights stay fixed through goals. If a human joins or the lineup changes, the exhibition no longer applies and the regular LAN rules take over.

The trainer refreshes the local `exhibition.npz` snapshot at each candidate export while enabled. This optional file is separate from `approved.npz`. Matches with mixed controllers do not count toward promotion. In LAN play only cars using the original controller credit decisions to its shared model. The neural trainer picks up that experience indirectly through the original driver?s saved tactics and timing. Neural cars use frozen weights for inference.

## Learning from replays

Run the replay command on the bot host. It reads the existing stats connection from the bot folder, with PostgreSQL restricted to read-only access. The first run streams all supported 1v1, 2v2 and 3v3 summaries from the anonymous training library in small batches. The learner keeps aggregate statistics and a resumable checkpoint in `replay-totals.json`. It does not copy the replay archives or read private Discord player histories.

Every two minutes the watcher checks for new imports and merges the local study snapshot afresh. It checks for duplicate starts in the same mode when the date ranges overlap. The learner publishes a compact `replays.json` atomically. Omit `--watch` for a single pass. With `--watch --train`, the simulator runs successive 1,000-drill generations at below-normal priority, including validation and reference tests. It starts the next generation even when no new replays arrive. Scans run independently and the simulator can use saved snapshots during a database outage. A failed simulation waits 30 seconds before retrying. This worker runs for the current session and adds no Windows startup item.

### Parallel simulations

While the neural trainer is warming up or learning, the background rule-based simulator uses one worker. It still completes the same drills, promotion checks and benchmarks for all three modes, in sequence. The simulator checks the neural process and its latest report at the start of each batch. If the trainer stops or its report is more than 30 seconds old, the next batch can use up to half the physical cores, capped at four workers. Manual jobs keep their usual automatic limit or an explicit `--workers` setting.

Each mode keeps its own decision history, drill sequence and random seed. The coordinator combines new skill observations with the saved totals and writes one checkpoint. Workers never write their own models. On a stop request the coordinator collects each worker’s last checkpoint before releasing the training lock.

During testing, independent trials can run together. Each mode still compares the current timing and candidate timing before testing new tactics with the winner. Physics runs at 120 Hz and each car chooses controls at 60 Hz. The dashboard shows the remaining modes and worker limit. The latest generation time covers training, promotion tests and the reference comparison. It varies with PC load, goals that end drills early and the number of timing changes to test. Older generations without a measured duration keep their original scores.

### Practice from recorded positions

The trainer samples up to 16 recordings per pass from **Replay Training** and the directories in **Sources.txt**. It reads ZIP members in place, caches a small selection of archive offsets in memory and checks each file digest against the imported library. Only recordings from the training split qualify. The library supplies the professional, SSL or elite label. The reader takes up to ten separated live-play positions per recording, excluding incomplete rosters, stationary play, contacts and discontinuities. The local `replay-scenes.json` retains up to 512 anonymous starts per mode. The file contains physics measurements and source category. It omits identities, replay files, timestamps and future actions.

When a mode has usable positions, about half of its training drills come from them. Norm plays the same car from a position twice, facing a frozen opponent policy and then a dedicated challenger. Professional positions get double weight in the shuffle. The simulator restores the ball’s motion and spin, plus each car’s position, orientation, velocity, rotation rate and boost. Initial wheel contact is estimated. Airborne cars wait for landing to regain jumps. The following ten seconds are simulated, so the play can diverge from the recording. This does not recreate a full match or teach exact professional inputs.

Each generation freezes the available starts for all three modes. If the archives are offline, it reuses cached positions. A mode without valid starts keeps all its usual generated drills. The dashboard counts only completed replay drills and shows the professional subset. Promotion tests and the fixed reference comparison always use separate generated positions.

Whole matches are assigned to training or validation by a stable hash, roughly 80% and 20%. The driver considers a preference only when both options have enough evidence, the outcome advantage holds up in validation, and both are available in the current play. Where follow-up is known, the first three seconds contribute 70% and the later result contributes 30%. A separate test checks one-second movement estimates against continuing at the current velocity. These forecasts are used to estimate arrivals. The car uses actual observations when computing rewards.

The driver checks for replay and accepted simulation updates on the first playable frame and about every ten seconds of play. It keeps its live decisions, pending rewards and match experience when switching versions. A running simulation freezes its replay snapshot for the entire batch and comparison. If a file is missing or damaged, the driver keeps its last working model. A driver running older code needs a new spawn once.

## Neural driver

The original driver keeps playing and improving while the neural candidate learns. It supplies examples of ground decisions, plays alongside and against the learner, and provides the first benchmark. The neural trainer uses twelve RocketSim fields spread across 1v1, 2v2 and 3v3. Each mode gets four fields. One practices ground shots, defense and recoveries. A second practices aerials, wall touches and kickoffs. A third plays from recorded and generated situations. A fourth runs five-minute games. This keeps full games from crowding out mechanics. The drill fields revisit easier starts and give weaker skills more attempts. Partners and opponents include older neural versions. Individual success counts describe the drills attempted, whose difficulty changes during training.

In training revision 3 the situation and match fields run one complete learning team, with one independent input history and reward trace for each car. The same network controls all of them. The nearest viable challenger pressures, a second car can support and the deepest remaining car covers. Shared goals, completed passes, spacing and coverage at dangerous moments complement individual credit for shots and saves. Each standard generation gathers 2,304 RocketSim decisions from 18 learning seats over 128 steps. This includes 1,280 decisions from the full 2v2 and 3v3 learning teams.

### Reading a play

Training revision 5 adds 32 inputs per observation. Both observations keep the previous weights and optimizer history. New columns start at zero. The live neural driver, replay sampler, learner and evaluation use the same feature calculations. The driver reads positions, motion, orientation, boost and wheel contact for each car. It estimates time to the moving ball and compares each team's earliest arrival over a three-second horizon. A difference of 0.14 seconds or less is treated as a contested play. If no one can reach the ball in time the prediction has no winner.

The forecast compares a central touch and two angled touches. It estimates which could threaten the goal and where a covering player could get in the way. If the first player is beaten, the teacher can suggest cutting the angle while the last player covers deeper. A contested ball alone does not tell the first player to retreat. These are estimates from current physics.

The controller also predicts whether each other car will move toward the play, hold or move laterally, or peel away over the next half second. It starts from current velocity, accounts for the turn rate of grounded cars and learns corrections from replay clips. Turning in midair alone does not redirect momentum. Each observed slot follows the same car through the target interval, even when the nearest players change. Labels measure the car's displacement along the initial line to the ball. They require at least 150 units and 40% of total displacement toward or away, with the remaining movements in the middle category. The training loss ignores empty slots and observations with less than half a second of remaining footage.

These predicted probabilities feed the controls alongside the network's other observations. Only the replay training loss sees the actual future movements. The study dashboard compares prediction accuracy with keeping a constant velocity on the same held-out observations, separately for teammates and opponents. Multiple observations can cover the same player. The figures measure movement predictions and do not establish a player's intended tactic.

While carrying a low ball, the learner compares continuing straight, easing off, accelerating and cutting to either side over 0.9 seconds. It considers crossing challenges, retreating defenders, secondary challengers and crowded escape routes. The suggested escape only becomes a training target if there is a clear safer option. The learner gets limited credit for retaining the ball through the challenge. Neither the defensive nor the possession teaching targets override the deployed network's controls.

The situation fields mix replay starts with short contested possessions and incoming attacks. The extra starts include similar approaches where the defender turns away. Passing support, goal coverage and double commits are judged in context. Boost feedback considers whether the car could still reach the ball, and first touches and carries require sustained progress. Every fourth advanced fundamentals slot revisits control, ground dribbling, boost or passing. Extra demonstrations of those four skills must succeed in RocketSim before entering the training buffer.

### Advanced drills and freestyle

Training revision 4 alternates the six original exercises with 76 focused drills. The two drill fields in each mode each cover 38 exercises in shuffled order, then reshuffle. Each exercise lasts up to six simulated seconds. Full matches and replay situations continue on their own fields. Regular goals still matter. The same network learns from all of these plays. The driver receives no drill name or instruction to perform a trick during a match.

In **Practice AI ? Advanced drills**, choose a category and a team size. Completions and attempts are cumulative for that exercise. A completed training episode adds one attempt and at most one success. The target difficulty is shared across modes and follows recent successes with roughly 40 attempts of history. Most starts vary near that target and 15% sample the full difficulty range. A falling percentage can reflect harder starts. Use independent match results to judge whether play has improved. Resuming a checkpoint retains the counters and optimizer state.

The exercises follow the [Rocket League Help mechanics guide](https://www.rocketleague-help.com/mechanics-by-rank). Some cover a particular phase of a longer play.

* Ground control requires sustained possession and progress after contact. A flick needs a carry, jump, dodge and a new touch that launches the ball. Angled and delayed variants check the yaw change or timing of the dodge.
* A save begins with a threat on goal. Shot placement needs a goal on the open side. Team passes require a teammate to receive the ball. Solo passing practices a self-pass off the wall. The Squishy save starts inside the goal on the ceiling.
* Air dribbles require separated controlled contacts in flight. Double, triple and quadruple touches end in a backboard read and redirect. A flip reset requires a new airborne flip confirmed by the simulator. Demolitions, bumps and boost pickups use events attributed to the car.
* The 11 freestyle drills include stalls, pogos, dashes, ceiling work and other tricks. Their smaller bonuses apply only during dedicated practice. Partial progress can earn a reward without a completion. A successful exercise can still start partway into a maneuver. The driver chooses inputs at 15 Hz, which limits fine timing, and some sequences have only been verified in parts.

The trainer also proposes timed control sequences for 48 of the drills. It runs them through RocketSim on separate starts and adds successful controls to the demonstration buffer. These examples never increase the learner?s own drill totals. Advanced drills omit generic scripted driving labels and first-touch bonuses, since a fake or a controlled carry may need a different action. Qualification still uses the independent matches and the original six skill checks.

### Core practice and examples

Kickoff practice assigns the taker by spawn distance with a team-relative tie break. Other cars trail or defend. It rehearses the initial steering, boost, jump, release and forward flip. A successful example also has to keep the ball forward through the initial reply. The challenger gets no scripted kickoff override when tested or playing.

A second GPU simulation runs 49,152 short, parallel 2v2 and 3v3 ground plays per batch once enough suitable training starts are available. For each of 128 starts the simulator tries six steering and boost choices against 64 matched variations in how players react. It simulates car motion, boost consumption, contact, ball travel and rebounds over 1.6 seconds. Aerials, wall driving and car collisions need the full simulator. Up to four proposals with a consistent advantage face paired RocketSim checks before any control targets enter training. The dashboard counts these approximate plays separately from RocketSim decisions. GPU simulations overlap CPU work, so the duration of CPU collection includes time when the GPU is busy.

The network sees two observations including ball motion, nearby pads, car orientation and motion, teams, score and time where available. It chooses five three-position axes and three buttons at 15 Hz. PPO updates the policy and its value estimates from simulated play. A separate training objective forecasts movement a quarter second ahead. The car only sees past and present information. Training revision 2 adds 24 measurements per observation, including bearings to the ball and a projected contact point, angles relative to the shooting lane, motion relative to the car, distances compared with other players and the direction home. When loading a previous checkpoint the trainer preserves the original weights and Adam optimizer history for both observations. New input weights start at zero.

Each goal counts for three reward points and the final match result counts for four. Smaller rewards recognize successful drills, approaching a new closest distance in interception drills, sending shots on target, reducing danger and directing the ball toward an open teammate. The trainer estimates a direct shot from ball velocity, goal width and height. These estimates can miss bounces and interceptions. Positive touch credit has a cap of 0.65 per play. The first eligible teammate contact in a game situation also checks for available cover or crowding. The independent tests still use actual match scores and the six existing skill checks.

The trainer rehearses successful examples from separate RocketSim starts. It runs the proposed inputs through the simulator, keeps controls through the successful move and discards failed attempts. Occasionally it hides the clock, pad and flip information absent from replay clips. The trainer makes a short round of supervised updates at initial calibration, then keeps a mix of demonstrations, replay examples, ground driving and recovery guidance in the regular updates. It refills a temporary buffer of up to 8,192 decisions after restarts. Once the buffer contains at least 24 takeoff decisions, about one in eleven demonstration samples specifically rehearses the first six decisions of successful aerial launches, including the release before the second jump. The driver never receives the name of a drill or a future observation.

In **Practice AI**, open **Training time, skills, replay examples and offline tests** to compare the last independently tested challenger with its baseline. Select a mode to see successful attempts out of the same number of starts. The dashboard identifies tests from before the current training revision. The practice table includes the entire training history.

For a smaller repeatable diagnostic run `practice\.local\neural311\Scripts\python.exe practice\neural_probe.py --trials 12` from the repository root. This reads the latest training checkpoint and compares 12 starts per skill in each mode with the current scripted driver. It prints the scripted snapshot fingerprint, personal contacts, approach controls and separate aerial results for midair starts and ground launches. The ground check measures a projected shot on target. These diagnostics use their own seeds, leave training files untouched and cannot approve a driver.

On a CUDA system with at least eight physical cores, ten available logical processors and 18 GiB of available memory at launch, the neural trainer divides its twelve fields among six CPU workers, including the trainer itself. Each worker pairs one drill field with a situation or match field. Smaller hosts use up to four workers according to cores, available processors and memory. CPU-only training keeps one worker. All workers use the same frozen policy for a generation. The trainer combines their results before updating a single model. A worker failure leaves the last complete checkpoint intact.

Open the neural details in **Practice AI** to compare simulation time, model update and validation time, and overhead for the last generation. The GPU updates weights in bursts between CPU simulations. These timings show elapsed time, including data transfers. Use simulated decisions per second across several warmed-up generations to compare training speed. Startup, replay refreshes and saving candidate models add occasional delays.

### GPU ground interception practice

While the CPU simulates full plays, a separate CUDA stream searches for better steering and boost choices in short ground approaches. It samples the preceding training rollout, training clips and newly generated ground drills. It skips crowded approaches, jumps, kickoffs and other situations outside its simplified model. It leaves held-out recordings and evaluation starts alone.

Each batch tests 96 starts with six initial choices, 256 follow-up plans and 16 variations in movement and traction. Each path looks ahead up to 1.2 seconds. Repeated batches vary the plans and conditions. The trainer adapts the number of batches to the time available during CPU simulation. The first generation takes longer to prepare the CUDA graph. CPU-only trainers skip this search.

The search proposes a short list of actions. RocketSim runs up to 16 paired checks per generation, using the proposal and current model's choice from the same start with the same follow-up controller. Both start at full throttle without jumping or sliding. Only clear improvements teach the changed steering or boost controls through a small additional loss. The original actions and rewards remain intact. Practice AI counts these possible paths, verified training examples and full simulation decisions separately. The batch time overlaps CPU simulation and is an average for the latest generation. Qualification still uses the full match and mechanics tests.

For regular batches the trainer reuses a CUDA graph to calculate gradients. Each update still checks the loss, gradient norm and policy change before stepping the optimizer. Variable-sized batches with verified examples and CPU runs use the ordinary update path.

The sampler also produces short anonymous sequences in `neural-replays.json`. It reads the original archives in place and separates training and held-out games before extracting clips. The cache rotates within a 32 MB limit. Steering, throttle and replicated button states can provide partial examples. Unknown controls are masked, including aerial axes absent from the replay. Replay agreement counts individual known controls, including common actions such as leaving jump released. A high percentage alone says little about match strength. Example totals include repeated sampling of clips.

### Qualifying for LAN play

Starting with generation 2, the trainer publishes a candidate every 25 generations. The evaluator freezes the newest available candidate after each completed assessment. Both the incumbent and candidate play the same two scripted opponents from 16 starting situations per mode on both colors. They also play each other from those same starts on each color. Each assessment covers 384 reference games, 96 direct games and 1,152 skill trials across three modes. Regulation lasts five minutes with up to one minute of sudden-death overtime. The study dashboard separates the reference and head-to-head records. These simulated tests cannot establish a human rank.

Each mode qualifies independently after the complete assessment. The incumbent starts as the original driver or an existing global champion. A promotion in doubles changes only the doubles incumbent. A paused assessment from the previous format finishes with its original schedule and rules.

Each start contributes one comparison across both colors and all opponents. A one-sided paired sign test requires p ≤ 0.01 for that assessment, with tied starts excluded. Seven improvements and nine ties can pass. Six improvements and ten ties cannot. Total match points must improve. Match points and goal difference must hold or improve separately against each opponent, including head-to-head. None of the six tested skills may decline. The threshold applies to one assessment and does not guarantee an error rate across repeated generations.

The local `neural` directory contains the resumable `training.pt`, rotating opponents, assessment progress, the latest completed result and passing models with their test records. The atomic `mode-champions.json` index identifies the approved generation and receipt digest for each mode. After checking the assessment and archived weights, the trainer atomically publishes `approved-1.npz`, `approved-2.npz` or `approved-3.npz` with the team size embedded. The legacy `approved.npz` can cover a missing per-mode file. Outside a mixed exhibition, each updated driver checks at spawn and between plays. All its cars share the selection for that play. The original controller covers missing or invalid models and unsupported lineups. Its learning algorithm never receives credit for actions taken by the neural driver. No training runtime loads in the game process.

### Checking progress

Open **Practice AI** in the [local study dashboard](../companion/README.md#studying-successive-matches-on-one-windows-pc). It checks a small local report every second by default and remembers an explicit choice. During active play the car sends counters to a background writer about once per second. These updates are independent of full saves and Companion captures. The other tabs use a 30-second interval.

* **Live bot versions** compares the five groups of source files the driver loaded at startup with what a new car would load. Expand **Compare build IDs** for each part. Unknown or offline versions have no confirmed match. Replay and accepted simulation models can refresh in play. The dashboard uses short identifiers for these versions and excludes paths and process IDs.
* **Training** includes all saved practice. **Accepted** shows the versions that passed testing in each mode. **Loaded** requires confirmation from a driving process on a playable frame. A timing update can change the version without increasing its drill count.
* **Live choices changed** compares the chosen tactic with the choice from the same live experience and replay evidence after removing the simulation values. Only decisions with multiple legal options and relevant simulation data count. Forced moves and random exploration are excluded. Timing corrections are tracked separately. These counters measure influence, not wins.
* **Skills shared across modes** shows observations, live uses and the number of approved timing adjustments per mode. **Replay evidence** reports changed tactical choices and movement estimates separately for the simulator and live car. Older builds predate some counters.

### Comparing generations

**AI progress by generation** compares the latest 5, 10, 25 or all recorded generations. One generation is a completed training cycle with evaluations in all three modes. **Current AI** uses the approved tactics and timing that entered the cycle. **Next AI** uses the challenger tested in that cycle. The adoption labels show which of its tactics or timing changes passed the separate promotion tests. An improvement on the chart alone cannot promote a model.

Both sides use the same snapshot of live experience and replay evidence, with exploration off. Each plays 96 reference drills per mode. The starts, untrained reference cars and challenging opponent follow the same schedule across generations. Each drill starts in a fresh arena and stops at the first goal or ten seconds. Demolitions are disabled for these measurements. Car contact can still introduce small differences. Training and promotion trials keep their usual physics.

The score is goals for minus goals against per 100 plays. A move from −4 to +2 means six extra net goals per 100 plays on that test. The dashboard also counts matched starts where Next AI did better, worse or the same. Combined results give each mode equal weight. Look for gains over several generations, since a small change can come from a single goal. The score measures drill performance and cannot establish a competitive rank.

The first complete comparison establishes a baseline. Earlier builds retained only the latest promotion test with changing opponents, so historical comparisons cannot be reconstructed. `generations.json` retains summary scores for the latest 1,000 complete comparisons. Interrupted comparisons leave existing history intact.

## How the original driver learns

The controller handles steering, acceleration, braking, boost, slides, jumps, forward dodges and air recovery. It looks for a reachable intercept using RLBot’s ball prediction when available. It can aim around a keeper, take a soft touch and rotate behind a teammate. It cannot yet execute advanced aerials reliably.

The policy selects among shooting, challenging, controlling, shadowing, supporting and covering. It uses teammates, opponent arrival times, ball movement, field position and boost to narrow the choices. It revisits the decision roughly every 0.36 seconds. Eight-step SARSA updates the value of previous choices during play. Scoring or conceding ends the sequence. Smaller signals reward progress and useful touches. Interruptions discard incomplete sequences. Goals missed during an interruption are excluded from credited totals.

Simulation divides each batch across 1v1, 2v2 and 3v3. Each drill lasts up to ten seconds on an approximate, procedurally built field. The learner rotates through the positions on both teams. Other cars use the frozen policy, with a dedicated challenger in half the drills. Roles, kickoff decisions and tactic values are specific to team size. Live experience gradually outweighs simulation values for matching situations.

### Skills shared across modes

Norm measures how far the car actually travels toward a ground intercept and how quickly other cars close on the ball. It groups similar approaches by speed, angle and distance across team sizes. A hit that changes the target, a reset or a demolition can invalidate a measurement. Whole drills or uninterrupted live plays supply separate checks. A correction needs at least 48 training observations, 16 check observations and a reduction in mean squared error of more than 5%. The adjustment is limited to 80 game units. Live evidence can refine these estimates during play.

For each mode with an existing policy, the simulator first tests changed timing on the current tactics. It then compares new tactics with the current ones using the winning timing. Each comparison uses the same 128 fresh starts, sides and opponents without random exploration. Each change requires a better goal difference in that mode. A new mode tests its first complete policy against the default behavior. These results measure simulator performance. A rejected version still contributes to future training. Separately, a replay movement estimate can draw on other modes only when the local estimate lacks support or fails validation and the shared estimate passes that mode's held-out checks.

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. If this folder is a Windows directory junction, practice writes to its physical target. Run `npm run practice -- status` to see the storage location. The study dashboard and its separate replay study stay under `%LOCALAPPDATA%\Norm Replay Study`.

Training resumes from `training.json`, accepted results are in `validated.json` and live updates persist in `matches.json`. The car saves after goals, periodically during play and on normal retirement. Many observations update existing values. File size can level off even as the update count grows. The dashboard reads progress from `batch.json`, test results from `evaluation.json`, counters from `live.json` and confirmations from `driver.json` and `runtime.json`. No model weights are uploaded or used to change Discord coaching.
