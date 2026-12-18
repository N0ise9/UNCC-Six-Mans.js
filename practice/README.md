# Norm practice car

Norm drives its own car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

Run `npm run practice:setup-neural` once to install the neural trainer. The separate Python 3.11 environment contains the simulator and the CUDA 12.8 build of PyTorch. It uses CUDA when available and can train on CPU. Run `npm run test:neural` to check learning, checkpoints and qualification. The car only needs the regular practice environment to drive an approved model.

### After a restart

Double-click [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) in the project folder. A desktop shortcut can point to that file. The launcher starts or reuses the verified RLBot server, LAN watcher, neural training supervisor and local study watcher. It opens **Practice AI** once the dashboard is ready. Repeating the command reuses running workers. It leaves Windows startup, the Discord bot, Companion and Rocket League alone.

Open Rocket League in its [offline mods mode](https://www.epicgames.com/help/c-37599050/c-42869540/how-to-enable-easy-anti-cheat-for-rocket-league-a16737879) with RLBot connected to the local controller on port 23233, then host the LAN game yourself. The desktop **Play Rocket League with Norm** launcher on the training PC does both startup steps. Use it with the game closed. It follows [RLBot's Windows Steam launch procedure](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/LaunchManager/Steam.Windows.cs). It leaves the normal Steam launch preferences alone. Replay and simulation training can continue while the game is closed.

The watcher checks the current game log for the offline mode and controller endpoint before subscribing and again before changing a lineup. A socket connection alone can be misleading. [RLBot can change a join into a match restart](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/MatchStarter.cs#L72-L100) if it cannot recognize the running game. When the launcher reports that the game is already open, finish the current game, exit and use the desktop launcher again.

The launcher remembers the folder containing the bot’s existing configuration in `%LOCALAPPDATA%\Norm Practice\bot-home.txt`. It saves only the folder path. If the installation moves, put the new folder on one line in that file or set `NORM_HOME`. See `%LOCALAPPDATA%\Norm Practice\logs` for worker logs.

### Start and stop training

Use **Practice AI → Stop training** to request a checkpoint and pause Neural Norm, its evaluator, replay sampling and the local study. The current match keeps running. The trainer saves completed generations, optimizer state and replay position. The evaluator saves the candidate, opponents, starting situations and completed tests. An interrupted test can run again.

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

Every Norm on LAN uses the neural driver. Each car maintains independent controls and movement history. They share frozen model weights and report goals to the dashboard. A self-play goal counts once across the fleet. LAN play leaves the old tactical values and training counts unchanged.

Use `stop-host` to stop watching without changing the match. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) explains host requirements. Follow [Rocket League’s mod rules](https://www.rocketleague.com/code-of-conduct).

### Neural Norm on LAN

The watcher checks for a usable neural controller before requesting a slot. A confirmed all-Norm roster uses the latest candidate available at match start, with the same weights for every car through goals and demolitions. The driver checks each assigned ID, side and bot name against the local configuration. As soon as a human joins, the normal roster rules apply.

With human players, Norm prefers the approved controller for that team size and then a global approval. If neither is available, the driver can use the latest candidate. Uneven lineups with up to three players per side can use a global model or the candidate. A controller for one specific mode only runs in that mode. If a model fails during play, the driver releases its controls. It never switches to a scripted driver.

The trainer refreshes `exhibition.v4.npz` every 25 generations. A candidate stays separate from formal approvals. To require approved models only, run `practice\.local\neural311\Scripts\python.exe practice\neural_train.py --exhibition off` from the project folder. Use `--exhibition on` to restore the default. These commands persist locally and leave the running game and roster alone.

## Neural training

Neural Norm is the only learner. The local replay worker refreshes anonymous starts and short clips from **Replay Training** and the directories in **Sources.txt**. It reads ZIP members in place and checks the recordings against the imported library. The rotating `replay-scenes.json` cache holds up to 512 starts per mode from the training split. These starts include ball and car motion, orientation and boost. RocketSim plays them forward using the learner's actions. When sources are unavailable, training can continue using cached and generated situations.

Frozen scripts provide reference opponents and examples during neural practice. They do not run their own training jobs or occupy LAN seats. The previous learner's saved files remain on disk. Training uses recent neural opponents, a longer-term archive and independently approved neural checkpoints. It samples opponents more often when results against them have been weak in that mode. Qualification games stay separate from this selection.

The neural trainer uses twelve RocketSim fields spread across 1v1, 2v2 and 3v3. Each mode gets four fields. One practices ground shots, defense and recoveries. A second practices aerials, wall touches and kickoffs. A third plays from recorded and generated situations. A fourth runs five-minute games. This keeps full games from crowding out mechanics. The drill fields revisit easier starts and give weaker skills more attempts. Partners and opponents include older neural versions. Individual success counts describe the drills attempted, whose difficulty changes during training.

The situation and match fields run one complete learning team, with one independent input history and reward trace for each car. The same network controls all of them. The nearest viable challenger pressures, a second car can support and the deepest remaining car covers. Shared goals, completed passes, spacing and coverage at dangerous moments complement individual credit for shots and saves. Each standard generation gathers 2,304 RocketSim decisions from 18 learning seats over 128 steps. This includes 1,280 decisions from the full 2v2 and 3v3 learning teams.

### Reading a play

Training revision 5 added 32 inputs per observation. Both observations keep the previous weights and optimizer history. New columns start at zero. The live neural driver, replay sampler, learner and evaluation use the same feature calculations. The driver reads positions, motion, orientation, boost and wheel contact for each car. It estimates time to the moving ball and compares each team's earliest arrival over a three-second horizon. A difference of 0.14 seconds or less is treated as a contested play. If no one can reach the ball in time the prediction has no winner.

The forecast compares a central touch and two angled touches. It estimates which could threaten the goal and where a covering player could get in the way. If the first player is beaten, the teacher can suggest cutting the angle while the last player covers deeper. A contested ball alone does not tell the first player to retreat. These are estimates from current physics.

The controller also predicts whether each other car will move toward the play, hold or move laterally, or peel away over the next half second. It starts from current velocity, accounts for the turn rate of grounded cars and learns corrections from replay clips. Turning in midair alone does not redirect momentum. Each observed slot follows the same car through the target interval, even when the nearest players change. Labels measure the car's displacement along the initial line to the ball. They require at least 150 units and 40% of total displacement toward or away, with the remaining movements in the middle category. The training loss ignores empty slots and observations with less than half a second of remaining footage.

These predicted probabilities feed the controls alongside the network's other observations. Only the replay training loss sees the actual future movements. The study dashboard compares prediction accuracy with keeping a constant velocity on the same held-out observations, separately for teammates and opponents. Multiple observations can cover the same player. The figures measure movement predictions and do not establish a player's intended tactic.

While carrying a low ball, the learner compares continuing straight, easing off, accelerating and cutting to either side over 0.9 seconds. It considers crossing challenges, retreating defenders, secondary challengers and crowded escape routes. The suggested escape only becomes a training target if there is a clear safer option. The learner gets limited credit for retaining the ball through the challenge. Neither the defensive nor the possession teaching targets override the deployed network's controls.

The situation fields mix replay starts with short contested possessions and incoming attacks. The extra starts include similar approaches where the defender turns away. Passing support, goal coverage and double commits are judged in context. Boost feedback considers whether the car could still reach the ball, and first touches and carries require sustained progress. Every fourth advanced fundamentals slot revisits control, ground dribbling, boost or passing. Extra demonstrations of those four skills must succeed in RocketSim before entering the training buffer.

### Advanced drills and freestyle

Training revision 4 alternates the six original exercises with 76 focused drills. The two drill fields in each mode each cover 38 exercises in shuffled order, then reshuffle. Each exercise lasts up to six simulated seconds. Full matches and replay situations continue on their own fields. Regular goals still matter. The same network learns from all of these plays. The driver receives no drill name or instruction to perform a trick during a match.

In **Practice AI → Advanced drills**, choose a category and a team size. Completions and attempts are cumulative for that exercise. A completed training episode adds one attempt and at most one success. The target difficulty is shared across modes and follows recent successes with roughly 40 attempts of history. Most starts vary near that target and 15% sample the full difficulty range. A falling percentage can reflect harder starts. Use independent match results to judge whether play has improved. Resuming a checkpoint retains the counters and optimizer state.

The exercises follow the [Rocket League Help mechanics guide](https://www.rocketleague-help.com/mechanics-by-rank). Some cover a particular phase of a longer play.

* Ground control requires sustained possession and progress after contact. A flick needs a carry, jump, dodge and a new touch that launches the ball. Angled and delayed variants check the yaw change or timing of the dodge.
* A save begins with a threat on goal. Shot placement needs a goal on the open side. Team passes require a teammate to receive the ball. Solo passing practices a self-pass off the wall. The Squishy save starts inside the goal on the ceiling.
* Air dribbles require separated controlled contacts in flight. Double, triple and quadruple touches end in a backboard read and redirect. A flip reset requires a new airborne flip confirmed by the simulator. Demolitions, bumps and boost pickups use events attributed to the car.
* The 11 freestyle drills include stalls, pogos, dashes, ceiling work and other tricks. Their smaller bonuses apply only during dedicated practice. Partial progress can earn a reward without a completion. A successful exercise can still start partway into a maneuver. The driver chooses inputs at 15 Hz, which limits fine timing, and some sequences have only been verified in parts.

The trainer also proposes timed control sequences for 48 of the drills. It runs them through RocketSim on separate starts and adds successful controls to the demonstration buffer. These examples never increase the learner's own drill totals. Advanced drills omit generic scripted driving labels and first-touch bonuses, since a fake or a controlled carry may need a different action. Qualification still uses the independent matches and the original six skill checks.

### Core practice and examples

Kickoff practice assigns the taker by spawn distance with a team-relative tie break. Other cars trail or defend. It rehearses the initial steering, boost, jump, release and forward flip. A successful example also has to keep the ball forward through the initial reply. The challenger gets no scripted kickoff override when tested or playing.

A second GPU simulation runs 49,152 short, parallel 2v2 and 3v3 ground plays per batch once enough suitable training starts are available. It simulates car motion, boost consumption, contact, ball travel and rebounds over 1.6 seconds. Aerials, wall driving and car collisions need the full simulator. Proposals with a consistent advantage face paired RocketSim checks before any control targets enter training. The dashboard counts these approximate plays separately from RocketSim decisions. GPU simulations overlap CPU work, so the duration of CPU collection includes time when the GPU is busy.

The network sees the current observation and one from roughly 130 ms earlier, including ball motion, nearby pads, car orientation and motion, teams, score and time where available. It chooses five three-position axes and three buttons at 15 Hz. PPO updates the policy and its value estimates from simulated play. A separate training objective forecasts movement a quarter second ahead. The car only sees past and present information.

Controller format 4 adds 27 measurements per observation. Each car tracks up to half a second of ball and car movement, its own velocity changes and the progress of up to five other cars toward the ball. It tracks cars by identity even as their distance order changes. The network also sees the previous command and how long jump has been held or released. Replays provide only previously recorded controls, with missing channels marked unknown. Memory resets between plays, respawns, recording windows and gaps in the input stream. When upgrading earlier checkpoints the trainer preserves the original weights and Adam optimizer history for both observations. The new inputs start with zero weight.

Each goal counts for three reward points and the final match result counts for four. Smaller rewards recognize successful drills, approaching a new closest distance in interception drills, sending shots on target, reducing danger and directing the ball toward an open teammate. The trainer estimates a direct shot from ball velocity, goal width and height. These estimates can miss bounces and interceptions. Positive touch credit has a cap of 0.65 per play. The first eligible teammate contact in a game situation also checks for available cover or crowding. The independent tests still use actual match scores and the six existing skill checks.

Training revision 6 follows eligible touches for up to two seconds, ending early on a goal or reset. Repeated touches cannot restart the clock. The outcome includes attacking progress, sustained possession, passes, danger, recoveries and costly turnovers. Outcome bonuses share the play's touch budget. Penalties also have a limit. Contested touches and incomplete plays do not automatically count as losses.

In doubles and standard, some situation starts pair a neural passer and receiver. The receiver needs to offer a lane at release and reach the pass before the opposing team. Each car learns from its own observations. A clean reception rewards both cars. Each mode adjusts its difficulty separately.

The trainer rehearses successful examples from separate RocketSim starts. It runs the proposed inputs through the simulator, keeps controls through the successful move and discards failed attempts. Occasionally it hides the clock, pad and flip information absent from replay clips. The trainer makes a short round of supervised updates at initial calibration, then keeps a mix of demonstrations, replay examples, ground driving and recovery guidance in the regular updates. It refills a temporary buffer of up to 8,192 decisions after restarts. Once the buffer contains at least 24 takeoff decisions, about one in eleven demonstration samples specifically rehearses the first six decisions of successful aerial launches, including the release before the second jump. The driver never receives the name of a drill or a future observation.

In **Practice AI**, open **Training time, skills, replay examples and offline tests** to compare the last independently tested challenger with its baseline. Select a mode to see successful attempts out of the same number of starts. The dashboard identifies tests from before the current training revision. The practice table includes the entire training history.

For a smaller repeatable diagnostic run `practice\.local\neural311\Scripts\python.exe practice\neural_probe.py --trials 12` from the repository root. This reads the latest training checkpoint and compares 12 starts per skill in each mode with the current scripted driver. It prints the scripted snapshot fingerprint, personal contacts, approach controls and separate aerial results for midair starts and ground launches. The ground check measures a projected shot on target. These diagnostics use their own seeds, leave training files untouched and cannot approve a driver.

On a CUDA system with at least eight physical cores, ten available logical processors and 18 GiB of available memory at launch, the neural trainer divides its twelve fields among six CPU workers. Each worker pairs one drill field with a situation or match field. Smaller hosts use up to four workers according to cores, available processors and memory. CPU-only training keeps one worker. In multi-worker CUDA training a separate trainer owns the GPU and runs the searches while the workers advance the fields. A worker failure leaves the last complete checkpoint intact.

RocketSim still advances the cars and ball. At startup the trainer looks for a compiled copy of the ball forecast and car arrival calculations. It builds one locally with Rust if available, and falls back to the Python estimates if the build is unavailable. The `nativeInterceptions` field in `neural/status.json` shows which path is active. Live ball predictions supplied by the game take precedence. Workers share buffers for policy weights, opponents, exploration noise and simulation results. Each worker writes its own section and the trainer waits for all sections before using them.

Each generation uses one frozen policy. The GPU draws independent exploration noise for every car and tick in one batch. CPU workers pick controls locally using that noise and report the original action scores, observations, rewards and resets. Before changing any weights, the GPU evaluates the critic for the whole generation, computes the original action probabilities and assigns credit independently for each seat up to the next reset. A continuing play uses its own final observation for the remaining value estimate. The trainer normalizes credit once across all fields and updates a single model.

Open the neural details in **Practice AI** to compare simulation time, model update and validation time, and overhead for the last generation. The GPU updates weights in bursts between CPU simulations. These timings show elapsed time, including data transfers. Use simulated decisions per second across several warmed-up generations to compare training speed. Startup, replay refreshes and saving candidate models add occasional delays.

Training keeps full precision. To compare CUDA precision on a copy of the current model, run `practice\.local\neural311\Scripts\python.exe practice\neural_precision.py` from the repository root. This checks gradient time, gradient agreement, control choices and policy drift on the same replay observations with synthetic advantages. It saves no weights and does not measure playing strength.

### GPU ground interception practice

While the CPU simulates full plays, a separate CUDA stream searches for better steering and boost choices in short ground approaches. It samples the preceding training rollout, training clips and newly generated ground drills. It skips crowded approaches, jumps, kickoffs and other situations outside its simplified model. It leaves held-out recordings and evaluation starts alone.

Each batch tests 96 starts with six initial choices, 256 follow-up plans and 16 variations in movement and traction. Each path looks ahead up to 1.2 seconds. Repeated batches vary the plans and conditions. The trainer adapts the number of batches to the time available during CPU simulation. The first generation takes longer to prepare the CUDA graph. CPU-only trainers skip this search.

The search proposes a short list of actions. RocketSim runs up to 16 paired checks per generation, using the proposal and current model's choice from the same start with the same follow-up controller. Both start at full throttle without jumping or sliding. Only clear improvements teach the changed steering or boost controls through a small additional loss. The original actions and rewards remain intact. Practice AI counts these possible paths, verified training examples and full simulation decisions separately. The batch time overlaps CPU simulation and is an average for the latest generation. Qualification still uses the full match and mechanics tests.

The GPU ranks six steering and boost choices across the same 64 variations of each team start. A batch covers 128 starts. The CPU workers receive the frozen policy first. The trainer runs searches and verifies proposals while the workers simulate games. It uses their completion times to estimate how much time remains after ground searches. It can grow from one to five team batches per generation and reduces the budget when searches delay learning. It draws from 2v2 and 3v3 games, keeping the modes balanced while both are available. Extra batches require enough distinct eligible starts.

RocketSim checks the top four distinct proposals in a single batch, or up to eight across multiple batches. The dashboard counts the short plays separately from verified examples used for training. The trainer reuses separate CUDA graphs for regular updates and batches with up to 24 verified examples. Padding carries no supervision and only actual examples determine the weight. Each update still checks the loss, gradient norm and policy change before stepping the optimizer. CPU runs and unsupported batch shapes use the ordinary update path.

The sampler also produces short anonymous sequences in `neural-replays.json`. It reads the original archives in place and separates training and held-out games before extracting clips. The cache rotates within a 32 MB limit. Steering, throttle and replicated button states can provide partial examples. Unknown controls are masked, including aerial axes absent from the replay. Replay agreement counts individual known controls, including common actions such as leaving jump released. A high percentage alone says little about match strength. Example totals include repeated sampling of clips.

### Replay library passes

The trainer loads the rotating cache at startup. A background process prepares subsequent versions while training continues with the last complete set. A failed refresh leaves those examples available.

Alongside the rotating cache, the trainer walks the configured Replay Training folders and ZIP archives in order. It checks each recording against the imported library by file hash, reads up to 32 one-second windows spread across each eligible game and uses the same whole-game split as the existing sampler. Roughly four games in five supply training examples. The remaining games measure agreement with recorded controls and never supply gradients. Duplicate games, unmatched files and invalid recordings are counted separately. A fresh pass samples different windows and includes new files.

The CPU decodes recordings, checks continuity and assembles observations. The GPU trains on recorded controls, future velocity and other cars' movements. Each professional example receives full weight, SSL receives 95% and the remaining high-level group, including GC and games without a verified rank, receives 65%. These are per-example loss weights. The larger sources can still contribute more examples overall. When the random cache is available it keeps at least half of each replay minibatch for a mix of modes and sources.

The trainer checks the next quarter to half second of recorded play for signs of avoidable mistakes. It can reduce imitation weight while retaining the forecast targets. A small subset of rotating training clips also gets a paired RocketSim test from the same start. Only consistent advantages at both horizons change steering or boost labels. These approximations cannot establish the best possible action. Dashboard replay checks count repeated uses of examples, whereas library progress counts completed games.

The library keeps two decoders running when the host has at least 12 available threads and 8 GiB of free memory. It uses one on smaller hosts. Set `NORM_REPLAY_WORKERS=1` before launch to limit decoding to one worker. Results return in archive order. A generation can draw from several fresh games without waiting for the next recording to finish decoding. If an update stops early, the next generation resumes at the first unused row.

The **Replay library** section in **Practice AI** tracks the current pass. A game counts as trained once all its usable sampled rows have reached completed optimizer steps. The position within a game is saved with the model in `training.pt`. A small local `library.keys` index contains only one opaque digest per recognized game for deduplication. Keep it with the checkpoint. Reading ahead never advances the saved position. Pausing training also stops this reader. If a source drive or database becomes unavailable the trainer retries from the last acknowledged position and continues its other practice.

Advanced exercises end when their scorer records a final outcome. Partial progress contributes to learning without counting as completion. Some difficult exercises have two prerequisite stages. A prerequisite alone cannot complete the full drill. The trainer rotates specialist demonstration attempts every three generations and keeps up to three distinct verified sequences per skill and setup in `specialist-demonstrations.bin` across restarts. Once four skills have sequences, about one in eleven demonstration rows rehearses those skills with equal sampling by skill. Instructor successes and the policy's own drill success counts remain separate.

### Qualifying for approval

Starting with generation 2, the trainer publishes a candidate every 25 generations. The evaluator freezes the newest available candidate after each completed assessment. Both the incumbent and candidate play the same two scripted opponents from 16 starting situations per mode on both colors. They also play each other from those same starts on each color. Each assessment covers 384 reference games, 96 direct games and 1,152 skill trials across three modes. Regulation lasts five minutes with up to one minute of sudden-death overtime. The study dashboard separates the reference and head-to-head records. These simulated tests cannot establish a human rank.

Each mode qualifies independently after the complete assessment. The incumbent starts as the original driver or an existing global champion. A promotion in doubles changes only the doubles incumbent. A paused assessment from the previous format finishes with its original schedule and rules.

Each start contributes one comparison across both colors and all opponents. A one-sided paired sign test requires p ≤ 0.01 for that assessment, with tied starts excluded. Seven improvements and nine ties can pass. Six improvements and ten ties cannot. Total match points must improve. Match points and goal difference must hold or improve separately against each opponent, including head-to-head. None of the six tested skills may decline. The threshold applies to one assessment and does not guarantee an error rate across repeated generations.

The local `neural` directory contains the resumable `training.pt`, rotating opponents, assessment progress, the latest completed result and passing models with their test records. The atomic `mode-champions.json` index identifies the approved generation and receipt digest for each mode. After checking the assessment and archived weights, the trainer atomically publishes `approved-1.v4.npz`, `approved-2.v4.npz` or `approved-3.v4.npz` with the team size embedded. A global `approved.v4.npz` can cover a missing per-mode file. The trainer leaves earlier unversioned exports in place for running LAN drivers. A newly launched driver prefers version 4 and can read an earlier file if its version 4 counterpart is absent. When humans are playing, the driver checks for a compatible model at spawn, at play boundaries and when team sizes change. All cars share the selection for that play. No training runtime loads in the game process.

### Checking progress

Open **Practice AI** in the [local study dashboard](../companion/README.md#studying-successive-matches-on-one-windows-pc). It checks for updates every second by default. A live generation needs a report from the driving process. Training, testing, approved and currently driving generations can differ.

The repeatable quality check uses six starts for each of five situations in each mode, 90 starts in all. The evaluator compares first contact and the following play with the previous measured generation. It runs this check between assessments when at least 1,000 generations have elapsed. The trainer also tracks how often the policy starts a jump, boosts or uses ground powerslide in held-out examples. Counts on a small set are diagnostic. Qualification still depends on full matches and skill trials.

### Storage

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. If this folder is a Windows directory junction, practice writes to its physical target. Run `npm run practice -- status` to see the storage location. The study dashboard and its separate replay study stay under `%LOCALAPPDATA%\Norm Replay Study`.
