# Norm practice car

Norm drives its own car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

Run `npm run practice:setup-neural` once to install the neural trainer. The separate Python 3.11 environment contains the simulator and the CUDA 12.8 build of PyTorch. It uses CUDA when available and can train on CPU. Run `npm run test:neural` to check learning, checkpoints and qualification. The car only needs the regular practice environment to drive an approved model.

### After a restart

Double-click [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) in the project folder. A desktop shortcut can point to that file. The launcher starts or reuses the verified RLBot server, LAN watcher, neural training supervisor and local study watcher. It opens **Practice AI** once the dashboard is ready. Repeating the command reuses running workers. It leaves Windows startup, the Discord bot, Companion and Rocket League alone.

Open Rocket League in its [offline mods mode](https://www.epicgames.com/help/c-37599050/c-42869540/how-to-enable-easy-anti-cheat-for-rocket-league-a16737879) with RLBot connected to the local controller on port 23233, then host the LAN game yourself. The desktop **Play Rocket League with Norm** launcher on the training PC does both startup steps. Use it with the game closed. It follows [RLBot's Windows Steam launch procedure](https://github.com/RLBot/core/blob/v5.0.1/RLBotCS/ManagerTools/LaunchManager/Steam.Windows.cs). It leaves the normal Steam launch preferences alone. Replay and simulation training can continue while the game is closed.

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

Open **LAN teams**, select a bot for each side and choose **Save for next match**. **Norm vs Nexto** sets up Blue Norm and Orange Nexto. You can also compare two saved generations or two pack bots. Saving the lineup leaves the current game alone. The LAN watcher reads it at the next spectator fill and rechecks that the room is still clear. If either choice is unavailable for the room size, it leaves the slots open. Use **Refresh bots** to see the current status. Joining a team returns the room to the human-player rules above.

For a new installation, run `practice\.local\test311\Scripts\python.exe practice\install_botpack.py` from the repository root to install the [Windows RLBot pack](https://github.com/RLBot/botpack/releases/tag/r-63) and its [shared Torch runtime](https://github.com/VirxEC/pytorch-archive/releases/tag/r-1). The installer verifies both archives. To add a trusted native v5 bot, place its complete folder in **LAN Bots** inside Norm's AI data folder, then refresh. The watcher reads `bot.toml` and `*.bot.toml` one folder deep. Use a relative Windows executable inside that folder with no shell arguments. Install its dependencies first. Bots run as local programs. Only use software you trust. The picker uses mode tags to filter choices for Soccar.

### Neural Norm on LAN

**Latest generation** is the default. At spectator match start each Norm team loads the newest compatible exhibition export unless you picked a specific generation. A team keeps that snapshot through goals and demolitions. The driver checks assigned IDs, sides and names against the RLBot configuration. A lone Norm joining a human team also prefers the latest export. With previews disabled or unavailable the driver can use a mode-specific or global approval. A selected historical generation never falls back to a different generation.

The picker lists compatible snapshots available on this PC. The trainer retains the latest 96 milestones, one every 2,500 generations and at training revision starts. Recent snapshots rotate. Saving a generation explicitly keeps its inference weights under `neural/lan/pins` even after rotation. A snapshot missing from disk cannot be reconstructed from its generation number. Choosing a generation for play leaves the trainer, optimizer and qualification results alone.

The trainer refreshes `exhibition.v6.npz` every 25 generations. A candidate stays separate from formal approvals. To require approved models only, run `practice\.local\neural311\Scripts\python.exe practice\neural_train.py --exhibition off` from the project folder. Use `--exhibition on` to restore the default. These commands persist locally and leave the running game and roster alone.

## Neural training

Neural Norm is the only learner. The local replay worker refreshes anonymous starts and continuous play sequences from **Replay Training** and the directories in **Sources.txt**. It reads ZIP members in place and checks the recordings against the imported library. The rotating `replay-scenes.json` cache holds up to 512 starts per mode from the training split. These starts include ball and car motion, orientation and boost. RocketSim plays them forward using the learner's actions. When sources are unavailable, training can continue using cached and generated situations.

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

The two drill fields in each mode alternate six core skills with 76 focused drills. Full matches and replay situations continue on separate fields. The same network learns from all these plays. Starting with training revision 12, guided drills and Watch Norm identify the skill family and specific task. A coordinated pass distinguishes the sender, receiver and supporting car. On fresh attempts, the trainer hides those instructions for the whole play 20% to 70% of the time as recent results improve. Freestyle drills use half that rate. Coordinated passes use 40% for the entire team. Matched retries and delayed reviews always withhold instructions. Match play, qualification and ordinary replays receive no task cue.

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

### Learning from missed plays

Training revision 20 adds three kinds of examples to the same neural learner. Only the learner supplies commands in a match. The simulator tests alternatives during training.

* **Earlier aerial** starts from a copy of an actual simulated play, including the challenger's recent actions and match history. Other cars repeat their recorded controls for up to 25 decisions. The trainer tests up to five takeoff timings and pitch combinations. A clean airborne touch must beat the original play and a grounded pursuit, move the ball forward and survive a follow-up check. Other cars can react differently in a real match, so these short comparisons only establish what worked against the recorded movements.
* **Aerial race** uses varied starts with active opponents. A grounded retry must lose to a rival. The airborne attempt must win the ball and produce a useful result. Low-boost examples include traveling on momentum and using a second jump without boost.
* **Wide shot** replays a missed ground shot from the same start. The trainer changes one steering decision and checks that the resulting first strike is on target and clears nearby traffic. It excludes likely passes. A narrow boost-release check also covers support players who can conserve fuel without giving up a race or leaving a threat uncovered.

In **Practice AI → Training quality → All modes**, the corrections table counts verified alternatives and decisions used for training. A single alternative can supply several decisions. Uses include later repetitions. The example pools refill after a restart. Each pool samples without repeating a decision within one update, and padding contributes no training signal. The trainer keeps the real actions, returns and rewards separate from these examples. The approval tests are unchanged.

Run these diagnostics from the repository root with the neural Python environment. Each reads the latest export by default and accepts `--export` for a saved model.

* `practice/neural_air_probe.py --cases 24` checks 72 separate, repeatable races across the three modes. It gives the model control before the takeoff decision and measures contact and follow-through. The reference pilot can win every selected start, so these results measure execution on known opportunities.
* `practice/neural_ground_probe.py --cases 96` checks shot placement on 288 uncued starts at different clock times. The on-target count measures first strikes. Wide counts clear misses suitable for a steering correction. Other covers the remaining attempts, including blocks and lost races. No retries change the score.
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

Kickoff practice assigns the taker by spawn distance with a team-relative tie break. Other cars trail or defend. It rehearses the initial steering, boost, jump, release and forward flip. A successful example also has to keep the ball forward through the initial reply. The challenger gets no scripted kickoff override when tested or playing.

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

On a CUDA system with at least eight physical cores, ten available logical processors and 18 GiB of available memory at launch, the neural trainer divides its twelve fields among six CPU workers. Each worker pairs one drill field with a situation or match field. Smaller hosts use up to four workers according to cores, available processors and memory. CPU-only training keeps one worker. In multi-worker CUDA training a separate trainer owns the GPU and runs the searches while the workers advance the fields. A worker failure leaves the last complete checkpoint intact.

RocketSim still advances the cars and ball. At startup the trainer looks for a compiled copy of the ball forecast and car arrival calculations. It builds one locally with Rust if available, and falls back to the Python estimates if the build is unavailable. The `nativeInterceptions` field in `neural/status.json` shows which path is active. Live ball predictions supplied by the game take precedence. Workers share buffers for policy weights, opponents, exploration noise and simulation results. Each worker writes its own section and the trainer waits for all sections before using them.

Each generation uses one frozen policy. The GPU draws independent exploration noise for every car and tick in one batch. CPU workers pick controls locally using that noise and report the original action scores, observations, rewards and resets. Before changing any weights, the GPU evaluates the critic for the whole generation, computes the original action probabilities and assigns credit independently for each seat up to the next reset. A continuing play uses its own final observation for the remaining value estimate. The trainer normalizes credit once across all fields and updates a single model.

Open the neural details in **Practice AI** to compare simulation time, model update and validation time, and overhead for the last generation. The GPU updates weights in bursts between CPU simulations. These timings show elapsed time, including data transfers. Use simulated decisions per second across several warmed-up generations to compare training speed. Startup, replay refreshes and saving candidate models add occasional delays.

Training keeps full precision. To compare CUDA precision on a copy of the current model, run `practice\.local\neural311\Scripts\python.exe practice\neural_precision.py` from the repository root. This checks gradient time, gradient agreement, control choices and policy drift on the same replay observations with synthetic advantages. It saves no weights and does not measure playing strength.

### GPU ground interception practice

While the CPU simulates full plays, a separate CUDA stream searches for better steering and boost choices in short ground approaches. It samples the preceding training rollout, training clips and newly generated ground drills. It skips crowded approaches, jumps, kickoffs and other situations outside its simplified model. It leaves held-out recordings and evaluation starts alone.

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

Starting with generation 2, the trainer publishes a candidate every 25 generations. The evaluator freezes the newest available candidate after each completed assessment. Both the incumbent and candidate play the same two scripted opponents from 16 starting situations per mode on both colors. They also play each other from those same starts on each color. Each assessment covers 384 reference games, 96 direct games and 1,152 skill trials across three modes. Regulation lasts five minutes with up to one minute of sudden-death overtime. The study dashboard separates the reference and head-to-head records. These simulated tests cannot establish a human rank.

Each mode qualifies independently after the complete assessment. The incumbent starts as the original driver or an existing global champion. A promotion in doubles changes only the doubles incumbent. A paused assessment from the previous format finishes with its original schedule and rules.

Under approval rules v4, a win earns one point and a draw earns half a point. The candidate must gain points overall and at least tie the incumbent head-to-head. Against each scripted opponent it can give up at most two points per 32 games. Its overall goal difference per game can fall by at most 0.25.

Each starting situation contributes one comparison across both colors and all opponents. The one-sided paired sign test excludes tied starts. A result of p â‰¤ 0.02 clears the match evidence requirement immediately. If the candidate meets the match safeguards and 0.02 < p â‰¤ 0.20, it gets one confirmation round of 16 fresh starts (160 games) in that mode. It must gain points in the new round, meet the safeguards across both rounds and achieve a combined p â‰¤ 0.03. Splitting the 5% threshold between these two tests limits the risk of a false positive for a single assessment in one mode. That limit does not apply across generations.

For each skill, both controllers get 32 attempts from identical setups. A net loss of more than two successes triggers another 32 paired attempts for that skill. If losses across skills add up to more than six, every declining skill gets a retest. The final check combines both rounds, scales each deficit to 32 attempts and applies the same limits. Improvements in other skills cannot cancel a deficit.

The dashboard shows extra matches and skill retests as they run. Under **Practice AI â†’ Approval decisions**, the most recent completed assessment shows the change in match points for each mode, improved, worse and tied starts, any allowed declines, and what held a candidate back. Match tables cover the initial games. The approval decision uses all scheduled evidence.

The local `neural` directory contains the resumable `training.pt`, rotating opponents, assessment progress, the latest completed result and passing models with their test records. The atomic `mode-champions.json` index identifies the approved generation and receipt digest for each mode. After checking the assessment and archived weights, the trainer atomically publishes `approved-1.v6.npz`, `approved-2.v6.npz` or `approved-3.v6.npz` with the team size embedded. A global `approved.v6.npz` can cover a missing per-mode file. Running drivers can finish with their existing exports. A newly launched driver prefers version 6 and can fall back to version 5, version 4 or original exports. When humans are playing, the driver checks for a compatible model at spawn, at play boundaries and when team sizes change. All cars share the selection for that play. No training runtime loads in the game process.

### Checking progress

Open **Practice AI** in the [local study dashboard](../companion/README.md#studying-successive-matches-on-one-windows-pc). It checks for updates every second by default. A live generation needs a report from the driving process. Training, testing, approved and currently driving generations can differ.

The repeatable quality check uses six starts for each of five situations in each mode, 90 starts in all. The evaluator compares first contact and the following play with the previous measured generation. It runs this check between assessments when at least 1,000 generations have elapsed. Qualification still depends on full matches and skill trials.

Held-out replay timing uses the model's own previous button predictions alongside recorded physics. Each jump, boost or grounded powerslide press can match once, first exactly and then within one adjacent replay sample (125 ms). Extra presses are reported separately. These counts measure input agreement. They cannot establish whether an actual maneuver succeeded. Training gives extra weight to observed transitions in both directions and ignores airborne powerslide labels that can represent air roll.

### Storage

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. If this folder is a Windows directory junction, practice writes to its physical target. Run `npm run practice -- status` to see the storage location. The study dashboard and its separate replay study stay under `%LOCALAPPDATA%\Norm Replay Study`.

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
