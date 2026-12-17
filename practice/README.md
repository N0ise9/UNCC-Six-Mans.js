# Norm practice car

Norm drives its own Blue car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

| Command | What happens |
| --- | --- |
| `npm run practice -- status` | Read the saved training and match totals. |
| `npm run practice:replays -- --bot-home "<running bot folder>" --watch --train` | Read accepted replay summaries, keep up with new matches and run simulation batches alongside the driver. |
| `npm run practice:replays -- --status` | Check the replay learner. Use `--stop` to stop after its current work. |
| `npm run practice -- train --episodes 1000` | Practice in RocketSim, then compare with the current version. |
| `npm run practice -- play` | Start a five-minute 1v1 against a built-in All-Star bot. |
| `npm run practice -- host` | Wait for your hosted LAN Soccar games and add Norm to Blue. |
| `npm run practice -- stop-host` | Stop automatic joins and leave the current game open. |

Only `play` launches an exhibition. It uses Steam by default. Append `--epic` to `play` for the Epic launcher.

## Playing on a LAN

1. Run the host command once for the session. It waits for an existing local RLBot server connected to Rocket League. It does not open the game, load a map or navigate menus. A normal game session without an RLBot connection cannot accept Norm.
2. Host LAN Soccar on this PC, turn off stock bots, leave a free Blue slot and join a team. The watcher checks the latest map and match type in the local game log, verifies the game's LAN socket and waits for advancing frames. It only requests **Continue and Spawn** while the hosted match is active. The single local player keeps their team. If several humans have already joined, RLBot may move the host to spectator and the host can rejoin a team.
3. Norm joins Blue automatically. The watcher checks the roster and waits for the next match. No input is needed between games. A goal, replay, pause or missing car cannot by itself trigger another request. If the Blue slot is unavailable, the watcher waits for another game.

Use `stop-host` to stop watching without changing the match. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) explains host requirements. Follow [Rocket League’s mod rules](https://www.rocketleague.com/code-of-conduct).

## Learning from replays

Run the replay command on the bot host. It reads the existing stats connection from the bot folder, with PostgreSQL restricted to read-only access. The first run streams all supported 1v1, 2v2 and 3v3 summaries from the anonymous training library in small batches. The learner keeps aggregate statistics and a resumable checkpoint in `replay-totals.json`. It does not copy the replay archives or read private Discord player histories.

Every two minutes the watcher checks for new imports and merges the local study snapshot afresh. It checks for duplicate starts in the same mode when the date ranges overlap. The learner publishes a compact `replays.json` atomically. Omit `--watch` for a single pass. The optional `--train` runs 1,000 simulator drills at startup and again after changes, with at least 30 minutes between batches. This worker runs for the current session and adds no Windows startup item.

Whole matches are assigned to training or validation by a stable hash, roughly 80% and 20%. The driver considers a preference only when both options have enough evidence, the outcome advantage holds up in validation, and both are available in the current play. Where follow-up is known, the first three seconds contribute 70% and the later result contributes 30%. A separate test checks one-second movement estimates against continuing at the current velocity. These forecasts are used to estimate arrivals. The car uses actual observations when computing rewards.

An updated driver checks for a new replay snapshot about every ten seconds of play. A running simulation freezes its snapshot for the entire batch and comparison. The previous working model remains available during interrupted writes. An already running driver from before this feature needs a new spawn to load the code.

### Checking progress

Open **Practice AI** in the [local study dashboard](../companion/README.md#studying-successive-matches-on-one-windows-pc). It shows replay coverage, validation by mode, the latest simulation comparison and saved replay usage separately for the simulator and live car. A changed choice means a replay preference changed the winning tactic after the arrival estimates were calculated. The movement count records decision points where at least one other car's estimated velocity changed. Updates from older builds can predate these counters. The dashboard publishes totals only. Its optional 30-second refresh picks up new snapshots even without a new Companion capture.

## What learns

The controller handles steering, acceleration, braking, boost, slides, jumps, forward dodges and air recovery. It looks for a reachable intercept using RLBot’s ball prediction when available. It can aim around a keeper, take a soft touch and rotate behind a teammate. It cannot yet execute advanced aerials reliably.

The policy selects among shooting, challenging, controlling, shadowing, supporting and covering. It uses teammates, opponent arrival times, ball movement, field position and boost to narrow the choices. It revisits the decision roughly every 0.36 seconds. Eight-step SARSA updates the value of previous choices during play. Scoring or conceding ends the sequence. Smaller signals reward progress and useful touches. Interruptions discard incomplete sequences. Goals missed during an interruption are excluded from credited totals.

Simulation runs 1v1 drills of up to ten seconds on an approximate, procedurally built field. Both teams practice against a fixed challenger and the previously accepted policy. Each training run compares both versions without exploration on the same 128 fresh starts. A better goal difference promotes the new version as a starting point for future matches. This check measures simulator performance only. RLBot match experience gradually outweighs the simulation prior for matching situations. Team modes learn separately from 1v1.

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. Training resumes from `training.json`, exhibitions read `validated.json` and match updates persist in `matches.json`. The car loads the latest simulation prior when initialized. It saves after goals, periodically during play and on normal retirement. No model weights are uploaded or used to change Discord coaching.
