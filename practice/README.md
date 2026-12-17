# Norm practice car

Norm drives its own Blue car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

| Command | What happens |
| --- | --- |
| `npm run practice -- status` | Read the saved training and match totals. |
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

## What learns

The controller handles steering, acceleration, braking, boost, slides, jumps, forward dodges and air recovery. It looks for a reachable intercept using RLBot’s ball prediction when available. It can aim around a keeper, take a soft touch and rotate behind a teammate. It cannot yet execute advanced aerials reliably.

The policy selects among shooting, challenging, controlling, shadowing, supporting and covering. It uses teammates, opponent arrival times, ball movement, field position and boost to narrow the choices. It revisits the decision roughly every 0.36 seconds. Eight-step SARSA updates the value of previous choices during play. Scoring or conceding ends the sequence. Smaller signals reward progress and useful touches. Interruptions discard incomplete sequences. Goals missed during an interruption are excluded from credited totals.

Simulation runs 1v1 drills of up to ten seconds on an approximate, procedurally built field. Both teams practice against a fixed challenger and the previously accepted policy. Each training run compares both versions without exploration on the same 128 fresh starts. A better goal difference promotes the new version as a starting point for future matches. This check measures simulator performance only. RLBot match experience gradually outweighs the simulation prior for matching situations. Team modes learn separately from 1v1.

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. Training resumes from `training.json`, exhibitions read `validated.json` and match updates persist in `matches.json`. The car loads the latest simulation prior when initialized. It saves after goals, periodically during play and on normal retirement. No model weights are uploaded or used to change Discord coaching.
