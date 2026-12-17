# Norm practice car

Norm drives its own Blue car through [RLBot v5](https://wiki.rlbot.org/v5/). Use a local Soccar exhibition or a compatible LAN match hosted on this PC. The launcher leaves an existing game or server alone. It does not control a human slot or change game or anti-cheat settings.

## Windows setup

From the repository root, run `npm run practice:setup` with 64-bit Python 3.11 and Node installed. This creates a private Python environment, installs the pinned packages and verifies the [RLBot server release](https://github.com/RLBot/core/releases/tag/v5.0.1) against its SHA-256 digest. Setup does not start Rocket League. Use `npm run test:practice` to check the simulator, learning, match configuration and packet handling without launching the game.

| Command | What happens |
| --- | --- |
| `npm run practice -- status` | Read the saved training and match totals. |
| `npm run practice -- train --episodes 1000` | Practice in RocketSim, then compare with the current version. |
| `npm run practice -- play` | Start a five-minute 1v1 against a built-in All-Star bot. |
| `npm run practice -- host` | Start the host session and wait for you to add Norm to Blue. |

Steam is the default. Append `--epic` to `play` or `host` for the Epic launcher.

## Playing on a LAN

1. When ready, close the previous Rocket League session normally. Run the host command and leave its terminal open. The first match uses two stock bots to initialize RLBot.
2. Return to the main menu. Host a compatible LAN Soccar game on this PC with a free Blue slot and no other bots. Join a team. The [RLBot LAN guide](https://wiki.rlbot.org/v5/miscellaneous/lan-setup/) describes hosting with Rocket Plugin. Setup only installs the practice runtime, so any separate LAN hosting tools must already be available. Follow [Rocket League’s mod rules](https://www.rocketleague.com/code-of-conduct).
3. While play is active, press Enter in the terminal. The host checks for advancing game frames with human players, requests **Continue and Spawn** and checks the roster for Norm on Blue. Enter Q at the prompt to cancel. The game stays open.

If the host does not report the expected players, check that this PC is hosting, the game is active and there is space on Blue. The launcher cannot add bots to a session started outside RLBot. The `play` command is a separate local option that needs no LAN host.

## What learns

The controller handles steering, acceleration, braking, boost, slides, jumps, forward dodges and air recovery. It looks for a reachable intercept using RLBot’s ball prediction when available. It can aim around a keeper, take a soft touch and rotate behind a teammate. It cannot yet execute advanced aerials reliably.

The policy selects among shooting, challenging, controlling, shadowing, supporting and covering. It uses teammates, opponent arrival times, ball movement, field position and boost to narrow the choices. It revisits the decision roughly every 0.36 seconds. Eight-step SARSA updates the value of previous choices during play. Scoring or conceding ends the sequence. Smaller signals reward progress and useful touches. Interruptions discard incomplete sequences. Goals missed during an interruption are excluded from credited totals.

Simulation runs 1v1 drills of up to ten seconds on an approximate, procedurally built field. Both teams practice against a fixed challenger and the previously accepted policy. Each training run compares both versions without exploration on the same 128 fresh starts. A better goal difference promotes the new version as a starting point for future matches. This check measures simulator performance only. RLBot match experience gradually outweighs the simulation prior for matching situations. Team modes learn separately from 1v1.

Checkpoints are written atomically under `%LOCALAPPDATA%\Norm Practice`. Training resumes from `training.json`, exhibitions read `validated.json` and match updates persist in `matches.json`. The car loads the latest simulation prior when initialized. It saves after goals, periodically during play and on normal retirement. No model weights are uploaded or used to change Discord coaching.
