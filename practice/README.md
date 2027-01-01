# Norm practice

The active trainer is **Autonomous League's large network**. It learns from recorded games and GPU simulations. Independent matches in RocketSim decide whether a challenger becomes the champion. Training, LAN play and the Discord bot run separately.

## After a restart

| What you want to do | Where to start |
| --- | --- |
| Resume training and open the dashboard | [Start Norm Practice.cmd](../Start%20Norm%20Practice.cmd) |
| Review progress or pause the learner | **Autonomous League** on the Study dashboard |
| See the current update and champion from the terminal | `npm run practice -- status` |
| Follow decisions in a simulated or local match | **Brain** on the Study dashboard |
| Pick a lineup and play offline | **Play on LAN** or [Play Rocket League with Norm.cmd](../Play%20Rocket%20League%20with%20Norm.cmd) |

Use **Pause** and wait for the saved checkpoint before closing a trainer. Leave the replay drives connected. A regular restart needs no setup commands or changes to the trainer selection files.

## Where to work

| Area | Main files | Reference |
| --- | --- | --- |
| Startup and trainer selection | [start.py](start.py), [league_train.py](league_train.py) | [Running an existing installation](#after-a-restart) |
| Training schedule and checkpoint | [league_large_train.py](league_large_train.py), [league_search.py](league_search.py) | [Autonomous League](docs/autonomous-league.md) |
| Network and replay supervision | [league_large.py](league_large.py), [league_large_lessons.py](league_large_lessons.py), [league_design_lessons.py](league_design_lessons.py) | [Timing and transfer](docs/autonomous-league.md#control-timing-and-transfer) |
| GPU self-play, rewards and predictions | [league_large_play.py](league_large_play.py), [league_rewards.py](league_rewards.py), [league_world.py](league_world.py) | [World model](docs/autonomous-league.md#world-model-and-advisory-planning) |
| Evaluation and promotion | [league_exam.py](league_exam.py), [league_progress.py](league_progress.py) | [Learning progress](docs/autonomous-league.md#learning-progress) |
| Dashboard and controls | [study-watch.mjs](../scripts/study-watch.mjs), [study-report.html](../scripts/study-report.html), [study-controls.mjs](../scripts/study-controls.mjs) | [Brain](docs/autonomous-league.md#reading-the-large-network) |
| LAN watcher and driver | [play_match.py](play_match.py), [lan.py](lan.py), [bot.py](bot.py), [league_live.py](league_live.py) | [LAN setup and teams](docs/lan.md) |

### Checking progress

Compare the same held-out games in **Learning progress**. The controller display pairs **Model** (preferred axis or button probability) with **Chosen** (issued command). The training view shows exploration. Champion checks and standard LAN play use deterministic decisions.

### Qualifying for approval

Only full games against the incumbent count toward promotion. Candidates play 24 games in the initial round and, if selected, 48 more in confirmation. Nexto is an independent benchmark. The latest published champion is the default LAN driver. LAN results do not affect qualification.

## Data and recovery

The practice data directory defaults to `%LOCALAPPDATA%\Norm Practice` and may point to another drive through a junction. The dashboard lives under `%LOCALAPPDATA%\Norm Replay Study`. The following paths are relative to the practice data directory.

| Path | Purpose |
| --- | --- |
| `competitive/league/large-training.pt` | Resume the learner, optimizers, replay cursor and incomplete checks |
| `competitive/league/large-champion.npz` | Latest approved LAN champion, the default driver |
| `competitive/league/large-learner.npz` | Optional LAN preview of the most recently exported learner |
| `competitive/league/champions/` | Previous approved drivers |
| `competitive/league/Sources.txt` | Optional independent replay locations, one absolute directory per line. Lines starting with `#` are comments |
| `competitive/status.json` | Latest training report |
| `logs/competitive.log` | Startup, worker and training errors |

Keep the complete data directory together. The large trainer checks the fingerprints of earlier checkpoints and still loads certified skills and previous driver definitions. Deleting a file because it has an older name can prevent resuming.

## Windows setup

Use 64-bit Python 3.11, Node, Git, Cargo, a CUDA-compatible NVIDIA GPU and the Visual Studio C++ build tools. Run these commands from the repository root on a new installation.

```powershell
npm run practice:setup
npm run practice:setup-neural
npm run practice:setup-gpu
```

Setup prepares two local Python environments, the pinned RLBot server and the CUDA simulator. See [native build requirements](docs/gpu-benchmark.md) for compiler and simulator details. The separate `practice:gpu` command benchmarks a Stage 7 driver and does not start league training.

### Nexto

For the independent benchmark, put `agent.py`, `nexto_obs.py` and `nexto-model.pt` from the [pinned upstream release](https://github.com/Rolv-Arild/Necto/tree/2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca/rlbot-support) in `sparring/nexto` under the practice data directory. Review the [upstream license](https://github.com/Rolv-Arild/Necto/blob/2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca/LICENSE) before use. [nexto_source.py](nexto_source.py) verifies the files before loading them. The [LAN bot pack](docs/lan.md#choosing-teams-in-the-study-dashboard) is installed separately.

### Earlier training stages

For a fresh training lineage, follow the [Academy](docs/academy.md), [match training](docs/match-training.md) and [earlier league checkpoints](docs/earlier-leagues.md) in order. The first league start needs a ready Stage 7 driver in `match/training.pt`. Keep `academy/enabled` and `match/enabled` in place.

After saving the architecture search, keep its checkpoint and `competitive/league/design.enabled`. Add `competitive/league/large.enabled` to select the large network, then resume league training. Reopening a predecessor for training can change the fingerprint of a checkpoint the large network uses.

[Legacy Neural Norm](docs/legacy-neural.md) describes the pre-Academy installations and their saved reports.

## Tests

Run `npm run test:practice` for the lightweight runtime suite and `npm run test:neural` for the training suite. Run GPU and multi-worker tests with training paused so they have enough memory. The real twelve-worker integration test requires 32 GiB of free Windows commit. The two-worker check exercises the same comparison against serial execution.

Tests are grouped in [tests/](tests/). For a focused run, use the corresponding environment from this directory.

```powershell
.local\test311\Scripts\python.exe -m unittest tests.runtime.test_start
.local\neural311\Scripts\python.exe -m unittest tests.league.neural_league_initiation_test
.local\neural311\Scripts\python.exe -m unittest discover -s tests/league -t . -p "*_test.py"
```
