# Optional Stage 7 GPU benchmark

[Practice home](../README.md)

This benchmark runs the earlier Stage 7 driver in isolation. Its results do not measure or update the large network.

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
