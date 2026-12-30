# League optimization passes · December 29, 2026

**Keep two passes for live training.** Two and three tied on RocketSim points. Two had the best total goal difference and the lowest measured training time in both runs. Four led the longer GPU comparison but lost that lead on the repeat. Adaptive averaged 3.46 passes on the first run and 3.60 on the repeat. It finished behind two fixed passes on both GPU comparisons.

## Test design

All four settings started from the same paused learner at update 26,388, with champion 16,934. Each run reloaded the optimizer state, movement library, opponent allocation and training history. The live checkpoint, promotion results, rewards and LAN configuration stayed separate from the trial.

The first run used seed 3884729 and 80 practice batches per setting on 120 CUDA fields. The second used seed 417353, reversed the run order and took 40 batches per setting. Both used 128 simulation steps per batch. The 1v1, 2v2 and 3v3 split was 50%, 25% and 25%. Each batch had the same random seed across settings. The unfolding games changed as decisions diverged.

The fixed settings split the scheduled direct control rate of 0.000015 across passes. They scaled the movement selector's rate by two divided by the pass count. The adaptive setting used the three-pass rates and varied the number of passes according to the latest improvement in the clipped policy objective and projected cumulative policy change. All four retained the hard limit on policy change. The measured time excludes the first four batches for GPU initialization in every run.

## Independent RocketSim check

The four final drivers from the 80-batch run each played the same 24 assignments against the champion and another 24 against the original learner. Each set used four kickoff draws per mode and both team colors. The first set used seed 81099891 and the second 77523781. Matches followed the promotion simulator's regulation and overtime rules. Trial results could never award a promotion.

| Passes | vs. champion W/D/L | vs. starting learner W/D/L | Points out of 48 | Goal difference | Seconds after warmup, first run / repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 11/2/11 | 14/2/8 | 27 | +15 | 117.45 / 54.40 |
| 3 | 13/0/11 | 13/2/9 | 27 | +6 | 117.67 / 57.18 |
| 4 | 11/1/12 | 14/1/9 | 26 | −4 | 121.74 / 57.58 |
| Adaptive | 11/0/13 | 15/0/9 | 26 | +3 | 119.86 / 58.33 |

A single result by mode could easily change the ranking. Four passes won seven of eight 3v3s against the champion and only one of eight 2v2s. The same settings also left the jump gap intact. In every run the exploratory policy tried ground launches while the direct deterministic controller chose none on the same eligible inputs. The comparison excludes saved movements.

## GPU checks during training

Each win counted for one point and each draw for half. At one third, two thirds and all of the shortest measured training time, each setting contributed the snapshot closest in elapsed time. The trial saved every four batches, so times are approximate. There were 60 duels against the champion, 60 duels against the starting learner and 40 doubles games against the champion at each checkpoint. The evaluation seeds were 918341, 261370 and 839261. In the shorter repeat, each setting played 60 duels against the champion at the halfway and final time points with seed 529712.

| Passes | First run, 480 games | Repeat, 120 duels |
| --- | ---: | ---: |
| 2 | 49.27% | 65.83% |
| 3 | 48.23% | 50.00% |
| 4 | 51.56% | 59.17% |
| Adaptive | 47.50% | 46.25% |

The simulator repeated five starting layouts for duels and 20 for doubles with matching kickoff sequences across drivers. Ties at the end of regulation counted as draws. These games share layouts and training histories. Treat the percentages as descriptive samples. The shorter repeat checks a different training seed on one matchup. Neither test establishes long-term improvement.
