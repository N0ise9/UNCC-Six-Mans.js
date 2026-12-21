"""Read-only, side-swapped memory diagnostic for one frozen Neural Norm checkpoint."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch

from neural_features import V5_WIDTH, V6_WIDTH, WIDTH
from neural_model import Agent, NeuralTeam, load_tensors
from neural_trials import play_match
from policy import HOME


class Probe:
    """Compare commands at identical states, even if the games end scoreless."""
    def __init__(self, agent, masked):
        self.agent, self.masked = agent, masked
        self.changed = self.decisions = 0

    def action_logits(self, x):
        short = x.clone()
        short.view(-1, 2, WIDTH)[:, :, V5_WIDTH:V6_WIDTH] = 0
        baseline = self.agent.action_logits(short)
        if self.masked:
            return baseline
        full = self.agent.action_logits(x)
        different = (full.argmax(-1) != baseline.argmax(-1)).any(-1)
        self.changed += int(different.sum())
        self.decisions += len(x)
        return full


def compare(agent, size, pairs, seconds):
    full, short = Probe(agent, False), Probe(agent, True)
    wins = losses = scored = conceded = 0
    for index in range(pairs):
        key = f"memory-probe-v1/{size}/{index}".encode()
        seed = (1 << 112) | int.from_bytes(sha256(key).digest()[:8], "big")
        for side in (0, 1):
            # Fresh seat histories every game, including the reverse fixture.
            blue, orange = (short, full) if side else (full, short)
            score = play_match(size, seed, NeuralTeam(blue), NeuralTeam(orange), seconds=seconds, overtime=0)
            own, other = score[side], score[1 - side]
            wins += own > other
            losses += own < other
            scored += own
            conceded += other
    return dict(games=2 * pairs, wins=wins, losses=losses, draws=2 * pairs - wins - losses,
                scored=scored, conceded=conceded, changed=full.changed, decisions=full.decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HOME / "neural" / "candidate.pt")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    if args.pairs < 1 or args.seconds < 1:
        parser.error("Pairs and seconds must be positive")
    torch.set_num_threads(1)
    state = load_tensors(args.checkpoint)
    agent = Agent().eval()
    agent.load_state_dict(state["agent"])
    print(f'Generation {state["generation"]} with memory vs same weights with memory masked. '
          f'{args.pairs} paired starts per mode, {args.seconds}s each. Diagnostic only.')
    for size in (2, 3):
        row = compare(agent, size, args.pairs, args.seconds)
        print(f'{size}v{size}  {row["games"]} games  W-L-D {row["wins"]}-{row["losses"]}-{row["draws"]}  '
              f'goals {row["scored"]}-{row["conceded"]}  '
              f'commands changed on {row["changed"]}/{row["decisions"]} memory-side car decisions')


if __name__ == "__main__":
    main()
