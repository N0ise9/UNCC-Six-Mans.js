"""Read-only regulation comparison of frozen league exports on the GPU.

Each candidate plays both colors against the same champion on the same
sequence of kickoff layouts. These are repeated deterministic starts, not
independent trials or a substitute for the RocketSim promotion matches.
"""
import argparse
import json
from math import perm
from pathlib import Path
from secrets import randbits
from time import perf_counter

import torch

import gpu_observations as inputs
from gpu_fields import Fields
from gpu_league import Rivals
from gpu_match import Clock, HZ
from league_precision import device_midpoint
from league_senses import DeviceSenses
from match_freedom import PRESSES, _parameters
from match_moves import SPAWNS
from match_regulation import KICKOFF_WAIT, SECONDS, TOTAL_WAIT, ZERO_PLAY
from policy import HOME


KEYS = ("open", "empty", "tank", "burn", "pickups", "speed", "jumps", "edges",
        "touches", "rawJumps", "raw", "dryCommands", "dryPresses")
ROUNDS = 256
MAX_ARMS = 32  # 32 x 64 pairs x two colors is the native 4096-field limit.


def read(path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    update = packet.get("leagueUpdate", packet.get("update"))
    if type(update) is not int or update < 0 or type(packet.get("precision", False)) is not bool:
        raise ValueError("Expected a frozen league export")
    return dict(update=update, model=packet["model"], moves=packet["moves"],
                precision=packet.get("precision", False), directSpawns=packet.get("directSpawns", 0))


def seats(arms, pairs):
    """Retain the original four slots, then one per additional candidate."""
    if not 2 <= arms <= MAX_ARMS or not 1 <= pairs <= 64:
        raise ValueError(f"Expected 2 to {MAX_ARMS} candidates and 1 to 64 mirrored pairs")
    index = torch.arange(arms*2*pairs)
    ours = torch.arange(2)[None] == index[:, None] % 2
    bank = torch.tensor([2, 1, *range(3, arms+1)])[index//(2*pairs)]
    return ours, (ours*bank[:, None]).flatten()


def schedule(f, pairs, arms, seed):
    """Map layout to reset key per field, since the native RNG uses field ID."""
    size = f.c//2
    count = perm(len(SPAWNS), size)
    gen = torch.Generator().manual_seed(seed)
    reset = torch.full((f.n,), 2, dtype=torch.uint8, device=f.device)
    line = f.cars.new_tensor(SPAWNS)
    weights = len(line)**torch.arange(size, device=f.device)
    table = torch.zeros((f.n, len(line)**size), dtype=torch.long, device=f.device)
    # Capture both teams' actual slots to verify subsequent resets as well.
    layout = f.cars.new_empty((f.n, table.shape[1], f.c))
    fields = torch.arange(f.n, device=f.device)
    for values in torch.randint(1, 2**50, (24*count, f.n), generator=gen).to(f.device):
        f.reset(reset, values)
        spots = (f.cars[:, :size, :1]-line).abs().argmin(-1)
        code = (spots*weights).sum(-1)
        table[fields, code] = values
        layout[fields, code] = f.cars[..., 0]
    available = (table > 0).all(0).nonzero().flatten()
    if len(available) != count:
        raise RuntimeError("Incomplete paired kickoff calibration")
    layouts = layout.index_select(1, available)
    torch.testing.assert_close(layouts, layouts[:1].expand_as(layouts))
    order = torch.randint(count, (pairs, ROUNDS), generator=gen)
    order[:, 0] = torch.randperm(count, generator=gen)[torch.arange(pairs) % count]
    draws = order.repeat_interleave(2, 0).repeat(arms, 1).to(f.device)
    return table.gather(1, available[draws]), layouts[0, draws]


class FrozenPanel(Rivals):
    """Static inference banks for this probe only. Each team uses one driver."""
    def __init__(self, f, who, banks, champion, candidates):
        super().__init__(f, torch.ones((f.n, f.c), dtype=torch.bool), who.flatten(),
                         (champion, candidates[0]), torch.tensor(PRESSES, device=f.device))
        self.load((candidates[1], candidates[2] if len(candidates) >= 3 else candidates[1]), 1, bank=1)
        self.panel = len(candidates) > 3
        if self.panel:
            # Reuse the normal snapshot validation, padding and precision
            # conversion. The two staging slots are 1 and 3 in each load.
            def buffers():
                return (self.precision, self.launches, self.starts, self.actions, *self.network, *self.net)
            blocks = [tuple(t.clone() for t in buffers())]
            for i in range(3, len(candidates), 2):
                self.load((candidates[i], candidates[min(i+1, len(candidates)-1)]), i, bank=1)
                blocks.append(tuple(t[1::2].clone() for t in buffers()))
            (self.precision, self.launches, self.starts, self.actions, *layers) = (
                torch.cat(group)[:len(candidates)+1] for group in zip(*blocks, strict=True))
            self.network, self.net = layers[:len(self.network)], layers[len(self.network):]
            # Contiguous groups of matched fields let each car run just its
            # assigned network, without a per-car copy of the weights.
            team = torch.arange(who.numel()).view_as(who)
            order = torch.cat((team[~who], team[who]))
            self.order = order.to(f.device)
            self.inverse = order.argsort().to(f.device)
            groups = banks[order].view(2*len(candidates), -1)[:, 0].to(f.device)
            self.grouped = tuple(t.index_select(0, groups) for t in self.net)
        self.active.copy_(banks)
        self.target.copy_(banks)

    def _raw(self, x):
        if not self.panel:
            return super()._raw(x)
        n, size = self.row.shape
        obs = x.view(n, size, -1)
        out = obs.index_select(0, self.order).view(len(self.grouped[0]), -1, obs.shape[-1])
        for i in range(0, len(self.grouped), 2):
            w, b = self.grouped[i:i+2]
            out = torch.baddbmm(b[:, None], out, w.transpose(1, 2))
            if i+2 < len(self.grouped):
                out = out.tanh()
        axes, _, logits = _parameters(out.view(n, size, -1).index_select(0, self.inverse), torch.tanh)
        return obs, torch.cat((axes.clamp(-1., 1.), logits+self.bias >= 0.), -1)


class Probe:
    def __init__(self, f, pairs, seed, champion, candidates):
        self.f = f
        self.arms = len(candidates)
        who, banks = seats(self.arms, pairs)
        self.ours = who.to(f.device)
        self.deck, self.expected = schedule(f, pairs, self.arms, seed)
        self.index = torch.arange(f.n, device=f.device)
        # One Rivals row for each team, with all teammates on that snapshot.
        self.driver = FrozenPanel(f, who, banks, champion, candidates)
        self.direction = f.ball.new_tensor([[1.]*(f.c//2)+[-1.]*(f.c//2)])
        self.history = inputs.History(f.cars)
        self.senses = DeviceSenses(f.cars)
        self.prev = f.cars.new_zeros((f.n, f.c, 8))
        self.clock = Clock(f)
        self.opening = inputs.spawn_role(f.cars)
        self.total = f.cars.new_zeros((f.n, f.c, len(KEYS)))
        self.goals = torch.zeros_like(f.scores)
        self.finished = torch.zeros_like(self.index, dtype=torch.bool)
        self.wrong = self.finished.clone()
        self.stalled = self.finished.clone()
        self.quiet = torch.zeros_like(self.index)
        self.longest = torch.zeros_like(self.index)
        self.round = torch.zeros_like(self.index)
        self.x = self.observe()
        self.start()

    def observe(self):
        f, c = self.f, self.clock
        x = inputs.observe(f.cars, f.ball, f.pads, self.prev, scores=f.scores, remaining=c.left/HZ,
                           touched=f.touched, kickoff=c.kickoff, opening=self.opening, history=self.history)
        self.senses.write(x, f.cars, f.ball)
        return x

    def start(self):
        f, c = self.f, self.clock
        reset = torch.ones_like(self.finished)
        f.reset(reset.byte()*2, self.deck[:, 0].contiguous())
        self.driver.reset(reset.index_select(0, self.driver.fields))
        self.driver.context.zero_()
        self.driver.velocity.zero_()
        self.history.reset(reset)
        self.senses.reset(reset)
        self.opening.copy_(inputs.spawn_role(f.cars))
        c.left.fill_(SECONDS*HZ)
        c.kickoff.fill_(True)
        c.last_ball.copy_(f.ball)
        for t in (c.scores, c.overtime, c.paused, c.wait, c.extra, c.air, self.prev, self.total, self.goals,
                  self.finished, self.round, self.wrong, self.stalled, self.quiet, self.longest):
            t.zero_()
        self.x.copy_(self.observe())
        torch.testing.assert_close(f.cars[..., 0], self.expected[:, 0])
        for state in (f.cars, f.ball, f.pads):
            starts = state.reshape(self.arms, -1, 2, *state.shape[1:])
            torch.testing.assert_close(starts, starts[:1, :, :1].expand_as(starts))

    def step(self):
        f, c, x = self.f, self.clock, self.x
        live = ~self.finished
        active = (live & ~c.kickoff)[:, None] & ~f.cars[..., 18].bool()
        first = torch.zeros_like(self.prev)
        taken = self.driver.drive(x, f.cars[..., 18], first)
        f.half_step(first, False)
        mx = device_midpoint(x, f, first, self.direction)
        alive = ~f.cars[..., 18].bool() & (f.scores == c.scores).all(-1, keepdim=True)
        second = first.clone()
        self.driver.refine(mx, taken, alive, second)
        f.half_step(second, True)
        delta, _, restart, done, _ = c.advance(f)
        play = active & ~f.cars[..., 18].bool() & ~restart[:, None]
        j1, j2 = first[..., 5], second[..., 5]
        d1, d2 = (x[..., 10] == 0.).float(), (mx[..., 10] == 0.).float()
        edges = j1*(1.-self.prev[..., 5])+j2*(1.-j1)
        raw = ~taken.view(f.n, f.c)
        measures = torch.stack((torch.ones_like(d1), d1, x[..., 10]*100, f.events[..., 6],
                                (f.events[..., 3] > 0.).float(), x[..., 3:6].norm(dim=-1)*2300.,
                                j1+j2, edges, f.touched, raw*(j1+j2), raw.float()*2,
                                d1+d2, d1*first[..., 6]+d2*second[..., 6]), -1)
        self.total.add_(measures*play[..., None])
        self.goals.add_(delta*live[:, None])
        self.stalled.logical_or_(live & (c.wait >= KICKOFF_WAIT*HZ))
        self.quiet.add_(1).mul_(live & ~f.touched.any(-1) & ~restart)
        self.longest.copy_(torch.maximum(self.longest, self.quiet))
        # A tie at 0:00 is a regulation draw. Never add overtime statistics.
        self.finished.logical_or_(done | c.overtime)
        self.round.add_(restart & ~self.finished)
        self.wrong.logical_or_(self.round >= ROUNDS)
        self.round.clamp_max_(ROUNDS-1)
        f.reset(restart.byte()+done.byte(), self.deck[self.index, self.round])
        mismatch = (f.cars[..., 0] != self.expected[self.index, self.round]).any(-1)
        self.wrong.logical_or_(restart & ~self.finished & mismatch)
        self.history.reset(restart)
        self.senses.reset(restart)
        self.driver.advance(restart, done)
        self.opening.copy_(torch.where(restart[:, None], inputs.spawn_role(f.cars), self.opening))
        self.prev.copy_(second).masked_fill_(restart[:, None, None], 0.)
        self.prev[..., 0].copy_(f.pedal)
        self.x.copy_(self.observe())

    def results(self):
        if not self.finished.all() or self.wrong.any():
            raise RuntimeError("Incomplete regulation or mismatched kickoff sequence")
        totals = self.total.cpu().view(self.f.n, 2, -1, len(KEYS)).sum(2)
        ours = self.ours.cpu()
        goals = self.goals.cpu()
        def rows(t):
            return t.reshape(self.arms, -1, *t.shape[1:])
        return comparison(rows(totals[ours]), rows(totals[~ours]), rows(goals[ours]), rows(goals[~ours]),
                          rows(self.stalled.cpu()), rows(self.longest.cpu()))


def summarize(stats):
    s = dict(zip(KEYS, stats.double().sum(0).tolist(), strict=True))
    def ratio(num, den, scale=100):
        return round(scale*num/den, 3) if den else None
    n = s["open"]
    return dict(touches=int(s["touches"]), speed=ratio(s["speed"], n, 1),
                avgFuel=ratio(s["tank"], n, 1), emptyPct=ratio(s["empty"], n),
                dryPressPct=ratio(s["dryPresses"], s["dryCommands"]), burnPct=ratio(s["burn"], n),
                pickups=int(s["pickups"]), jumpEdges=int(s["edges"]),
                jumpPct=ratio(s["jumps"], 2*n), rawJumpPct=ratio(s["rawJumps"], s["raw"]))


def comparison(ours, theirs, scored, allowed, stalled, longest):
    diff = scored-allowed
    def tally(row):
        return [int((row.sign() == v).sum()) for v in (1, 0, -1)]
    results = []
    for i, games in enumerate(diff):
        paired = (games-diff[0]).view(-1, 2).sum(1)
        results.append(dict(WDL=tally(games), goalsFor=int(scored[i].sum()), goalsAgainst=int(allowed[i].sum()),
                            pairedGoalDiffBetterEqualWorse=tally(paired), stalledKickoffGames=int(stalled[i].sum()),
                            gamesWithoutTouchFor30s=int((longest[i] >= 30*HZ).sum()),
                            maxSecondsWithoutTouch=round(int(longest[i].max())/HZ, 2),
                            openPlay=summarize(ours[i]), championOpenPlay=summarize(theirs[i])))
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=randbits(30))
    parser.add_argument("--mode", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--folder", type=Path, default=HOME/"competitive"/"league")
    parser.add_argument("--champion", type=Path)
    parser.add_argument("--names", nargs="+", required=True)
    args = parser.parse_args()
    n, pairs, seed = len(args.names), args.pairs, args.seed
    if not 2 <= n <= MAX_ARMS or not 1 <= pairs <= 64 or not 0 <= seed < 2**63:
        parser.error(f"Use 2 to {MAX_ARMS} snapshots, 1 to 64 pairs and a nonnegative 63-bit seed")
    torch.set_num_threads(1)
    champion = read(args.champion or args.folder/"champion.pt")
    models = [read(args.folder/(name if name.endswith(".pt") else name+".pt")) for name in args.names]
    print(json.dumps(dict(mode=args.mode, seed=seed, champion=champion["update"], mirroredPairs=pairs,
                          gamesPerCandidate=2*pairs, distinctStartingLayouts=min(pairs, perm(5, args.mode)),
                          repeatedStarts=True, independentTrials=False, baseline=args.names[0])), flush=True)
    started = perf_counter()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), Fields(2*n*pairs, args.mode, seed) as f:
        probe = Probe(f, pairs, seed, champion, models)
        for _ in range(3):
            probe.step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            probe.step()
        probe.start()
        for tick in range((SECONDS+ZERO_PLAY+TOTAL_WAIT)*HZ+2):
            graph.replay()
            if tick >= SECONDS*HZ and tick % 128 == 0 and probe.finished.all().item():
                break
        for name, model, summary in zip(args.names, models, probe.results(), strict=True):
            print(json.dumps(dict(name=name, update=model["update"], **summary)))
        print(json.dumps(dict(seconds=round(perf_counter()-started, 2))))


if __name__ == "__main__":
    main()
