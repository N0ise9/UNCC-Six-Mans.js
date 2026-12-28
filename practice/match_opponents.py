"""Training-only Nexto difficulty. Evaluation always uses the native team."""
from collections import deque

from arena import Controls


# Additional command latency in 15 Hz decisions. Use the same frozen model,
# physics and input rate throughout, including at the slowest tier.
DELAYS = (6, 5, 4, 3, 2, 1, 0)
NAMES = tuple(f"Nexto delay {d}" if d else "Nexto" for d in DELAYS)
WINDOW = 24


def is_nexto(name):
    # A frozen Norm is a tuple of arrays, never a Nexto job.
    return isinstance(name, str) and name in NAMES


class _Delayed:
    def __init__(self, team, delay):
        self.team = team
        self.delay = delay
        self.pending = []

    def __call__(self, frames, reset):
        if reset or not self.pending:
            self.pending = [deque() for _ in frames]
        issued = self.team(frames, reset)
        output = []
        for queue, frame, command in zip(self.pending, frames, issued, strict=True):
            if frame.me.demolished:
                queue.clear()
            else:
                queue.append(command)
            output.append(queue.popleft() if len(queue) > self.delay else Controls())
        return output


def opponent(name, home, sim, slots):
    """Only the training parent should construct these teams."""
    from neural_sparring import NextoTeam
    delay = DELAYS[NAMES.index(name)]
    team = NextoTeam(home/"sparring"/"nexto", sim, slots)
    return _Delayed(team, delay) if delay else team


def rivals(g, stage, workers, nexto, ladder, mode=None):
    """Keep one parent-side inference job. Other fields retain the existing mix."""
    if not nexto or workers < 1 or (workers == 1 and stage >= 4 and g % 16 == 0):
        return {}
    # Preserve the early sparring budget, staggering starts across all six
    # scenarios rather than tying a tier to a single kickoff or attack.
    interval = (5-stage) if stage < 3 else 1
    block, offset = divmod(g-1, interval)
    if offset != block % interval:
        return {}
    ladder = ladder or {}
    if mode is None:
        mode = ladder.get("mode", 1) if stage == 7 else max(1, stage-3)
    tier = ladder.get("modes", {}).get(str(mode), {}).get("tier", 1)
    # Keep the single existing inference field. In continuous competition
    # double its full-speed share to collect properly timed demonstrations.
    full = block % 5 == 4 or (stage == 7 and block % 5 == 1)
    return {0: "Nexto" if full else NAMES[tier-1]}


def _window(scores):
    wins = sum(a > b for a, b in scores)
    losses = sum(a < b for a, b in scores)
    return dict(games=len(scores), wins=wins, draws=len(scores)-wins-losses, losses=losses,
                goalsFor=sum(a for a, _ in scores), goalsAgainst=sum(b for _, b in scores))


def update(ladder, jobs, games):
    """Update only from completed practice. No tensors or game objects persist."""
    ladder = ladder or {}
    modes = dict(ladder.get("modes", {}))
    mode = None
    for job, game in zip(jobs, games, strict=True):
        if not job[8]:
            continue
        name, size = job[2:4]
        mode = mode or size  # First field has the current mode, even without Nexto.
        if not is_nexto(name) or game["counts"].get("games") != 1:
            continue
        row = dict(modes.get(str(size), dict(tier=1, games=0, fullGames=0, scores=[])))
        modes[str(size)] = row
        row["games"] += 1
        row["fullGames"] += int(name == "Nexto")
        tier = row["tier"]
        # An opening chance is a useful lesson, but it gives the learner
        # possession in attack. Never use these scores to set difficulty.
        if (name != NAMES[tier-1] or game["counts"].get("finishingStarts")
                or game["counts"].get("creationStarts")):
            continue  # Separate the full-strength practice samples from this tier.
        counts = game["counts"]
        score = [int(counts.get(k, 0)) for k in ("goalsFor", "goalsAgainst")]
        row["scores"] = (row["scores"]+[score])[-WINDOW:]
        if len(row["scores"]) == WINDOW:
            sample = _window(row["scores"])
            edge = sample["wins"] - sample["losses"]
            margin = sample["goalsFor"] - sample["goalsAgainst"]
            # Several wins and a positive margin are required. A few bad
            # rounds can't immediately undo a step up in difficulty.
            if tier < len(DELAYS) and sample["wins"] >= 6 and edge >= 2 and margin > 0:
                row.update(tier=tier+1, scores=[])
            elif tier > 1 and edge <= -8 and margin < 0:
                row.update(tier=tier-1, scores=[])
    if mode is None:
        return ladder
    current = modes.get(str(mode), {})
    tier = current.get("tier", 1)
    return dict(mode=mode, tier=tier, tiers=len(DELAYS), delayMs=round(1000*DELAYS[tier-1]/15),
                games=sum(m["games"] for m in modes.values()),
                fullGames=sum(m["fullGames"] for m in modes.values()),
                window=_window(current.get("scores", [])), windowSize=WINDOW, modes=modes)
