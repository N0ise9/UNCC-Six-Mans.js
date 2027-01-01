"""Short mixed-team practice and independent, repeatable partner checks."""
import logging
from time import monotonic

import torch

from gpu_match import HZ
from league_design_sim import Step
from league_large_lessons import reinforce
from league_team_aerial import high_ball
from league_team_metrics import measure
from league_team_partners import Partners
from league_team_starts import FIELDS, TEST_SEED, build


INTERVAL = 400
TICKS = 6*HZ
HISTORY = 12
CRITERIA = 2


def initial(trained):
    return dict(version=1, criteria=CRITERIA, next=trained, history=[],
                practice=dict(batches=0, fields=0, optimized=0, byMode={}, byPartner={},
                              aerials=dict(launches=0, high=0, frames=0),
                              passes=dict(passes=0, frames=0)))


def record_practice(practice, fields, counts):
    """Track observed conversions in practice apart from human labels and tests."""
    totals = practice.get("outcomes")
    if totals is None or totals["criteria"] != CRITERIA:
        totals = practice["outcomes"] = dict(criteria=CRITERIA, batches=0, fields=0, counts={})
    totals["batches"] += 1
    totals["fields"] += fields
    for skill, (won, known) in counts.items():
        tally = totals["counts"].setdefault(skill, [0, 0])
        tally[0] += won
        tally[1] += known


def _lineup(batch, choices):
    # Run each partner on both team sizes before repeating the cycle.
    return 2+batch%2, choices[(batch//2) % len(choices)]


def _generation(archive, champion, visit):
    """Alternate current and earlier approved drivers, preferring recent ones."""
    if visit % 2:
        previous = sorted((int(p.stem[6:]) for p in archive.glob("large-*.pt")
                           if p.stem[6:].isdigit() and int(p.stem[6:]) < champion["update"]),
                          reverse=True)[:3]
        if previous:
            selected = previous[(visit//2) % len(previous)]
            path = archive/f"large-{selected}.pt"
            try:
                packet = torch.load(path, map_location="cpu", weights_only=True)
                if packet["update"] == selected and packet["design"]["name"] == "large":
                    return packet
            except (KeyError, OSError, RuntimeError, ValueError):
                logging.exception("Unavailable previous team partner, using the champion")
    return champion


def focus(rows, actors, mode):
    ids = torch.tensor([i*mode*2+a for i, a in enumerate(actors)], device=rows[0].x.device)
    return [Step(*(v.index_select(0, ids) for v in row)) for row in rows], ids


class Teamwork:
    def __init__(self, home, search, device):
        self.state = search.setdefault("teamwork", initial(search["trained"]))
        if self.state["version"] != 1:
            raise ValueError("Unknown teamwork history")
        if self.state.get("criteria", 1) < CRITERIA:
            # Keep the old results for audit. Establish a fresh comparable
            # baseline on the next update; never re-score a retired driver.
            self.state.update(criteria=CRITERIA, next=search["trained"]+1)
        self.archive = home/"competitive/league/champions"
        self.partners = Partners(home, device)

    def _run(self, sim, student, champion, mode, source, seed, scene, *, evaluation):
        initial, actors, high = scene
        lineup = self.partners.lineup(source, champion, mode, actors, student,
                                      evaluation=evaluation, seed=seed)
        capture = dict(scores=[], credits=[], trajectory={})
        rows, ends = sim.play({"large": student}, mode, initial, seed, TICKS,
                              lineup=lineup, evaluation=evaluation, **capture)
        counts, pref = measure(mode, actors, rows, **capture)
        counts["aerial"], flight = high_ball(mode, actors, high, rows, **capture)
        if evaluation:
            return dict(fields=len(actors), counts=counts)
        # Only the focal policy sampled these actions. No deterministic
        # partner, rival, or held-out trial supplies a PPO update.
        focal, ids = focus(rows, actors, mode)
        del capture, rows
        result = reinforce(student, focal, ends["large"][1][ids],
                           adjustment=torch.maximum(pref, flight).flatten())
        record_practice(self.state["practice"], len(actors), counts)
        return result

    @torch.no_grad()
    def assess(self, sim, student, champion, trained, update, stopped):
        """Every partner sees the same test poses. No optimizer or training RNG."""
        if trained < self.state["next"]:
            return
        device = student.bias.device
        choices = self.partners.available(champion)
        modes = {}
        with torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(TEST_SEED)
            for mode in (2, 3):
                scene = build(mode, TEST_SEED, device, evaluation=True)
                results = modes[str(mode)] = {}
                for source in choices:
                    # The champion changes. It cannot be a fixed benchmark.
                    if source == "champion":
                        continue
                    if stopped():
                        return
                    results[source] = self._run(sim, student, champion, mode, source,
                                                TEST_SEED, scene, evaluation=True)
        # Publish only complete reports. Keep these counts out of simulation
        # time, skill allocation, learning rate and promotion statistics.
        check = dict(update=update, criteria=CRITERIA, modes=modes)
        self.state["history"] = (self.state["history"]+[check])[-HISTORY:]
        self.state["next"] = trained+INTERVAL
        self.state.pop("issue", None)

    def practice(self, sim, student, champion, trained, frames):
        counters = self.state["practice"]
        mode, source = _lineup(counters["batches"], self.partners.available(champion))
        if source == "champion":
            visits = counters["byPartner"].get("champion", 0)//(2*FIELDS)
            champion = _generation(self.archive, champion, visits)
        seed = 9210377+trained
        device = student.bias.device
        with torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
            scene = build(mode, seed, device, evaluation=False, frames=frames)
            result = self._run(sim, student, champion, mode, source, seed, scene, evaluation=False)
        counters["batches"] += 1
        counters["fields"] += FIELDS
        counters["optimized"] += result[1]
        for key, value in (("byMode", str(mode)), ("byPartner", source)):
            counts = counters[key]
            counts[value] = counts.get(value, 0)+FIELDS
        if source == "champion":
            counters["lastChampion"] = champion["update"]
        return result

    def tick(self, sim, student, champion, search, frames, stopped):
        trained = search["trained"]
        if trained < self.state["next"] and trained % 12 != 0:
            return
        if stopped():
            return
        # Reuse the existing GPU handover pool. Don't add processes or
        # allocate a second set of full-game fields during a champion check.
        if torch.cuda.mem_get_info(student.bias.device)[0] < 2*2**30:
            self.state["issue"] = "memory"
            self.state["next"] = max(self.state["next"], trained+12)
            return
        if trained >= self.state["next"]:
            self.assess(sim, student, champion, trained, search["offset"]+trained, stopped)
            return
        began = monotonic()
        samples, optimized, steps = self.practice(sim, student, champion, trained, frames)
        stats = search["simStats"]
        stats["decisions"] += samples
        stats["optimized"] += optimized
        stats["steps"] += steps
        row = search["designs"][0]
        row["simSteps"] += samples
        row["seconds"] += monotonic()-began
