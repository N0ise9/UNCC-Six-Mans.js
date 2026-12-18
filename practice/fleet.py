"""Coordinate independent RLBot clients in one process."""
import sys
from contextlib import contextmanager
from dataclasses import replace
from threading import Lock
from time import monotonic, sleep

from driver import LiveLearning
from policy import HOME


@contextmanager
def driving_lock(home=HOME, timeout=10):
    """The previous game's clients must finish saving before we load their model."""
    if sys.platform != "win32":
        yield
        return
    import msvcrt

    home.mkdir(parents=True, exist_ok=True)
    with (home / "driving.lock").open("a+b") as lock:
        lock.seek(0)
        deadline = monotonic() + timeout
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if monotonic() >= deadline:
                    raise RuntimeError("Previous Norm drivers still own the match checkpoint.") from error
                sleep(0.1)
        yield


class Fleet:
    """The bots hold this lock for each packet, initialization and retirement."""

    def __init__(self, live=None):
        self.lock = Lock()
        self.live = live or LiveLearning(observations_only=True)
        self.seats = {}
        self.playing = set()
        self.goals = set()
        self.last_read = {}
        self.time = 0

    def confirm(self, driver, players, index, now, scores):
        # Every client must have verified its own player ID, team and bot flag
        # on a playable packet before it counts. An entry in a config is not enough.
        if now < self.time - 1 and now < 15 and scores == (0, 0):
            self.seats.clear()
            self.playing.clear()
            self.goals.clear()
            self.last_read.clear()
            self.live.refresh_at = 0
        self.time = now
        for owner, (slot, identity, team, seen) in list(self.seats.items()):
            if (now - seen > 1.5 or slot >= len(players) or not players[slot].is_bot
                    or players[slot].player_id != identity or players[slot].team != team):
                self.remove(owner)
            elif owner is not driver and slot == index:
                return False
        player = players[index]
        self.seats[driver] = (index, player.player_id, player.team, now)
        self.playing.add(driver)
        return True

    def remove(self, driver):
        self.seats.pop(driver, None)
        self.playing.discard(driver)

    def copies(self):
        blue = sum(team == 0 for _, _, team, _ in self.seats.values())
        return blue, len(self.seats) - blue

    def unique_reads(self, start, end):
        # Each client observes all other cars. Sample each car's movement only
        # once per decision interval, allowing for slightly staggered packets.
        others = tuple(car for car in start.others if end.time - self.last_read.get(car.id, -1) >= 0.3)
        for car in others:
            self.last_read[car.id] = end.time
        return replace(start, others=others)

    def goal(self, scores):
        if scores not in self.goals:
            self.goals.add(scores)
            self.live.model.counts["self_play_goals"] += 1

    def finished(self, driver):
        # Wait for the other clients to acknowledge the goal before saving.
        self.playing.discard(driver)
        self.live.dirty = True
        if not self.playing:
            self.live.save()
