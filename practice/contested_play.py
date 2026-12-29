"""Uncued RocketSim transfer trials for the autonomous, Academy-backed driver.

Only the scenario initializer and the post-play judge see the course name.
Each opponent car receives a live Nexto command at the normal match rate.
"""
from contextlib import closing
from math import dist
from random import Random

from contested_starts import AREAS, reset
from match_exchange import Exercise
from match_free_play import _rollout
from match_freedom import Direct
from match_guard import incoming
from match_openings import advantage
from match_opponents import NAMES
from match_outcomes import controlled, on_target
from match_rollout import MOTOR_HZ


def _pressing(frame):
    """A player closing on the ball, or already in blocking range."""
    car = frame.me
    if car.demolished:
        return False
    gap = dist(car.pos, frame.ball)
    along = sum((b-p)*v for b, p, v in zip(frame.ball, car.pos, car.vel))
    return frame.touched or gap < 400 or (gap < 1400 and along > 200*gap)


def play(home, foundation, driver, area, size, side, tier, seed, training, *, placement=False):
    """One opening, never the free kickoff after scoring. Exams generate no paths."""
    if (area not in AREAS or type(training) is not bool or type(placement) is not bool
            or placement and training
            or any(type(v) is not int for v in (size, side, tier, seed)) or seed < 0
            or size not in (1, 2, 3) or (size == 1 and area == "passing") or side not in (0, 1)
            or not 1 <= tier <= len(NAMES) or (not training and not placement and tier != len(NAMES))
            or not isinstance(driver, Direct) or driver.moves is None or foundation is None):
        raise ValueError("Expected a valid contested Academy play with a complete direct driver")
    trial = Trial(area, side, tier, seed)
    trial.placement = placement
    exercise = Exercise(trial, "contested", "Nexto")
    seconds = 6
    with closing(_rollout(home, foundation, driver, size, side, exercise, seed, seconds, training,
                          False, 0, exam_interval=0 if training else seconds*MOTOR_HZ,
                          contest=trial)) as stream:
        game = next(stream)
    game.update(area=area, side=side, tier=tier, training=training, placement=placement,
                rival=trial.rival)
    game.setdefault("kickoffs", {})
    game.setdefault("events", [])
    game.setdefault("commands", [])
    trial.grade(game)
    return game


class Trial:
    def __init__(self, area, side, tier, seed):
        self.area, self.side, self.tier = area, side, tier
        self.rival = NAMES[tier-1]
        # Never expose an artificial six-second deadline in the observation.
        self.remaining = Random(seed ^ (1 << 126)).randint(15, 300)
        self.pressure = self.jump = self.pickup = self.hit = self.impact = None
        self.pass_tick = self.save = self.shot = self.air = self.close = None
        self.carry = self.carry_start = self.progress = self.pad_play = None
        self.confirmed = {}
        self.lost = self.pressured_carry = self.scored_shot = False
        self.first_rival = self.first_team_touch = None
        self.air_release = self.air_advance = None
        self.secured = False

    def restore(self, sim):
        reset(sim, self.area, self.side, self.tier)

    def observe(self, tick, before, after, verified, pickups, command):
        """Inspect fresh physics once per action. Store causal anchors, never future inputs."""
        us, them = self.side, 1-self.side
        f, a = before[us], after[us]
        rivals = after[them::2]
        self.last = after
        if tick == 0:
            self.threat = bool(incoming(f))
        if self.area == "kickoff":
            return
        ours = a.touched and not a.me.demolished
        other = any(c.touched for c in rivals)
        mate = any(c.touched for c in after[us+2::2])
        if command.jump and f.me.grounded:
            self.jump = tick
        if pickups and self.pickup is None and f.me.boost < 30 and a.me.boost > f.me.boost:
            self.pickup = tick
        pressure = any(map(_pressing, rivals))
        if pressure:
            self.pressure = tick
        if other and self.first_rival is None:
            self.first_rival = tick
        if (ours or mate) and self.first_team_touch is None:
            self.first_team_touch = tick
        if other and self.hit is not None:
            self.lost = True
        if other or mate or ours:
            self.impact = None
        if ours:
            if self.hit is None:
                self.hit = tick
            if not other and not mate and dist(a.velocity, f.velocity) >= 180:
                self.impact = tick
            if (self.close is None and self.pressure is not None and tick-self.pressure <= 4
                    and _pressing(f) and tick <= 3*MOTOR_HZ):
                self.close = tick
            if (self.air is None and self.impact == tick and self.jump is not None
                    and self.first_rival is None and self.first_team_touch == tick
                    and not f.me.grounded and not a.me.grounded and a.me.pos[2] >= 225
                    and f.ball[2] >= 350 and tick <= 3*MOTOR_HZ):
                self.air = tick
                self.air_release = a.ball[1]
        if self.air is not None and tick-self.air == 9 and self.impact == self.air:
            # A beat to open space can be useful without a shot. Confirm
            # actual forward travel and an advantage on the next play.
            self.air_advance = (a.me.direction*(a.ball[1]-self.air_release) >= 500
                                and advantage(after, us) >= .25)
        if self.area == "dribble" and self.hit is not None:
            # Require a moving carry in one uninterrupted spell. A single
            # bounce, proximity with no touch or an earlier loose ball fails.
            if controlled(a) and not other and not mate and not self.lost:
                if self.carry_start is None:
                    self.carry_start = tick, a.ball[1]
                begin, y = self.carry_start
                self.pressured_carry |= pressure
                if tick-begin >= 6 and a.me.direction*(a.ball[1]-y) >= 250:
                    self.carry = begin
                    if self.pressured_carry:
                        if self.progress is None:
                            self.progress = tick
                        if tick-self.progress >= 6:
                            self.secured = True
            else:
                self.carry_start = None
                self.pressured_carry = False
                if not self.secured:
                    self.progress = None
        if verified.giveaway is not None:
            self.lost = True
        # The match verifier already delays shot, save, pressure, possession
        # and pass events. Link to the actual impact, not confirmation time.
        for name, event in (("shot", verified.shot), ("save", verified.save),
                            ("pressure", verified.pressure), ("pass", verified.passed),
                            ("control", verified.control)):
            if not event or event[0] != 0:
                continue
            touch = event[1]
            self.confirmed[touch] = name
            if name == "shot":
                self.shot = touch
            if name == "save" and touch == self.first_team_touch:
                self.save = touch
            if name == "pass" and event[2] != 0:
                self.pass_tick = touch
            if self.pickup is not None and self.pickup < touch <= self.pickup + 3*MOTOR_HZ:
                self.pad_play = touch
        if a.scores[us] and self.impact is not None and self.impact == self.shot:
            self.scored_shot = True

    def grade(self, game):
        counts, opening = game["counts"], game["kickoffs"]
        us, them = self.side, 1-self.side
        end = self.last[us]
        safe = not counts["goalsAgainst"] and (
            counts["goalsFor"] or not (incoming(end) or on_target(end, them)))
        checks = {}
        anchor = None
        if self.area == "kickoff":
            # The existing Opening verifier pays the actual taker at
            # contact according to the settled outcome. No second bonus.
            checks["Contest the opening within 150 ms"] = (
                opening.get("games") == 1 and not opening.get("unanswered") and not opening.get("stalled"))
            checks["Gain an advantage 1.2 s after contact or score earlier"] = opening.get("wins") == 1
        elif self.area == "defense":
            checks["Face a shot headed into our net"] = self.threat
            checks["Stop it with a confirmed save"] = self.save is not None
            anchor = self.save
        elif self.area == "challenge":
            checks["Meet a live challenge in the first 3 s"] = self.close is not None
            checks["Keep control or create a useful play within 0.8 s"] = (
                self.close is not None and any(self.close <= t <= self.close+12 and kind != "save"
                                               for t, kind in self.confirmed.items()))
            anchor = self.close
        elif self.area == "boost":
            checks["Collect a pad while low on boost"] = self.pickup is not None
            checks["Use the route for control, pressure, a shot, pass or save within 3 s"] = self.pad_play is not None
            anchor = self.pickup
        elif self.area == "dribble":
            checks["Control the ball for 0.4 s and advance 250 units"] = self.carry is not None
            checks["Maintain control under pressure for another 0.4 s"] = self.secured
            checks["Keep possession or finish the attack"] = (
                self.scored_shot or not self.lost and (
                    controlled(end) or self.pass_tick is not None or self.shot is not None))
            anchor = self.carry
        elif self.area == "shooting":
            checks["Create a verified shot on target"] = self.shot is not None
            checks["Score from that shot without another touch"] = self.scored_shot
            anchor = self.shot
        elif self.area == "aerial":
            checks["Jump and hit first above 350 units in 3 s"] = self.air is not None
            checks["Create a verified play or advance 500 units to an advantage"] = (
                self.air in self.confirmed or self.air_advance)
            anchor = self.air
        elif self.area == "passing":
            checks["Deliver a directed pass to a teammate"] = self.pass_tick is not None
            checks["Keep the advantage after the reception"] = (
                self.pass_tick is not None and advantage(self.last, us) >= .25)
            anchor = self.pass_tick
        checks["Avoid conceding or leaving an immediate shot on our net"] = safe
        game["checks"] = {key: bool(value) for key, value in checks.items()}
        game["passed"] = all(game["checks"].values())
        if game["training"] and game["passed"] and anchor is not None:
            # A bounded reward goes to the decision that made the play
            # possible. The main scorer already handles goals and turnovers.
            path = game["paths"][0]
            record, reward, done = path[anchor]
            path[anchor] = record, reward + .40, done
            counts["reward"] += .40 / len(game["paths"])
