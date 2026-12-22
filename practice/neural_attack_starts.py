"""Uncued attack opportunities for short, full-team gameplay."""
from math import dist

import RocketSim as rs

import neural_buildup
from arena import Frame
from neural_data import _car
from neural_intercept import intercepts
from neural_trials import _shot_arena
from scenes import valid_scene


MAX_DRAWS = 12


def would_score(frame, seconds, team=None):
    """Follow the untouched ball to either goal, or only the specified team's score."""
    arena = _shot_arena()
    arena.reset_kickoff(0)
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0, 0, 0)))))
    before = arena.blue_score, arena.orange_score
    arena.step(round(120 * seconds))
    after = arena.blue_score, arena.orange_score
    return after != before if team is None else after[team] > before[team]


def _attacker(scene, size, preferred):
    """Look for a winnable first touch with space to advance against a defender."""
    if not valid_scene(scene, size):
        return None
    x, y, z = scene["ball"]
    if abs(y) > 3600 or abs(x) > 3900 or z > 1150:
        return None

    # Decode just this snapshot, leaving the training field untouched.
    cars = tuple(_car(i, row) for i, row in enumerate(scene["cars"]))
    frame = Frame(0., cars[0], cars[1:], tuple(scene["ball"]), tuple(scene["ballVelocity"]),
                  spin=tuple(scene["ballSpin"]))
    race = intercepts(frame).values()
    first = min(hit.time for hit in race)
    if first < .12:  # Leave the players time to make a decision before contact.
        return None
    for team in (preferred, 1 - preferred):
        hit = min((h for h in race if h.car.team == team), key=lambda h: h.time)
        # Within one forecast step either side can win the challenge.
        if hit.time > min(1.25, first + .08):
            continue
        x, y, z = hit.point
        d = hit.car.direction
        if (not -1600 <= d*y <= 3850 or abs(x) > 3950 or z > 550
                or d*(y - hit.car.pos[1]) < -50 or d*hit.velocity[1] < -900):
            continue
        # A nearby challenger or a deeper keeper can still affect the play.
        if any(dist(c.pos, hit.point) < 2250 or (d*(c.pos[1] - y) >= 0 and abs(c.pos[0]) <= 1650)
               for c in cars[1-team::2]):
            # Include slow rollers throughout the longest short situation.
            return None if would_score(frame, 16) else team
    return None


def start(field, scenes, pro_cases, levels):
    """Change only the physical start and the side learning from it."""
    rng, size = field.rng, field.size
    if (scenes or pro_cases) and rng.random() < 2/3:
        buckets = tuple(pro_cases.values()) if pro_cases else ()
        seen = set()
        for _ in range(MAX_DRAWS):
            if buckets and (not scenes or rng.random() < .40):
                scene = rng.choice(rng.choice(buckets)).scene
            else:
                scene = rng.choice(scenes)
            if id(scene) in seen:
                continue
            seen.add(id(scene))
            team = _attacker(scene, size, field.team)
            if team is not None:
                field.sim.reset_scene(scene)
                field.slot = field.team = team
                return "replay"

    # Retain variety even with a plentiful replay bank. The buildup helpers
    # randomize the collector. Leave the whole side in simulator slot order.
    level = levels.get(f"build_{size}", 0.)
    level = rng.random() if rng.random() < .12 else max(0., min(1., level + rng.uniform(-.1, .1)))
    setup = neural_buildup.reset_team if size > 1 and rng.random() < 2/3 else neural_buildup.reset
    setup(field.sim, size, field.team, rng, level)
    return "generated"
