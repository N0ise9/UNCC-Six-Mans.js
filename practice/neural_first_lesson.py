"""A clean-slate, offline first lesson. No writes to live Norm data."""
import argparse
import json
import os
from collections import Counter
from copy import deepcopy
from math import atan2, copysign, dist, pi
from pathlib import Path
from random import Random
from tempfile import gettempdir

import numpy as np
import psutil
import RocketSim as rs
import torch

from arena import Controls
from controller import _ground
from neural_coordination import owns_ball
from neural_features import History, commands, labels
from neural_intercept import intercepts
from neural_live import load_approved
from neural_model import Agent, NeuralTeam, imitation_loss, load_tensors, save_tensors
from neural_play import ScriptedTeam, threat
from neural_trials import _car
from policy import HOME
from simulation import Simulation

KINDS = ("rolling", "low_bounce", "opposed")


def reset(sim, seed, side, kind, pressure=1.):
    rng = Random(seed)
    u = rng.uniform
    d = 1 - 2 * side
    x, y = u(-1100, 1100), u(-2050, 1000)
    vx, vy = u(-700, 700), u(500, 975)
    z, vz = (93.15, 0) if kind == "rolling" else (u(170, 365), u(-250, 120))
    cx = x + u(-525, 525)
    sim.fresh_cars()
    sim._begin(False)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y*d, z), vel=rs.Vec(vx, vy*d, vz)))
    # Reflect y only. Both colors see identical physical setups.
    cy = y*d - u(650, 1250)*d
    aim = atan2(y*d + d * .85 * vy - cy, x + .85 * vx - cx)
    sim._cars[side].set_state(_car(cx, cy, 17, aim + d*u(-.48, .48), u(770, 1260), u(12, 72)))
    if kind == "opposed":
        # Start with a defender closing from farther away, then shorten
        # the time available. At 1.0 this is the untouched full-pressure test.
        extra = 1. - pressure
        rx = x + copysign(u(1400, 2350) + extra*760, vx or 1)
        ry = (y + u(500, 1200) + extra*950)*d
        enemy = _car(rx, ry, 17, atan2(y*d-ry, x-rx), u(350, 850), u(12, 50))
    else:
        enemy = _car(-2700, 4250*d, 17, -d*pi/2, 0, 0)
    sim._cars[1-side].set_state(enemy)
    sim._observe()


class Contact:
    """Require a sole touch and sustained control, never proximity alone."""
    def __init__(self):
        self.hit = None
        self.held = self.confirmed = 0
        self.result = "miss"

    def step(self, frame, tick, ours, theirs, goal):
        if goal:
            self.result = "goal" if goal > 0 and self.hit is not None and not theirs else "lost"
            return True
        if theirs:
            self.result = "lost"
            return True
        if self.hit is None and ours:
            self.hit = (tick, frame.ball[1])
        if self.hit is None:
            return False
        self.result = "touch_only"
        age, origin = tick - self.hit[0], self.hit[1]
        self.held = self.held + 1 if owns_ball(frame) else 0
        if age >= 4 and self.held >= 3 and (frame.ball[1]-origin)*frame.me.direction > 140:
            self.confirmed += 1
        if threat(frame, -frame.me.direction) > .08:
            self.result = "lost"
            return True
        if age >= 12 and self.confirmed >= 3 and self.held >= 3:
            self.result = "control"
            return True
        return age >= 18


def coach(frame, lead, cap, escape_bias=0.):
    me = frame.me
    race = intercepts(frame)[me.id]
    close = dist(me.pos, frame.ball)
    if close < 320 or owns_ball(frame):
        gap = max(85., min(155., close * .45))
        speed = min(1460., max(750., frame.velocity[1]*me.direction + 230))
        x = frame.ball[0] + .11*frame.velocity[0]
        # Optional near-contact choice: approach slightly behind the
        # defender-side edge so the controlled exit has room on the far side.
        # Selection is verified by actual possession, never this target alone.
        if escape_bias and not owns_ball(frame):
            rivals = [r for r in frame.others if r.team != me.team and not r.demolished]
            if rivals:
                closest = min(rivals, key=lambda r: dist(r.pos, frame.ball))
                if dist(closest.pos, frame.ball) < 1250:
                    x += copysign(escape_bias, closest.pos[0]-frame.ball[0])
                    speed = min(speed, 1260.)
        return _ground(me, (x, frame.ball[1]+gap*me.direction, 17), "control", speed)
    t = min(.7, max(.12, race.time))*lead
    target = (frame.ball[0] + t*frame.velocity[0], frame.ball[1]+t*frame.velocity[1] - 48*me.direction, 17)
    if race.time < 1.15 and race.point[2] < 210:
        target = (target[0]*.45 + .55*race.point[0], target[1]*.45 + .55*race.point[1], 17)
    return _ground(me, target, "drive", cap)


def trial(sim, seed, side, kind, *, agent=None, variant=None, collect=False, switch=0, pressure=1., handoff=None):
    reset(sim, seed, side, kind, pressure)
    policy = NeuralTeam(agent) if agent is not None else None
    opponent = ScriptedTeam("aggressive", weights={k:{} for k in ("live","prior","timing","replays")}) if kind == "opposed" else None
    tracker, history = Contact(), History()
    previous = last = action = None
    records = []
    taking_over = handoff is None
    for tick in range(62):
        frame, rival = (sim.neural_frame(i, 180.-tick/15) for i in (side, 1-side))
        if handoff is not None and (dist(frame.me.pos,frame.ball) <= handoff or tracker.hit is not None):
            taking_over = True
        coaching = variant is not None and taking_over and tick >= switch
        if policy and not coaching:
            chosen = policy([frame], tick == 0)[0]
        elif variant:
            raw = coach(frame, *variant)
            encoded = labels({key: getattr(raw,key) for key in
                              ("throttle","steer","pitch","yaw","roll","jump","boost","handbrake")})
            chosen = commands(encoded)
        else:
            chosen = Controls()
        if collect:
            current = history.observe(frame, action)
            if history.fresh:
                previous = last = current
            if coaching:
                records.append((np.concatenate((current, previous)), encoded))
            previous, last, action = last, current, chosen
        adversary = opponent([rival],tick==0)[0] if opponent else Controls()
        ends = sim.step_neural(*((chosen, adversary) if side == 0 else (adversary, chosen)))
        f, other = sim.frame(side), sim.frame(1-side)
        goal = f.scores[side]-f.scores[1-side] if ends else 0
        if tracker.step(f,tick,f.touched,other.touched,goal):
            break
    return tracker.result, records


def metrics(sim, agent, start, count):
    report = {}
    for j, kind in enumerate(KINDS):
        outcomes = Counter(trial(sim, start+j*10000+i//2, i%2, kind, agent=agent)[0] for i in range(count))
        report[kind] = {"starts":count, **outcomes}
    return report


def pulse(root, data):
    pending = root / "result.partial"
    pending.write_text(json.dumps(data, indent=2),encoding="utf-8")
    pending.replace(root/"result.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--starts",type=int,default=420)
    cli.add_argument("--rounds",type=int,default=6)
    cli.add_argument("--pressure-from",type=Path,help="Continue a previous lesson on live simulated opposition.")
    cli.add_argument("--keep-under-pressure",action="store_true",
                     help="Verify and balance corrections specifically after the student reaches the contest.")
    cli.add_argument("--eval",type=int,default=48)
    args = cli.parse_args()
    root = args.output.resolve()
    if root.exists() or not root.is_relative_to(Path(gettempdir()).resolve()) or root.is_relative_to(HOME.resolve()):
        cli.error("Use a new temporary path, not the live training directory.")
    if not (4 <= args.starts <= 3000 and 1 <= args.rounds <= 16 and 4 <= args.eval <= 256):
        cli.error("Use bounded sample counts.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.manual_seed(162041)
    rng = Random(6022026)
    root.mkdir(parents=True)
    sim = Simulation(11,1,reference=True)
    fresh, current = Agent().eval(), Agent().eval()
    reference_id, weights = load_approved(args.reference)
    untrained = deepcopy(fresh)
    retention_run = args.keep_under_pressure
    if retention_run and not args.pressure_from:
        cli.error("Retention practice requires the previous pressure checkpoint.")
    pressure_run = args.pressure_from is not None
    if pressure_run:
        fresh.load_state_dict(load_tensors(args.pressure_from)["agent"])
    incoming = deepcopy(fresh)
    current.load_state_dict({k: torch.from_numpy(weights[k]) for k in current.state_dict()})
    report = {"lesson":"intercept and retain", "reference":reference_id, "complete":False, "rounds":[]}
    validate_seed, test_seed = ((12040100,12540100) if retention_run else
                                (10300100,10600100) if pressure_run else (8822400,9322400))
    report["baseline"] = {key:metrics(sim, model, validate_seed, args.eval)
                          for key,model in (("incoming",incoming),("current",current),("idle",None))}
    report["pressureRun"] = pressure_run
    report["retentionRun"] = retention_run
    pulse(root,report)
    rows, pressure_rows, seen, passed, grades = [], [], Counter(), Counter(), Counter()
    pressure_seeds, hardest_seeds = set(), set()
    variants = ((.85,1450.),(1.15,1680.),(.6,1320.))
    hard_variants = variants + ((1.25,1900.),(.92,2150.),(1.40,2250.))
    control_variants = ((.92,1900.,42.),(.85,1450.,65.),(1.1,1700.,28.),
                        (.8,1320.,86.),(.85,1450.),(1.25,1900.))
    for i in range(args.starts):
        if retention_run:
            k = KINDS[(0, 1, 2, 2, 2, 2)[(i//2)%6]]
            pressure = (.54,.80,1.,1.)[(i//12)%4] if k == "opposed" else 1.
            seed, side = 124100000+i//2, i%2
        elif pressure_run:
            k = KINDS[(0, 1, 2, 2)[(i//2)%4]]
            pressure = (.18,.40,.65,1.)[(i//8)%4] if k == "opposed" else 1.
            seed, side = 80278901+i//2, i%2
        else:
            k = KINDS[i%2]
            seed, side, pressure = 6120040+i//4, (i//2)%2, 1.
        seen[k] += 1
        focus = retention_run and k == "opposed"
        options = control_variants if focus else hard_variants if k == "opposed" else variants
        for j, variant in enumerate(options):
            kwargs = {"agent":incoming,"handoff":(440.,590.,750.)[j%3]} if focus else {}
            result, samples = trial(sim,seed,side,k,variant=variant,collect=True,pressure=pressure,**kwargs)
            if result == "control" and samples:
                passed[k] += 1
                if k == "opposed":
                    grades[str(pressure)] += 1
                    pressure_seeds.add(seed)
                    if pressure == 1.:
                        hardest_seeds.add(seed)
                (pressure_rows if focus else rows).extend(samples)
                break
        if (i+1) % 25 == 0 or i+1 == args.starts:
            report["demonstrations"] = {"attempted":dict(seen),"verified":dict(passed),"pressureVerified":dict(grades),"actions":len(rows),"nearContactCorrections":len(pressure_rows),
                                        "independentPressure":len(pressure_seeds),"independentFullPressure":len(hardest_seeds)}
            pulse(root,report)
    # Large sampling runs should not move the goalposts. Count independent
    # encounters, not mirrored duplicates or repeated frames of one catch.
    enough_pressure = (len(pressure_seeds) >= 24 and len(hardest_seeds) >= 8 if retention_run
                       else passed["opposed"] >= max(2,args.starts//40) and bool(grades["1.0"]))
    if (not all(passed[k] >= max(2,args.starts//28) for k in KINDS[:2])
            or pressure_run and not enough_pressure):
        report["blocked"] = "Too few physically verified catches to train a balanced first lesson."
        pulse(root,report)
        return
    opt = torch.optim.AdamW(fresh.parameters(), lr=1.5e-4 if retention_run else 2.5e-4 if pressure_run else 4e-4)
    for r in range(args.rounds):
        recoveries = Counter()
        if r:
            # The student's own first moves produce the new situations.
            # Teach a correction only if it actually completes the play.
            for i in range(min(100,args.starts)):
                if retention_run:
                    k, side = KINDS[(0,1,2,2,2,2)[(i//2)%6]], i%2
                    pressure = (.60,.82,1.,1.)[(i//12+r)%4] if k == "opposed" else 1.
                    seed = 127000100 + 1000*r + i//2
                elif pressure_run:
                    k, side = KINDS[(0,1,2,2,2,2)[(i//2)%6]], i%2
                    pressure = (.45,.70,1.)[(i//12+r)%3] if k == "opposed" else 1.
                    seed = 89910020 + 1000*r + i//2
                else:
                    k, side, pressure = KINDS[i%2], (i//2)%2, 1.
                    seed = 7122200 + 1000*r + i//4
                focus = retention_run and k == "opposed"
                options = control_variants if focus else hard_variants if k == "opposed" else variants
                for j, variant in enumerate(options):
                    extra = {"handoff":(440.,590.,750.)[j%3]} if focus else {}
                    result, samples = trial(sim,seed,side,k,agent=fresh,variant=variant,pressure=pressure,
                                            collect=True,switch=4+(seed%12),**extra)
                    if result == "control" and samples:
                        recoveries[k] += 1
                        (pressure_rows if focus else rows).extend(samples)
                        break
        available = rows + pressure_rows
        states = torch.from_numpy(np.stack([x for x,_ in available]))
        labels_tensor = torch.as_tensor([y for _,y in available],dtype=torch.long)
        fresh.train()
        for _ in range(180):
            n = 72 if pressure_rows else 0
            i = rng.choices(range(len(rows)),k=256-n) + rng.choices(range(len(rows),len(available)),k=n)
            loss = imitation_loss(fresh.action_logits(states[i]),labels_tensor[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fresh.parameters(),1.)
            opt.step()
        fresh.eval()
        report["rounds"].append({"round":r+1,"verifiedRecoveries":dict(recoveries),"validation":metrics(sim,fresh,validate_seed,args.eval)})
        save_tensors(root/f"lesson-{r+1}.pt",{"agent":fresh.state_dict(),"round":r+1,"reference":reference_id})
        pulse(root,report)
    # Different fixtures from both training and the repeatedly viewed chart.
    report["heldout"] = {key:metrics(sim, model, test_seed, 2*args.eval)
                         for key,model in (("idle",None),("untrained",untrained),("current",current),("incoming",incoming),("new",fresh))}
    limits = {"rolling": .75, "low_bounce": .75, "opposed": .50}
    report["lessonGate"] = {"target":limits,"advanced":all(
        report["heldout"]["new"][kind].get("control",0) >= rate * 2 * args.eval
        for kind, rate in limits.items())}
    report["complete"] = True
    pulse(root,report)


if __name__ == "__main__":
    main()
