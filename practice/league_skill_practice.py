"""Training-only skill comparisons on responsive, matched GPU fields."""
from collections import Counter

import torch

from gpu_match import HZ
from league_branches import COPIES
from league_design_sim import EXPLORE_TICKS, Step
from league_large_lessons import reinforce
from league_contact import TOUCH_SCALE
from league_rewards import KEYS
from league_skill_schedule import DEFENSE, SKILLS


TICKS = 4*HZ


def _first(mask):
    """Index the first event. Use the length as the missing sentinel."""
    tick = torch.arange(len(mask), device=mask.device)[:, None]
    return torch.where(mask, tick, len(mask)).amin(0)


def _ball(x):
    return torch.stack((4100.*x[..., 0]+8200.*x[..., 15],
                        5200.*x[..., 1]+10400.*x[..., 16],
                        2050.*(x[..., 2]+x[..., 17])), -1)


def _defense(x, tick, ball, mine, other, valid, danger, scores, me, rival_shot):
    # A save is paid five intervals after the responsible contact, only
    # after six safe observations. Keep the original hit even if a rebound
    # cancels the payment. Read goal-side distance before that hit.
    confirmed = me[..., KEYS.index("save")] > 0.
    blocked = mine & danger[:-1] & ~danger[1:] & (scores == 0)
    blocked[:-5] |= mine[:-5] & confirmed[5:]
    at = _first(blocked)
    hit = tick == at
    after = tick >= at
    conceded = (scores < 0).any(0)
    # The original shooter can receive delayed shot credit when the save
    # is confirmed. Only a new touch can turn that into another attempt.
    second_chance = rival_shot & ((after & other).cumsum(0) > 0)
    renewed = (after & valid & (danger[1:] | second_chance) & (scores == 0)).any(0)
    rebound = (at < len(x)) & (renewed | conceded)
    proved = (hit[:-5] & confirmed[5:]).any(0) & ~rebound

    # A defender who cuts off a diagonal shot well in front of the goal
    # has real time in reserve, even without standing on a fixed lane.
    margin = (ball[:-1, :, 1]+5213.)/(-6000.*x[..., 19]).clamp_min(1.)-1./HZ
    early = (hit & (margin >= .30) & (x[..., 19] < 0.)).any(0)
    origin = (ball[:-1]*hit[..., None]).sum(0)
    flight = after & valid & (tick < at+HZ) & (scores == 0)
    flight &= (after & other).cumsum(0) == 0
    upfield = ball[1:, :, 1]-origin[:, 1] >= 480.
    wide = (ball[1:, :, 0].abs() > 1250.) & (ball[1:, :, 0].abs()-origin[:, 0].abs() > 400.)
    secure = me[..., KEYS.index("possession")] > 0
    exit_ok = (flight & (upfield | wide | secure)).any(0)
    controlled = proved & early & exit_ok
    emergency = proved & ~controlled
    miss = ~proved & ~rebound
    return (controlled, emergency, rebound, miss), at


def _movement(rows, x, final, tick, contact, valid):
    """Require actual fuel expenditure or a sliding turn before contact."""
    prior = tick < contact
    a, b, refined = (torch.stack([getattr(r, k) for r in rows]) for k in ("a", "b", "refined"))
    def pressed(key):
        return ((a[..., key] > .5) | (refined & (b[..., key] > .5))) & prior & valid

    fuel = torch.cat((x[..., 10], final[None, :, 10]))
    burn = pressed(6) & (fuel[:-1]-fuel[1:] > .005)
    velocity = x[..., 3:5]*2300.
    speed = velocity.norm(dim=-1)
    # Measure acceleration into the approach, not the speed after a hit.
    first = _first(burn)
    start = (speed*(tick == first)).sum(0)
    faster = (tick > first) & (speed >= start+100.) & (tick <= contact) & valid
    # Acceleration must accompany the burn. A much later flip cannot
    # validate early wasted fuel.
    burning = (tick >= first) & (tick <= first+6)
    spent = (burn & burning).cumsum(0)-burn.long()
    boosted = (faster & burning & (spent >= 2)).any(0)

    heading = x[..., 6:8]
    sideways = (velocity[..., 0]*heading[..., 1]-velocity[..., 1]*heading[..., 0]).abs()
    sliding = pressed(7) & (x[..., 11] > .5) & (speed >= 400.) & (sideways > 150.)
    # A tap while already aligned or a drift with no useful change of
    # direction earns nothing. Check the actual heading after the slide.
    first = _first(sliding)
    start = (heading*(tick == first)[..., None]).sum(0)
    bearing = x[..., 15:17]*x.new_tensor((8200., 10400.))
    aligned = (heading*bearing).sum(-1) > .65*bearing.norm(dim=-1)
    turned = ((heading*start).sum(-1) < .80) & aligned
    rolling = ((tick >= first) & (x[..., 11] < .5)).cumsum(0) == 0
    powerslide = ((tick > first) & (tick <= first+HZ) & (tick <= contact)
                  & valid & rolling & turned).any(0)
    return boosted, powerslide


@torch.no_grad()
def measure(info, rows, scores, credits, trajectory):
    """Score observed outcomes for scheduling and only adjust the focal policy."""
    if getattr(info, "held_out", None) is not False or len(rows) != TICKS:
        raise ValueError("Expected a complete training skill batch")
    end = trajectory["end"]
    actors = torch.tensor(info.actors, device=end.device).repeat_interleave(COPIES)
    field = torch.arange(len(actors), device=end.device)
    tick = torch.arange(TICKS, device=end.device)[:, None]
    side = actors//info.mode
    ids = field*(2*info.mode)+actors
    focal = [Step(*(v.index_select(0, ids) for v in row)) for row in rows]
    active, terminal = (torch.stack([getattr(r, k) for r in focal]) for k in ("active", "terminal"))
    scores = torch.stack(scores)*(1-2*side)
    goal = scores.ne(0)
    live = goal.cumsum(0) == goal.long()
    scores = scores*live
    ended = terminal | ~active
    valid = live & active & (ended.cumsum(0) == ended.long())
    # Later goals can veto an apparent save, but later touches after a
    # demolition, kickoff or respawn must never teach the original attempt.
    intact = (~live | (active & (~terminal | goal))).all(0)
    focal = [r._replace(active=valid[i]) for i, r in enumerate(focal)]
    x = torch.stack([r.x[:, :28] for r in focal])
    final = end[ids, :28]
    path = torch.cat((x, final[None]))
    danger = path[..., 27] > .5
    ball = _ball(path)
    contacts = trajectory["touches"] & live[..., None]
    mine = contacts[:, field, actors] & (contacts.sum(-1) == 1) & valid
    other = contacts.any(-1) & ~mine
    events = torch.stack(credits).masked_fill(~live[..., None, None], 0.)
    me = events[:, field, actors].masked_fill(~valid[..., None], 0.)
    shot = events[..., KEYS.index("shot")].view(TICKS, len(ids), 2, info.mode)
    rival_shot = (shot[:, field, 1-side] > 0).any(-1)
    defense, block = _defense(x, tick, ball, mine, other, valid, danger, scores, me, rival_shot)
    controlled, emergency, rebound, _ = defense
    controlled &= intact
    emergency &= intact
    defense = controlled, emergency, rebound, ~(controlled | emergency | rebound)

    contact = _first(mine)
    first = tick == contact
    masks = {k: torch.tensor([name == k for name in info.kinds], device=end.device).repeat_interleave(COPIES)
             for k in SKILLS}
    # A fuel-limited race is lost if another car gets there first.
    # Recoveries can turn a rival's loose touch into possession.
    clean = ((contact < _first(other)) | masks["recovery"] | masks["powerslide"]) & intact
    result = scores.sum(0)
    # A positive shot tick can be reversed on a later decision. Do not
    # certify that attempt or amplify its approach in the skill bonus.
    spoiled = (me[..., KEYS.index("shot")] < 0).any(0)
    safe = ~spoiled & ((result > 0) | ((result == 0) & ~danger[-1]))
    # Delay judgment through the exit. Do not count the next player's
    # touch, a dead graze, or the post-goal reset as forward travel.
    origin = (ball[:-1]*first[..., None]).sum(0)
    initial_play = (tick >= contact) & (tick < contact+HZ) & valid
    initial_play &= ((other & (tick >= contact)) | (mine & (tick > contact))).cumsum(0) == 0
    flight = initial_play & (scores == 0)
    progress = ball[1:, :, 1]-origin[:, 1] >= 220.
    secure = me[..., KEYS.index("possession")] > 0
    improved = (first & (me[..., KEYS.index("touch")] > .005*TOUCH_SCALE)).any(0)
    attack = sum(me[..., KEYS.index(k)] for k in ("shot", "forcedSave", "chance", "pass", "assist"))
    created = (attack > .005).any(0) & mine.any(0)
    overturned = ((tick >= contact) & (tick < contact+HZ) &
                  ((me[..., KEYS.index("possession")] < 0) | rival_shot)).any(0)
    initial_chance = (initial_play & (attack > .005)).any(0)
    productive = clean & safe & ~overturned & (initial_chance | (flight & (secure | (progress & improved))).any(0))
    high = (x[..., 11] < .5) & (x[..., 2]*2050. >= 135.) & (ball[:-1, :, 2] >= 180.)
    aerial = productive & (first & high).any(0)
    boost, slide = _movement(focal, x, final, tick, contact, valid)
    hits = dict(defense=controlled, recovery=productive, boost=productive & boost,
                powerslide=productive & slide, aerial=aerial, attack=created & safe & intact)

    # Better timing earns a small preference only on productive plays.
    # Winning the race by another method remains a valid alternative.
    outcome = sum((masks[k] & hits[k]).long() for k in SKILLS).bool()
    race = masks["boost"] | masks["powerslide"] | masks["recovery"]
    success = torch.where(race, productive, outcome)
    quality = success.float()+.3*(masks["defense"] & emergency)
    quality += .3*(race & productive)*(1.-contact/TICKS)
    # Compare like for like. A goal or concession outranks technique, and
    # ordinary PPO still sees all the actual rewards, including failed runs.
    grade = (quality+2.*result).view(-1, COPIES)
    gain = grade-(grade.sum(1, keepdim=True)-grade)/(COPIES-1)
    bonus = .06*gain.flatten().clamp(0., 1.)*outcome
    event = torch.where(masks["defense"], block, contact)
    adjustment = bonus*valid*(tick <= event)*(tick < EXPLORE_TICKS)
    counts = torch.stack([*((outcome & masks[k]).sum() for k in SKILLS),
                          *((masks["defense"] & v).sum() for v in defense)]).tolist()
    trials = Counter(info.kinds)
    results = {k: (trials[k]*COPIES, counts[i]) for i, k in enumerate(SKILLS)}
    exits = dict(zip(DEFENSE, counts[len(SKILLS):], strict=True))
    return results, exits, focal, ids, adjustment.flatten()


def practice(sim, student, schedule, mode, seed, sources):
    from league_skill_starts import build
    device = student.bias.device
    with torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
        torch.cuda.manual_seed(seed)
        initial, info = build(mode, seed, device, schedule.kinds(seed))
        capture = dict(scores=[], credits=[], trajectory={})
        rows, ends = sim.play({"large": student}, mode, initial, seed, TICKS,
                              sources=sources(info, device), **capture)
        results, exits, focal, ids, adjustment = measure(info, rows, **capture)
        del rows, capture
        stats = reinforce(student, focal, ends["large"][1][ids], adjustment=adjustment)
        schedule.record(results, exits, stats[2])
        return stats
