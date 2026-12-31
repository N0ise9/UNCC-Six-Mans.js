"""Team decisions in mixed-partner GPU play, one opportunity per skill per field.

Rotation is vacating a beaten challenge. Cover is recovering the last defender's
lane or saving. Spacing requires sustained, playable support. Discipline is
yielding an overlapping approach. Transition is stepping in for a withdrawing
partner. Passing measures conversion of open outlets on non-shot releases.
Receiving measures productive receptions on directed feeds. Neither estimates
intent from team goals. All verdicts are from the focal player's perspective.
"""
import torch

from gpu_match import HZ
from league_contact import TOUCH_SCALE
from league_passing import DELIVERY, Passing
from league_rewards import KEYS


def _first(mask, tick):
    return torch.where(mask, tick, len(mask)).amin(0)


def _held(mask):
    """Three consecutive decisions. Never wrap through the end of a scene."""
    return torch.cat((torch.zeros_like(mask[:2]), mask[2:] & mask[1:-1] & mask[:-2]))


@torch.no_grad()
def measure(mode, actors, rows, scores, credits, trajectory):
    """Return successes/opportunities and bounded pre-event policy preferences."""
    if mode not in (2, 3) or not rows or not actors or any(i < 0 or i >= 2*mode for i in actors):
        raise ValueError("Expected one focal driver per doubles or standard field")
    ticks, n = len(rows), len(actors)
    device = rows[0].x.device
    tick = torch.arange(ticks, device=device)[:, None]
    actor = torch.tensor(actors, device=device)
    side = actor//mode
    field = torch.arange(n, device=device)
    # Keep seat identity as roles change. All members of one team already
    # observe the game oriented toward positive Y, including orange cars.
    slots = side[:, None]*mode+(actor[:, None]+torch.arange(mode, device=device)) % mode
    team = field[:, None]*2*mode+slots
    ids = team[:, 0]
    other = field[:, None]*2*mode+(1-side[:, None])*mode+torch.arange(mode, device=device)
    x = torch.stack([r.x[:, :28] for r in rows])
    post = torch.cat((x[1:], trajectory["end"][None, :, :28]))
    obs, rival = x[:, team], x[:, other]
    active = torch.stack([r.active for r in rows])[:, team].all(-1)
    terminal = torch.stack([r.terminal for r in rows])[:, team].any(-1)
    score = torch.stack(scores)*(1-2*side)
    goal = score != 0
    # A goal ends the handover before the next observation (a reset). A
    # demolition interrupts the partnership, even if that seat later respawns.
    valid = active & ~obs[..., 0, 13].bool() & ((terminal | ~active | goal).long().cumsum(0) == goal.long())
    events = torch.stack(credits)[:, field[:, None], slots]
    touches = trajectory["touches"].bool()
    own = touches[:, field[:, None], slots]
    single = touches.sum(-1) == 1
    hit = single & own[..., 0]
    mate_hit = single & own[..., 1:].any(-1)
    dangerous = obs[..., 0, 27].bool()
    cut = events[..., 0, KEYS.index("rotation")] < 0
    clash = own[..., 0] & own[..., 1:].any(-1)
    pos_scale = x.new_tensor((4100., 5200., 2050.))
    pos = obs[..., :3]*pos_scale
    vel = obs[..., 3:6]*2300.
    delta = obs[..., 15:18]*x.new_tensor((8200., 10400., 2050.))
    distance = delta.norm(dim=-1)
    closing = (vel*delta).sum(-1)/distance.clamp_min(1.)
    eta = 3.*obs[..., 21]
    lead = obs[..., 26] == 0
    support = ~lead[..., 0]
    ball = pos[..., 0, :]+delta[..., 0, :]
    car = pos[..., 0, :]
    depth = delta[..., 0, 1]
    gap = distance[..., 0]
    separated = ((pos[..., 1:, :]-car[..., None, :]).norm(dim=-1) >= 850.).all(-1)
    approaching = (closing > 250.) & (closing > .55*vel.norm(dim=-1))
    committed = lead & ((approaching & (eta <= .8) & (distance < 1450.)) |
                        ((distance < 260.) & obs[..., 14].bool()) | own)
    partner = committed[..., 1:].any(-1)
    trailing = (eta[..., 1:]+.10 < eta[..., :1]) & lead[..., 1:]
    yielding = trailing.any(-1)
    ready = (support & separated & (depth > 250.) & (gap >= 800.)
             & (gap <= 3000.+800.*(obs[..., 0, 26] == 1.)) & (eta[..., 0] < 2.5))

    # Bonuses teach the approach, not a second payment on the event tick.
    # Only real control input with motion qualifies. A single good maneuver
    # cannot stack bonuses for several labels or override a cut or concession.
    a, b, refined = (torch.stack([getattr(r, key) for r in rows])[:, ids]
                     for key in ("a", "b", "refined"))
    def steering(command):
        return (command[..., :5].abs().amax(-1) > .12) | (command[..., 5:] > .5).any(-1)
    moving = vel[..., 0, :].norm(dim=-1) > 150.
    acted = moving & (steering(a) | (refined & steering(b)))
    # Starts can already be moving and well positioned. Look for actual
    # displacement under this controller before accepting a demonstration.
    displacement = (car[1:]-car[:-1]).norm(dim=-1)
    travel = torch.cat((x.new_zeros(1, n), (displacement*acted[:-1]).cumsum(0)))
    credited = ((events[..., 0, KEYS.index("spacing")] != 0) |
                (events[..., 0, KEYS.index("rotation")] != 0))
    bonus = x.new_zeros((ticks, n))
    results = {}

    def window(eligible, duration):
        start = _first(valid & ~goal & eligible, tick)
        return start, valid & (tick >= start) & (tick < start+duration)

    def at(values, when):
        return values[when.clamp_max(ticks-1), field]

    def record(name, window, success, failure, duration, *, decision=None, allowance=.018,
               held=None, teach=None):
        start, inside = window
        begin = start-6 if name == "passing" else start
        progress = travel-at(travel, begin.clamp_min(0))
        active_response = (progress if decision is None else at(progress, decision)) > 20.
        if held is not None:
            active_response |= held
        when = _first(inside & success & active_response, tick)
        fail = (inside & (failure | (score < 0))).any(0)
        won = (when < ticks) & ~fail
        known = won | fail | (inside.sum(0) == duration)
        results[name] = torch.stack((won.sum(), known.sum()))
        end = when if decision is None else decision
        before = (tick >= begin) & (tick >= end-6) & (tick < end)
        use = before & valid & won & acted & ~credited & ~goal & ~cut
        if teach is not None:
            use &= teach
        torch.maximum(bonus, allowance*use, out=bonus)

    # Both cars must be approaching the same projected play, with clear
    # priority for the other driver. Emergency saves are exempt.
    points = obs[..., 22:25]*pos_scale
    overlap = (points[..., 1:, :]-points[..., :1, :]).norm(dim=-1) < 650.
    chasing = (support & (overlap & trailing & committed[..., 1:]).any(-1)
               & approaching[..., 0] & ~dangerous)
    contest = chasing & (gap < 1800.) & (eta[..., 0] < 1.25)
    route = points[..., 0, :2]-car[..., :2]
    v = vel[..., 0, :2]
    cross = (route[..., 0]*v[..., 1]-route[..., 1]*v[..., 0]).abs()
    stacked = chasing & (closing[..., 0] > 900.) & (cross < 530.*v.norm(dim=-1))

    # Match full-play spacing. Distance driven can be a circle, and the
    # forecast can move toward an idle car. Freeze both ends of the run.
    spacing = window(partner & support & ~dangerous & (gap <= 3900.), HZ)
    origin = at(car[..., :2], spacing[0])
    target = at(points[..., 0, :2], spacing[0])
    gain = (target-origin).norm(dim=-1)-(target-car[..., :2]).norm(dim=-1)
    opened = moving & ((car[..., :2]-origin).norm(dim=-1) > 90.) & (gain > 60.)
    playable = (spacing[1] & ready & ~dangerous & ~contest & ~stacked & (~touches.any(-1) | mate_hit)
                & (closing[..., 0] >= -350.) & (partner | mate_hit))
    # A useful outlet can hold position when a teammate advances the ball.
    # Count the decision, but do not reinforce inactivity or orbiting.
    forward = post[:, ids, 19]
    held = (_held(playable & ~moving) & mate_hit & ~goal & (forward > 0.)
            & ((forward-obs[..., 0, 19])*6000. > 100.))
    improved = torch.cat((gain[1:]-gain[:-1], torch.zeros_like(gain[:1]))) > 1.
    record("spacing", spacing, (_held(playable) & opened) | held,
           cut | clash | (events[..., 0, KEYS.index("spacing")] < 0), HZ,
           held=held, teach=playable & improved)

    discipline = window(contest, HZ)
    leaving = ~approaching[..., 0] & support & (gap > 500.) & separated & moving
    record("discipline", discipline, _held(discipline[1] & leaving & ~dangerous), cut | clash, HZ)

    # A car already stranded ahead of the ball can also start a rotation
    # without a visible previous touch. Require real homeward displacement.
    last = torch.where((committed[..., 0] | hit) & valid, tick, -HZ).cummax(0).values
    beaten = ((depth < -100.) | (tick-last < HZ)) & (gap < 2100.) & (gap > 320.)
    rotation = window(beaten & yielding & partner & ~dangerous, 2*HZ)
    back = at(car[..., 1], rotation[0])-car[..., 1] >= 450.
    # A teammate who backed away without making the play no longer needs
    # a handoff. Match the full-game cancellation even if we reach cover.
    acting = committed[..., 1:] | own[..., 1:]
    recent = torch.where(acting, tick[..., None], -HZ).cummax(0).values
    engaged = (lead[..., 1:] & (tick[..., None]-recent < HZ)).any(-1)
    last_hit = torch.where(touches.any(-1), tick, -HZ).cummax(0).values
    sent = own[..., 1:] & single[..., None] & (post[:, ids, 19:20]*6000. > 350.)
    last_feed = torch.where(sent, tick[..., None], -HZ).cummax(0).values
    fed = (last_feed == last_hit[..., None]) & (tick[..., None]-last_feed < HZ)
    withdrew = (lead[..., 1:] & (closing[..., 1:] < -180.) & ~fed).any(-1)
    broken = withdrew | dangerous | hit | (touches.any(-1) & ~own.any(-1))
    intact = (rotation[1] & broken).cumsum(0) == 0
    record("rotation", rotation, _held(rotation[1] & back & ready & engaged & intact), cut | clash, 2*HZ)

    # Cover when the other defenders are upfield or committed. The lane
    # follows the live ball, but the actor has to close the original deficit.
    bx, by = ball[..., 0], ball[..., 1]
    lane = bx*((car[..., 1]+5120.)/(by+5120.).clamp_min(1.)).clamp(0., 1.)
    lateral = (car[..., 0]-lane).abs()
    exposed = (depth < 250.) | (lateral > 950.)
    alone = (committed[..., 1:] | (delta[..., 1:, 1] < 200.) |
             (pos[..., 1:, 1] > car[..., None, 1]+300.)).all(-1)
    pressure = (rival[..., 21] < .30).any(-1) | (obs[..., 0, 19] < -.10)
    cover = window(alone & (dangerous | (exposed & pressure & (by < 1700.))), 2*HZ)
    origin = at(car, cover[0])
    shift = (origin[..., 0]-at(lane, cover[0])).abs()-(car[..., 0]-at(lane, cover[0])).abs()
    moved = (origin[..., 1]-car[..., 1] > 200.) | (shift > 200.)
    guarded = moved & ~exposed & (car[..., 1] > -5200.) & (car[..., 2] < 450.)
    saved = events[..., 0, KEYS.index("save")] > 0
    record("cover", cover, saved | _held(cover[1] & guarded), cut, 2*HZ)

    # Step in when a nearby partner actually turns away and the ball is
    # contestable. A later, unrelated touch cannot rescue a missed handoff.
    withdraw = ((closing[..., 1:] < -180.) & (vel[..., 1:, 1] < -180.) &
                (distance[..., 1:] < 1900.) & (eta[..., 1:] > eta[..., :1]+.10)).any(-1)
    takeover = window(withdraw & ~support & (eta[..., 0] <= 1.5) & (obs[..., 0, 25] >= -.06), 2*HZ)
    first = _first(takeover[1] & touches.any(-1), tick)
    solid = ((events[..., 0, KEYS.index("touch")] > .002*TOUCH_SCALE) |
             (events[..., 0, KEYS.index("challenge")] > 0))
    record("transition", takeover, (tick == first) & hit & solid & approaching[..., 0],
           ((tick == first) & ~hit) | cut | clash, 2*HZ)

    # Decide whether a pass was available at release, before the receiver
    # or defenders can make a new touch. Reject blocked outlets and shots.
    outlet = pos[..., 1:, :2]-ball[..., None, :2]
    defenders = -rival[..., :2]*pos_scale[:2]-ball[..., None, :2]
    along = ((defenders[..., None, :, :]*outlet[..., None, :]).sum(-1) /
             outlet.square().sum(-1).clamp_min(1.)[..., None]).clamp(0., 1.)
    clearance = (defenders[..., None, :, :]-along[..., None]*outlet[..., None, :]).norm(dim=-1)
    open_lane = ((clearance.amin(-1) > 360.) & (outlet[..., 1] > 250.)
                 & (distance[..., 1:] > 600.) & (distance[..., 1:] < 3300.))
    outgoing = post[:, ids, 18:21]*6000.
    impact = (outgoing-obs[..., 0, 18:21]*6000.).norm(dim=-1)
    release = ((impact >= 180.) & (outgoing[..., :2].norm(dim=-1) >= 400.)
               & ~dangerous & ~post[:, other, 27].bool().any(-1))
    completion = (events[..., KEYS.index("pass")] >= DELIVERY) | (events[..., KEYS.index("assist")] > 0)
    passing = window(release & hit & open_lane.any(-1) & approaching[..., 0], Passing.WINDOW)
    next_touch = _first(passing[1] & (tick > passing[0]) & touches.any(-1), tick)
    intended = (at(own[..., 1:], next_touch) & at(open_lane, passing[0])).any(-1)
    received = (tick == next_touch) & mate_hit & intended
    receiver = at(own[..., 1:], next_touch)
    interrupted = ((tick > next_touch) & touches.any(-1)
                   & ~(mate_hit & (own[..., 1:] & receiver).any(-1)))
    paid = completion[..., 0] & (tick >= next_touch) & received.any(0) & (interrupted.cumsum(0) == 0)
    record("passing", passing, paid, (tick == next_touch) & ~received, Passing.WINDOW,
           decision=passing[0], allowance=.03)

    relative = outgoing[..., :2]-vel[..., 0, :2]
    toward = -delta[..., 0, :2]
    time = (relative*toward).sum(-1)/relative.square().sum(-1).clamp_min(1.)
    altitude = ball[..., 2]+time*(outgoing[..., 2]-325.*time)
    feed = ((time > .12) & (time < 1.8) & (gap > 500.) & (altitude < car[..., 2]+700.) &
            ((relative*time[..., None]-toward).norm(dim=-1) < 480.) &
            ((toward*outgoing[..., :2]).sum(-1) > 0.))
    receiving = window(release & mate_hit & feed, Passing.WINDOW)
    sender = at(own[..., 1:], receiving[0])
    arrival = _first(receiving[1] & (tick > receiving[0]) & touches.any(-1), tick)
    caught = (tick == arrival) & hit & moving
    intercepted = (tick > arrival) & touches.any(-1) & ~hit
    confirmed = ((completion[..., 1:] & sender).any(-1) & (tick >= arrival)
                 & caught.any(0) & (intercepted.cumsum(0) == 0))
    record("receiving", receiving, confirmed, (tick == arrival) & ~caught, Passing.WINDOW,
           decision=arrival, allowance=.03)

    counts = torch.stack(list(results.values())).tolist()
    return dict(zip(results, map(tuple, counts), strict=True)), bonus
