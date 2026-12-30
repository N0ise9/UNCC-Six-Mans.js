"""Select verified demonstrations on device. Only the winning windows leave it."""
import torch

from match_policy import BASE_WIDTH, N
from match_retention import FOLLOW, LENGTH, QUALITY, _valid


AFTER = 8  # half a second at 15 Hz to confirm a clear, won ball or stable landing
SELF = BASE_WIDTH + 19  # observer's own 19-value car record in the context block


def _past(rows):
    """Windows of executed decisions, indexed by the start of the demonstration."""
    return rows.unfold(0, LENGTH, 1)


def _future(rows):
    """Consequences begin after the last decision, never part of its input."""
    return rows[LENGTH:].unfold(0, AFTER, 1)


def _commands(batch):
    """Project 30 Hz execution onto the 15 Hz proposal interface when faithful."""
    first = batch.executed
    if not hasattr(batch, "mid_active"):
        return first, torch.zeros_like(batch.policy)
    # A button edge inside a decision can't be reproduced at the lower rate.
    # Equal-duration analog inputs can be averaged if each half is within .2
    # of the proposal and neither reverses a meaningful input in the other.
    # During a sustained steering test the executed action can differ
    # from the latent PPO draw. Only reproduce what reached physics.
    second = getattr(batch, "mid_executed", batch.mid_action).clamp(-1., 1.)
    a, b = first[..., :5], second[..., :5]
    reverse = (a*b < 0.) & (a.abs() > .1) & (b.abs() > .1)
    incompatible = (((a-b).abs() > .4) | reverse).any(-1)
    jump, boost, slide = (first[..., 5:] != second[..., 5:]).unbind(-1)
    # A boost toggle with an empty tank at both ends has no effect. A pad
    # pickup would leave fuel after just four ticks, so reject that case.
    fuel = batch.x[..., 10]
    dry = torch.nn.functional.pad((fuel[:-1] == 0.) & (fuel[1:] == 0.), (0, 0, 0, 1))
    incompatible |= jump | (boost & ~dry) | slide
    incompatible |= ~torch.isfinite(batch.mid_action).all(-1)
    active = batch.mid_active.bool()
    axes = torch.where(active[..., None], .5*(a+b), a)
    buttons = torch.stack((first[..., 5], first[..., 6].masked_fill(active & boost & dry, 0.),
                           first[..., 7]), -1)
    return torch.cat((axes, buttons), -1), active & incompatible


def _challenger(x):
    """Require a live opponent actually driving at the ball, in striking range."""
    rivals = x[..., 58:97].unflatten(-1, (3, 13))
    dx = (x[..., 15, None]-rivals[..., 1])*8200.
    dy = (x[..., 16, None]-rivals[..., 2])*10400.
    dz = ((x[..., 2]+x[..., 17])[..., None]-rivals[..., 3])*2050.
    distance = (dx.square()+dy.square()+dz.square()).sqrt()
    closing = (dx*rivals[..., 4]+dy*rivals[..., 5]+dz*rivals[..., 6])*2300.
    return ((rivals[..., 0] > .5) & (rivals[..., 11] < .5)
            & (distance < 530.) & (closing > 300.*distance)).any(-1)


def _league(x, commands, clean, sole, blocked, offer):
    # Observations are pre-step. A hit at t changes velocity at t+1.
    # Only use full follow-throughs, never the beginning of the next play.
    now = slice(LENGTH-1, -AFTER)
    after = slice(LENGTH, 1-AFTER)
    later = slice(LENGTH-1+AFTER, None)
    safe = clean[:-AFTER] & ~_future(blocked | x[..., 27].bool()).any(-1)
    ground = x[..., 11].bool()
    height = x[..., 2]*2050.
    up = x[..., SELF+11]
    velocity = x[..., 19]*6000.
    ball = 5200.*x[..., 1] + 10400.*x[..., 16]
    gain = ball[later]-ball[now]
    impulse = velocity[after]-velocity[now]
    # Contact alone is insufficient. Require the car to drive into the play,
    # add speed and send the ball upfield with no intervening touch or danger.
    delta = torch.stack((x[now, :, 15]*8200., x[now, :, 16]*10400., x[now, :, 17]*2050.), -1)
    approach = (x[now, :, 3:6]*delta).sum(-1)*2300.
    drove = safe & sole[now] & (approach > 200.*delta.norm(dim=-1))
    clear = (drove & (impulse > 400.) & (velocity[after] > 600.) & (gain > 300.)
             & (velocity[later] > 0.))
    threat = x[now, :, 27].bool()
    # A keeper can also redirect a shot safely past the post. Require an
    # outward impulse and a ball still moving wide after the entire follow-up.
    across = 4100.*x[..., 0]+8200.*x[..., 15]
    side = across[later].sign()
    wide = (drove & (impulse > 300.) & (across[later].abs() > 1300.)
            & (across[later].abs()-across[now].abs() > 450.)
            & ((x[after, :, 18]-x[now, :, 18])*6000.*side > 500.)
            & (x[later, :, 18]*6000.*side > 500.) & (gain > -250.))
    save = (clear | wide) & threat & (ball[now] < -2300.) & (velocity[now] < -500.)
    offer("save", save, impulse)
    active_air = (~ground & ((commands[..., 2:5].abs().amax(-1) > .2)
                             | (commands[..., 6].bool() & (x[..., 10] > 0.))))
    aerial = (clear & ~threat & ~ground[now] & (height[now] > 250.)
              & (height[now]+2050.*x[now, :, 17] > 320.)
              & (_past(active_air)[:-AFTER].sum(-1) >= 2))
    offer("aerial", aerial, gain+height[now])
    offer("challenge", clear & ~threat & ~aerial & _challenger(x[now]), gain)

    # Recoveries are a separate non-contact event. Require a tilted flight
    # with corrective inputs followed by sustained wheels-down forward speed.
    correct = ((commands[..., 2].abs() > .2) | (commands[..., 4].abs() > .2))
    tilted = ~ground & (height > 190.) & (up < .65) & correct
    rolling = ground & (up > .9) & (height < 70.)
    speed = (x[..., 3]*x[..., 6]+x[..., 4]*x[..., 7])*2300.
    recovery = (safe & ~blocked[now] & ~ground[now] & (x[now, :, 5] < 0.)
                & (_past(tilted)[:-AFTER].sum(-1) >= 2)
                & _future(rolling & (speed > 800.)).all(-1))
    offer("recovery", recovery, _future(speed).amin(-1))


def _next(mask, clock):
    """Time of the first matching decision per car, or the rollout boundary."""
    return torch.where(mask, clock, len(mask)).flip(0).cummin(0).values.flip(0)


def _archive(batch, size, clean, sole, team, invalid, clock, end, outcomes):
    """Stricter, per-car evidence for generation records, independent of Retention."""
    from league_rewards import KEYS

    x, credits = batch.x, batch.credits
    ticks, seats = team.shape
    seat = torch.arange(seats, device=x.device)

    def paid(name):
        return credits[..., KEYS.index(name)] > 0.

    # Never hide a penalty behind a teammate's goal or a positive sum of
    # other rewards. Evaluate outcomes equally on original and reused moves.
    harmless = ((credits >= 0.) & (credits < torch.inf)).all(-1)
    verified = clean & _past(harmless).all(-1)
    danger = x[..., 27].bool()
    stop = invalid | ~harmless | batch.terminal | batch.contested | danger
    ball = 5200.*x[..., 1]+10400.*x[..., 16]
    # The action at t changes the ball in x[t+1]. Reject even a temporary
    # reversal on the way to a favorable endpoint. Never use x after reset.
    ahead = (x[1:, :, 19] > 0.) & (ball[1:] > ball[:-1])
    advancing = torch.nn.functional.pad(ahead, (0, 0, 1, 0))
    broken = _next(stop | ~advancing, clock)[LENGTH:]
    arrival = end.clamp_max(ticks-1)
    strike = slice(LENGTH-1, -1)
    launch = verified[:-1] & paid("touch")[strike] & ~danger[strike]
    shot, impulse = outcomes["shot"]
    # A confirmed goal is itself a terminal decision. Judge the incoming
    # ball on that frame and stop reading there, before the kickoff reset.
    arrives = (advancing & harmless & ~danger)[arrival, seat]
    yield "shot", shot & launch & (broken == end) & arrives, impulse

    # A repeat touch by the same player doesn't erase own-goal attribution.
    # Reuse this clock to check that the receiver kept the pass intact.
    cutoff = _next(invalid | batch.terminal | batch.contested | ((team > 0) & ~sole), clock)

    if size > 1:
        # Credit is paid to the original passer, sometimes several decisions
        # after reception. The *first* event after release must be one other
        # teammate. Only that recipient may touch again before confirmation.
        payment = _next(paid("pass"), clock)[LENGTH:]
        receiver = (team == 1) & ~batch.touched
        identity = torch.where(batch.touched, seat, -1).unflatten(1, (-1, size)).amax(-1)
        identity = identity.repeat_interleave(size, 1)
        player = identity[arrival, seat].clamp_min(0)
        gain = ball[arrival, seat]-ball[LENGTH:]
        passed = (launch & sole[strike] & receiver[arrival, seat]
                  & (end >= clock[strike]+3) & (payment >= end)
                  & (payment-clock[strike] <= FOLLOW) & (broken > payment+1)
                  & (cutoff[arrival, player] > payment) & (gain >= 300.))
        yield "pass", passed, gain

    if ticks < LENGTH+AFTER:
        return
    now = slice(LENGTH-1, -AFTER)
    later = slice(LENGTH-1+AFTER, None)
    # The existing physical tests prove clearances, active aerials, duels
    # and landings. Match delayed payments to the exact frame of the play.
    # Follow a direct own goal even if the untouched ball takes more than
    # half a second to reach the net.
    last = cutoff[LENGTH:1-AFTER]
    lost = batch.conceded[last.clamp_max(ticks-1), seat] & (last < ticks)
    good = verified[:-AFTER] & ~_future(stop).any(-1) & ~lost
    forward = _future(advancing).all(-1)
    cleared = forward & paid("touch")[now]
    # Wide saves may travel slightly back as long as they keep moving
    # toward the same touchline. The save reward arrives at t+5.
    vx = _future(x[..., 18])
    wide = (vx.amin(-1) > 0.) | (vx.amax(-1) < 0.)
    for kind, proof in (
            ("save", _future(paid("save"))[..., 4] & (forward | wide)),
            ("challenge", cleared & paid("challenge")[later]),
            ("aerial", cleared),
            ("recovery", ~danger[now])):
        viable, score = outcomes[kind]
        yield kind, viable & good & proof, score

    # A real touch starts a carry. Allow repeated touches by this car only.
    # Demand close, advancing control all the way through the final observed
    # state, with personal credit on all five decisions from t+3 to t+7.
    gap2 = ((x[..., 15]*8200.).square() + (x[..., 16]*10400.).square()
            + (x[..., 17]*2050.).square())
    relative = x[..., 3:6]*2300.-x[..., 18:21]*6000.
    keeping = (((team == 0) | sole) & (gap2 <= 290.**2) & (x[..., 4] > 0.)
               & (relative.square().sum(-1) <= 750.**2))
    gain = ball[later]-ball[now]
    carry = (good & sole[now] & ~danger[now] & forward & (gain >= 220.)
             & _future(keeping).all(-1))
    pressure = (_future(paid("pressure"))[..., 2:-1].all(-1)
                & (_future(ball)[..., 3:] > 700.).all(-1))
    possession = _future(paid("possession"))[..., 2:-1].all(-1)
    yield "pressure", carry & pressure, gain
    yield "control", carry & possession, gain


@torch.no_grad()
def remember(memory, batch, size, *, archive=None, update=None):
    """Keep at most one example per skill per training wave, never exam data."""
    hit = batch.touched.bool()
    ticks, seats = hit.shape
    if size not in (1, 2, 3) or seats % size or ticks <= LENGTH:
        raise ValueError("Invalid practice window")
    device = hit.device
    x = batch.x
    commands, incompatible = _commands(batch)
    team = hit.reshape(ticks, -1, size).sum(-1).repeat_interleave(size, dim=1)
    sole = hit & (team == 1) & ~batch.contested
    invalid = batch.conceded | x[..., 13].bool() | x[..., SELF+17].bool()
    if hasattr(batch, "learner"):
        # A flexible seat can switch between the learner and a frozen rival.
        invalid = invalid | ~batch.learner
    active = ((commands[..., 0].abs() > .15) | commands[..., 5].bool()
              | (commands[..., 6].bool() & (x[..., 10] > 0.))
              | (~x[..., 11].bool() & (commands[..., 2:5].abs().amax(-1) > .2)))
    clean = ~_past(invalid | batch.terminal | incompatible).any(-1)
    autonomous = _past(batch.policy & active).any(-1)
    # A rival's touch on the approach may be exactly what prompted the
    # response. Simultaneous or subsequent touches invalidate attribution.
    blocked = invalid | batch.contested | batch.terminal | (team > 0)
    candidates, outcomes = {}, {}
    recording = (archive is not None and update is not None
                 and hasattr(batch, "learner") and hasattr(batch, "credits"))

    def winner(record, kind, viable, score):
        values = torch.where(viable & torch.isfinite(score), score, -1.)
        candidates[record, kind] = values.flatten().max(0)

    def offer(kind, viable, score):
        winner(False, kind, viable & autonomous[:len(viable)], score)
        if recording:
            outcomes[kind] = viable, score

    # The very next contact or reset after the strike must be a clean goal.
    # A later goal cannot validate a deflection or a shot from another play.
    clock = torch.arange(ticks, device=device)[:, None]
    event = _next(blocked, clock)
    end = event[LENGTH:]
    seat = torch.arange(seats, device=device)
    clean_goal = batch.goals & batch.terminal & ~invalid & ~batch.contested & (team == 0)
    goal = (end < ticks) & clean_goal[end.clamp_max(ticks-1), seat]
    strike = slice(LENGTH-1, -1)
    speed = x[LENGTH:, :, 19]*6000.
    added = speed-x[strike, :, 19]*6000.
    shot = (clean[:-1] & sole[strike] & goal & (end-clock[strike] <= FOLLOW)
            & (speed > 1000.) & (added > 300.))
    offer("shot", shot, added)
    if hasattr(batch, "learner") and ticks >= LENGTH+AFTER:
        _league(x, commands, clean, sole, blocked, offer)
    if recording:
        # A replay can prove the move works again but cannot set a new record.
        # Reject a single move takeover or missing half-step anywhere in the
        # original demonstration, including follow-through during a carry.
        raw = batch.policy & batch.learner
        if hasattr(batch, "mid_active"):
            raw = raw & batch.mid_active
        original = _past(raw).all(-1)
        verified = {}
        for kind, viable, score in _archive(batch, size, clean & _past(active).any(-1),
                                            sole, team, invalid, clock, end, outcomes):
            verified[kind] = viable
            eligible = viable & original[:len(viable)]
            if kind in ("control", "pressure"):
                eligible &= _future(raw).all(-1)
                if kind == "control":
                    # Prefer a specific pressure record for a dual success.
                    eligible &= ~verified["pressure"]
            winner(True, kind, eligible, score)
        if hasattr(archive, "review"):
            archive.review(size, batch, verified)

    # One small result per category on device. Avoid synchronizing between
    # decisions, seats or kinds. Gather copies so PPO observations stay intact.
    # One strike can both save and score. Prefer the strongest label when
    # Retention deduplicates their identical starts.
    kinds = sorted(candidates, key=lambda key: QUALITY[key[1]], reverse=True)
    scores, indices = (torch.stack(rows) for rows in zip(*(candidates[k] for k in kinds)))
    starts, players = indices // seats, indices % seats
    window = starts[:, None]+torch.arange(LENGTH, device=device)
    obs = x[window, players[:, None]]
    obs[..., BASE_WIDTH-N:BASE_WIDTH] = 0
    obs[..., -8:] = 0
    actions = commands[window, players[:, None]]
    before = memory.accepted
    states = obs.half().cpu().numpy()
    controls = actions.float().cpu().numpy()
    for (record, kind), score, states_i, controls_i in zip(kinds, scores.tolist(), states, controls):
        if score > 0. and _valid(states_i, controls_i):
            if record:
                archive.offer(size, update, kind, score, states_i, controls_i)
            else:
                memory.admit("autonomous", kind, states_i, controls_i)
    return memory.accepted-before
