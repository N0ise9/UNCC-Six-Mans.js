"""Autonomous league reward accounting. One row per car per 15 Hz decision."""
import torch

from gpu_contested_rewards import _lane
from gpu_match import HZ
from gpu_observations import _flight
from league_contact import PlayCredit
from league_attack import Attack
from league_contests import Contests
from league_interference import Interference
from league_mechanics import Mechanics
from league_passing import Passing
from league_rotation import Rotation
from match_policy import BASE_WIDTH
from match_priorities import CONCEDE, RESULT


GOAL = 6.
OFFENSE = ("shot", "forcedSave", "beat", "pass", "assist", "rebound", "pressure", "chance")
# Stable order on the GPU, in checkpoints and on the Brain wire.
KEYS = ("team", "touch", "boost", "speed", "demo", "pickup", "movement",
        "mechanic", "wrongSide", "rotation", "spacing", "challenge", "fifty",
        "possession", "save", "ownGoal", "bonus") + OFFENSE + ("netIdle", "boostWaste")


def score_change(scores, delta, winner):
    """Pay the change in goal margin and lead, plus the final match outcome."""
    prior = scores-delta
    lead = (scores > scores.flip(-1)).float() - (prior > prior.flip(-1)).float()
    return CONCEDE*(delta-delta.flip(-1)) + (GOAL-CONCEDE)*lead + RESULT*winner


def demolition(x, given, taken, gap, incoming, paused):
    """Require an identifiable opponent in the play or protecting a threatened net."""
    size = given.shape[-1]//2
    challenger = (gap < 1450.) & (x[..., 21]*3. <= 1.) & (x[..., 26] == 0)
    defender = incoming & (x[..., 1]*5200. < -3500.) & (x[..., 0].abs()*4100. < 1200.)
    relevant = (taken > 0) & (challenger | defender)
    # Physics supplies counts per car, not attacker-victim pairs. Don't
    # guess which driver cleared the way when several victims are possible.
    victim = taken.view(-1, 2, size).sum(-1) == 1
    cleared = victim & relevant.view(-1, 2, size).any(-1)
    useful = (given == 1) & cleared.flip(-1).repeat_interleave(size, -1) & ~paused[:, None]
    return .05*(useful.float()-taken)


def boost_waste(x, post, events, commands, safe):
    """Charge only verified sustained straight ground burn at the speed cap.

    A dry request, a minimum-duration latch after release, an acceleration
    into the cap, or a turning/aerial correction cannot trigger this term.
    """
    first, second, mid = commands
    def cruising(obs, action):
        forward = (obs[..., 3:5]*obs[..., 6:8]).sum(-1)
        return ((forward >= 2290./2300.) & (obs[..., 10] > 0.)
                & obs[..., 11].bool() & (obs[..., 2]*2050. < 75.)
                & (action[..., 6] > .5) & (action[..., 1].abs() < .1)
                & (action[..., 5] < .5) & (action[..., 7] < .5))
    speed = (post[..., 3:5]*post[..., 9:11]).sum(-1)
    straight = (safe & cruising(x, first) & cruising(mid, second) & (speed >= 2290.)
                & post[..., 16].bool() & (post[..., 2] < 75.) & events[..., 6].bool()
                & (events[..., :4] == 0.).all(-1))
    spent = (100.*x[..., 10] - post[..., 15]).clamp(0., 2.25)
    return -.0002*spent*straight


class Reward:
    def __init__(self, f):
        self.size = f.c//2
        self.direction = f.ball.new_tensor([1., -1.])
        self.control = torch.zeros_like(f.touched, dtype=torch.int32)
        self.owner = torch.zeros_like(f.scores, dtype=torch.bool)
        self.incoming = torch.zeros_like(self.owner)
        self.prior_target = torch.zeros_like(self.owner)
        self.prior_danger = torch.zeros_like(self.owner)
        self.history_valid = torch.zeros_like(self.owner[:, :1])
        self.offset = f.ball.new_tensor([8200., 10400., 2050.])
        self.position = f.ball.new_tensor([4100., 5200., 2050.])
        self.paid = torch.zeros_like(f.scores)
        self.carry_origin = torch.zeros_like(f.ball[:, :3])
        self.carry_last = torch.zeros_like(self.carry_origin)
        self.carry_best = torch.zeros_like(f.scores)
        self.fault = torch.zeros_like(self.control, dtype=torch.bool)
        self.block = torch.zeros_like(self.control)
        self.plays = PlayCredit(f)
        self.contests = Contests(f)
        self.rotation = Rotation(f)
        self.mechanics = Mechanics(f)
        self.attack = Attack(f)
        self.interference = Interference(f)
        self.passing = Passing(f)
        self.cut_bonuses = f.ball.new_tensor(
            [k in ("touch", "boost", "speed", "demo", "pickup", "movement", "mechanic",
                   "challenge", "fifty", "possession", "pressure", "bonus") for k in KEYS[1:]], dtype=torch.bool)

    def reset(self):
        # Discard CUDA graph warmup, never reset at optimizer boundaries.
        for buf in (self.control, self.owner, self.incoming, self.prior_target, self.prior_danger,
                    self.history_valid, self.paid, self.carry_origin, self.carry_last,
                    self.carry_best, self.fault, self.block):
            buf.zero_()
        for module in (self.plays, self.contests, self.rotation, self.mechanics, self.attack,
                       self.interference, self.passing):
            module.reset()

    def seats(self, team):
        return team.repeat_interleave(self.size, -1)

    def possession(self, f, restart, active, danger):
        # Only the last uncontested touching car can prove possession. A
        # teammate cannot finish the three-decision test for another car.
        gap = (f.cars[..., :3]-f.ball[:, None, :3]).norm(dim=-1)
        speed = (f.cars[..., 3:6]-f.ball[:, None, 3:6]).norm(dim=-1)
        near = (gap <= 290.) & (speed <= 750.) & ~f.cars[..., 18].bool()
        touched = f.touched.bool()
        contest = (near | touched).view(f.n, 2, self.size).any(-1).all(-1, keepdim=True)
        hits = touched.sum(-1, keepdim=True)
        same = torch.where(hits == 0, self.control > 0, touched & (hits == 1))
        keep = near & same & active & self.seats(danger >= 0) & ~contest
        self.control.add_(1).mul_(keep)
        self.held = (self.control.view(f.n, 2, self.size) >= 3).any(-1)
        takeover = self.held & ~self.owner
        self.owner.logical_or_(takeover).logical_and_(~(takeover.flip(-1) | restart[:, None]))
        # Keep a single displacement record for a possession, even if the
        # team drops and recatches the ball or changes the controlling car.
        reset = takeover.any(-1, keepdim=True) | restart[:, None]
        self.paid.masked_fill_(reset, 0.)
        pos = f.ball[:, :3]
        self.carry_origin.copy_(torch.where(reset, pos, self.carry_origin))
        dx, dy, dz = (pos-self.carry_origin).split(1, -1)
        reach = (dx.square()+(dy*self.direction).relu().square()+dz.relu().square()).sqrt()
        self.carry_best.masked_fill_(reset, 0.)
        gain = (reach-self.carry_best).relu()
        self.carry_best.copy_(torch.maximum(self.carry_best, reach))
        # Don't cash in a free flight on a later pickup. Count only the
        # distance traveled on this decision with matched motion.
        step = (pos-self.carry_last).norm(dim=-1, keepdim=True)
        self.carry_last.copy_(pos)
        car_v, ball_v = f.cars[..., 3:6], f.ball[:, None, 3:6]
        car_speed, ball_speed = car_v.norm(dim=-1), ball_v.norm(dim=-1)
        moving = ((self.control > 3) & (ball_speed >= 100.) & (car_speed >= 100.)
                  & ((ball_v*car_v).sum(-1) >= .75*car_speed*ball_speed))
        distance = self.seats(torch.minimum(gain, step)).clamp_max(2300./HZ)
        # Reward the same carry equally at any pace. Integrate the rate
        # over the newly covered distance, up to the 1200-unit ramp.
        end = self.seats(reach)
        start = (end-distance).clamp_min(0.)
        below = ((1200.-start).relu().square()-(1200.-end).relu().square())/2400.
        rate = (.00007*distance-.00002*below).clamp_min(0.)*moving
        earned = torch.minimum(rate, self.seats((.12-self.paid).relu()))
        total = earned.view(f.n, 2, self.size).sum(-1)
        self.paid.add_(total)
        return takeover, earned

    def defense(self, f, x, already_incoming, danger, goals, restart):
        # An own goal needs a unique responsible touch that PUT a previously
        # safe ball on net. A failed save of an incoming shot is a concession
        # only. A touch by someone else ends attribution. A follow-through
        # by the same player cannot erase fault. A long roller can remain a
        # continuous threat for more than three seconds.
        touch = f.touched.bool()
        hits = touch.sum(-1, keepdim=True)
        impulse = (f.ball[:, 3:6]-6000.*x[:, 0, 18:21]).norm(dim=-1, keepdim=True)
        incoming = self.seats(danger < 0)
        caused = (touch & (hits == 1) & (impulse > 56.) & ~already_incoming
                  & incoming & ~x[:, :1, 13].bool())
        self_created = self.fault & already_incoming
        other_touch = (hits > 0) & (~touch | (hits != 1))
        self.fault.logical_and_(~other_touch).logical_or_(caused)
        own_goal = -.60*(self.fault & self.seats(goals.flip(-1)))
        self.fault.logical_and_(incoming & ~restart[:, None])
        return self_created, own_goal

    def saves(self, f, before, danger, restart):
        # The defender must actually remove a goal path. Six clear decisions
        # including the block confirm it. Rebounds, goals and an intervening
        # opponent touch cancel pending credit.
        rival = f.touched.bool().view(f.n, 2, self.size).any(-1).flip(-1)
        clear = self.seats((danger >= 0) & ~rival) & ~restart[:, None]
        removed = self.seats(before < 0) & (self.plays.quality > 0)
        self.block.add_((self.block > 0).int()).masked_fill_(removed, 1).mul_(clear)
        saved = self.block == 6
        self.block.masked_fill_(saved, 0)
        return .30*saved

    def paths(self, ball):
        # Use 2.5 s at current speed as the direct-shot estimate. The full
        # forecast must confirm a crossing on that side. Keep a longer
        # defensive veto so slowing a shot on target is not a clearance.
        directed = _lane(ball, self.direction, min_speed=1., horizon=1./.03)
        imminent = (ball[:, 1:2]+2.5*ball[:, 4:5])*self.direction > 5120.
        return directed & imminent, directed

    def projected(self, forecast):
        # The forecast marks only the first goal crossing. Use its actual
        # side, including banks and balls that reverse under sliding friction.
        # The full forecast vetoes unsafe play. Only a near-term goal can
        # set up save credit, even if a more distant roll stays dangerous.
        path, _, goal = forecast[:3]
        line = torch.where(goal, path[..., 1], 0.).sum(-1, keepdim=True)
        side = line*self.direction > 0.
        soon = (goal & (self.attack.t <= 2.5)).any(-1, keepdim=True)
        return side, side & soon

    def step(self, f, delta, winner, restart, kickoff, x, controls=None, *,
             late_pitch=None, first_dodge=None, next_fields=None, boost_commands=None, scoreboard=None):
        # Keep the counterfactual at the same position for chance creation.
        # Save attribution instead uses the actual preceding flight. Moving
        # the pre-hit velocity sideways with the ball can invert a post save.
        stopped = restart | kickoff
        self.threat, directed = self.paths(f.ball)
        coast = f.ball.clone()
        coast[:, 3:6] = 6000.*x[:, 0, 18:21]
        # Sliding friction depends on spin as well as velocity. A new hit
        # cannot spin the no-touch comparison in the shooter's favor.
        if coast.shape[1] >= 9 and x.shape[-1] >= BASE_WIDTH+19:
            coast[:, 6:9] = 6.*x[:, 0, BASE_WIDTH+15:BASE_WIDTH+18]
        outlook = self.attack.opportunity(f if next_fields is None else next_fields, coast)
        projected, imminent = self.projected(self.attack.forecast)
        delta_car = x[..., 15:18]*self.offset
        gap = delta_car.norm(dim=-1)
        velocity = x[..., 3:6]*2300.
        geometry = (delta_car, gap, velocity, (delta_car*velocity).sum(-1)/gap.clamp_min(1.))
        initial_crossing = None
        if next_fields is None:
            # Standalone replays may open mid-play. Older sparse recordings
            # lack positions and have only a velocity on the first frame.
            origin = x[:, 0, :3]*self.position + delta_car[:, 0]
            initial = torch.where(origin[:, 2:3] > 0., origin, f.ball[:, :3])
            # Retain the incoming spin. A slowly sliding ball can reverse
            # before it reaches the net even while its velocity points in.
            prior_ball = torch.cat((initial, coast[:, 3:]), -1)
            first, prior_line = self.paths(prior_ball)
            initial_path = _flight(prior_ball, self.attack.t)
            pre_goal, pre_soon = self.projected(initial_path)
            initial_crossing = torch.where(self.history_valid, self.interference.crossing,
                                           self.interference.arrival(initial_path, self.attack.t))
            first = first & pre_goal
            previous = torch.where(self.history_valid, self.prior_target, first)
            prior = torch.where(self.history_valid, self.incoming, (prior_line | pre_goal).flip(-1))
            danger_before = torch.where(self.history_valid, self.prior_danger, (first | pre_soon).flip(-1))
        else:
            # GPU games always start on a kickoff. These buffers hold the
            # previous decision even when PPO rolls over to a new window.
            previous = self.prior_target.clone()
            prior = self.incoming
            danger_before = self.prior_danger
        before = previous.float()-danger_before.float()
        already_incoming = self.seats(prior) | x[..., 27].bool()
        goals = delta.bool()
        gain, (would_score, will_score) = outlook
        # Keep the stricter direct-shot test for the attacking team. A
        # projected danger alone must not promote a touch into a shot.
        confirmed = self.threat & will_score & projected
        threat = torch.where(stopped[:, None], goals, confirmed).float()
        against = torch.where(stopped[:, None], goals, directed | projected).flip(-1)
        danger = threat-against.float()
        self.incoming.copy_(against & ~stopped[:, None])
        self.prior_target.copy_(confirmed & ~stopped[:, None])
        self.prior_danger.copy_((confirmed | imminent).flip(-1) & ~stopped[:, None])
        self.history_valid.fill_(True)
        paused = stopped | x[:, 0, 13].bool()
        active = ~(paused[:, None] | f.cars[..., 18].bool())
        events = getattr(f, "events", None)
        if events is None:  # Recorded CPU fixtures without physics event data.
            events = f.cars.new_zeros(f.n, f.c, 7)
        given, taken, bump, picked = events[..., :4].unbind(-1)
        collision = (given+bump) > 0
        interfering, spoiled = self.interference.step(
            f, x, active, collision, gap, previous, would_score, projected | directed, coast,
            self.attack.forecast, self.attack.t, initial_crossing)
        _, possession = self.possession(f, restart, active & ~interfering, danger)
        # Absolute post-goal scores include the replay's opening scoreboard.
        # Standalone one-goal tests start level.
        scores = delta if scoreboard is None else scoreboard
        shared = score_change(scores, delta, winner)
        self_created, own_goal = self.defense(f, x, already_incoming, danger, goals, restart)
        self.impact, self.preparation, self.speed = self.plays.step(
            x, f, before, danger, paused, self.control == 3, goals, self_created)
        save = self.saves(f, before, danger, restart)
        demo = demolition(x, given, taken, gap, already_incoming, paused)
        pickup = .000025*picked.clamp(0., 60.)*active*(x[..., 10] < .3)
        if controls is None:
            controls = f.cars.new_zeros(f.n, f.c, 8)
        travel, skill, factor = self.mechanics.step(x, f, controls, active, collision, self.plays.quality,
                                                   late_pitch=late_pitch, first_dodge=first_dodge)
        incoming = self.seats(against)
        unsafe = incoming | (already_incoming & (self.plays.quality <= 0))
        waste = torch.zeros_like(pickup)
        if boost_commands is not None:
            safe = active & ~already_incoming & ~incoming & ~f.touched.bool()
            waste = boost_waste(x, f.cars, events, boost_commands, safe)
        wrong, rotation, spacing = self.rotation.step(
            x, f, active, skill=skill, collision=collision, unsafe=already_incoming | incoming,
            geometry=geometry)
        challenge, fifty = self.contests.step(x, f, active, goals, self.held, danger, geometry=geometry)
        shot, forced, rebound, pressing, chance = self.attack.step(
            x, f, restart, active, goals, self.control, self.held, self.plays.quality, save.masked_fill(unsafe, 0.),
            unsafe, coast, previous, confirmed, gain, would_score)
        beat, completed, assist = self.passing.step(
            x, f, active, restart, goals, self.control, self.plays.quality, unsafe,
            on_target=confirmed, geometry=geometry)

        # Multiply individual useful actions only, never goals, teammate
        # results, penalties or pad farming. No multiplier stacking.
        completed = completed+self.passing.reception
        travel, skill = .5*travel, .5*skill
        bonus = .5*(factor-1.)*(self.impact+self.preparation+self.speed+challenge.relu()+fifty+save+skill)
        # Preserve attacking carry labels for rehearsal, within a single
        # possession budget. Extra time in their half earns no second payment.
        pressure = .25*possession*pressing
        personal = torch.stack((self.impact, self.preparation, self.speed, demo, pickup,
                                travel, skill, wrong, rotation, spacing, challenge, fifty,
                                possession-pressure, save, own_goal, bonus, shot+spoiled, forced, beat, completed,
                                assist, rebound, pressure, chance, self.rotation.net_idle, waste), -1)
        # A missed save cannot be offset by incidental positive activity.
        # A bystander also cannot cash a pad while a teammate makes the save.
        # Delayed confirmation can arrive after the shooter or keeper is
        # demolished. That car's decision chain has already ended. Keep
        # the verified event for the other players, never pay a respawn.
        unavailable = f.cars[..., 18].bool()
        personal.masked_fill_((unsafe | unavailable)[..., None] & (personal > 0.), 0.)
        # A confirmed cut cannot pay for itself with approach bonuses.
        # Preserve penalties, genuine shots, saves, assists and team results.
        cut = self.rotation.cut_window
        self.plays.pending.masked_fill_(cut, 0.)
        suppressed = cut[..., None] & self.cut_bonuses & (personal > 0.)
        self.blocked = suppressed.any(-1)
        personal.masked_fill_(suppressed, 0.)
        # Charge only verified progress that survived the safety/cut checks.
        # Opponents share one debit, independent of team size. Demolished
        # players are outside the play and cannot receive an activity cost.
        carry = personal[..., KEYS.index("possession")-1]
        earned = carry+personal[..., KEYS.index("pressure")-1]
        cost = earned.view(f.n, 2, self.size).sum(-1).flip(-1)
        count = active.view(f.n, 2, self.size).sum(-1).clamp_min(1)
        carry.sub_(self.seats(cost/count)*active)
        self.credits = torch.cat((self.seats(shared)[..., None], personal), -1)
        # Keep the real score, win/loss and attributed own goal separate
        # from activity rewards. A dead car can share only these outcomes.
        reset = restart[:, None].expand_as(own_goal)
        self.settlement = torch.stack((reset, self.credits[..., 0]+own_goal), -1)
        return self.credits.sum(-1)
