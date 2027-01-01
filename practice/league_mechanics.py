"""Infer executed mechanics from controls and the resulting 15 Hz physics.

Timers live on the field's CUDA stream. A rollout boundary never restarts a
carry or lets a second car inherit the first car's setup.
"""
import torch

from gpu_contested_rewards import _lane
from gpu_match import HZ


FLICK_WINDOW = 8


class Mechanics:
    def __init__(self, f):
        self.sides = f.ball.new_tensor([1., -1.])
        self.direction = self.sides.repeat_interleave(f.c//2)[None]
        self.buffers = []

        def state(dtype=torch.int32):
            data = torch.zeros_like(f.touched, dtype=dtype)
            self.buffers.append(data)
            return data

        self.flight, self.flip, self.dash, self.sprint = (state() for _ in range(4))
        self.start_speed = state(torch.float32)
        self.target_x, self.target_y, self.range_at_start, self.home_at_start = (
            state(torch.float32) for _ in range(4))
        self.released, self.spent, self.cancel = (state(torch.bool) for _ in range(3))
        self.supersonic = state(torch.bool)
        self.rest, self.approach = state(), state()
        self.ground, self.air, self.loaded = state(), state(), state()
        self.carry_start, self.closest = state(torch.float32), state(torch.float32)
        self.separated, self.second, self.clear = (state(torch.bool) for _ in range(3))
        self.release, self.flick, self.musty, self.confirm = (state() for _ in range(4))
        self.launch_y, self.launch_distance, self.budget = (state(torch.float32) for _ in range(3))

    def reset(self):
        for state in self.buffers:
            state.zero_()

    def _travel(self, x, f, controls, active, collision, dodge, lift, forward, lateral, late_pitch):
        car = f.cars
        free = active & ~f.touched.bool() & ~collision
        pitch = controls[..., 2]
        was = x[..., 3:5].norm(dim=-1)*2300.
        speed = car[..., 3:5].norm(dim=-1)
        grounded = car[..., 16].bool()
        events = getattr(f, "events", None)
        if events is not None:
            supersonic, burn = events[..., 5].bool(), events[..., 6].bool()
        else:
            supersonic = speed >= 2200.
            burn = (x[..., 10] > .001) & ((controls[..., 6] > .5) |
                                         (car[..., 15] < x[..., 10]*100.-.1))
        self.flight.copy_((self.flight+1)*((self.flight > 0) & free)).masked_fill_(lift & free, 1)
        self.spent.logical_or_(burn)
        self.start_speed.copy_(torch.where(lift, was, self.start_speed))
        # A quick dodge on the descent should accelerate the car and put
        # it back on its wheels within 0.2 seconds. A jump alone cannot pay.
        wave = (dodge & (pitch < -.5) & (forward > .7) & (x[..., 2]*2050. < 57.) &
                (x[..., 5]*2300. < -40.) & (x[..., 8]*1.6 > .08) & (speed-was > 290.))
        diagonal = ((self.flight > 0) & (self.flight <= 6) & dodge &
                    (forward >= .4) & (lateral >= .25) & (speed-was > 130.))
        self.dash.masked_fill_(wave, 4)
        self.sprint.masked_fill_(diagonal, 22)
        # A correction can oppose the launch pitch within this same decision.
        # Holding jump does not disable the simulator's pitch cancellation.
        cancel = pitch > .5
        if late_pitch is not None:
            cancel |= late_pitch > .5
        self.cancel.logical_or_((self.sprint >= 20) & cancel)
        empty = (x[..., 10] < .001) & (car[..., 15] < .1)
        sonic = dodge & empty & (was < 2200.) & ~self.supersonic & supersonic & (speed >= 2200.)
        self.supersonic.copy_(supersonic & active)
        self.flip.masked_fill_(sonic, 22)
        level = grounded & (car[..., 2] < 40.) & (car[..., 14] > .92)
        landed = free & level & (speed > self.start_speed+235.)
        dash = landed & (self.dash > 0)
        sprint = landed & (self.sprint > 0) & self.cancel & (speed >= 1800.)
        # A car already at 2100 cannot gain 235 before the speed cap.
        rapid = free & level & (self.flip > 0) & supersonic

        # A landing can face a new forecast without having made progress.
        # Freeze the target at takeoff, or at the dodge for a dash from a
        # drop where there was no observed launch.
        start = lift | (dodge & (self.flight == 0))
        px, py = x[..., 0]*4100., x[..., 1]*5200.
        tx, ty = x[..., 22]*4100., x[..., 23]*5200.
        dx, dy = tx-px, ty-py
        distance = torch.hypot(dx, dy)
        self.target_x.copy_(torch.where(start, tx, self.target_x))
        self.target_y.copy_(torch.where(start, ty, self.target_y))
        self.range_at_start.copy_(torch.where(start, distance, self.range_at_start))
        home = torch.hypot((px.abs()-810.).relu(), (py+5120.).relu())
        self.home_at_start.copy_(torch.where(start, home, self.home_at_start))
        cx, cy = car[..., 0]*self.direction, car[..., 1]*self.direction
        vx, vy = car[..., 3]*self.direction, car[..., 4]*self.direction
        remaining = torch.hypot(self.target_x-cx, self.target_y-cy)
        to_goal = torch.hypot((cx.abs()-810.).relu(), (cy+5120.).relu())
        # Require a fraction of a second's travel, scaled down for a
        # same-decision wave dash. No contact with the ball is required.
        progress = speed*self.flight.clamp(1, 6)*(.10/HZ)
        toward = ((dx*vx+dy*vy) > .5*speed*distance) & (self.range_at_start-remaining > progress)
        route = toward | ((x[..., 27] > .5) & (vy < -.5*speed) & (self.home_at_start-to_goal > progress))
        success = route & (dash | sprint | rapid)
        eligible = success & ~self.spent & (self.rest == 0)
        award = eligible*(.004*(dash | sprint) + .002*rapid)
        self.rest.sub_(1).clamp_min_(0).mul_(active).masked_fill_(eligible, 2*HZ)
        # The follow-up multiplier uses the same boost and cooldown gates.
        self.approach.sub_(1).clamp_min_(0).masked_fill_(eligible, 12)
        flying = free & ~grounded
        self.flight.mul_(flying)
        for timer in (self.dash, self.sprint, self.flip):
            timer.sub_(1).clamp_min_(0).mul_(flying)
        self.cancel.logical_and_(self.sprint > 0)
        self.spent.logical_and_(flying)
        self.start_speed.mul_(flying)
        return award

    @torch.no_grad()
    def step(self, x, f, controls, active, collision, quality, *, late_pitch=None, first_dodge=None):
        car, ball = f.cars, f.ball[:, None]
        ground = car[..., 16].bool()
        was_ground = x[..., 11] > .5
        jump = controls[..., 5] > .5
        touch = f.touched.bool()
        other = touch.sum(-1, keepdim=True) > touch.int()
        own = active & ~other
        clean = own & touch
        lift = active & was_ground & jump & ~ground & (car[..., 5] > 0.)
        # The simulator normalizes (-pitch, yaw + roll) for the impulse.
        # Air roll can produce a diagonal dodge or cancel yaw entirely.
        pitch, side = controls[..., 2], (controls[..., 3]+controls[..., 4]).abs()
        length = torch.hypot(pitch, side).clamp_min(1e-6)
        forward, lateral = -pitch/length, side/length
        if getattr(f, "events", None) is not None:
            # The simulator observed a real directional flip start, including
            # a dodge that ends on all four wheels within the same decision.
            dodge = active & f.events[..., 4].bool()
        else:
            dodge = (active & ~was_ground & jump & self.released & (x[..., 12] > .5)
                     & ((car[..., 17] < .5) | ground) & (controls[..., 2:5].abs().sum(-1) >= .5))
        dodge &= (pitch.abs() >= .1) | (side >= .1)
        self.released.copy_(active & ~ground & ~jump)
        movement = self._travel(x, f, controls, active, collision, dodge, lift, forward, lateral, late_pitch)
        self.approach.mul_(own)

        y = ball[..., 1]*self.direction
        progress = ball[..., 4]*self.direction
        # Advancing along the boards can still take the ball farther from
        # the goal mouth. Measure horizontal distance to the nearest opening.
        distance = torch.hypot((ball[..., 0].abs()-810.).relu(), (5120.-y).relu())
        offset = ball[..., :3]-car[..., :3]
        gap = offset.norm(dim=-1)
        relative = ball[..., 3:6]-car[..., 3:6]
        high = car[..., 2] >= 135.
        above = offset[..., 2] >= 35.
        # Match the Academy catch test. A short vertical bounce off the hood
        # is normal even when the car and ball are moving together.
        floor = (own & ground & (car[..., 2] < 45.) & (offset[..., :2].norm(dim=-1) < 98.)
                 & (ball[..., 2] >= 122.) & (ball[..., 2] < 215.) & (relative[..., :2].norm(dim=-1) < 320.)
                 & (progress > 260.) & (car[..., 4]*self.direction > 260.))
        airborne = (own & ~ground & high & above & (gap <= 445.) & (relative.norm(dim=-1) < 800.)
                    & (progress > 250.) & (car[..., 4]*self.direction > 0.))
        # Ground flicks require a controlled carry through takeoff. A Musty
        # can come straight off the wall or ceiling instead.
        loaded = lift & (self.ground >= 4) & (y-self.carry_start >= 75.)
        self.loaded.sub_(1).clamp_min_(0).masked_fill_(loaded, 13).mul_(own & ~ground)
        # A first-half touch cannot come from a second-half dodge.
        if first_dodge is not None and getattr(f, "touch_tick", None) is not None:
            dodge &= first_dodge | ~touch | (f.touch_tick > 4)
        self.flick.masked_fill_(dodge & (self.loaded > 0), 5)
        # Match the Academy's nose, roof and backflip torque checks.
        angle = x[..., 8]*1.6
        nose_down = ((angle.sin() < -.62) & (angle.cos()*(x[..., 9]*3.15).cos() < .12)
                     & (x[..., 2]*2050. >= 185.))
        self.musty.masked_fill_(dodge & nose_down & (pitch > .5) & (forward < -.6), 9)
        prior = x[..., 18:21]*6000.
        velocity = torch.stack((ball[..., 3]*self.direction, progress, ball[..., 5].expand_as(y)), -1)
        launch = ((self.flick > 0) & (ball[..., 5] > 240.) & (progress > 1150.)
                  & ((velocity-prior).norm(dim=-1) > 400.))
        backflip = ((self.musty > 0) & (progress > 900.) & (ball[..., 5] > 15.)
                    & (ball[..., 3:6].norm(dim=-1) > prior.norm(dim=-1)+380.))
        release = clean & ~ground & (quality > 0) & (launch | backflip)
        self.flick.sub_(1).clamp_min_(0).mul_(own & ~ground & ~touch)
        self.musty.sub_(1).clamp_min_(0).mul_(own & ~ground & ~touch)
        self.launch_y.copy_(torch.where(release, y, self.launch_y))
        self.launch_distance.copy_(torch.where(release, distance, self.launch_distance))
        # A single flick can strike twice across a decision boundary. Keep
        # the original launch point and deadline for that same-car follow-up.
        follow = clean & ~ground & (self.confirm == FLICK_WINDOW-1) & (progress > 900.)
        self.confirm.mul_(own & (~touch | follow) & (progress > 0.)).masked_fill_(release, FLICK_WINDOW)
        finish = (self.confirm > 0) & (y-self.launch_y >= 160.) & (distance < self.launch_distance)
        self.confirm.sub_(1).clamp_min_(0).masked_fill_(finish, 0)

        start = clean & ((floor & (self.ground == 0)) | (airborne & (self.air == 0)))
        self.carry_start.copy_(torch.where(start, y, self.carry_start))
        self.closest.copy_(torch.where(start, distance, self.closest))
        self.ground.copy_((self.ground+1)*(floor & ((self.ground > 0) | clean)))
        self.air.copy_((self.air+1)*(airborne & ((self.air > 0) | clean)))
        self.second.logical_or_(self.separated & clean).logical_and_(self.air > 0)
        self.separated.logical_or_((gap > 185.) & ~touch).logical_and_(self.air > 0)
        travel = y-self.carry_start
        rolling = (self.ground >= 4) & (travel >= 90.)
        flying = (self.air >= 6) & self.second & (travel >= 300.)
        advancing = distance < self.closest-8.
        self.closest.copy_(torch.minimum(distance, self.closest))

        # A bump requires a completed airborne carry, a clean release, then
        # an independent collision ahead of a live goal-bound ball.
        self.release.masked_fill_(flying & touch, 22).mul_(own & ~ground & (~touch | flying)
                                                         & (progress > 0.) & (gap < 1200.))
        lane = _lane(f.ball, self.sides).repeat_interleave(f.c//2, -1)
        # The collision occurs at the bumper, about 74 units in front of
        # the car origin. The ball can pass the origin during the impact.
        bumper = (car[..., 1]+74.*car[..., 10])*self.direction
        # A collision off to the side cannot clear the shot if the defender
        # could not even reach its line at maximum speed. Allow both bodies,
        # the ball radius and one sampling interval of timing uncertainty.
        cross = (bumper-y)/progress.clamp_min(1.)
        lane_x = ball[..., 0]+ball[..., 3]*cross
        reachable = (car[..., 0]-lane_x).abs() <= 300.+2300.*(cross+1./HZ)
        bump = ((self.release > 0) & self.clear & collision & ~touch & (car[..., 2] > 55.)
                & (bumper > y) & (gap > 185.) & (y > 2600.) & lane & reachable)
        self.release.sub_(1).clamp_min_(0).masked_fill_(bump, 0)
        self.clear.logical_or_((gap > 185.) & (offset[..., 2] > 80.)).logical_and_((self.release > 0) & ~touch)
        # Cap all skill points at .05 per uninterrupted involvement.
        carry = (.0005*rolling + .001*flying)*advancing
        self.budget.masked_fill_(~own | ((gap > 1200.) & (self.confirm == 0)), 0.)
        extra = .02*(finish | bump)
        points = torch.minimum((.03-self.budget).relu(), carry) + extra
        skill = torch.minimum((.05-self.budget).relu(), points)
        self.budget.add_(skill)
        trained = (self.approach > 0) | ((rolling | flying) & advancing) | finish | bump
        return movement, skill, 1.+.10*trained
