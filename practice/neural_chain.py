"""Offline ground dash chain for low-boost races in a clear lane."""
from arena import Controls


class Chain:
    """Two accelerating forward dodges linked by a brief wheel reset."""

    def __init__(self, slot):
        self.slot = slot
        self.closed = self.launched = self.reloaded = self.held = False
        self.dashes = 0
        self.last_dash = -1.

    def action(self, frame, phase):
        car = frame.me
        # Pitch back for a rear-wheel landing. After the first dodge,
        # counter the pitch through touchdown so the rear wheels lift
        # briefly. The second input uses that reset without another launch.
        lift = 0 <= phase < 4 or self.dashes == 1 and frame.time - self.last_dash < .12
        descending = not car.grounded and car.vel[2] < -32 and frame.flip_available
        dash = descending and (
            self.dashes == 0 and car.pos[2] < 65 and car.pitch > .35
            or self.dashes == 1 and self.reloaded and car.pos[2] < 32)
        return Controls(throttle=1., jump=phase == 0 or bool(dash), pitch=-1. if dash else float(lift))

    def step(self, sim, before, after, command, done):
        """Verify both impulses and the intervening reset before checking the race."""
        old, car = before.me, after.me
        native = sim._cars[self.slot].get_state()
        pressed = command.jump and not self.held
        self.held = command.jump
        if (self.closed or done or command.boost or car.demolished or after.touched
                or native.car_contact_cooldown_timer > 0
                or self.dashes and after.time - self.last_dash > .55):
            self.closed = True
            return 0., False
        if not self.launched:
            self.launched = pressed and old.grounded and not car.grounded and native.has_jumped
            self.closed = not self.launched
            return 0., False
        if pressed:
            # The final dodge can land within one 15 Hz action. Its flip flag
            # clears on landing. Require a fresh forward impulse even when
            # the simulator retains the previous dodge's torque.
            gain = (car.vel[1] - old.vel[1]) * car.direction
            if (old.grounded or not before.flip_available or old.pos[2] > 70 or old.vel[2] >= 0
                    or command.pitch > -.5 or command.yaw or command.roll or gain < 240
                    or native.flip_rel_torque.y < .5 or not (native.has_flipped or car.grounded)
                    or self.dashes == 0 and old.pitch < .35
                    or self.dashes and (not self.reloaded or old.pos[2] > 35)):
                self.closed = True
                return 0., False
            self.dashes += 1
            self.last_dash = after.time
        if self.dashes == 1 and native.got_flip_reset() and any(native.wheels_with_contact):
            self.reloaded = True
        landed = (self.dashes == 2 and car.grounded and car.pos[2] < 32
                  and abs(car.pitch) < .16 and car.vel[1] * car.direction > 1880)
        self.closed = landed
        return 0., landed
