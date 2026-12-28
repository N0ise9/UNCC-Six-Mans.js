"""Ephemeral dashboard clips, independent of the policy's observations and memory."""
from math import hypot

import numpy as np

from academy_feedback import requirements


class Recording:
    """One existing 15 Hz simulation, up to nine seconds plus the initial pose."""

    def __init__(self, size, *, pinch=None):
        self.data = np.empty((136, 3 + 2*size*10 + 8), dtype=np.float32)
        self.count = 0
        self.pinch = dict(speeds=[]) if pinch else None
        if pinch == "kuxir":
            self.pinch.update(horizontal=True, scored=False)
        self.shot = None
        self.air_bump = None
        self.pass_failure = ""
        self.receiver_slot = None

    def observe_air_bump(self, task, frame):
        """Attach only instructor-independent events confirmed by the live drill."""
        carry = getattr(task, "carry", None)
        if carry is None:
            return
        if self.air_bump is None:
            self.air_bump = dict(keeperSlot=task.rival, touches=[])
        events = self.air_bump
        # add() already stored the interval's ending pose. A contact that
        # spans multiple decisions is only one touch in the drill.
        if frame.touched and carry.count > len(events["touches"]):
            events["touches"].append(self.count-1)
        if carry.released:
            events.setdefault("release", self.count-1)
        else:
            # A later controlled touch can start another carry phase.
            events.pop("release", None)
        if task.other is not None and "bump" not in events:
            events["bump"] = self.count-1
        if carry.failure:
            events["failure"] = carry.failure
        # A live goal can stop physics before all eight ticks have elapsed.
        events["seconds"] = frame.time
        events["scored"] = bool(frame.scores[frame.me.team])

    def finish_shot(self, flight, reason, kind=None):
        # The isolated physics check continues past the last decision.
        # Keep its samples apart from the observed car poses and controls.
        if flight.path:
            self.shot = dict(scored=flight.scored, reason=reason, seconds=flight.seconds,
                             points=[[round(v, 1) for v in p] for p in flight.path])
            if kind:
                self.shot.update(kind=kind, met=flight.direct and not reason)

    def add(self, frames, command):
        if self.count < len(self.data):
            if self.pinch is not None:
                # Use the same post-step ball velocity as the drill.
                # Differencing positions would average across the collision.
                f = frames[0]
                velocity = f.velocity
                if self.pinch.get("horizontal"):
                    # Height cannot help a Kuxir hit meet either speed gate.
                    velocity = velocity[:2]
                    self.pinch["scored"] = bool(f.scores[f.me.team])
                self.pinch["speeds"].append(hypot(*velocity))
                self.pinch["seconds"] = f.time
            row = list(frames[0].ball)
            for frame in frames:
                car = frame.me
                row.extend((*car.pos, car.yaw, car.pitch, car.roll, hypot(*car.vel), car.boost,
                            frame.touched, car.demolished))
            row.extend((command.throttle, command.steer, command.pitch, command.yaw, command.roll,
                        command.jump, command.boost, command.handbrake))
            self.data[self.count] = row
        self.count += 1

    def finished(self):
        # Never show a partial clip as the outcome of a longer attempt.
        if 2 <= self.count <= len(self.data):
            rows = self.data[:self.count]
            if np.isfinite(rows).all():
                return rows
        return None


def failures(skill, stage, row):
    if not row["success"]:
        # The other requirements are only scored on completed maneuvers.
        return ["completion"]
    checks = requirements(skill, stage, row["error"], row["seconds"], row["efficiency"], row["stability"])
    return [name for name, met in checks.items() if not met]


def frames(data):
    """Expand only the two selected recordings, rounding display coordinates only."""
    result = []
    for row in data.tolist():
        frame = [[round(n, 1) for n in row[:3]]]
        for i in range(3, len(row)-8, 10):
            x, y, z, yaw, pitch, roll, speed, boost, touched, demolished = row[i:i+10]
            frame.append([round(x, 1), round(y, 1), round(z, 1), round(yaw, 4), round(pitch, 4),
                          round(roll, 4), round(speed, 1), round(boost, 1), int(touched), int(demolished)])
        frame.append([*(round(n, 4) for n in row[-8:-3]), *(int(n) for n in row[-3:])])
        result.append(frame)
    return result
