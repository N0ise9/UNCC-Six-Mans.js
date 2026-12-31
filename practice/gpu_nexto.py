"""Device-resident observations for the verified local Nexto opponent."""

import torch

from gpu_observations import PADS
from neural_sparring import _opponent
from policy import HOME


class Views:
    """Prepare fixed rosters before capture. Seats index flattened field-major cars."""

    def __init__(self, fields, seats, *, folder=None):
        self.device = device = torch.device(fields.device)
        self.n, self.c = fields.n, fields.c
        if self.c not in (2, 4, 6):
            raise ValueError("Expected two equal teams of 1, 2 or 3 cars")
        seats = torch.as_tensor(seats)
        if seats.ndim != 1 or seats.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a one-dimensional integer seat list")
        if seats.device.type == "cpu" and ((seats < 0) | (seats >= self.n * self.c)).any():
            raise ValueError("Seat outside the field batch")
        indices = seats.to(device=device, dtype=torch.long)
        self.rows = indices.numel()
        self.fields = indices // self.c
        slot = indices % self.c
        size = self.c // 2
        # Match CPU seat_order after converting from alternating cars to
        # contiguous Blue/Orange teams. Preserve teammate and opponent order.
        order = []
        for i in range(self.c):
            allies = [j for j in range(self.c) if i != j and i // size == j // size]
            rivals = [j for j in range(self.c) if i // size != j // size]
            order.append([i, *allies, *rivals])
        local = torch.tensor(order, device=device).index_select(0, slot)
        self.order = (self.fields[:, None] * self.c + local).flatten()

        module = _opponent(HOME / "sparring" / "nexto" if folder is None else folder)[0]
        builder = module.NextoObsBuilder()
        # Match nexto_source.pad_values even where the published
        # location is rounded differently from the native pad center.
        native = {(x, round(y / 10), i >= 28): i for i, (x, y) in enumerate(PADS)}
        pad_order = [native[round(x), round(y / 10), z > 72]
                     for x, y, z in builder._boost_locations]
        if sorted(pad_order) != list(range(34)):
            raise ValueError("Unrecognized Nexto boost pad layout")
        self.pads = torch.tensor(pad_order, device=device)
        base = torch.zeros(1, self.c + 35, 24, dtype=torch.float32)
        base[0, 0, 0] = 1.
        base[0, :size, 1] = 1.
        base[0, size:self.c, 2] = 1.
        base[0, self.c, 3] = 1.
        refills = base[0, self.c + 1:]
        refills[:, 4] = 1.
        refills[:, 5:8] = torch.as_tensor(builder._boost_locations)
        refills[:, 20] = torch.as_tensor(.12 + .88 * builder._boost_types)
        self.base = base.to(device)
        scale = torch.as_tensor(1. / builder._norm, dtype=torch.float32)
        invert = torch.as_tensor(builder._invert, dtype=torch.float32)
        sides = torch.stack((scale, scale * invert)).to(device)
        self.scale = sides.index_select(0, slot // size)[:, None]
        self.mask = self.base.new_zeros(self.rows, self.c + 35)

    def __call__(self, cars, ball, pads, previous):
        if (cars.shape != (self.n, self.c, 19) or ball.shape != (self.n, 9)
                or pads.shape != (self.n, 34) or previous.shape != (self.rows, 8)):
            raise ValueError("Unexpected Nexto input shape")
        roster = cars.flatten(0, 1).index_select(0, self.order).view(self.rows, self.c, 19)
        balls = ball.index_select(0, self.fields)
        entities = self.base.expand(self.rows, -1, -1).clone()
        players = entities[:, :self.c]
        players[..., 5:11] = roster[..., :6]
        players[..., 11:17] = roster[..., 9:15]
        players[..., 17:20] = roster[..., 6:9]
        players[..., 20] = roster[..., 15] / 100.
        players[..., 21] = roster[..., 18]
        players[..., 22:24] = roster[..., 16:18]
        entities[:, self.c, 5:11] = balls[:, :6]
        entities[:, self.c, 17:20] = balls[:, 6:9]
        active = pads.index_select(0, self.fields).index_select(1, self.pads) <= 0
        entities[:, self.c + 1:, 21] = active
        entities.mul_(self.scale)
        # Query stays in team coordinates. Only the entity positions are
        # translated. All five xyz vectors rotate into the driver's heading.
        query = torch.cat((entities[:, :1], previous[:, None]), dim=-1)
        entities[..., 5:8].sub_(query[..., 5:8])
        angle = torch.atan2(query[..., 11], query[..., 12])[..., None]
        cosine, sine = angle.cos(), angle.sin()
        x, y = entities[..., 5:20:3], entities[..., 6:20:3]
        right, ahead = cosine * x - sine * y, sine * x + cosine * y
        x.copy_(right)
        y.copy_(ahead)
        return query, entities, self.mask
