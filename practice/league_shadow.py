"""Read-only, short-horizon play comparison shared by the GPU and LAN viewers.

Only the current observation, pre-action representation and first command
are available. No future frames or realized rewards enter the ranking.
"""
import numpy as np

import league_tactics_cpu as tactics_cpu


PLAYS = 8
SLOTS = 6  # 200 ms at 30 Hz


def _contact_options(x, seq, names, ground, fuel, released):
    """Aim the nose through a contact point at the predicted meeting time."""
    # Use the driver's spin/bounce-aware unchallenged intercept. The shot
    # line is team relative, so a mirrored Orange car sees the same choice.
    eta = x[:, 21]*3.
    bx, by, height = (x[:, 22:25]*(4100., 5200., 2050.)).T
    dx, dy = bx-4100.*x[:, 0], by-5200.*x[:, 1]
    gap = np.hypot(dx, dy)
    usable = ground & (x[:, 13] < .5) & (eta > 0.) & (eta <= 1.2) & (gap > 150.) & (height < 310.)
    block = (x[:, 27] > .5) | ((by < -2200.) & (x[:, 19] < 0.))
    # A defender tries to send the rebound wide. A shooter aims inside
    # the near post rather than steering directly at a moving ball's center.
    side = np.where(np.abs(bx) > 180., np.sign(bx), np.where(dx >= 0., 1., -1.))
    gx = np.where(block, side*3750., np.clip(bx*.2, -480., 480.))-bx
    gy = np.where(block, -800., 5120.)-by
    length = np.hypot(gx, gy).clip(1.)
    line = usable & (block | ((by > -1000.) & (gx*dx+gy*dy > .4*length*gap)))
    # Approach behind the incoming ball. A steering angle alone does not
    # change the return; this proposal has to beat free driving in physics.
    ax, ay = dx-145.*gx/length, dy-145.*gy/length
    fx, fy = x[:, 6], x[:, 7]
    angle = np.arctan2(fx*ay-fy*ax, fx*ax+fy*ay)
    seq[line, 7, :, 1] = np.clip(3.5*angle[line], -1., 1.)[:, None]
    seq[line, 7, :, 6] = (fuel & (np.abs(angle) < .42) & (eta > .15))[line, None]
    names[line, 7] = np.where(block[line], "clear", "shoot")
    # Offer a directional dodge at contact instead of a vertical jump
    # when the ball is low and will arrive during the impulse.
    strike = (line & released & (np.abs(angle) < .34) & (height <= 185.) &
              (eta >= .14) & (eta <= .32))
    names[strike, 5] = "strike"
    seq[strike, 5, :, 1] = seq[strike, 7, :, 1]
    seq[strike, 5, :, 5] = (1., 1., 0., 0., 1., 0.)
    seq[strike, 5, 4, 2] = -1.
    seq[strike, 5, 4, 3] = np.clip(2.*angle[strike], -.75, .75)


def proposals(x, actions):
    """Keep the issued command as a reference and propose seven alternatives."""
    n = len(x)
    if (x.ndim != 2 or x.shape[1] < 97 or actions.shape != (n, 8) or not n or
            not np.isfinite(x).all() or not np.isfinite(actions).all() or
            (np.abs(actions) > 1).any() or (actions[:, 5:] < 0).any()):
        raise ValueError("Invalid shadow planning inputs")
    ground = x[:, 11] > .5
    air = ~ground
    fuel = x[:, 10] > .005
    released = x[:, -12] <= .5
    flip = (x[:, 12] > .5) & released
    # Aim the attacking option at a short lead on the ball in team coordinates.
    dx, dy = (x[:, 15:17]*(8200., 10400.)).T
    lead = np.clip(np.hypot(dx, dy)/2000., .05, .35)
    dx += x[:, 18]*6000.*lead
    dy += x[:, 19]*6000.*lead
    fx, fy = x[:, 6:8].T
    aim = np.clip(3.*np.arctan2(fx*dy-fy*dx, fx*dx+fy*dy), -1., 1.)
    turn = np.where(aim >= 0, 1., -1.)
    names = np.empty((n, PLAYS), dtype="<U10")
    seq = np.zeros((n, PLAYS, SLOTS, 8), dtype=np.float32)
    names[:, 0] = "driver"
    seq[:, 0] = actions[:, None]

    def put(index, kind, throttle=0., steer=0., pitch=0., yaw=0., roll=0.,
            jump=0., boost=0., slide=0.):
        names[:, index] = kind
        controls = (throttle, steer, pitch, yaw, roll, jump, boost, slide)
        seq[:, index] = np.stack(np.broadcast_arrays(x[:, 0], *controls)[1:], 1)[:, None]

    put(1, np.where(ground, "left", "turnLeft"), 1., -1.*ground, yaw=-1.*air)
    put(2, np.where(ground, "right", "turnRight"), 1., ground, yaw=air)
    put(3, np.where(ground, "press", "rise"), 1., ground*aim, pitch=air, boost=fuel)
    put(4, np.where(ground, "slow", "dive"), -1.*ground, ground*aim, pitch=-1.*air)
    put(5, np.where(ground, np.where(released, "jump", "coast"), "rollLeft"),
        ground & released, ground*aim*released, roll=-1.*air, jump=ground & released)
    put(6, np.where(ground, "slide", "rollRight"), ground, ground*turn, roll=air, slide=ground)
    put(7, np.where(ground, "straight", np.where(flip, "dodge", np.where(fuel, "boost", "coast"))),
        ground | flip | fuel, pitch=-1.*(air & flip), jump=air & flip, boost=air & ~flip & fuel)
    # Release the jump button during the prefix. A dodge is a short impulse.
    seq[:, 5, 4:, 5] = 0.
    seq[:, 7, 2:, (2, 5)] = 0.
    _contact_options(x, seq, names, ground, fuel, released)
    # Avoid duplicate plans at full lock, with an empty tank, or when the
    # driver is already executing one of these maneuvers.
    for i in range(1, PLAYS):
        same = (np.abs(seq[:, :i]-seq[:, i:i+1]) < 1e-5).all(axis=(-1, -2)).any(1)
        if same.any():
            names[same, i] = np.where(ground[same], "reverse", "rise")
            seq[same, i] = 0.
            seq[same, i, :, 0] = (-.65*ground[same])[:, None]
            seq[same, i, :, 1] = (turn[same]*(.3+.08*i)*ground[same])[:, None]
            seq[same, i, :, 2] = ((.3+.08*i)*air[same])[:, None]
    return names, seq


def alternatives(x, actions, learned):
    """Keep four varied reference maneuvers, plus up to three learned sequences."""
    names, seq = proposals(x, actions)
    if learned is not None:
        if (learned.shape != (len(x), 3, SLOTS, 8) or not np.isfinite(learned).all() or
                (np.abs(learned) > 1).any() or not np.isin(learned[..., 5:], (0, 1)).all()):
            raise ValueError("Invalid generated controls")
        for j, index in enumerate((1, 2, 4)):
            proposal = learned[:, j]
            distinct = (np.abs(seq-proposal[:, None]).max((-1, -2)) >= 1e-4).all(1)
            names[distinct, index] = "learned"
            seq[distinct, index] = proposal[distinct]
    return names, seq


def compare(x, actions, predict):
    names, seq = alternatives(x, actions, getattr(predict, "commands", None))
    motion, logits, *extra = predict(seq)
    if (motion.shape != (len(x), PLAYS, 3, 13) or logits.shape != (len(x), PLAYS, 3, 4)
            or not np.isfinite(motion).all() or not np.isfinite(logits).all()):
        raise ValueError("Invalid shadow forecasts")
    start = x[:, None, None, :3]*(4100., 5200., 2050.)
    car = start+2300.*motion[..., :3]
    ball = start+x[:, None, None, 15:18]*(8200., 10400., 2050.)+6000.*motion[..., 7:10]
    prob = np.exp(logits-logits.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)

    if (np.abs(car) > 50000).any() or (np.abs(ball) > 50000).any():
        raise ValueError("Unusable shadow trajectory")
    details = None
    if extra:
        gain, sigma, errors, delta, other = extra
        if not all(np.isfinite(v).all() for v in extra):
            raise ValueError("Invalid planner estimates")
        gain, sigma = gain.clip(-100., 100.), sigma.clip(0., 100.)
        # Option zero represents free driving in the comparison. Its visual
        # forecast holds the issued command because later controls are unknown.
        gain[:, 0] = sigma[:, 0] = 0.
        scores = (gain-.25*sigma).astype(float).clip(-100., 100.).round(4)
        if not predict.counts["ready"]:
            scores.fill(0.)
        details = gain, sigma, errors, delta, other
    else:
        scores = _legacy(ball, car, prob)
    return scores.argmax(1), seq, names, scores, ball, car, prob, details


def _legacy(ball, car, prob):
    """Older observer snapshots have no trained return estimator."""
    def near_net(y):
        distance = np.linalg.norm(ball-(0., y, 300.), axis=-1)
        return np.exp(-distance/1400.)

    progress = np.clip(ball[..., 1]/5200., -1., 1.)
    possession = prob[..., 1]+prob[..., 2]-prob[..., 3]
    support = np.exp(-np.linalg.norm(car-ball, axis=-1)/1600.)
    utility = (2.*near_net(5120.)-3.*near_net(-5120.)+.6*progress+
               .45*possession+.15*support)
    total = utility @ np.array([.45, .35, .20])
    return ((total-total[:, :1])*10.).round(4)


def frames(x, actions, side, updates, predict):
    """Serialize team-relative predictions in the same world frame as the pitch."""
    if side not in (0, 1) or updates < 1:
        raise ValueError("Expected a team and a trained world model")
    choice, seq, names, scores, ball, car, prob, details = compare(x, actions, predict)
    sign = (1-2*side, 1-2*side, 1)
    paths = [np.rint(v*sign).astype(int).tolist() for v in (ball, car)]
    touch = prob[:, :, 1].astype(float).round(5).tolist()
    controls = seq[:, :, 0].astype(float).round(5).tolist()
    rows = [dict(version=1, updates=int(updates), choice=int(best), options=[
        dict(kind=str(names[i, j]), score=float(scores[i, j]), action=controls[i][j],
             ball=paths[0][i][j], car=paths[1][i][j], touch=touch[i][j])
        for j in range(PLAYS)]) for i, best in enumerate(choice)]
    if details is not None:
        from league_world_cars_cpu import origins
        gain, sigma, errors, delta, other = details
        start, valid = origins(x)
        path = np.rint((start[:, None, :, None]+delta)*sign).astype(int)
        initial = np.rint(start*sign).astype(int).tolist()
        errors = np.rint(errors.clip(0, 50000)).astype(int)
        other = np.rint(other.clip(0, 50000)).astype(int).tolist()
        for i, row in enumerate(rows):
            row["learned"] = dict(predict.counts)
            slots = np.flatnonzero(valid[i]).tolist()
            for j, play in enumerate(row["options"]):
                play["forecast"] = dict(gain=round(float(gain[i, j]), 5),
                    sigma=round(float(sigma[i, j]), 5), ballError=errors[i, j, :, 0].tolist(),
                    carError=errors[i, j, :, 1].tolist(), others=[
                        dict(ally=k < 2, start=initial[i][k], path=path[i, j, k].tolist(),
                             error=other[i][j][k]) for k in slots])
    trace = getattr(predict, "trace", None)
    if trace is not None:
        _activity(rows, trace, choice, sign)
        if details is not None and "interaction.updates" in trace:
            _interactions(rows, trace, choice, sign, valid)
        if details is not None and "tactics" in trace:
            _tactics(rows, trace["tactics"], choice, sign, valid, ball, car)
    return rows


def _tactics(rows, trace, choice, sign, valid, ball, car):
    """Keep all eight alternatives, packing hidden layers for the selected play only."""
    from league_brain_activity import _pack
    updates, scene, states, raw = trace
    n = len(rows)
    if (type(updates) is not int or updates < tactics_cpu.WARMUP or
            scene.shape != (n*PLAYS, 192) or states.shape != (n*PLAYS, 4, 96) or
            raw.shape != (n*PLAYS, 4, 31)):
        raise ValueError("Invalid tactical activity")
    ids = np.arange(n)*PLAYS+choice
    # Gather a whole clip on device, with a single transfer for the new data.
    if isinstance(scene, np.ndarray):
        data = np.concatenate((scene[ids], states[ids].reshape(n, -1), raw.reshape(n, -1)), 1)
    else:
        import torch
        ids = torch.as_tensor(ids, device=scene.device)
        data = torch.cat((scene.index_select(0, ids), states.index_select(0, ids).flatten(1),
                          raw.reshape(n, -1)), 1).detach().cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite tactical activity")
    raw = data[:, 576:].reshape(n, PLAYS, 4, 31)
    activity = zip(_pack(data[:, :192], 0), _pack(data[:, 192:576], 0),
                   _pack(raw[np.arange(n), choice].reshape(n, -1), 0), strict=True)
    cars, balls, errors, *probs = tactics_cpu.decode(raw, ball, car, sign)
    first, second, possession, goal, opponents = (v.astype(float).round(5).tolist() for v in probs)
    for i, (row, net) in enumerate(zip(rows, activity, strict=True)):
        row["tacticalActivity"] = list(net)
        slots = np.flatnonzero(valid[i, 2:]).tolist()
        for j, play in enumerate(row["options"]):
            play["tactics"] = dict(updates=updates, horizons=[
                dict(ms=ms, car=cars[i, j, k].tolist(), ball=balls[i, j, k].tolist(),
                     carError=int(errors[i, j, k, 0]), ballError=int(errors[i, j, k, 1]),
                     first=first[i][j][k], second=second[i][j][k], possession=possession[i][j][k],
                     goal=goal[i][j][k], opponents=[opponents[i][j][k][s] for s in slots])
                for k, ms in enumerate((1000, 2000, 3000, 4000))])


# Inference-only telemetry for the selected proposal. The full eight paths
# remain available without sending eight copies of every layer to the UI.
ACTIVITY = ("scene", "cmd", "action", "states", "decoded", "read", "event", "contact",
            "redirect", "correction", "generate", "cars.scene", "cars.player", "cars.mix",
            "errors", "quality")
INTERACTION_ACTIVITY = (("scene", (64,)), ("player", (6, 64)), ("team", (6, 64)),
                        ("collision", (6, 3, 32)), ("events", (6, 3, 21)),
                        ("branches", (7, 64)), ("paths", (7, 3, 3)), ("odds", (7,)))


def _interactions(rows, trace, choice, sign, valid):
    """Pack the selected proposal only. Keep live seats in forecast.others order."""
    from league_brain_activity import _pack
    updates = trace["interaction.updates"]
    if type(updates) is not int or updates < 1:
        raise ValueError("Invalid interaction update count")
    n = len(rows)
    ids = np.arange(n)*PLAYS+choice
    parts = []
    for key, shape in INTERACTION_ACTIVITY:
        layer = trace.get("interaction."+key)
        if getattr(layer, "shape", None) != (n*PLAYS, *shape):
            raise ValueError("Invalid interaction activity "+key)
        parts.append(layer)
    # A single device transfer for all new channels across the whole clip.
    if isinstance(parts[0], np.ndarray):
        values = np.concatenate([v[ids].reshape(n, -1) for v in parts], axis=1)
    else:
        import torch
        ids = torch.as_tensor(ids, device=parts[0].device)
        values = torch.cat([v.index_select(0, ids).flatten(1) for v in parts], 1).detach().cpu().numpy()
    if values.shape != (n, 2304) or not np.isfinite(values).all():
        raise ValueError("Invalid interaction activity")
    start = 0
    layers = {}
    for key, shape in INTERACTION_ACTIVITY:
        end = start+int(np.prod(shape))
        layers[key] = values[:, start:end].reshape(n, *shape)
        start = end
    odds = layers["odds"]
    paths = layers["paths"]
    if (np.abs(paths).max() > 50000 or (odds < 0.).any() or (odds > 1.).any()
            or (odds[:, 2:][~valid] > 1e-6).any() or (np.abs(odds.sum(1)-1.) > 1e-5).any()):
        raise ValueError("Invalid interaction branches")
    # First event by one second, including the 200 ms control prefix. Behaviors
    # are independent. Only first-touch odds form a probability distribution.
    behavior = 1./(1.+np.exp(-np.clip(layers["events"][:, :, 1, :5], -80., 80.)))
    players = np.concatenate((behavior, odds[:, 1:, None]), -1).astype(float).round(5)
    probabilities = odds.astype(float).round(5)
    absolute = np.rint(paths*sign).astype(int)
    # Use field units for packed activations so 3D predictions don't all saturate.
    paths /= (4100., 5200., 2050.)
    for i, (row, net) in enumerate(zip(rows, _pack(values, 0), strict=True)):
        slots = [0, *(np.flatnonzero(valid[i])+1).tolist()]
        row["interactions"] = dict(version=1, updates=updates, network=net,
            players=players[i, slots].tolist(), futures=[
                dict(p=float(probabilities[i, j]), path=absolute[i, j].tolist())
                for j in (0, *(k+1 for k in slots))])


def _activity(rows, trace, choice, sign):
    from league_brain_activity import _pack
    ids = np.arange(len(rows))*PLAYS+choice
    if isinstance(trace["scene"], np.ndarray):
        values = np.concatenate([(trace[k] if k == "generate" else trace[k][ids]).reshape(len(rows), -1)
                                 for k in ACTIVITY], 1)
        hits = trace["contact"]
    else:
        import torch
        ids = torch.as_tensor(ids, device=trace["scene"].device)
        values = torch.cat([(trace[k] if k == "generate" else trace[k].index_select(0, ids)).flatten(1)
                            for k in ACTIVITY], 1).detach().cpu().numpy()
        hits = trace["contact"].detach().cpu().numpy()
    if values.shape != (len(rows), 3453) or not np.isfinite(values).all() or not np.isfinite(hits).all():
        raise ValueError("Invalid world activity")
    # The one-second contact forecast includes the opening 200 ms. Unlike
    # later-touch odds it describes the first impulse from this exact frame.
    hit = hits[:, 1].reshape(len(rows), PLAYS, 8)
    p = np.exp(hit[..., :4]-hit[..., :4].max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    velocity = np.rint(hit[..., 5:]*6000.*sign).astype(int).tolist()
    for i, (row, net) in enumerate(zip(rows, _pack(values, 0), strict=True)):
        row["network"] = net
        for j, play in enumerate(row["options"]):
            play["impact"] = dict(touch=p[i, j].astype(float).round(5).tolist(),
                                  ms=round(float(hit[i, j, 4])*1000), velocity=velocity[i][j])
    if "blend" in trace:
        weights = trace["blend"][:, 1]
        if not isinstance(weights, np.ndarray):
            weights = weights.detach().cpu().numpy()
        weights = weights.reshape(len(rows), PLAYS, 3)
        for row, values in zip(rows, weights.astype(float).round(5).tolist(), strict=True):
            for option, blend in zip(row["options"], values, strict=True):
                option["blend"] = blend


def predictor(world, x, hidden, *, capture=False):
    """Batch all eight choices on the trainer device. LAN uses its NumPy mirror."""
    import torch

    trace = {} if capture and world.planner.forecast_updates else None

    def observe(key):
        def record(module, inputs, value):
            trace[key] = torch.nn.functional.silu(value) if key.startswith("cars.") else value
        return record

    @torch.no_grad()
    def predict(seq):
        commands = torch.as_tensor(seq, device=x.device).flatten(0, 1)
        sx, sh = x.repeat_interleave(PLAYS, 0), hidden.repeat_interleave(PLAYS, 0)
        if hasattr(predict, "commands"):
            driver = commands[::PLAYS, 0].repeat_interleave(PLAYS, 0)
            model = world.planner.model
            handles = []
            try:
                if trace is not None:
                    for key in ("errors", "quality", "cars.scene", "cars.player", "cars.mix"):
                        layer = model.get_submodule(key)
                        handles.append((layer[1] if key in ("errors", "quality") else layer)
                                       .register_forward_hook(observe(key)))
                other = model.cars(sx, sh, commands)[:2]
                outputs = world.forecast(sx, sh, commands, trace=trace, other=other)
                tactics = getattr(world, "tactics", None)
                if trace is not None and tactics is not None and tactics.updates >= tactics_cpu.WARMUP:
                    trace["tactics"] = (tactics.updates, *tactics.model(sx, sh, commands, *outputs))
                outputs += model.forecast(sx, sh, driver, commands, outputs, other=other)
            finally:
                for handle in handles:
                    handle.remove()
        else:
            outputs = world.forecast(sx, sh, commands, trace=trace)
        return tuple(y.unflatten(0, (len(x), PLAYS)).cpu().numpy() for y in outputs)
    if world.planner.forecast_updates:
        with torch.no_grad():
            model = world.planner.model
            handle = model.generate[1].register_forward_hook(observe("generate")) if trace is not None else None
            try:
                predict.commands = model.commands(x, hidden).cpu().numpy()
            finally:
                if handle is not None:
                    handle.remove()
            predict.trace = trace
            predict.counts = world.planner.counts()
    return predict


def rank(world, x, hidden, actions):
    """Freeze the pick and every proposal before the simulation advances."""
    import torch
    choice, seq, *_ = compare(x.detach().cpu().numpy(), actions.detach().cpu().numpy(),
                              predictor(world, x, hidden))
    return (torch.as_tensor(choice, dtype=torch.long, device=x.device),
            torch.as_tensor(seq, device=x.device))


def select(world, x, hidden, actions):
    """Return a proposal only to the independent physics comparison."""
    import torch
    choice, seq = rank(world, x, hidden, actions)
    return choice, seq[torch.arange(len(x), device=x.device), choice]
