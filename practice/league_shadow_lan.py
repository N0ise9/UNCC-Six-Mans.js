"""Read-only world predictions for the LAN Brain writer. No Torch on LAN."""
from io import BytesIO
from math import prod
from os import replace
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED

import numpy as np

import league_interactions_cpu as interaction_model
import league_planner_cpu as advisor
import league_tactics_cpu as tactics_cpu
from league_large_cpu import Policy, WIDTH
from match_exchange import values
from match_policy import BASE_WIDTH


FILE = "brain-shadow.npz"
VERSION = 1
_BLENDED_VERSION = 3
_INTERACTION_VERSION = 4
_TACTICAL_VERSION = 5
_MAX_BYTES = 24*1024*1024
_SECONDS = np.array([.4, 1., 2.], np.float32).reshape(1, 3, 1)
_SHAPES = {
    "seconds": _SECONDS.shape, "time": (3, 128),
    "scene.weight": (192, WIDTH+97), "scene.bias": (192,),
    "controls.0.weight": (128, 96), "controls.0.bias": (128,),
    "controls.2.weight": (128, 128), "controls.2.bias": (128,),
    "advance.weight_ih": (576, 128), "advance.bias_ih": (576,),
    "advance.weight_hh": (576, 192), "advance.bias_hh": (576,),
    "read.0.weight": (128, 192), "read.0.bias": (128,),
    "read.2.weight": (17, 128), "read.2.bias": (17,),
}
_IMPACT = {
    "impact.event.0.weight": (96, 341), "impact.event.0.bias": (96,),
    "impact.event.2.weight": (8, 96), "impact.event.2.bias": (8,),
    "impact.path.0.weight": (64, 200), "impact.path.0.bias": (64,),
    "impact.path.2.weight": (6, 64), "impact.path.2.bias": (6,),
}
_BLENDER = {"0.weight": (16, 24), "0.bias": (16,), "2.weight": (3, 16), "2.bias": (3,)}


def _validate(weights):
    shapes = {**_SHAPES, **_IMPACT} if set(weights) & set(_IMPACT) else _SHAPES
    if set(weights) != set(shapes):
        raise ValueError("Incomplete world projection")
    for key, shape in shapes.items():
        value = weights[key]
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid world parameter "+key)
    if not np.array_equal(weights["seconds"], _SECONDS):
        raise ValueError("Incompatible forecast horizons")


def _validate_planner(weights):
    # Legacy observers have a narrower scorer without the geometry features.
    layer = weights.get("quality.0.weight")
    shapes = advisor.shapes(legacy=layer is not None and layer.shape[1:] == (advisor.OLD_WIDTH,))
    if set(weights) != set(shapes) or any(
            value.dtype != np.float32 or value.shape != shapes[key] or not np.isfinite(value).all()
            for key, value in weights.items()):
        raise ValueError("Invalid planner weights")


def _validate_blend(dynamics, baseline, blender):
    _validate(baseline)
    if not set(_IMPACT) <= dynamics.keys() or baseline.keys() != dynamics.keys():
        raise ValueError("Blended projection requires two impact models")
    if blender.keys() != _BLENDER.keys() or any(
            value.dtype != np.float32 or value.shape != _BLENDER[key] or not np.isfinite(value).all()
            for key, value in blender.items()):
        raise ValueError("Invalid ball blender weights")


def _validate_interactions(weights):
    shapes = interaction_model.SHAPES
    if (weights.keys() != shapes.keys() or any(
            v.dtype != np.float32 or v.shape != shapes[k] or not np.isfinite(v).all()
            for k, v in weights.items()) or (weights["trust"] < 0.).any() or (weights["trust"] > 1.).any()):
        raise ValueError("Invalid interaction weights")


def _validate_tactics(weights):
    shapes = tactics_cpu.SHAPES
    if weights.keys() != shapes.keys() or any(
            v.dtype != np.float32 or v.shape != shapes[k] or not np.isfinite(v).all()
            for k, v in weights.items()):
        raise ValueError("Invalid tactical weights")


def publish(home, student, world):
    """Learner side only. Pair the world with its own encoder in one atomic write."""
    path = home/"match"/FILE
    try:
        if world is None or student is None or not world.counts["updates"]:
            path.unlink(missing_ok=True)
            return False
        updates = world.counts["updates"]
        packet = student.model.export()
        if (type(updates) is not int or not 0 < updates < 2**63 or packet["version"] != 3
                or packet["name"] != Policy.name):
            path.unlink(missing_ok=True)
            return False
        policy = Policy(packet)
        dynamics = {k: v.detach().cpu().numpy() for k, v in world.models[0].state_dict().items()}
        _validate(dynamics)
        header = np.asarray([VERSION, packet["version"], updates], np.int64)
        arrays = {"policy."+k: v for k, v in policy.w.items()}
        arrays.update({"world."+k: v for k, v in dynamics.items()})
        planner = getattr(world, "planner", None)
        if planner is not None and planner.forecast_updates:
            weights = {k: v.detach().cpu().numpy() for k, v in planner.model.state_dict().items()}
            _validate_planner(weights)
            arrays.update({"planner."+k: v for k, v in weights.items()})
            header = np.asarray([2, packet["version"], updates, planner.updates, planner.groups], np.int64)
        blender = getattr(world, "blender", None)
        if blender is not None:
            baseline = {k: v.detach().cpu().numpy() for k, v in world.models[1].state_dict().items()}
            weights = {k: v.detach().cpu().numpy() for k, v in blender.model.state_dict().items()}
            _validate_blend(dynamics, baseline, weights)
            arrays.update({"baseline."+k: v for k, v in baseline.items()})
            arrays.update({"blender."+k: v for k, v in weights.items()})
            header[0] = _BLENDED_VERSION
        interactions = getattr(world, "interactions", None)
        if interactions is not None and interactions.updates:
            # The contact branches require the paired ball and player forecasts.
            if (len(header) != 5 or header[0] != _BLENDED_VERSION
                    or type(interactions.updates) is not int or not 0 < interactions.updates < 2**63):
                raise ValueError("Incomplete interaction observer")
            weights = {k: v.detach().cpu().numpy() for k, v in interactions.model.state_dict().items()}
            _validate_interactions(weights)
            arrays.update({"interactions."+k: v for k, v in weights.items()})
            header = np.asarray([_INTERACTION_VERSION, *header[1:], interactions.updates], np.int64)
        tactics = getattr(world, "tactics", None)
        if tactics is not None and tactics.updates >= tactics_cpu.WARMUP:
            if (len(header) < 5 or header[0] not in (_BLENDED_VERSION, _INTERACTION_VERSION)
                    or type(tactics.updates) is not int or tactics.updates >= 2**63):
                raise ValueError("Incomplete tactical observer")
            weights = {k: v.detach().cpu().numpy() for k, v in tactics.model.state_dict().items()}
            _validate_tactics(weights)
            arrays.update({"tactics."+k: v for k, v in weights.items()})
            # A pre-interaction observer can still supply the blended path.
            steps = header[5] if len(header) == 6 else 0
            header = np.asarray([_TACTICAL_VERSION, *header[1:5], steps, tactics.updates], np.int64)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                np.savez(handle, allow_pickle=False, header=header, **arrays)
                if handle.tell() > _MAX_BYTES:
                    raise ValueError("Observer exceeds the LAN snapshot budget")
            replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return True
    except OSError:
        return False  # A busy publication leaves the previous complete pair intact.
    except (ValueError, AttributeError, KeyError, IndexError, TypeError, RuntimeError):
        # Never represent a previous observer as the current one after an
        # incompatible model upgrade or a failed numeric validation.
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _load(path):
    # Release the Windows handle before decoding. Only accept bounded,
    # uncompressed numeric arrays with complete names and exact layer shapes.
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES+1)
    if len(data) > _MAX_BYTES or not data.startswith(b"PK\x03\x04"):
        raise ValueError("Invalid observer archive")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        files = archive.zip.infolist()
        if (len(files) > 120+len(_IMPACT)+len(interaction_model.SHAPES)+len(tactics_cpu.SHAPES)
                or len(set(archive.files)) != len(files)
                or any(f.compress_type != ZIP_STORED or not f.filename.endswith(".npy") for f in files)
                or sum(f.file_size for f in files) > _MAX_BYTES):
            raise ValueError("Invalid observer files")
        # NumPy may allocate from a claimed shape before reaching a short
        # member's EOF. Check every header against actual bytes first.
        for member in files:
            with archive.zip.open(member) as part:
                if np.lib.format.read_magic(part) != (1, 0):
                    raise ValueError("Unexpected observer array version")
                shape, _, dtype = np.lib.format.read_array_header_1_0(part)
                if (dtype not in (np.float32, np.int64) or not 1 <= len(shape) <= 3
                        or min(shape) < 1 or prod(shape)*dtype.itemsize != member.file_size-part.tell()):
                    raise ValueError("Invalid observer array extent")
        header = archive["header"]
        versions = {3: (VERSION, _BLENDED_VERSION), 5: (2, _BLENDED_VERSION),
                    6: (_INTERACTION_VERSION,), 7: (_TACTICAL_VERSION,)}
        if (header.dtype != np.int64 or header.ndim != 1 or header.size not in versions
                or header[0] not in versions[header.size]
                or (header[3:] < 0).any()
                or (header.size == 6 and not header[5])
                or (header.size == 7 and header[6] < tactics_cpu.WARMUP)
                or header[1] != 3 or header[2] <= 0):
            raise ValueError("Incompatible observer version")
        policy = {k[7:]: archive[k] for k in archive.files if k.startswith("policy.")}
        world = {k[6:]: archive[k] for k in archive.files if k.startswith("world.")}
        planner = {k[8:]: archive[k] for k in archive.files if k.startswith("planner.")}
        baseline = {k[9:]: archive[k] for k in archive.files if k.startswith("baseline.")}
        blender = {k[8:]: archive[k] for k in archive.files if k.startswith("blender.")}
        interactions = {k[13:]: archive[k] for k in archive.files if k.startswith("interactions.")}
        tactics = {k[8:]: archive[k] for k in archive.files if k.startswith("tactics.")}
        if len(header) >= 5:
            _validate_planner(planner)
        _validate(world)
        if header[0] in (_BLENDED_VERSION, _INTERACTION_VERSION, _TACTICAL_VERSION):
            _validate_blend(world, baseline, blender)
        elif baseline or blender:
            raise ValueError("Unexpected legacy blend weights")
        if len(header) >= 6 and header[5]:
            _validate_interactions(interactions)
        elif interactions:
            raise ValueError("Unexpected legacy interaction weights")
        if header[0] == _TACTICAL_VERSION:
            _validate_tactics(tactics)
        elif tactics:
            raise ValueError("Unexpected legacy tactical weights")
        fields = len(policy)+len(world)+len(planner)+len(baseline)+len(blender)+len(interactions)+len(tactics)+1
        if bool(planner) != (len(header) >= 5) or fields != len(files):
            raise ValueError("Unexpected observer field")
    for group in (world, planner, baseline, blender, interactions, tactics):
        for value in group.values():
            value.flags.writeable = False
    encoder = Policy(dict(name=Policy.name, version=int(header[1]), weights=policy))
    counts = advisor.counts(*map(int, header[3:5])) if planner else None
    pair = int(header[2]), encoder, world
    if tactics:
        return (*pair, planner, counts, baseline, blender, interactions or None, int(header[5]),
                tactics, int(header[6]))
    if interactions:
        return (*pair, planner, counts, baseline, blender, interactions, int(header[5]))
    if blender:
        return (*pair, planner or None, counts, baseline, blender)
    return (*pair, planner, counts) if planner else pair


def _sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x, -80., 80.)))


def _predict(weights, x, hidden, commands, *, trace=None):
    """Mirror Dynamics.forward for one watched car and its candidate prefixes."""
    def linear(name, inputs):
        return inputs @ weights[name+".weight"].T + weights[name+".bias"]

    def block(name, inputs, key):
        y = linear(name+".0", inputs)
        h = y*_sigmoid(y)
        if trace is not None:
            trace[key] = h
        return linear(name+".2", h)

    def gates(suffix, inputs):
        z = inputs @ weights["advance.weight_"+suffix].T + weights["advance.bias_"+suffix]
        return np.split(z, 3, axis=-1)

    state = np.tanh(linear("scene", np.concatenate((hidden, x[:97]))))
    prefix = np.concatenate((np.nan_to_num(commands), np.isfinite(commands)), -1)
    action = block("controls", prefix.reshape(-1, 96), "cmd")
    if trace is not None:
        trace.update(scene=np.broadcast_to(state, (len(action), len(state))), action=action)
    states = []
    for i, token in enumerate(weights["time"]):
        ir, iz, candidate = gates("ih", action+token if i == 0 else token)
        hr, hz, recurrent = gates("hh", state)
        new = np.tanh(candidate+_sigmoid(ir+hr)*recurrent)
        state = new+_sigmoid(iz+hz)*(state-new)
        states.append(state)
    states = np.stack(states, 1)
    y = block("read", states, "decoded")
    if "impact.event.0.weight" in weights:
        features = np.concatenate((np.broadcast_to(x[:21], (len(action), 21)), action), 1)
        context = np.broadcast_to(features[:, None], (len(action), 3, 149))
        raw = block("impact.event", np.concatenate((states, context), -1), "event")
        prob = np.exp(raw[..., :4]-raw[..., :4].max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        res = np.concatenate((_sigmoid(raw[..., 4:5]), np.tanh(raw[..., 5:])), -1)
        h = block("impact.path", np.concatenate((states, prob, res), -1), "redirect")
        correction = np.tanh(h)*(1.-prob[..., :1])
        if trace is not None:
            trace.update(states=states, read=y.copy(), correction=correction,
                         contact=np.concatenate((raw[..., :4], res), -1))
        y[..., 7:13] += correction
    y[..., :3] = (x[3:6]+y[..., :3])*weights["seconds"]
    y[..., 7:10] = (x[18:21]+y[..., 7:10])*weights["seconds"]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite observer prediction")
    return y[None, ..., :13], y[None, ..., 13:]


def _forecast(world, baseline, blender, x, hidden, commands, *, trace=None, other=None):
    """Mirror World.forecast while keeping the action model's activity for Brain."""
    if blender is None:
        return _predict(world, x, hidden, commands, trace=trace)
    from league_ball_flight import combine_numpy
    if trace is None:
        trace = {}
    motion, logits = _predict(world, x, hidden, commands, trace=trace)
    # Every proposal shares the same initial state and zero-input forecast.
    base, _ = _predict(baseline, x, hidden, np.zeros_like(commands[:, :1]))
    blended = combine_numpy(blender, x, motion[0], np.broadcast_to(base[0], motion[0].shape),
                            trace["contact"], trace=trace, other=other).astype(np.float32, copy=False)
    if blended.shape != motion[0].shape or not np.isfinite(blended).all():
        raise ValueError("Invalid blended forecast")
    return blended[None], logits


class Observer:
    """Owned by one writer. Never fall back to an older pair after a replacement."""

    def __init__(self, folder):
        self.path = folder/FILE
        self.stamp = self.pair = None

    def frame(self, x, history, command, side):
        if history is None or x[BASE_WIDTH+36] or not x[BASE_WIDTH+37]:
            return None  # The watched car must be present and active.
        try:
            info = self.path.lstat()
            if not S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_BYTES:
                raise ValueError("Observer unavailable")
        except (OSError, ValueError):
            self.stamp = self.pair = None
            return None
        stamp = info.st_ino, info.st_mtime_ns, info.st_size
        if stamp != self.stamp:
            self.pair = None
            self.stamp = stamp
            try:
                self.pair = _load(self.path)
            except OSError:
                self.stamp = None  # A busy file is retryable on a later sample.
                return None
        if self.pair is None:
            return None
        from league_shadow import frames
        updates, policy, world, *extra = self.pair
        planner, counts = extra[:2] if extra else (None, None)
        baseline, blender = extra[2:4] if len(extra) >= 4 else (None, None)
        interactions, steps = extra[4:6] if len(extra) >= 6 else (None, None)
        tactics, updates_tactical = extra[6:] if len(extra) == 8 else (None, None)
        # The watched champion may be many updates behind the learner. Its
        # hidden units are not interchangeable with the world's input space.
        hidden = policy.trace(x, history)[1]
        action = np.array([values(command)], np.float32)
        trace = {} if planner and "impact.event.0.weight" in world else None
        def predict(c):
            if not planner:
                return _forecast(world, baseline, blender, x, hidden, c)
            n = c.shape[1]
            sx, sh = np.repeat(x[None], n, axis=0), np.repeat(hidden[None], n, axis=0)
            other = advisor.other_cars(planner, sx, sh, c[0], trace=trace)
            outputs = _forecast(world, baseline, blender, x, hidden, c, trace=trace, other=other)
            if interactions is not None:
                result = interaction_model.forecast(interactions, steps, sx, sh, c[0],
                                                    outputs[0][0], outputs[1][0], trace=trace, other=other)
                outputs = tuple(v[None] for v in result)
            if tactics is not None:
                trace["tactics"] = (updates_tactical, *tactics_cpu.forecast(
                    tactics, sx, sh, c[0], outputs[0][0], outputs[1][0]))
            values = advisor.forecast(planner, sx, sh, np.repeat(action, n, axis=0), c[0],
                                      outputs[0][0], outputs[1][0], trace=trace, other=other)
            return (*outputs, *(v[None] for v in values))

        if planner:
            predict.commands = advisor.generate(planner, x[None], hidden[None], trace=trace)
            predict.counts = counts
            predict.trace = trace
        row, = frames(x[None], action, side, updates, predict)
        return row
