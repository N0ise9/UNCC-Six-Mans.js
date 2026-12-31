"""Read-only world predictions for the LAN Brain writer. No Torch on LAN."""
from io import BytesIO
from math import prod
from os import replace
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED

import numpy as np

import league_planner_cpu as advisor
from league_large_cpu import Policy, WIDTH
from match_exchange import values
from match_policy import BASE_WIDTH


FILE = "brain-shadow.npz"
VERSION = 1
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


def _validate(weights):
    if set(weights) != set(_SHAPES):
        raise ValueError("Incomplete world projection")
    for key, shape in _SHAPES.items():
        value = weights[key]
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid world parameter "+key)
    if not np.array_equal(weights["seconds"], _SECONDS):
        raise ValueError("Incompatible forecast horizons")


def _validate_planner(weights):
    shapes = advisor.shapes()
    if set(weights) != set(shapes) or any(
            value.dtype != np.float32 or value.shape != shapes[key] or not np.isfinite(value).all()
            for key, value in weights.items()):
        raise ValueError("Invalid planner weights")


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
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                np.savez(handle, allow_pickle=False, header=header, **arrays)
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
        if (len(files) > 120 or len(set(archive.files)) != len(files)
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
        if (header.dtype != np.int64 or header.shape not in ((3,), (5,))
                or header[0] != (2 if len(header) == 5 else VERSION) or (header[3:] < 0).any()
                or header[1] != 3 or header[2] <= 0):
            raise ValueError("Incompatible observer version")
        policy = {k[7:]: archive[k] for k in archive.files if k.startswith("policy.")}
        world = {k[6:]: archive[k] for k in archive.files if k.startswith("world.")}
        planner = {k[8:]: archive[k] for k in archive.files if k.startswith("planner.")}
        if len(header) == 5:
            _validate_planner(planner)
        if bool(planner) != (len(header) == 5) or len(policy)+len(world)+len(planner)+1 != len(files):
            raise ValueError("Unexpected observer field")
    _validate(world)
    for value in (*world.values(), *planner.values()):
        value.flags.writeable = False
    pair = int(header[2]), Policy(dict(name=Policy.name, version=int(header[1]), weights=policy)), world
    return (*pair, planner, advisor.counts(*map(int, header[3:]))) if planner else pair


def _sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x, -80., 80.)))


def _predict(weights, x, hidden, commands):
    """Mirror Dynamics.forward for one watched car and its candidate prefixes."""
    def linear(name, inputs):
        return inputs @ weights[name+".weight"].T + weights[name+".bias"]

    def block(name, inputs):
        y = linear(name+".0", inputs)
        return linear(name+".2", y*_sigmoid(y))

    def gates(suffix, inputs):
        z = inputs @ weights["advance.weight_"+suffix].T + weights["advance.bias_"+suffix]
        return np.split(z, 3, axis=-1)

    state = np.tanh(linear("scene", np.concatenate((hidden, x[:97]))))
    prefix = np.concatenate((np.nan_to_num(commands), np.isfinite(commands)), -1)
    action = block("controls", prefix.reshape(-1, 96))
    states = []
    for i, token in enumerate(weights["time"]):
        ir, iz, candidate = gates("ih", action+token if i == 0 else token)
        hr, hz, recurrent = gates("hh", state)
        new = np.tanh(candidate+_sigmoid(ir+hr)*recurrent)
        state = new+_sigmoid(iz+hz)*(state-new)
        states.append(state)
    y = block("read", np.stack(states, 1))
    y[..., :3] = (x[3:6]+y[..., :3])*weights["seconds"]
    y[..., 7:10] = (x[18:21]+y[..., 7:10])*weights["seconds"]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite observer prediction")
    return y[None, ..., :13], y[None, ..., 13:]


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
        # The watched champion may be many updates behind the learner. Its
        # hidden units are not interchangeable with the world's input space.
        hidden = policy.trace(x, history)[1]
        action = np.array([values(command)], np.float32)
        def predict(c):
            outputs = _predict(world, x, hidden, c)
            if not extra:
                return outputs
            n = c.shape[1]
            values = advisor.forecast(extra[0], np.repeat(x[None], n, axis=0),
                                      np.repeat(hidden[None], n, axis=0),
                                      np.repeat(action, n, axis=0), c[0], outputs[0][0], outputs[1][0])
            return (*outputs, *(v[None] for v in values))

        if extra:
            predict.commands = advisor.generate(extra[0], x[None], hidden[None])
            predict.counts = extra[1]
        row, = frames(x[None], action, side, updates, predict)
        return row
