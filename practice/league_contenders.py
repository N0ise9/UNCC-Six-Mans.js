"""Keep promising frozen drivers separate from the LAN champion and live learner."""
from copy import deepcopy
from hashlib import sha256

import torch

from academy_train import save
from league_exam import CHAMPION_CONFIRMED, CONFIRMED, EXTRA_SEEDS, MODES, SEEDS
from league_live import LAYERS, _actor, _design


SIZES = tuple(map(str, MODES))
OVERALL = 3
FIELDS = ("wins", "losses", "draws", "goalsFor", "goalsAgainst")


def _score(row, games):
    values = tuple(row[k] for k in FIELDS)
    if (row["games"] != games or sum(values[:3]) != games or
            any(type(x) is not int or x < 0 for x in values)):
        raise ValueError("Invalid contender match counts")
    return values


def _split(report, seeds):
    scores = {size: _score(report["modes"][size]["headToHead"], 2*seeds) for size in SIZES}
    scores["all"] = _score(report["headToHead"], 2*seeds*len(SIZES))
    if tuple(map(sum, zip(*(scores[size] for size in SIZES)))) != scores["all"]:
        raise ValueError("Contender totals disagree with mode scores")
    return scores


def _ranks(report):
    """Do not let a strong screen compensate for losing on the new draws."""
    combined = _split(report, SEEDS+EXTRA_SEEDS)
    initial = _split(report["initial"], SEEDS)
    ranks = {}
    for size, score in combined.items():
        fresh = tuple(v-u for v, u in zip(score, initial[size], strict=True))
        if min(fresh) < 0:
            raise ValueError("Contender results exclude initial games")
        lead, margin = score[0]-score[1], score[3]-score[4]
        repeat, difference = fresh[0]-fresh[1], fresh[3]-fresh[4]
        if ((lead >= 4 and margin > 0 and repeat > 0 and difference > 0)
                or (size == "all" and report["promote"])):
            # A stronger subsequent incumbent takes precedence over a large
            # margin against an earlier opponent. Break ties on fresh draws.
            ranks[size] = (report["championUpdate"], lead, repeat, margin, difference,
                           report["candidateUpdate"])
    return ranks


def _validate(packet, result):
    update = result["candidateUpdate"]
    if (type(update) is not int or type(result["championUpdate"]) is not int
            or not 0 <= result["championUpdate"] < update or type(packet["update"]) is not int
            or packet["update"] != update
            or packet["precision"] is not True or packet["design"]["name"] != "large"
            or packet["design"]["version"] not in (2, 3)):
        raise ValueError("Incompatible frozen contender")
    # Reuse the inference validators without initializing a trainable model
    # or consuming random draws owned by the learner.
    _design(packet["design"])
    tensors = [packet["model"][k] for k in LAYERS] + list(packet["moves"])
    if any(not torch.is_tensor(w) or w.device.type != "cpu"
           for w in (*tensors, *packet["design"]["weights"].values())):
        raise ValueError("Frozen contender requires CPU tensors")
    _actor([w.detach().cpu().numpy() for w in tensors], True, packet.get("directSpawns", 0))


def _complete(result):
    kind = result.get("kind", "legacy")
    total = CHAMPION_CONFIRMED if kind == "champion" else CONFIRMED
    return (kind in ("champion", "legacy") and result.get("phase") == "confirmation"
            and result.get("total") == total and result.get("completed") == total
            and type(result.get("promote")) is bool)


def _leaders(entries):
    ranks = {k: _ranks(row["result"]) for k, row in entries.items()}

    def order(size):
        return sorted((k for k in ranks if size in ranks[k]), key=lambda k: ranks[k][size], reverse=True)

    best = {size: ids[0] for size in SIZES if (ids := order(size))}
    return best, set(order("all")[:OVERALL]) | set(best.values())


class Contenders:
    """One atomic file per training lineage. A driver may hold multiple records."""
    def __init__(self, folder, source):
        self.path = folder/"contenders"/(sha256(source.encode()).hexdigest()+".pt")
        self.source = source
        self.entries, self.modes = {}, {}
        if not self.path.is_file():
            return
        data = torch.load(self.path, map_location="cpu", weights_only=True)
        if (data["version"] != 1 or data["source"] != source
                or len(data["entries"]) > OVERALL+len(MODES)):
            raise ValueError("Incompatible contender archive")
        for k, item in data["entries"].items():
            if k != item["packet"]["update"] or not _complete(item["result"]):
                raise ValueError("Incomplete contender archive")
            _validate(item["packet"], item["result"])
        self.modes, keep = _leaders(data["entries"])
        if keep != set(data["entries"]):
            raise ValueError("Unexpected contender standings")
        self.entries = data["entries"]

    def consider(self, frozen_packet, confirmation_summary):
        if not _complete(confirmation_summary):
            return False
        update = confirmation_summary["candidateUpdate"]
        if update in self.entries:
            # An interruption after this atomic write can replay the same
            # confirmation before the trainer has saved its new state.
            return False
        entries = dict(self.entries)
        entries[update] = dict(packet=frozen_packet, result=confirmation_summary)
        modes, keep = _leaders(entries)
        if update not in keep:
            return False
        _validate(frozen_packet, confirmation_summary)
        entries = {k: row for k, row in entries.items() if k in keep}
        entries[update] = deepcopy(entries[update])
        self.path.parent.mkdir(exist_ok=True)
        save(self.path, dict(version=1, source=self.source, entries=entries))
        self.entries, self.modes = entries, modes
        return True

    def best(self, mode):
        """Return an independent CPU packet only for a proven team size."""
        update = self.modes.get(str(mode))
        return deepcopy(self.entries[update]["packet"]) if update is not None else None

    def report(self):
        return dict(version=1, count=len(self.entries), latest=max(self.entries, default=None),
                    best=dict(self.modes))
