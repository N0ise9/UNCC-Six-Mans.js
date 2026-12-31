"""Rebaseline replay diagnostics once when the large driver's labels change."""
from league_progress import DRILLS
from league_stability import Stability


VERSION = 3  # v2 aligned steering. v3 aligns jump history and measures midpoint coverage.


def migrate(saved):
    """Keep the exact games, weights, optimizer state and independent results.

    The previous command influences all replay predictions. Start a fresh
    panel on the same games. Physical drills other than shot coverage still
    compare like for like. Retention handles its own sample format separately.
    """
    if saved is None:
        return
    search = saved["search"]
    version = search.get("replayAlignment", 1)
    if type(version) is not int or version not in (1, 2, VERSION):
        raise ValueError("Unknown large-driver replay alignment")
    if version == VERSION:
        return

    trained = search["trained"]
    learning = saved.get("learning")
    if learning is not None and "progress" in search:
        # Keep the retired measurements in the checkpoint, out of the live
        # trend lines. No replay bytes or additional weights are copied.
        old = search["progress"]
        learning["priorProgress"] = dict(alignment=version, best=old["best"], rows=old["rows"])
    saved["students"]["large"]["metrics"] = []
    for design in search["designs"]:
        if design["name"] == "large":
            design["validation"] = None
            if design.get("drills"):
                design["drills"].pop("positioning", None)
    search.pop("practiceTiming", None)
    panel = search.get("progress")
    if panel is not None:
        def drills(values):
            return {k: v for k, v in values.items() if k in DRILLS and k != "positioning"}
        panel["rows"] = [dict(row, values=values) for row in panel["rows"]
                         if (values := drills(row["values"]))]
        panel["best"] = drills(panel["best"])
        panel["next"] = trained

    if learning is not None:
        previous = Stability(learning.get("stability"))
        fresh = Stability()
        # Keep the current step size without carrying over an exploratory
        # speedup based on the previous development panel.
        fresh.scale = min(1., previous.scale)
        learning.update(stability=fresh.state(), next=trained)
        search.pop("learning", None)
    search["replayAlignment"] = VERSION
