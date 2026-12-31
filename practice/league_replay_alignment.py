"""Rebaseline replay diagnostics once when the large driver's labels change."""
from league_progress import DRILLS
from league_stability import Stability


VERSION = 2  # Prior files used same-packet steering.


def migrate(saved):
    """Keep the exact games, weights, optimizer state and independent results.

    The prior steering changed as well as the target. Every replay prediction
    now has a different input, so comparing even a button score to an older
    panel can misstate progress. Physical drills and match results still
    compare like for like. Retention handles its own sample format separately.
    """
    if saved is None:
        return
    search = saved["search"]
    version = search.get("replayAlignment", 1)
    if type(version) is not int or version not in (1, VERSION):
        raise ValueError("Unknown large-driver replay alignment")
    if version == VERSION:
        return

    trained = search["trained"]
    saved["students"]["large"]["metrics"] = []
    for design in search["designs"]:
        if design["name"] == "large":
            design["validation"] = None
    search.pop("practiceTiming", None)
    panel = search.get("progress")
    if panel is not None:
        def drills(values):
            return {k: v for k, v in values.items() if k in DRILLS}
        for row in panel["rows"]:
            row["values"] = drills(row["values"])
        panel["rows"] = [row for row in panel["rows"] if row["values"]]
        panel["best"] = drills(panel["best"])
        panel["next"] = trained

    learning = saved.get("learning")
    if learning is not None:
        previous = Stability(learning.get("stability"))
        fresh = Stability()
        # Keep the current step size without carrying over an exploratory
        # speedup based on the previous development panel.
        fresh.scale = min(1., previous.scale)
        learning.update(stability=fresh.state(), next=trained)
        search.pop("learning", None)
    search["replayAlignment"] = VERSION
