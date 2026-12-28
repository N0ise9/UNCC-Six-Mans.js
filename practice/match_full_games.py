"""Five-minute learner games, kept separate from short tests and promotion."""
from concurrent.futures import wait
from dataclasses import dataclass

from match_exchange import Exercise
from match_rollout import MOTOR_HZ

INTERVAL = 16
SECONDS = 300


@dataclass(frozen=True)
class RegulationPair:
    generation: int
    mode: int
    side: int
    rival: str
    assisted: object
    autonomous: object

    def wait_for_results(self, heartbeat):
        # A long overtime must not make the dashboard declare training offline.
        jobs = (self.assisted, self.autonomous)
        while wait(jobs, timeout=5).not_done:
            heartbeat(self.mode)
        return [_result(job.result(), self.mode, self.rival) for job in jobs]

    def record(self, report, results):
        # Publish only after *both* on-policy updates have succeeded.
        previous = report.get("regulation", {})
        report["regulation"] = dict(
            games=previous.get("games", 0)+1,
            generation=self.generation, mode=self.mode, side=self.side, rival=self.rival,
            seconds=SECONDS, interval=INTERVAL, assisted=results[0], autonomous=results[1])


def schedule(independent, submit, standard, generation):
    """Run both learners concurrently on the same fresh kickoff and fixed rival."""
    previous = independent.report.get("regulation", {})
    if previous and generation-previous["generation"] < INTERVAL:
        return None
    if independent.autonomy.learner is None:
        return None
    index = previous.get("games", 0)
    mode = 1+index % 3
    side = (index//3 + index//6) % 2
    rival = "protected" if index % 2 == 0 else "standard"
    exercise = Exercise("kickoff", "regulation", rival, standard if rival == "standard" else None)

    def field(driver):
        return submit(independent.reference, driver.export(), mode, side, exercise,
                      (1 << 124)+generation, SECONDS, True)

    return RegulationPair(generation, mode, side, rival, field(independent.learner),
                          field(independent.autonomy.learner))


def _result(game, mode, rival):
    clock, counts = game["regulation"], game["counts"]
    ticks, overtime = clock["ticks"], clock["overtimeTicks"]
    if (game["mode"] != mode or game["source"] != "regulation" or game["rival"] != rival
            or counts["games"] != 1 or clock["seconds"] != SECONDS
            or type(ticks) is not int or type(overtime) is not int
            or not 0 <= overtime <= SECONDS*MOTOR_HZ
            or ticks < SECONDS*MOTOR_HZ + overtime or clock["kickoffs"] < 1
            or counts["decisions"] != mode*ticks or len(game["paths"]) != mode
            or not all(len(path) == ticks and path[-1][2] for path in game["paths"])):
        raise ValueError("Incomplete regulation training game")
    return dict(goalsFor=int(counts["goalsFor"]), goalsAgainst=int(counts["goalsAgainst"]),
                touches=int(counts["touches"]), decisions=mode*ticks,
                overtimeTicks=overtime, kickoffs=clock["kickoffs"], capped=clock["capped"])
