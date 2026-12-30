"""Schedule diagnostics in the existing CPU pool, outside champion scoring."""
from league_competency import evaluate


class Benchmarks:
    def __init__(self, pool):
        self.pool = pool
        self.pending = {}
        self.attempted = set()
        self.execution = self.last_execution = None

    def start_execution(self, school, packet, workers):
        from competitive_checks import driver
        from league_replay_execution import evaluate as execution
        update = packet["update"]
        last = school.plays.get("execution", {}).get("candidateUpdate", -1)
        if (self.execution or update == self.last_execution or update <= last
                or update <= school.plays["since"]):
            return
        cases = school.panel()
        if not cases:
            return
        self.last_execution = update
        lane = min(2, workers-1)
        self.pool.open_lanes(lane+1)
        try:
            args = (cases, driver(packet), school.starting_driver())
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            print(f"Replay comparison unavailable for {update}: {type(exc).__name__}", flush=True)
            return
        future = self.pool.submit_slice(lane, execution, args)
        self.execution = (future, update, len(cases))

    def poll_execution(self, report):
        from academy_workers import WORKER_LIMIT, MemoryPressure
        if self.execution is None or not self.execution[0].done():
            return
        future, update, count = self.execution
        self.execution = None
        try:
            size, result = future.result()
            if size >= WORKER_LIMIT:
                raise MemoryPressure("Replay execution worker reached 3 GiB")
            study = report["replayStudy"]
            row = dict(candidateUpdate=update, baselineUpdate=study["since"], attempts=count)
            if result["attempts"] != count:
                raise ValueError("Incomplete comparison")
            for name in ("candidate", "baseline"):
                hits = result[name]["contacts"]
                aimed = result[name]["directions"]
                if type(hits) is not int or type(aimed) is not int or not 0 <= aimed <= hits <= count:
                    raise ValueError("Invalid replay execution counts")
                row[name] = dict(contacts=hits, directions=aimed)
            study["playStudy"]["execution"] = row
        except MemoryPressure:
            raise
        except Exception as exc:
            print(f"Replay comparison failed for {update}: {type(exc).__name__}", flush=True)

    def start(self, report, snapshots, workers):
        # Only called between assessment rounds, when the trainer owns
        # the pool. Scoring can proceed on all the other lanes immediately.
        known = {row["update"] for row in report.get("fundamentals", ())}
        for index, packet in enumerate(snapshots):
            update = packet["update"]
            if update in known or update in self.attempted:
                continue
            self.attempted.add(update)
            lane = index % workers
            self.pool.open_lanes(lane+1)
            self.pending[update] = self.pool.submit_slice(lane, evaluate, (packet,))

    def poll(self, report):
        from academy_workers import WORKER_LIMIT, MemoryPressure
        self.poll_execution(report)
        for update, future in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[update]
            self.attempted.discard(update)
            try:
                size, result = future.result()
                if size >= WORKER_LIMIT:
                    raise MemoryPressure("Fundamentals worker reached 3 GiB")
                if result["update"] != update:
                    raise ValueError("Unexpected driver in fundamentals check")
            except MemoryPressure:
                raise
            except Exception as exc:
                # Never let an optional measurement affect promotion.
                self.attempted.add(update)
                report["benchmarkError"] = f"Update {update} unavailable ({type(exc).__name__})."
                print(f"Fundamentals check {update} failed: {exc}", flush=True)
                continue
            rows = sorted([*report.get("fundamentals", ()), result], key=lambda row: row["update"])
            keep = (report["championUpdate"], report["drivingSince"], report.get("steeringSince"))
            report["fundamentals"] = [r for r in rows[:-48] if r["update"] in keep] + rows[-48:]
