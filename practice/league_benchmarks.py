"""Schedule diagnostics in the existing CPU pool, outside champion scoring."""
from league_competency import evaluate


class Benchmarks:
    def __init__(self, pool):
        self.pool = pool
        self.pending = {}
        self.attempted = set()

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
