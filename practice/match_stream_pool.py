"""Keep each in-progress RocketSim match in one process across policy updates."""
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing.util import Finalize
from threading import Lock


class _Game:
    def __init__(self, factory):
        self.factory = factory
        self.current = self.home = None

    def close(self):
        game, self.current, self.home = self.current, None, None
        if game is not None:
            game.close()

    def advance(self, start, actor):
        try:
            if start is not None:
                self.close()
                self.home, foundation, size, side, exercise, seed, ticks = start
                self.current = self.factory(self.home, foundation, actor, size, side, exercise, seed, ticks)
                chunk = next(self.current)
            else:
                chunk = self.current.send(actor)
            if chunk.get("complete"):
                self.close()
            return chunk
        except StopIteration as exc:
            self.close()
            raise RuntimeError("Regulation stream ended without a final result") from exc
        except BaseException:
            self.close()
            raise


_game = None


def _init_lane(slots, factory):
    from match_train import _init_worker
    global _game
    _init_worker(slots)
    _game = _Game(factory)
    Finalize(None, _game.close, exitpriority=1)


def _advance(start, actor):
    from match_train import _lan_playing, _slots
    # The same permits cover ordinary simulations and streaming workers.
    # A suspended match holds no permit while the trainer updates the policy.
    home = start[0] if start is not None else _game.home
    acquired = _slots is not None and _slots.acquire(False)
    try:
        while _slots is not None and not acquired and _lan_playing(home):
            acquired = _slots.acquire(timeout=.5)
        return _game.advance(start, actor)
    finally:
        if acquired:
            _slots.release()


class StreamPool:
    """Reserve lanes inside the trainer's worker limit, keeping one for Standard."""
    def __init__(self, capacity, context, slots):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a positive worker capacity")
        from match_free_play import stream
        self.lanes = 2 if capacity >= 6 else 1
        self.reserved = min(2*self.lanes, capacity-1)
        self._context, self._slots = context, slots
        self._parent = [_Game(stream) for _ in range(2*self.lanes)]
        self._workers = {}
        self._stack = ExitStack()
        self._lock = Lock()
        self._busy, self._local = set(), {}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        self._stack.close()
        for game in self._parent:
            game.close()
        self._local.clear()
        self._workers.clear()

    def _worker(self, lane):
        if lane not in self._workers:
            self._workers[lane] = self._stack.enter_context(ProcessPoolExecutor(
                1, mp_context=self._context, initializer=_init_lane,
                initargs=(self._slots, self._parent[lane].factory)))
        return self._workers[lane]

    def submit(self, lane, start, actor, *, native=False):
        """Start a game or pass a fresh on-policy actor to its next window."""
        if type(lane) is not int or not 0 <= lane < len(self._parent):
            raise ValueError("Invalid match lane")
        with self._lock:
            if self._closed or lane in self._busy:
                raise RuntimeError("Match lane is closed or busy")
            if start is None:
                if lane not in self._local:
                    raise RuntimeError("No match to continue")
                local = self._local[lane]
                if native and not local:
                    raise RuntimeError("Cannot move an active match")
            else:
                if lane in self._local:
                    raise RuntimeError("Match is already in progress")
                local = native or lane >= self.reserved or getattr(start[4], "rival", None) == "Nexto"
            self._busy.add(lane)

        # Resolve the public future only after marking the lane available.
        # Future.result() alone does not wait for a completion callback.
        result = Future()
        result.set_running_or_notify_cancel()

        def finish(chunk=None, error=None):
            with self._lock:
                self._busy.remove(lane)
                if error is not None or chunk.get("complete"):
                    self._local.pop(lane, None)
                else:
                    self._local[lane] = local
            if error is not None:
                result.set_exception(error)
            else:
                result.set_result(chunk)

        def received(job):
            try:
                chunk = job.result()
            except BaseException as error:
                finish(error=error)
            else:
                finish(chunk)

        try:
            if local:
                finish(self._parent[lane].advance(start, actor))
            else:
                self._worker(lane).submit(_advance, start, actor).add_done_callback(received)
        except BaseException as error:
            finish(error=error)
        return result
