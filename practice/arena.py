"""Shared Soccar observations in native field coordinates and game units."""
from dataclasses import dataclass
from math import hypot

Vec = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Car:
    id: int
    team: int  # Blue 0 attacks toward +Y, Orange 1 toward -Y
    pos: Vec
    vel: Vec
    yaw: float
    boost: float  # 0..100
    grounded: bool = True
    pitch: float = 0.0
    roll: float = 0.0
    demolished: bool = False
    angular: Vec = (0.0, 0.0, 0.0)
    # Optional display geometry, full local dimensions followed by center offset.
    hitbox: tuple[float, float, float, float, float, float] | None = None

    @property
    def direction(self) -> int:
        return 1 if self.team == 0 else -1


@dataclass(frozen=True, slots=True)
class Frame:
    time: float  # seconds of game time, increasing during active play
    me: Car
    others: tuple[Car, ...]
    ball: Vec
    velocity: Vec
    scores: tuple[int, int] = (0, 0)  # blue, orange
    touched: bool = False  # fresh touch by me on this step
    kickoff: bool = False
    prediction: tuple[tuple[float, Vec], ...] = ()  # seconds ahead, position
    # Optional richer observations for the offline controller. A recording
    # doesn't necessarily tell us whether a flip is still available.
    spin: Vec | None = None
    flip_available: bool | None = None
    pads: tuple[tuple[float, float, bool, float], ...] = ()
    remaining: float | None = None


@dataclass(frozen=True, slots=True)
class Controls:
    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False


def distance(a: Vec, b: Vec) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])
