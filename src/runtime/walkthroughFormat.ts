import type { ContextCar, PlayerContext } from "../services/companionProtocol";

// Only fixed-size Soccar playlists. Private, tournament and rotating modes need
// roster evidence. A playlist can still identify a match after someone leaves.
const playlists = new Map([
  [1, 1], [2, 2], [3, 3], [4, 4],
  [10, 1], [11, 2], [12, 3], [13, 3],
]);
export const soccarSize = (playlist: unknown) =>
  typeof playlist === "number" ? playlists.get(playlist) : undefined;

type Count = number | undefined | null;
const valid = (n: Count): n is number => n != null && Number.isInteger(n) && n >= 1 && n <= 8;

const positioned = (car: ContextCar) =>
  car.X != null && car.Y != null && car.Z != null && car.car?.bHasCar !== false && car.car?.bDemolished !== true;

// Never add up camera tracks. A demo cannot turn 3v3 into doubles, and
// separate shorthanded observations (3v2, 2v3) do not establish a 3v3.
export class WalkthroughFormat {
  private declared: number | undefined;
  private readonly positions = new Map<number, Set<number>>();
  private readonly seconds = new Set<number>();
  balanced = 0;
  largest = 0;

  observe(a: Count, b: Count, declared = false) {
    this.largest = Math.max(this.largest, valid(a) ? a : 0, valid(b) ? b : 0);
    if (!valid(a) || a !== b) return;
    this.balanced = Math.max(this.balanced, a);
    // Conflicting declarations leave the smaller size below the lower bound.
    if (declared) this.declared = Math.min(this.declared ?? a, a);
  }

  context(sample: Omit<PlayerContext, "gameKey" | "source">) {
    this.observe(sample.teamSize, sample.opponentSize);
    this.largest = Math.max(this.largest, sample.teammates.length + 1, sample.opponents.length);
    const board = sample.finalScoreboard;
    if (board) this.observe(board.teamSize, board.opponentSize);

    // A substitute may leave the departed player's score on the roster for
    // the rest of the game. Check simultaneous car positions within a single
    // observation. At least one declared side must agree with the active cars.
    if (!positioned(sample.self) || !valid(sample.teamSize) || !valid(sample.opponentSize)) return;
    this.seconds.add(sample.second);
    const own = sample.teammates.filter(positioned).length + 1;
    const other = sample.opponents.filter(positioned).length;
    if (own !== other || own !== Math.min(sample.teamSize, sample.opponentSize)) return;
    let observed = this.positions.get(own);
    if (!observed) this.positions.set(own, (observed = new Set()));
    observed.add(sample.second);
  }

  get active() {
    for (const [size, seconds] of this.positions) {
      if (seconds.size >= 8 && seconds.size >= this.seconds.size * 0.8) return size;
    }
    return null;
  }

  get size() {
    const size = this.declared ?? this.balanced;
    if (size && size === this.largest) return size;
    const active = this.active;
    if (!active || this.balanced > active || (this.declared && this.declared !== active)) return null;
    return active;
  }
}
