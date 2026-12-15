import type { PlayerContext } from "../services/companionProtocol";
import type { CoachFrame, Side } from "./analyticsCoachIndex";
import type { StoredContextCar } from "./walkthroughIdentity";
import { validRoleSize } from "./walkthroughRoles";

export type CounterSample = {
  shots: number;
  goals: number;
  saves: number;
  touches: number;
  followUps: number;
  retained: number;
  lowBoost: number;
  boostSamples: number;
};
type Context = Omit<PlayerContext, "gameKey" | "source">;
type Player = { team: Side | null; linked: boolean };
type Stop = { t: number; label: string };
type Car = {
  id?: string;
  seat: number;
  side: Side;
  boost?: number;
  moving: boolean;
  totals: [number, number, number, number, number, ...Array<number | undefined>];
};
type Frame = { t: number; second: number; cars: Car[] };
type Stream = {
  frames: Frame[];
  cuts: number[];
  playlist?: { id: string; side: Side; size: number };
};

// Per-second plausibility bounds, not estimates of contact times. CarTouches
// tracks car collisions and must never be counted as a second ball counter.
const fields = ["Touches", "Goals", "Shots", "Saves", "Demos", "Assists", "Score", "CarTouches"] as const;
const limits = [5, 1, 2, 2, 3, 1, 1000, 100];
function read(car: StoredContextCar, side: Side, slot: number, id?: string): Car | undefined {
  const data = car.car;
  if (!data || data.bDemolished === true || data.bHasCar === false) return;
  const totals = fields.map(key => data[key]);
  if (totals.some((n, i) => (i < 5 || n !== undefined) &&
    (typeof n !== "number" || !Number.isSafeInteger(n) || n < 0))) return;
  const boost = data.Boost;
  return {
    boost: typeof boost === "number" && boost >= 0 && boost <= 100 ? boost : undefined,
    id,
    moving: data.bBoosting === true || (typeof data.Speed === "number" && data.Speed > 1),
    seat: side * 10 + slot,
    side,
    totals: totals as Car["totals"],
  };
}

function difference(prev: Car, now: Car, seconds = 1) {
  if (prev.seat !== now.seat || prev.id !== now.id) return;
  const changes = now.totals.map((n, i) => {
    const baseline = prev.totals[i];
    return baseline === undefined || n === undefined ? 0 : n - baseline;
  });
  if (changes.some((n, i) => n < 0 || n > limits[i] * seconds)) return;
  const [touches, goals, shots, saves, demos] = changes;
  if (goals > Math.ceil(seconds / 5)) return;
  return { demos, goals, saves, shots, touches };
}

// Goal replays interrupt the active feed. A point can appear on the next
// kickoff's scoreboard. Read the cumulative change only for the same linked
// player on the same side and seat throughout, never timing a play from it.
function scoreboard(frames: Frame[], id: string, size: number) {
  let last: Car | undefined;
  for (const [i, frame] of frames.entries()) {
    const car = frame.cars.find(c => c.id === id);
    if (!car || frame.cars.length !== size * 2) return;
    if (last) {
      const prior = frames[i - 1];
      const seconds = frame.second - prior.second;
      // Context seconds are buckets. A late packet in one and an early
      // packet in the next can be only a few milliseconds apart. This
      // tolerance applies to cumulative totals, never to touch ordering.
      if (seconds < 1 || frame.t <= prior.t || Math.abs(frame.t - prior.t - seconds * 1000) > 1000 ||
          !difference(last, car, seconds)) return;
    }
    last = car;
  }
  if (!last) return;
  // A late join may start with a nonzero score. Only credit the part of
  // the game covered by the recording.
  const first = frames[0].cars.find(c => c.id === id)!;
  const [touches, goals, shots, saves] = last.totals;
  return {
    goals: goals - first.totals[1],
    saves: saves - first.totals[3],
    shots: shots - first.totals[2],
    touches: touches - first.totals[0],
  };
}

const empty = (): CounterSample => ({
  boostSamples: 0, followUps: 0, goals: 0, lowBoost: 0, retained: 0, saves: 0, shots: 0, touches: 0,
});
const quality = (s: CounterSample) => s.touches + 2 * s.followUps + s.boostSamples / 10 + s.goals + s.shots + s.saves;

function summarize(stream: Stream, players: ReadonlyMap<string, Player>, size: number, events: Stop[]) {
  const totals = new Map<string, CounterSample>();
  const stops = [...events, ...stream.cuts.map(t => ({ label: "Cut", t }))].sort((a, b) => a.t - b.t);
  let previous: Frame | undefined, pending: { since: number; id: string; side: Side } | undefined;
  let paused = false, stop = 0, action = false;
  for (const frame of stream.frames.sort((a, b) => a.t - b.t)) {
    const { cars, t } = frame;
    let boundary = false, blocked = paused;
    while (stop < stops.length && stops[stop].t <= t) {
      const label = stops[stop++].label;
      boundary = true;
      if (/goal|demo/i.test(label)) continue; // Keep credited totals, never infer possession across the break.
      blocked = true;
      if (/^pause$|countdown/i.test(label)) paused = true;
      if (/kickoff|play resumed|round start/i.test(label)) paused = false;
    }
    const before = previous;
    previous = frame;
    const prior = pending;
    pending = undefined;
    if (!before || blocked || frame.second !== before.second + 1 || t - before.t < 900 || t - before.t > 1100 ||
      cars.length !== size * 2 || before.cars.length !== size * 2 || cars.some(c =>
        c.id && (!players.get(c.id)?.linked || players.get(c.id)?.team !== c.side))) continue;
    const deltas = cars.map((car, i) => difference(before.cars[i], car)).filter(d => d !== undefined);
    if (deltas.length !== cars.length) continue;
    const touches = deltas.reduce((n, d) => n + d.touches, 0);
    const played = touches > 0 || deltas.some(d => d.shots || d.goals || d.saves);
    action ||= played;
    boundary ||= deltas.some(d => d.demos || d.goals);
    const active = !boundary && (played || cars.some((c, i) => c.moving ||
      (c.boost !== undefined && before.cars[i].boost !== undefined && c.boost !== before.cars[i].boost)));
    for (const car of cars) {
      if (!car.id) continue;
      const row = totals.get(car.id) ?? empty();
      totals.set(car.id, row);
      if (active && car.boost !== undefined) {
        row.boostSamples++;
        if (car.boost < 15) row.lowBoost++;
      }
    }
    // A tick containing two touches gives no ordering. The first hit can
    // be anywhere in its interval, so bound the window from its start.
    if (boundary || touches > 1) continue;
    if (!touches) { pending = prior; continue; }
    const next = cars[deltas.findIndex(d => d.touches === 1)];
    if (prior && t - prior.since <= 3000) {
      const row = totals.get(prior.id)!;
      row.followUps++;
      if (next.side === prior.side) row.retained++;
    }
    if (next.id) pending = { id: next.id, side: next.side, since: before.t };
  }
  for (const [id, row] of totals) {
    const board = scoreboard(stream.frames, id, size);
    if (!board) { totals.delete(id); continue; }
    Object.assign(row, board);
    action ||= board.touches + board.shots + board.saves + board.goals > 0;
  }
  if (!action) totals.clear();
  return totals;
}

export class WalkthroughCounterLearning {
  private readonly streams = new Map<string, Stream>();
  private stream(scope: string) {
    let stream = this.streams.get(scope);
    if (!stream) this.streams.set(scope, stream = { cuts: [], frames: [] });
    return stream;
  }

  frame(scope: string, t: number, id: string, f: CoachFrame, segmentChange: boolean) {
    const stream = this.stream(scope);
    if (f.source === "live" && f.side !== undefined && f.format !== undefined && validRoleSize(f.format))
      stream.playlist = { id, side: f.side, size: f.format };
    // Missing arena metadata alone marks every live frame as a spatial cut.
    // Counter continuity is independently measured in the active context feed.
    if (segmentChange || (f.barrier && (f.source !== "live" || !!f.arena || !stream.playlist))) stream.cuts.push(t);
  }

  context(scope: string, t: number, id: string, f: Context, names: ReadonlyMap<string, { id: string }>) {
    const stream = this.stream(scope);
    const size = f.teammates.length + 1;
    if (!validRoleSize(size) || f.opponents.length !== size ||
        (f.teamSize ?? size) !== size || (f.opponentSize ?? size) !== size) return;
    const owner = read(f.self, f.selfTeam, 8, id);
    if (!owner) return;
    const cars = [owner];
    for (const [side, others] of [[f.selfTeam, f.teammates], [1 - f.selfTeam, f.opponents]] as
      [Side, StoredContextCar[]][]) {
      for (const other of others) {
        const slot = other.slot;
        if (slot === undefined || !Number.isInteger(slot) || slot < 0 || slot > 7) return;
        const linked = other.walkthroughPlayer ? names.get(other.walkthroughPlayer)?.id : undefined;
        const car = read(other, side, slot, linked);
        if (!car || cars.some(c => c.seat === car.seat || (linked && c.id === linked))) return;
        cars.push(car);
      }
    }
    stream.frames.push({ cars: cars.sort((a, b) => a.seat - b.seat), second: f.second, t });
  }

  finish(players: ReadonlyMap<string, Player>, size: number | null, knownArena: boolean, events: Stop[]) {
    const results = new Map<string, CounterSample>();
    if (!validRoleSize(size)) return results;
    for (const stream of this.streams.values()) {
      const playlist = stream.playlist;
      if (!knownArena && !playlist) continue;
      if (playlist && (playlist.size !== size || players.get(playlist.id)?.team !== playlist.side ||
        stream.frames.some(frame => !frame.cars.some(c => c.id === playlist.id && c.seat === playlist.side * 10 + 8))))
          continue;
      // Never add the same match from two cameras, or join touches across cameras.
      for (const [id, row] of summarize(stream, players, size, events)) {
        if (quality(row) > (results.has(id) ? quality(results.get(id)!) : 0)) results.set(id, row);
      }
    }
    return results;
  }
}
