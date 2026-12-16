import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, nearGround } from "./walkthroughRoles";

// Maximum continuous play on each side of a decision.
export const decisionWindowMs = 15000;

// Duration in seconds, advantage near the ball (-1 to 1), central backup,
// ball progress, own close access, and pressure in the defending third.
// Only these six coarse values accompany a learned observation.
export type Buildup = [number, number, number, number, number, number];
export type BuildupRead = {
  vector: Buildup;
  evidence?: string;
  caution?: string;
  lostCover: boolean;
};
const round = (n: number) => Math.round(n * 10) / 10;
type Roster = ReadonlyMap<string, Player>;

function snapshot(f: Frame, roster: Roster, id: string, side: 0 | 1) {
  const ball = f.ball!, sign = side === 0 ? 1 : -1;
  let me = Infinity, mate = Infinity, opponent = Infinity;
  const backup = new Set<string>();
  for (const car of f.cars) {
    const d = contactDistance(car.p, ball);
    if (car.id === id) me = d;
    else if (roster.get(car.id)?.team !== side) opponent = Math.min(opponent, d);
    else {
      mate = Math.min(mate, d);
      if (nearGround(car.p) && (ball[1] - car.p[1]) * sign >= 550 &&
          goalLaneOffset(car.p, ball, sign) <= 1100) backup.add(car.id);
    }
  }
  const team = Math.min(me, mate), low = nearGround(ball);
  const access = low && team < 550 && team + 350 < opponent ? 1 :
    low && opponent < 550 && opponent + 350 < team ? -1 : 0;
  const depth = sign * ball[1];
  return { access, backup, depth, me: access === 1 && me + 250 < mate, pressure: access < 0 && depth < -1700 };
}

// Walk back on measured active steps. No later sample, touch, result, or
// end-of-play timestamp can complete a dwell or change these inputs.
export function readBuildup(frames: Frame[], playing: boolean[], roster: Roster, i: number, id: string,
  side: 0 | 1): BuildupRead | undefined {
  const now = frames[i];
  if (!playing[i] || !now?.cars.some(c => c.id === id) || roster.get(id)?.team !== side) return;
  let start = i;
  while (playing[start] && now.t - frames[start - 1].t <= decisionWindowMs) start--;
  const ms = now.t - frames[start].t;
  if (ms < 3000) return;
  const final = snapshot(now, roster, id, side);
  let advantage = 0, cover = 0, own = 0, pressure = 0, firstDepth = 0;
  let pressing: number | undefined, lastPressure = -Infinity;
  const priorCover = new Map<string, { since: number; last: number; fromY: number }>();
  for (let j = start; j < i; j++) {
    const f = frames[j], dt = frames[j + 1].t - f.t;
    const s = snapshot(f, roster, id, side);
    if (j === start) firstDepth = s.depth;
    advantage += dt * s.access;
    if (s.backup.size) cover += dt;
    if (s.me) own += dt;
    if (s.pressure) {
      pressure += dt;
      pressing ??= f.t;
      if (f.t - pressing >= 2000) lastPressure = f.t;
    } else pressing = undefined;
    for (const car of f.cars) {
      if (!s.backup.has(car.id)) continue;
      const prior = priorCover.get(car.id);
      if (prior && prior.last === j - 1) prior.last = j;
      else priorCover.set(car.id, { fromY: car.p[1], last: j, since: f.t });
    }
  }
  const progress = (final.depth - firstDepth) / 4500;
  const vector: Buildup = [round(ms / 1000), round(advantage / ms), round(cover / ms),
    round(Math.min(1, Math.max(-1, progress))), round(own / ms), round(pressure / ms)];
  const sign = side === 0 ? 1 : -1;
  const lostCover = !final.backup.size && now.cars.some(car => {
    const prior = priorCover.get(car.id);
    if (!prior || now.t - frames[prior.last].t > 3000 || frames[prior.last].t - prior.since < 2000) return false;
    return (car.p[1] - prior.fromY) * sign >= 800 && car.p[1] * sign >= final.depth - 250;
  });
  if (lostCover) return {
    caution: final.me ? "Keep the next touch within reach until cover returns." :
      "Check who can get back before you join the challenge.",
    evidence: "A teammate moved up from central cover. No other teammate was still covering that lane.",
    lostCover, vector,
  };
  if (now.t - lastPressure <= 4500 && final.access === 1) return {
    caution: "Check for the next challenger as you break out of defense.",
    evidence: "The opponents were closer to the ball in your end for at least two seconds. Your side is now closer.",
    lostCover, vector,
  };
  if (ms >= 6000 && Math.abs(progress) >= 0.5) return {
    evidence: `Over ${vector[0]} s the ball moved ${Math.round(Math.abs(final.depth - firstDepth) / 100)} m ` +
      (progress > 0 ? "upfield." : "toward your end."),
    lostCover, vector,
  };
  return { lostCover, vector };
}

// Missing history is unknown, including older imports. When both games have
// sustained coverage, discount unlike buildups instead of matching by the
// final snapshot alone. A reversal of sustained control is a different play.
export function buildupDistance(a?: Buildup, b?: Buildup) {
  if (!a || !b || !Array.isArray(a) || !Array.isArray(b) || a.length !== 6 || b.length !== 6 ||
    !a.every(Number.isFinite) || !b.every(Number.isFinite)) return 0;
  const shared = Math.min(a[0], b[0]);
  if (shared < 3) return 0;
  if (shared >= 6 && ((a[1] >= 0.5 && b[1] <= -0.5) || (b[1] >= 0.5 && a[1] <= -0.5))) return Infinity;
  const scale = shared / Math.max(a[0], b[0]);
  return scale * ((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 + 0.5 * (a[3] - b[3]) ** 2 +
    0.5 * (a[4] - b[4]) ** 2 + (a[5] - b[5]) ** 2);
}
