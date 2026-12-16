import type { Point, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer } from "./walkthroughCoaching";
import { contactDistance, readPressure } from "./walkthroughPressure";
import type { TouchReview } from "./walkthroughTouches";
import { readTeamPlay, type TeamRead } from "./walkthroughTeamPlay";

type Car = Frame["cars"][number];
type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
export type Situation = {
  buildup?: import("./walkthroughBuildup").BuildupRead;
  space: boolean;
  opponentRetreat: boolean;
  closing: boolean;
  threat: boolean;
  goalSeconds?: number;
  intervention: boolean;
  teammateControl: boolean;
  relieved: boolean;
  adjustment?: TeamRead;
  secondChallenge?: boolean;
  evidence: { before?: string; at?: string; after?: string };
};
const metres = (n: number) => Math.round(n / 100);
const seconds = (ms: number) => Number((ms / 1000).toFixed(2));
const gap = (car: Car, ball: Point) => contactDistance(car.p, ball);
const nearest = (cars: Car[], ball: Point) => Math.min(...cars.map((c) => gap(c, ball)));

// Extrapolate the approach to the line from two completed observations.
// A touch between the observations invalidates that estimate.
function goalTime(prior: Point, ball: Point, sign: number, dt: number) {
  const toLine = 5120 + sign * ball[1];
  const toward = sign * (prior[1] - ball[1]);
  if (toward / dt < 250 || toLine <= 0 || prior[2] === null || ball[2] === null) return;
  const fraction = toLine / toward;
  if (fraction * dt > 2.4 || Math.abs(ball[0] + (ball[0] - prior[0]) * fraction) > 893) return;
  const z = ball[2] + (ball[2] - prior[2]) * fraction - 325 * dt * dt * fraction * (1 + fraction);
  if (z < 643) return fraction * dt;
}

// Separate the car's own motion toward the ball from the ball rolling
// toward a stationary car. The heading alone does not prove a challenge.
function approach(car: Car, ball: Point, prior: Car, dt: number) {
  const dx = ball[0] - car.p[0],
    dy = ball[1] - car.p[1];
  const length = Math.max(1, Math.hypot(dx, dy));
  const vx = car.v?.[0] ?? (car.p[0] - prior.p[0]) / dt;
  const vy = car.v?.[1] ?? (car.p[1] - prior.p[1]) / dt;
  const speed = (vx * dx + vy * dy) / length;
  const facing = car.facing && (car.facing[0] * dx + car.facing[1] * dy) / length;
  return { facing, speed };
}

// Callers supply a continuous window of measured frames, clipped at phase
// changes. Interpolated preview positions never count as evidence.
export function readSituation(
  frames: Frame[],
  t: number,
  roster: Roster,
  id: string,
  side: 0 | 1,
  size: number | null,
  touches: TouchReview["touches"] = []
): Situation {
  const evidence: Situation["evidence"] = {};
  const result: Situation = {
    closing: false,
    evidence,
    intervention: false,
    opponentRetreat: false,
    relieved: false,
    space: false,
    teammateControl: false,
    threat: false,
  };
  const i = frames.findIndex((f) => f.t === t);
  const now = frames[i],
    ball = now?.ball,
    me = now?.cars.find((c) => c.id === id);
  if (!ball || !me || now.cut) return result;
  const sign = side === 0 ? 1 : -1;
  const before = frames.find((f) => f.t >= t - 1100 && f.t < t);
  const future = frames.slice(i + 1).filter((f) => f.t <= t + 2200);
  const after = future.find((f) => f.t >= t + 800) ?? future.at(-1);
  const touch = touches.findLast((h) => h.t <= t && h.t >= t - 350);
  const timedTouch = touch && !touch.approximate;
  result.intervention = !!touch;
  if (before?.ball) {
    const dy = sign * (ball[1] - before.ball[1]);
    const elapsed = seconds(t - before.t);
    if (Math.abs(dy) >= 250) {
      const direction = dy > 0 ? "upfield" : "toward your end";
      evidence.before = `The ball moved ${metres(Math.abs(dy))} m ${direction} in ${elapsed} s.`;
    } else {
      const prior = before.cars.find((c) => c.id === id);
      if (prior) evidence.before = `${elapsed} s earlier, you were ${metres(gap(prior, before.ball))} m from the ball.`;
    }
  }
  const touchText =
    timedTouch && touch.t <= t
      ? t - touch.t < 50
        ? "You touched the ball here."
        : `You touched the ball ${seconds(t - touch.t)} s earlier.`
      : undefined;
  evidence.at =
    touchText ??
    `You were ${metres(gap(me, ball))} m from the ball` + (me.boost == null ? "." : ` with ${me.boost} boost.`);
  // Follow-through belongs to the description of the play. Never use these
  // samples to choose a tactic, infer possession or assess the shot at t.
  if (after?.ball && after.t - t >= 450) {
    const elapsed = seconds(after.t - t);
    const delta = sign * (after.ball[1] - ball[1]);
    const lateral = Math.abs(after.ball[0] - ball[0]);
    const direction = delta > 0 ? "upfield" : "toward your end";
    evidence.after =
      lateral > Math.max(350, Math.abs(delta))
        ? `Over the next ${elapsed} s the ball moved ${metres(lateral)} m across the field.`
        : Math.abs(delta) > 250
          ? `Over the next ${elapsed} s the ball moved ${metres(Math.abs(delta))} m ${direction}.`
          : `${elapsed} s later, the ball was still at about the same depth on the field.`;
  }

  const prior = frames[i - 1];
  if (!before?.ball || !prior?.ball || prior.cut || prior.t >= t || t - prior.t > 1100) return result;
  const dt = (t - prior.t) / 1000;
  const interrupted = touches.some(h => h.t >= before.t && h.t <= t);
  const immediate = goalTime(prior.ball, ball, sign, dt);
  const sustained = goalTime(before.ball, ball, sign, (t - before.t) / 1000);
  if (!interrupted && immediate && sustained) {
    result.threat = true;
    result.goalSeconds = Math.min(immediate, sustained);
  }
  const delta = sign * (ball[1] - prior.ball[1]) / dt;
  const lateral = Math.abs(ball[0] - prior.ball[0]) / dt;
  result.relieved = !result.threat && !interrupted &&
    (delta > 500 || (delta >= -150 && lateral > 800 && Math.abs(ball[0]) > 1250));
  if (!size || ball[2] == null || me.p[2] == null) return result;

  const team = now.cars.filter(c => c.id !== id && roster.get(c.id)?.team === side);
  const opponents = now.cars.filter(c => roster.get(c.id)?.team === 1 - side);
  if (team.length !== size - 1 || opponents.length !== size || !opponents.length ||
    new Set(now.cars.map(c => c.id)).size !== size * 2 ||
    now.cars.some(c => roster.get(c.id)?.tracked === false ||
      !prior.cars.some(p => p.id === c.id) || !before.cars.some(p => p.id === c.id))) return result;

  // Use each car's own approach as well as the change in separation. A ball
  // rolling toward or away from a parked opponent is not a challenge or retreat.
  const readings = opponents.map(car => {
    const previous = prior.cars.find(c => c.id === car.id)!;
    const distance = gap(car, ball), was = gap(previous, prior.ball!);
    const { speed, facing } = approach(car, ball, previous, dt);
    const gain = (was - distance) / dt;
    const away = (speed < -220 || (speed < -50 && (facing ?? 1) < -0.6)) && gain < -80;
    const closing = ball[2]! <= 450 && gain > 180 && speed > 260 &&
      (distance < 1350 || (distance < 2650 && (distance - 650) / Math.min(speed, gain) <= 1.1));
    return { away, car, closing, distance, was };
  });
  const nearestNow = readings.reduce((a, b) => a.distance <= b.distance ? a : b);
  const nearestBefore = readings.reduce((a, b) => a.was <= b.was ? a : b);
  const foeGap = nearestNow.distance, myGap = gap(me, ball);
  result.closing = readings.some(r => r.closing);
  result.secondChallenge = myGap <= 520 &&
    readings.some(r => r.closing && (r !== nearestNow || r !== nearestBefore));
  result.opponentRetreat = nearestNow.away || (result.secondChallenge && nearestBefore.away);
  const pressure = readPressure(now, roster, id, side, size);
  const earlier = readPressure(prior, roster, id, side, size);
  result.teammateControl = !!(pressure?.room && earlier?.room && !result.closing &&
    earlier.mate.id === pressure.mate.id && gap(pressure.mate, ball) + 300 < myGap);
  const access = myGap < 480 && me.p[2] < 260 && ball[2] < 300 &&
    myGap + 240 < nearest(team, ball) && (timedTouch || myGap + 250 < foeGap);
  // A recorded touch corroborates first access even while the retreating
  // defender is still nearby. Without it require a larger uncontested gap.
  const clearance = Math.max(550, myGap + (timedTouch ? 120 : 300));
  result.space = access && !result.threat && !result.closing &&
    readings.every(r => r.distance > 950 || (r.away && r.distance > clearance));
  if (result.space) result.intervention = true;

  const verb = nearestNow.away ? " and moving away" : nearestNow.closing ? " and closing in" : "";
  evidence.at += ` The closest opponent was ${metres(foeGap)} m from the ball${verb}.`;
  const closest = nearestNow.car;
  const later = after?.cars.find(c => c.id === closest.id);
  const self = after?.cars.find(c => c.id === id);
  if (after?.ball && later && self && evidence.after) {
    const elapsed = seconds(after.t - t);
    const enemy = nearest(after.cars.filter(c => roster.get(c.id)?.team === 1 - side), after.ball);
    if (Number.isFinite(enemy)) {
      evidence.after += ` You were ${metres(gap(self, after.ball))} m from the ball and ` +
        `the nearest opponent was ${metres(enemy)} m away.`;
    }
    if (!nearestNow.away && gap(later, after.ball) > foeGap + 350 &&
        approach(later, after.ball, closest, elapsed).speed < -120)
      evidence.after += " The first defender moved away.";
    const change = future.find(f => f.ball && f.t <= t + 1600 && f.cars.some(c => {
      const start = opponents.find(o => o.id === c.id);
      if (!start || c.id === closest.id) return false;
      const d = gap(c, f.ball!);
      return d < 1650 && gap(start, ball) - d > 260 && approach(c, f.ball!, start, (f.t - t) / 1000).speed > 350;
    }));
    if (change) evidence.after += ` Another opponent closed in within ${seconds(change.t - t)} s.`;
  }

  if (!result.threat && !result.space) {
    result.adjustment = readTeamPlay(before, now, after, me, team, opponents, sign, !!timedTouch);
    if (result.adjustment) result.evidence = result.adjustment.evidence;
  }
  return result;
}
