import type { Point, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer } from "./walkthroughCoaching";
import { contactDistance } from "./walkthroughPressure";
import type { TouchReview } from "./walkthroughTouches";
import { readTeamPlay, type TeamRead } from "./walkthroughTeamPlay";

type Car = Frame["cars"][number];
type Roster = ReadonlyMap<string, WalkthroughCoachPlayer>;
export type Situation = {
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

// Incoming velocity can be stale immediately after a touch. Check where the
// ball actually went in the next observation before suggesting a retreat.
function goalTime(ball: Point, next: Point, sign: number, dt: number) {
  const toLine = 5120 + sign * ball[1];
  const toward = sign * (ball[1] - next[1]);
  if (toward / dt < 250 || toLine <= 0 || ball[2] === null || next[2] === null) return;
  const fraction = toLine / toward;
  if (fraction * dt > 2.4 || Math.abs(ball[0] + (next[0] - ball[0]) * fraction) > 893) return;
  // A ball passing high over the crossbar is not a shot on the goal line.
  const z = ball[2] + (next[2] - ball[2]) * fraction + 325 * dt * dt * fraction * (1 - fraction);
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
  const touch = touches.find((h) => Math.abs(h.t - t) <= 350);
  const timedTouch = touch && !touch.approximate;
  result.intervention = !!touch || touches.some((h) => h.t > t && h.t <= t + 1200);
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
  if (!after?.ball || after.t - t < 450) return result;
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
  const look = future.filter((f) => f.t <= after.t);
  const first = look[0];
  if (!first.ball) return result;
  const immediate = goalTime(ball, first.ball, sign, (first.t - t) / 1000);
  const sustained = goalTime(ball, after.ball, sign, (after.t - t) / 1000);
  if (immediate && sustained) {
    result.threat = true;
    result.goalSeconds = Math.min(immediate, sustained);
  }
  result.relieved =
    !result.threat && (delta > 500 || (delta >= -150 && lateral > 800 && Math.abs(after.ball[0]) > 1250));
  if (!size || !before?.ball || ball[2] == null || me.p[2] == null) return result;
  const team = now.cars.filter((c) => c.id !== id && roster.get(c.id)?.team === side);
  const opponents = now.cars.filter((c) => roster.get(c.id)?.team === 1 - side);
  if (
    team.length !== size - 1 ||
    opponents.length !== size ||
    !opponents.length ||
    now.cars.some((c) => roster.get(c.id)?.tracked === false)
  )
    return result;
  const closest = opponents.reduce((a, b) => (gap(a, ball) <= gap(b, ball) ? a : b));
  const previous = before.cars.find((c) => c.id === closest.id);
  if (!previous) return result;
  const foeGap = gap(closest, ball),
    myGap = gap(me, ball);
  const motion = approach(closest, ball, previous, (t - before.t) / 1000);
  const later = after.cars.find((c) => c.id === closest.id);
  const self = after.cars.find((c) => c.id === id);
  if (!later || !self) return result;
  const opening = gap(later, after.ball) - foeGap;
  const away = motion.speed < -220 || (motion.speed < -50 && (motion.facing ?? 1) < -0.6);
  const movedAway =
    gap(later, ball) - foeGap > 320 && approach(later, after.ball, closest, (after.t - t) / 1000).speed < -120;
  result.opponentRetreat = away && opening > 350;
  // Check each car independently. A beaten challenger does not give the
  // player room if a second defender steps in or their partner takes over.
  const readings = future
    .filter((f) => f.t <= t + 2000)
    .map((f) => {
      const actor = f.cars.find((c) => c.id === id);
      if (!f.ball || !actor) return;
      const mates = f.cars.filter((c) => team.some((m) => m.id === c.id));
      const enemies = f.cars.filter((c) => opponents.some((o) => o.id === c.id));
      if (mates.length !== team.length || enemies.length !== opponents.length) return;
      const enemy = nearest(enemies, f.ball),
        own = gap(actor, f.ball),
        mate = nearest(mates, f.ball);
      const closing = enemies.find((c) => {
        const d = gap(c, f.ball!),
          prior = opponents.find((o) => o.id === c.id)!;
        const speed = approach(c, f.ball!, prior, (f.t - t) / 1000).speed;
        return (
          f.t <= t + 1600 && f.ball![2]! <= 450 && d < 1650 && gap(prior, ball) - d > 260 && (d < 650 || speed > 350)
        );
      });
      return { closing: closing?.id, enemy, mate, own, t: f.t };
    });
  const next = readings.find((r) => r?.t === after.t);
  if (!next || readings.some((r) => !r)) return result;
  result.closing = readings.some((r) => r?.closing);
  result.secondChallenge = myGap <= 520 && readings.some((r) => r?.closing && r.closing !== closest.id);
  if (movedAway && opening > 350) result.opponentRetreat = true;
  result.teammateControl = team.some(
    (m) =>
      gap(m, ball) < 480 &&
      gap(m, ball) + 300 < Math.min(foeGap, myGap) &&
      look.every((f) => {
        const car = f.cars.find((c) => c.id === m.id);
        return (
          car &&
          f.ball &&
          gap(car, f.ball) < 530 &&
          nearest(
            f.cars.filter((c) => roster.get(c.id)?.team !== side),
            f.ball
          ) > 900
        );
      })
  );
  const access =
    myGap < 480 &&
    me.p[2] < 260 &&
    ball[2] < 300 &&
    myGap + 240 < nearest(team, ball) &&
    (timedTouch || myGap + 250 < foeGap);
  const follow =
    next.own < 550 ||
    (next.own < 1650 &&
      gap(self, ball) > myGap &&
      (self.p[0] - me.p[0]) * (after.ball[0] - ball[0]) + (self.p[1] - me.p[1]) * (after.ball[1] - ball[1]) > 0);
  result.space =
    access &&
    follow &&
    !result.threat &&
    !result.closing &&
    (foeGap > 950 || result.opponentRetreat || (foeGap > 480 && opening > 800 && motion.speed < 100)) &&
    readings.every((r) => r && (r.t - t < 450 || (r.enemy > Math.max(950, r.own + 500) && r.mate > r.own + 200)));
  if (result.space) result.intervention = true;
  if (result.opponentRetreat || result.space || result.closing) {
    const verb = result.opponentRetreat && away ? " and moving away" : "";
    evidence.at += ` The closest opponent was ${metres(foeGap)} m from the ball${verb}.`;
    evidence.after =
      `${elapsed} s later, you were ${metres(next.own)} m from the ball and the nearest opponent was ` +
      `${metres(next.enemy)} m away.`;
    if (result.opponentRetreat && !away) evidence.after += " The first defender moved away.";
    const change = readings.find((r) => r?.closing && r.closing !== closest.id);
    if (change) evidence.after += ` Another opponent closed in within ${seconds(change.t - t)} s.`;
  }
  if (!result.threat && !result.space) {
    result.adjustment = readTeamPlay(before, now, after, me, team, opponents, sign, !!timedTouch);
    if (result.adjustment) result.evidence = result.adjustment.evidence;
  }
  return result;
}
