import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { fieldPoint, measuredPlay } from "./walkthroughMeasuredPlay";
import type { LiveRead, Moment } from "./walkthroughPlayForecast";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, reviewContext, validRoleSize, type ReplayRole } from "./walkthroughRoles";
import type { TouchReview } from "./walkthroughTouches";

type Approach = NonNullable<Moment["approach"]>;
type Comparison = "near" | "different" | "unclear";
type Example = {
  t: number; elapsedMs: number; role: ReplayRole | null; approach: Approach;
  title: string; action: string; why: string; observed: string; context?: string;
  comparison: Comparison; routeErrorM?: number;
};
const counts = () => ({ different: 0, near: 0, unclear: 0, windows: 0 });
const metres = (value: number) => Math.round(value / 10) / 10;
const distance = (value: number) => metres(value) + " m";
const car = (f: Frame, id: string) => f.cars.find(c => c.id === id)!.p;

// Displacement of the car alone along a fixed direction. A moving ball
// rolling toward a stationary player must not count as an approach.
function along(a: Point, b: Point, start: Point, target: Point) {
  const dx = target[0] - start[0], dy = target[1] - start[1];
  const length = Math.hypot(dx, dy);
  return length < 100 ? 0 : ((b[0] - a[0]) * dx + (b[1] - a[1]) * dy) / length;
}

function buildup(before: Frame, now: Frame, roster: Map<string, Player>, id: string) {
  let biggest = 0, text: string | undefined;
  for (const other of now.cars) {
    if (other.id === id) continue;
    const p = car(before, other.id), gap = contactDistance(other.p, now.ball!);
    const gain = contactDistance(p, before.ball!) - gap;
    const move = along(p, other.p, p, before.ball!);
    if (Math.min(gap, gap + gain) > 1600 || Math.abs(move) < 400 ||
        gain * Math.sign(move) < 300 || Math.abs(move) <= biggest) continue;
    biggest = Math.abs(move);
    const who = roster.get(other.id)!.team === roster.get(id)!.team ? "a teammate" : "an opponent";
    const change = move > 0 ? "closed the gap to the ball by " : "moved away and the gap to the ball grew by ";
    text = "In the preceding " + (now.t - before.t) / 1000 + " s, " + who + " " +
      change + distance(Math.abs(gain)) + ".";
  }
  return text;
}

// Compare at the recorded car's timestamp. Interpolate the proposed path
// only, and never extend it through the proposed or observed contact.
function routeError(moment: Moment, now: Frame, after: Frame, id: string, hit?: number) {
  const plan = moment.forecast?.play, path = plan?.car;
  const t = after.t - now.t;
  if (!path?.length || path[0].t !== 0 || !fieldPoint(path[0].p) ||
      contactDistance(path[0].p, car(now, id)) > 1 || (hit != null && hit < after.t) ||
      t > (plan?.contactAt ?? Infinity)) return;
  const i = path.findIndex(s => s.t >= t);
  if (i < 1) return;
  const a = path[i - 1], b = path[i];
  if (a.t >= b.t || !fieldPoint(a.p) || !fieldPoint(b.p)) return;
  const fraction = (t - a.t) / (b.t - a.t);
  const expected = a.p.map((v, j) => v! + fraction * (b.p[j]! - v!)) as Point;
  return contactDistance(car(after, id), expected);
}

// Check the space around the positioning targets from tryCover. Give
// leeway for alternate routes, but require a playable distance. To credit
// a new lane, compare both car positions with the same final ball position.
// The ball drifting away from a parked car cannot create that movement.
function placement(approach: "cover" | "wide", p: Point, q: Point, ball: Point, next: Point, sign: number) {
  const depth = (b: Point, at: Point) => sign * (b[1] - at[1]);
  const side = (b: Point, at: Point) => Math.abs(at[0] - b[0]);
  const lane = (b: Point, at: Point) => goalLaneOffset(at, b, sign);
  const fits = (b: Point, at: Point) => {
    if (at[2]! >= 200 || contactDistance(at, b) > 3000) return false;
    const d = depth(b, at);
    return approach === "cover" ? d >= 450 && d <= 2800 && lane(b, at) <= 950 :
      d >= 250 && d <= 1900 && side(b, at) >= 800 && side(b, at) <= 2500;
  };
  if (!fits(next, q)) return false;
  const opened = contactDistance(q, next) - contactDistance(p, ball);
  if (fits(ball, p)) return opened <= 400;
  const toward = (measure: (b: Point, at: Point) => number, target: number) =>
    Math.abs(measure(next, p) - target) - Math.abs(measure(next, q) - target) >= 250;
  return approach === "cover" ? toward(lane, 0) || toward(depth, 1550) :
    toward(side, 1650) || toward(depth, 800);
}

function compare(approach: Approach, now: Frame, after: Frame, id: string, sign: number,
  hit?: number, error?: number) {
  const p = car(now, id), q = car(after, id), ball = now.ball!, next = after.ball!;
  const gap = contactDistance(p, ball), end = contactDistance(q, next);
  const closing = along(p, q, p, ball);
  const touch = hit == null ? "" : "A touch was recorded " + (hit - now.t) / 1000 + " s later. ";
  const spacing = "The gap to the ball went from " + distance(gap) + " to " + distance(end) + ".";
  const seen = (comparison: Comparison, detail: string) => ({ comparison, observed: touch + detail });
  if (approach === "cover" || approach === "wide") {
    const depth = sign * (next[1] - q[1]), lateral = Math.abs(q[0] - next[0]);
    const lane = goalLaneOffset(q, next, sign);
    if (closing >= 400 && gap - end >= 350 && end <= 380)
      return seen("different", "The car drove in toward the ball. " + spacing);
    const similar = hit == null && (error == null || error <= 600) && placement(approach, p, q, ball, next, sign);
    const result = similar ? "near" : "unclear";
    if (approach === "cover") return seen(result, "The car finished " + distance(Math.abs(depth)) +
      (depth >= 0 ? " behind" : " ahead of") + " the ball and " + distance(lane) + " off the line to its own goal.");
    return seen(result,
      "The car finished " + distance(lateral) + " to the side of the ball. " + spacing);
  }
  if (approach === "follow") {
    const travel = along(p, q, ball, next);
    if (Math.abs(travel) < 300) return seen("unclear", spacing);
    return seen(travel > 0 ? "near" : "different", "The car moved " + distance(Math.abs(travel)) +
      (travel > 0 ? " along" : " against") + " the ball’s horizontal direction of travel.");
  }
  if (approach === "carry" && (hit != null || gap <= 480)) {
    // A growing gap just after impact says little about the follow-up.
    if (hit != null && after.t - hit < 300) return seen("unclear", spacing);
    return seen(end <= 450 ? "near" : hit != null && end >= 1000 ? "different" : "unclear", spacing);
  }
  if (hit != null) return seen("near", spacing);
  if (ball[2]! > 340 && p[2]! <= 75 && q[2]! >= 220 && gap - end >= 250)
    return seen("near", "The car rose to " + distance(q[2]!) + " above the pitch. " + spacing);
  if (closing >= 400 && gap - end >= 300) return seen("near", "The car moved toward the ball. " + spacing);
  if (closing <= -400 && end - gap >= 300) return seen("different", "The car moved away from the ball. " + spacing);
  return seen("unclear", spacing);
}

// Offline only. The caller supplies already-computed decisions. A nearby
// route and a similar action are separate observations, neither a score.
export function checkChoices(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number, touches: TouchReview[], reads: LiveRead[]) {
  const totals = counts();
  const byApproach: Record<Approach, ReturnType<typeof counts>> = {
    block: counts(), carry: counts(), cover: counts(), follow: counts(), strike: counts(), wide: counts(),
  };
  const candidates: Example[] = [], errors: number[] = [];
  const roster = new Map(players.map(p => [p.id, p]));
  const index = new Map(frames.map((f, i) => [f.t, i]));
  if (validRoleSize(size) && sampleMs > 0 && sampleMs <= 1000 && players.length === roster.size &&
      frames.every((f, i) => Number.isFinite(f.t) && (!i || f.t > frames[i - 1].t))) {
    const { playing } = measuredPlay(frames, events, roster, size, sampleMs);
    const contacts = [
      ...touches.flatMap(row => row.touches.map(h => ({ exact: !h.approximate, id: row.playerId, t: h.t }))),
      ...events.filter(e => /touch|shot|save|ball ?hit/i.test(e.label))
        .map(e => ({ exact: false, id: e.playerId, t: e.t })),
    ].sort((a, b) => a.t - b.t);
    const until = new Map<string, number>();
    for (const { playerId: id, moments } of reads) {
      const player = roster.get(id);
      if (!player?.linked || player.tracked === false || player.team == null) continue;
      let cursor = 0;
      for (const m of moments) {
        const i = index.get(m.t), approach = m.approach;
        if (!approach || i == null || !playing[i] || m.t < (until.get(id) ?? -Infinity)) continue;
        let j = i;
        while (playing[j + 1] && frames[j].t < m.t + 900) j++;
        const now = frames[i], after = frames[j], elapsedMs = after.t - m.t;
        if (elapsedMs < 900 || elapsedMs > 1100) continue;
        while (cursor < contacts.length && contacts[cursor].t <= m.t) cursor++;
        let k = cursor;
        while (k < contacts.length && contacts[k].t <= after.t) k++;
        const hits = contacts.slice(cursor, k);
        if (hits.some(h => h.id !== id)) continue;
        const hit = hits.find(h => h.exact)?.t;
        until.set(id, after.t);
        const error = hits.some(h => !h.exact) ? undefined : routeError(m, now, after, id, hit);
        const result = compare(approach, now, after, id, player.team === 0 ? 1 : -1, hit, error);
        if (error != null) errors.push(error);
        let prior = i;
        while (playing[prior] && m.t - frames[prior - 1].t <= 1100) prior--;
        const context = m.t - frames[prior].t >= 500 ? buildup(frames[prior], now, roster, id) : undefined;
        const role = reviewContext(now, roster, id, player.team, size)?.role ?? null;
        candidates.push({ ...result, action: m.action, approach, context, elapsedMs, role,
          routeErrorM: error == null ? undefined : metres(error), t: m.t, title: m.title, why: m.why });
        for (const row of [totals, byApproach[approach]]) {
          row.windows++;
          row[result.comparison]++;
        }
      }
    }
  }
  const examples: Example[] = [];
  // Examples illustrate all outcomes. Only the aggregate counts represent
  // their frequency. Prefer a second distinct situation in each group.
  for (const comparison of ["different", "near", "unclear"] as const) {
    const group = candidates.filter(c => c.comparison === comparison)
      .sort((a, b) => Number(!!b.context) - Number(!!a.context) || Number(b.routeErrorM != null) -
        Number(a.routeErrorM != null) || a.t - b.t);
    const first = group[0];
    if (!first) continue;
    examples.push(first);
    const other = group.find(c => c.approach !== first.approach) ??
      group.find(c => Math.abs(c.t - first.t) >= 3000) ?? group[1];
    if (other) examples.push(other);
  }
  examples.sort((a, b) => a.t - b.t);
  errors.sort((a, b) => a - b);
  const mid = Math.floor(errors.length / 2);
  const medianErrorM = errors.length ? metres((errors[mid] + errors[errors.length - 1 - mid]) / 2) : null;
  const method = "Compare movement and spacing 0.9 to 1.1 s later in separate intervals per player. " +
    "Skip interruptions, missing cars and known touches by other or unidentified cars. " +
    "Look for a touch or approach for strikes and blocks, a gap within 4.5 m for possession, " +
    "or at least 3 m along the ball’s path for a follow. " +
    "For support, look for holding or moving into a lane within 30 m of the ball and within 6 m of any timed route. " +
    "Wide means 8–25 m to the side and 2.5–19 m behind. Cover means 4.5–28 m behind and " +
    "within 9.5 m of the line from ball to goal. " +
    "Route distance compares recorded and projected car positions where both exist. " +
    "Similarity cannot establish intent or whether a play was better.";
  return { ...totals, byApproach, examples, method, route: { medianErrorM, samples: errors.length } };
}
