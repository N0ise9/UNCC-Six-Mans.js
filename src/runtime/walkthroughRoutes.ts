import type { Evaluation, Point, Sample, WalkthroughCoachPlayer } from "./walkthroughCoaching";

type Roster = Map<string, WalkthroughCoachPlayer>;
type Car = Sample["frame"]["cars"][number];
type GroundStep = { t: number; car: Point; ball: Point; speed: number };
const gap = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const ground = (p: Point) => p[2] !== null && p[2] >= 0 && p[2] < 110 && Math.abs(p[0]) < 4096 && Math.abs(p[1]) < 5120;
const point = (x: number, y: number): Point => [x, y, 18];
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));

// Integrate the turn in short steps so crossing a pad or defender between display samples counts.
// A route keeps the recorded ball trajectory. It makes no assumptions about how other cars respond.
function drive(before: Sample, future: Sample[], via: Point, end: Point, speedLimit: number): GroundStep[] {
  const now = future[0],
    dt = (now.t - before.t) / 1000;
  let [x, y] = now.car,
    vx = (x - before.car[0]) / dt,
    vy = (y - before.car[1]) / dt;
  const steps: GroundStep[] = [{ ball: now.ball, car: now.car, speed: Math.hypot(vx, vy), t: now.t }];
  let target = via;
  for (let i = 1; i < future.length; i++) {
    const a = future[i - 1],
      b = future[i],
      count = Math.ceil((b.t - a.t) / 50);
    const step = (b.t - a.t) / (count * 1000);
    for (let j = 1; j <= count; j++) {
      if (Math.hypot(via[0] - x, via[1] - y) <= 145) target = end;
      const dx = target[0] - x,
        dy = target[1] - y,
        dist = Math.hypot(dx, dy);
      const speed = target === via ? speedLimit : Math.min(speedLimit, Math.sqrt(2000 * dist));
      const ax = (dx / (dist || 1)) * speed - vx,
        ay = (dy / (dist || 1)) * speed - vy;
      const steering = Math.min(1, (1100 * step) / (Math.hypot(ax, ay) || 1));
      vx += ax * steering;
      vy += ay * steering;
      x += vx * step;
      y += vy * step;
      if (Math.abs(x) > 4010 || Math.abs(y) > 5040) return steps;
      const f = j / count;
      const ball: Point = [
        a.ball[0] + (b.ball[0] - a.ball[0]) * f,
        a.ball[1] + (b.ball[1] - a.ball[1]) * f,
        a.ball[2] === null || b.ball[2] === null ? null : a.ball[2] + (b.ball[2] - a.ball[2]) * f,
      ];
      steps.push({
        ball,
        car: point(Math.round(x), Math.round(y)),
        speed: Math.hypot(vx, vy),
        t: Math.round(a.t + f * (b.t - a.t)),
      });
    }
  }
  return steps;
}

function evaluation(
  tactic: "backPost" | "boostSteal" | "demolition",
  label: string,
  detail: string,
  outcome: string,
  target: Point,
  score: number,
  steps: GroundStep[]
): Evaluation {
  const path = steps
    .filter((_, i) => i % 5 === 0 || i === steps.length - 1)
    .map(({ t, car, ball }) => ({ ball, car, t }));
  const marker = { backPost: "Far post", boostSteal: "Corner boost", demolition: "Possible demolition" }[tactic];
  const advanced = {
    backPost: "Enter from the far side with enough momentum to cover a near-post shot or a pass across goal.",
    boostSteal: "Skip the pad if the defender gets there first or the ball breaks toward midfield.",
    demolition: "Check that a shot is still possible. If the defender jumps or turns away, rotate back.",
  }[tactic];
  return {
    choice: { advanced, detail, label, tactic, target, weight: score },
    option: { label, outcome, path, target: { label: marker, p: target } },
    score,
  };
}

// Use actual observations on both sides of the time. Anonymous markers without a persistent slot
// cannot establish the motion of a defender or a single car's boost gain.
function track(future: Sample[], id: string) {
  return future.filter((s) => s.frame.t === s.t).map((s) => ({ car: s.frame.cars.find((c) => c.id === id), t: s.t }));
}
function fractionAtPoint(a: Point, b: Point, p: Point) {
  const x = b[0] - a[0],
    y = b[1] - a[1];
  return clamp(((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1), 0, 1);
}
function between(a: Point, b: Point, f: number): Point {
  return point(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
}
function distanceToSegment(a: Point, b: Point, p: Point) {
  return gap(p, between(a, b, fractionAtPoint(a, b, p)));
}

function routeBlocked(steps: GroundStep[], future: Sample[], roster: Roster, actorId: string, targetId?: string) {
  const observations = future.filter((s) => s.frame.t === s.t);
  for (let i = 1; i < observations.length; i++) {
    const a = observations[i - 1],
      b = observations[i];
    for (const other of a.frame.cars) {
      if (other.id === actorId || other.id === targetId || roster.get(other.id)?.tracked === false || !ground(other.p))
        continue;
      const next = b.frame.cars.find((c) => c.id === other.id);
      if (!next || !ground(next.p) || b.t - a.t > 1100 || gap(other.p, next.p) > 200 + 2.3 * (b.t - a.t)) continue;
      if (
        steps.some(
          (s) => s.t >= a.t && s.t <= b.t && gap(s.car, between(other.p, next.p, (s.t - a.t) / (b.t - a.t))) < 215
        )
      )
        return true;
    }
  }
  return false;
}

function backPost(
  before: Sample,
  future: Sample[],
  dir: number,
  mates: Car[],
  opponents: Car[],
  roster: Roster,
  actorId: string
): Evaluation | null {
  const now = future[0],
    ball = now.ball,
    ownDepth = -dir * ball[1],
    wing = Math.sign(ball[0]);
  if (
    ownDepth < 2100 ||
    Math.abs(ball[0]) < 1450 ||
    gap(now.car, ball) < 1100 ||
    -dir * now.car[1] > 4650 ||
    !mates.some((c) => gap(c.p, ball) < 800) ||
    !opponents.some((c) => gap(c.p, ball) < 1000)
  )
    return null;
  const via = point(-wing * 1170, -dir * 3730),
    post = point(-wing * 690, -dir * 4730);
  if (gap(now.car, post) < 1250 || mates.some((c) => gap(c.p, post) < 800)) return null;
  // A third defender cutting across the ball-side challenge would interfere with first cover.
  const steps = drive(before, future, via, post, (now.boost ?? 0) >= 20 ? 1810 : 1430);
  const last = steps.at(-1)!;
  if (
    last.t !== future.at(-1)!.t ||
    steps.some((s) => gap(s.car, s.ball) < 520) ||
    future.some((s) => gap(s.car, s.ball) < 320)
  )
    return null;
  const actual = future.at(-1)!.car,
    improvement = gap(actual, post) - gap(last.car, post);
  if (
    improvement < 520 ||
    gap(now.car, post) - gap(actual, post) > 500 ||
    gap(last.car, post) > 1900 ||
    future.some((s) => -dir * s.ball[1] < 1100) ||
    routeBlocked(steps, future, roster, actorId)
  )
    return null;
  return evaluation(
    "backPost",
    "Rotate through the far post",
    "A teammate and an opponent were close to the ball. Give your teammate room and cover the opposite post.",
    `The wider line leaves room for the challenge and ends ${Math.round(improvement / 100)} m closer to the far post.`,
    post,
    1.1 + Math.min(0.09, improvement / 18000),
    steps
  );
}

function boostSteal(
  before: Sample,
  future: Sample[],
  dir: number,
  opponents: Car[],
  roster: Roster,
  actorId: string,
  onExitOnly: boolean
): Evaluation | null {
  const now = future[0],
    wing = Math.sign(now.car[0]),
    pad = point(wing * 3072, dir * 4096);
  if (
    now.boost === undefined ||
    now.boost > 48 ||
    dir * now.car[1] < 3740 ||
    gap(now.car, pad) > 1500 ||
    gap(now.car, pad) < 250 ||
    future.some((s, i) => i > 0 && distanceToSegment(future[i - 1].car, s.car, pad) < 260)
  )
    return null;
  const exit = point(wing * 3130, dir * 1900);
  const actualEnd = future.at(-1)!.car;
  if (onExitOnly) {
    // With only the covering teammate, keep the pad on the player's existing exit. Budget
    // at most 2.5 metres of extra travel and compare the simulated recovery with the recorded one.
    const detour = gap(now.car, pad) + gap(pad, actualEnd) - gap(now.car, actualEnd);
    if (
      dir * (before.car[1] - now.car[1]) < 0.25 * (now.t - before.t) ||
      dir * (now.car[1] - actualEnd[1]) < 750 ||
      detour > 250 ||
      wing * actualEnd[0] < 1700 ||
      future.some((s) => dir * s.ball[1] < 2200)
    )
      return null;
  }
  const steps = drive(before, future, pad, exit, now.boost >= 20 ? 1800 : 1430);
  const arrival = steps.find((s) => gap(s.car, pad) <= 145);
  if (
    !arrival ||
    steps.at(-1)!.t !== future.at(-1)!.t ||
    dir * (arrival.car[1] - steps.at(-1)!.car[1]) < 280 ||
    steps.some((s) => gap(s.car, s.ball) < 350) ||
    (onExitOnly && dir * (steps.at(-1)!.car[1] - actualEnd[1]) > 200)
  )
    return null;
  for (const opponent of opponents) {
    const seen = track(future, opponent.id);
    for (let i = 1; i < seen.length; i++) {
      const a = seen[i - 1],
        b = seen[i],
        elapsed = b.t - a.t;
      if (
        !a.car ||
        !b.car ||
        elapsed > 1100 ||
        a.car.boost === undefined ||
        b.car.boost === undefined ||
        b.car.boost < 78 ||
        b.car.boost - a.car.boost < 45 ||
        !ground(a.car.p) ||
        !ground(b.car.p) ||
        gap(a.car.p, b.car.p) > 200 + 2.3 * elapsed
      )
        continue;
      const f = fractionAtPoint(a.car.p, b.car.p, pad),
        crossing = a.t + f * elapsed;
      const earliest = a.t + (1000 * Math.max(0, gap(a.car.p, pad) - 200)) / 2300;
      if (gap(between(a.car.p, b.car.p, f), pad) > 170 || arrival.t + 50 >= earliest || crossing - arrival.t > 1350)
        continue;
      if (routeBlocked(steps, future, roster, actorId)) return null;
      return evaluation(
        "boostSteal",
        "Steal the corner boost on your way out",
        `You had ${now.boost} boost. An opponent went from ${a.car.boost} to ${b.car.boost} boost at the corner pad.`,
        "The route reaches the pad first, then turns toward midfield. You could deny the pickup if the pad was lit.",
        pad,
        1.12,
        steps
      );
    }
  }
  return null;
}

function demolition(
  before: Sample,
  future: Sample[],
  dir: number,
  opponents: Car[],
  roster: Roster,
  actorId: string
): Evaluation | null {
  const now = future[0],
    dt = (now.t - before.t) / 1000;
  const vx = (now.car[0] - before.car[0]) / dt,
    vy = (now.car[1] - before.car[1]) / dt;
  const speed = Math.hypot(vx, vy),
    boostNeeded = Math.max(0, (2220 - speed) / 850) * 34;
  if (
    speed < 1510 ||
    speed > 2350 ||
    (speed < 2200 && (now.boost ?? 0) < boostNeeded + 4) ||
    dir * (now.ball[1] - before.ball[1]) < 180 * dt ||
    Math.abs(now.ball[0]) > 2150
  )
    return null;
  for (const opponent of opponents) {
    const prior = before.frame.cars.find((c) => c.id === opponent.id),
      separation = gap(opponent.p, now.car);
    if (
      !prior ||
      !ground(prior.p) ||
      !ground(opponent.p) ||
      dir * opponent.p[1] < 3300 ||
      Math.abs(opponent.p[0]) > 1150 ||
      dir * (opponent.p[1] - now.ball[1]) < 350 ||
      separation < 900 ||
      separation > 3200 ||
      gap(prior.p, opponent.p) / dt > 580
    )
      continue;
    const lead = Math.min(1.4, separation / 2150);
    const intercept = point(
      opponent.p[0] + (lead * (opponent.p[0] - prior.p[0])) / dt,
      opponent.p[1] + (lead * (opponent.p[1] - prior.p[1])) / dt
    );
    const dx = intercept[0] - now.car[0],
      dy = intercept[1] - now.car[1],
      dist = Math.hypot(dx, dy);
    if (!dist || (vx * dx + vy * dy) / (speed * dist) < 0.77) continue;
    const through = point(intercept[0] + (dx / dist) * 1200, intercept[1] + (dy / dist) * 1200);
    const steps = drive(before, future, intercept, through, 2280),
      seen = track(future, opponent.id);
    let projected = -1,
      defenderAtContact = intercept,
      actualGap = Infinity;
    for (let i = 1; i < seen.length; i++) {
      const a = seen[i - 1],
        b = seen[i],
        span = b.t - a.t;
      if (
        !a.car ||
        !b.car ||
        !ground(a.car.p) ||
        !ground(b.car.p) ||
        span > 1100 ||
        gap(a.car.p, b.car.p) / (span / 1000) > 850
      )
        break;
      let relative: Point | undefined;
      for (const s of future) {
        if (s.t < a.t || s.t > b.t) continue;
        const defender = between(a.car.p, b.car.p, (s.t - a.t) / span);
        const next = point(s.car[0] - defender[0], s.car[1] - defender[1]);
        if (relative) actualGap = Math.min(actualGap, distanceToSegment(relative, next, point(0, 0)));
        relative = next;
      }
      if (projected >= 0) continue;
      projected = steps.findIndex((s, j) => {
        if (j === 0 || s.t <= a.t || s.t > b.t || s.speed < 2200) return false;
        const defender = between(a.car!.p, b.car!.p, (s.t - a.t) / span),
          prior = steps[j - 1].car;
        if (gap(s.car, defender) > 125) return false;
        const alignment =
          (s.car[0] - prior[0]) * (defender[0] - prior[0]) + (s.car[1] - prior[1]) * (defender[1] - prior[1]);
        return alignment > 0.75 * gap(s.car, prior) * gap(defender, prior);
      });
      if (projected >= 0) defenderAtContact = between(a.car.p, b.car.p, (steps[projected].t - a.t) / span);
    }
    if (projected < 0 || actualGap < 350 || steps[projected].t - now.t < 450) continue;
    const approach = steps.slice(0, projected + 1);
    if (approach.some((s) => gap(s.car, s.ball) < 320) || routeBlocked(approach, future, roster, actorId, opponent.id))
      continue;
    return evaluation(
      "demolition",
      "Look for a demolition in front of goal",
      "One teammate was near the advancing ball and another had cover. You were driving toward a defender.",
      "This line could meet the defender at demolition speed. Whether a shooting lane opens depends on the next touch.",
      defenderAtContact,
      1.14,
      approach
    );
  }
  return null;
}

export function evaluateWalkthroughRoutes(
  before: Sample,
  now: Sample,
  future: Sample[],
  side: 0 | 1,
  roster: Roster,
  actorId: string,
  mode: "decision" | "execution"
): Evaluation[] {
  if (!ground(before.car) || !ground(now.car) || future.length < 3 || now.ball[2] === null || now.ball[2] > 370)
    return [];
  const dir = side === 0 ? 1 : -1;
  const mates = now.frame.cars.filter((c) => c.id !== actorId && roster.get(c.id)?.team === side && ground(c.p));
  const opponents = now.frame.cars.filter((c) => roster.get(c.id)?.team === 1 - side && ground(c.p));
  if (!mates.length || !opponents.length) return [];
  if (mode === "decision") {
    const recovery = backPost(before, future, dir, mates, opponents, roster, actorId);
    return recovery ? [recovery] : [];
  }
  const mateOnBall = mates.find((c) => gap(c.p, now.ball) < 650);
  // Preserve goal-side cover before spending time off the ball. A demo also needs attacking support.
  if (
    !mates.some((c) => c !== mateOnBall && Math.abs(c.p[0]) < 2050 && dir * (now.ball[1] - c.p[1]) > 1300 &&
      future.every(s => {
        if (s.t !== s.frame.t) return true;
        const cover = s.frame.cars.find(car => car.id === c.id);
        return cover && ground(cover.p) && Math.abs(cover.p[0]) < 2200 && dir * (s.ball[1] - cover.p[1]) > 700;
      })) ||
    future.some((s) => dir * s.ball[1] < 1750 || gap(s.ball, s.car) < 420)
  )
    return [];
  const tracked = opponents.filter((c) => roster.get(c.id)?.tracked !== false);
  return [
    mateOnBall ? demolition(before, future, dir, tracked, roster, actorId) : null,
    boostSteal(before, future, dir, tracked, roster, actorId, !mateOnBall),
  ].filter((r): r is Evaluation => r !== null);
}
