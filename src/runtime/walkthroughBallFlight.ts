import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame } from "./walkthroughCoaching";
import { phaseBoundary } from "./walkthroughMeasuredPlay";

type Vec = [number, number, number];
type Surface = "ground" | "ceiling" | "side wall" | "back wall" | "corner" | "post" | "crossbar";
type Position = { t: number; p: Vec };
type Contact = { gap: number; normal: Vec; surface: Surface };
export type BallFlight = {
  source: "measured" | "estimated" | "simulated";
  velocity: Vec;
  path: Position[];
  bounces: (Position & { surface: Surface })[];
  goal?: Position & { side: 0 | 1 };
};

// Standard Soccar only. Centimetres, seconds and radians internally. The
// collision envelope uses the observed resting height, rounded to 1 cm.
// https://wiki.rlbot.org/v5/botmaking/useful-game-values/
const radius = 93, gravity = 650, drag = 0.03056, maxSpeed = 6000;
const wall = 4096, end = 5120, ceiling = 2048, corner = 8064, ramp = 256;
const post = 892.755, bar = 642.775;
const rounded = ([x, y, z]: Vec): Vec => [Math.round(x), Math.round(y), Math.round(z)];
const valid = (p: Point | null): p is Vec => Array.isArray(p) && p.length === 3 &&
  Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]);
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const scaleBy = (v: Vec, k: number): Vec => [v[0] * k, v[1] * k, v[2] * k];
const move = (a: Vec, b: Vec, k: number): Vec => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
const between = (a: Vec, b: Vec, k: number) => move(a, move(b, a, -1), k);
const cross = (a: Vec, b: Vec): Vec =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function limit(v: Vec, max: number): Vec {
  const speed = Math.hypot(...v);
  return speed <= max ? v : scaleBy(v, max / speed);
}

// Distance from the ball's surface to the nearest arena feature. The lower
// ramps are circular approximations. The goal opening interrupts both the
// back wall and its ramp. Use distance to the edges inside the mouth so a
// glancing shot can deflect off a post or crossbar instead of scoring.
function clearance([x, y, z]: Vec): Contact {
  const ax = Math.abs(x), ay = Math.abs(y), sx = x < 0 ? 1 : -1, sy = y < 0 ? 1 : -1;
  let nearest: Contact = z <= ceiling / 2
    ? { gap: z - radius, normal: [0, 0, 1], surface: "ground" }
    : { gap: ceiling - z - radius, normal: [0, 0, -1], surface: "ceiling" };
  function check(distance: number, normal: Vec, surface: Surface) {
    if (distance - radius < nearest.gap) nearest = { gap: distance - radius, normal, surface };
  }
  function face(distance: number, nx: number, ny: number, surface: Surface) {
    // Taper the back-wall ramp into the post. A square end to the ramp
    // would make a shot along the goal line jump sideways instantaneously.
    const taper = surface === "back wall" && ax < post + ramp;
    const slope = taper ? (ramp - radius) / ramp : 0;
    const bend = taper ? radius + slope * (ax - post) : ramp;
    if (distance >= bend || z >= bend) return check(distance, [nx, ny, 0], surface);
    const a = bend - distance, b = bend - z, length = Math.hypot(a, b);
    const lateral = sx * slope * ((a + b) / length - 1);
    const scale = Math.hypot(lateral, 1);
    check(radius + (bend - length - radius) / scale,
      [(nx * a / length + lateral) / scale, ny * a / length / scale, b / length / scale], surface);
  }
  face(wall - ax, sx, 0, "side wall");
  face((corner - ax - ay) * Math.SQRT1_2, sx * Math.SQRT1_2, sy * Math.SQRT1_2, "corner");
  if (ay <= end && (ax >= post || z >= bar)) {
    face(end - ay, 0, sy, "back wall");
  } else {
    const lateral = post - ax, vertical = bar - z, depth = Math.max(0, end - ay);
    if (depth === 0) {
      check(lateral, [sx, 0, 0], "post");
      check(vertical, [0, 0, -1], "crossbar");
    } else {
      const d = Math.hypot(depth, lateral), h = Math.hypot(depth, vertical);
      check(d, [sx * lateral / d, sy * depth / d, 0], "post");
      check(h, [0, sy * depth / h, -vertical / h], "crossbar");
    }
  }
  return nearest;
}

function inPlay(p: Point | null): p is Vec {
  return valid(p) && Math.abs(p[1]) < end + radius && clearance(p).gap >= -15;
}

// The tangential impulse opposes the slip of the contact point. It also
// changes the ball's spin, which can redirect the next rebound.
// https://www.smish.dev/rocket_league/ball_simulation_1/
function rebound(v: Vec, spin: Vec, normal: Vec) {
  const incoming = Math.max(0, -dot(v, normal));
  const tangent = move(v, normal, incoming);
  const slip = move(tangent, cross(normal, spin), radius);
  const friction = -0.285 * Math.min(1, 2 * incoming / Math.max(1, Math.hypot(...slip)));
  // Settle small impacts instead of drawing dozens of tiny floor bounces.
  const bounce = incoming >= 105;
  const velocity = move(move(tangent, slip, friction), normal, bounce ? 0.6 * incoming : 0);
  return {
    bounce,
    spin: limit(move(spin, cross(slip, normal), 2.5 * friction / radius), 6),
    velocity: limit(velocity, maxSpeed),
  };
}

// Follow the lower curve when the ball was already rolling along it. A
// different tangent every tick is one turn up the wall, not repeated hits.
function gliding(p: Vec, v: Vec, normal: Vec) {
  if (p[2] > ramp || normal[2] < 0) return false;
  const start = clearance(p);
  return start.gap < 0.5 && dot(start.normal, normal) > 0.9 && Math.abs(dot(v, start.normal)) < 35;
}

// Find the first point of contact on a short integration step. At a post
// the surface normal can change sharply even within a single tick.
function crossing(p: Vec, next: Vec) {
  const delta = move(next, p, -1);
  let a = 0, b = 1;
  for (let i = 0; i < 8; i++) {
    const m = (a + b) / 2;
    if (clearance(move(p, delta, m)).gap < 0) b = m;
    else a = m;
  }
  return b;
}

// No future car contacts are assumed. Both the untouched path and a proposed
// shot use this same integrator. t is milliseconds from the supplied origin.
export function simulateBallFlight(p: Point, velocity: Vec, horizonMs = 3000, spin?: Vec): BallFlight | undefined {
  if (!inPlay(p) || !valid(velocity) || !Number.isFinite(horizonMs) || horizonMs < 1) return;
  const duration = Math.min(3000, Math.floor(horizonMs));
  let position: Vec = [...p], v = limit(velocity, maxSpeed);
  const rolling = p[2] <= radius + 3 && Math.abs(v[2]) < 40;
  let angular: Vec = spin && valid(spin) ? limit(spin, 6)
    : rolling ? limit([-v[1] / radius, v[0] / radius, 0], 6) : [0, 0, 0];
  const path: Position[] = [{ p: rounded(position), t: 0 }];
  const flight: BallFlight = { bounces: [], path, source: "simulated", velocity: [...v] };
  const append = (t: number, point: Vec) => {
    const sample = { p: rounded(point), t: Math.round(t) };
    if (sample.t > path.at(-1)!.t) path.push(sample);
    return path.at(-1)!;
  };
  // Six 120 Hz integration steps per plotted 50 ms. Resolve the impact
  // within its step and advance the remaining fraction after reflection.
  for (let tick = 1; ; tick++) {
    const at = Math.min(duration, tick * 1000 / 120);
    let dt = (at - (tick - 1) * 1000 / 120) / 1000;
    for (let impact = 0; dt > 1e-8 && impact < 3; impact++) {
      const from = position, start = at - dt * 1000;
      const grounded = position[2] <= radius + 0.5 && Math.abs(v[2]) < 40;
      const nextV = limit([v[0] * (1 - drag * dt), v[1] * (1 - drag * dt),
        grounded ? 0 : v[2] * (1 - drag * dt) - gravity * dt], maxSpeed);
      const next = move(move(position, v, dt / 2), nextV, dt / 2);
      if (grounded) next[2] = radius;
      const hit = clearance(next);
      let bounce: Surface | undefined;
      if (hit.gap >= -1e-5) {
        position = next;
        v = nextV;
        dt = 0;
      } else if (gliding(position, v, hit.normal)) {
        position = move(next, hit.normal, -hit.gap);
        v = move(nextV, hit.normal, -dot(nextV, hit.normal));
        angular = limit(scaleBy(cross(hit.normal, v), 1 / radius), 6);
        dt = 0;
      } else {
        const fraction = -dot(nextV, hit.normal) >= 105 ? crossing(position, next) : 1;
        const contact = between(position, next, fraction);
        const { gap, normal, surface } = clearance(contact);
        position = move(contact, normal, -gap);
        const result = rebound(between(v, nextV, fraction), angular, normal);
        v = result.velocity;
        angular = result.spin;
        if (result.bounce) bounce = surface;
        dt *= 1 - fraction;
      }
      const time = at - dt * 1000;
      if (Math.abs(position[1]) >= end + radius) {
        const fraction = (end + radius - Math.abs(from[1])) / (Math.abs(position[1]) - Math.abs(from[1]));
        const crossed = between(from, position, fraction);
        const goal = append(Math.ceil(start + (time - start) * fraction), crossed);
        flight.goal = { ...goal, side: position[1] < 0 ? 0 : 1 };
        return flight;
      }
      if (bounce && Math.round(time) > (flight.bounces.at(-1)?.t ?? -1))
        flight.bounces.push({ ...append(time, position), surface: bounce });
    }
    if (tick % 6 === 0 || at === duration) append(at, position);
    if (at === duration) return flight;
  }
}

// Recover the velocity at the END of the interval from displacement under
// linear drag and gravity. Ground motion has no vertical gravity correction.
function estimate(prior: Vec, now: Vec, seconds: number): Vec {
  const scale = drag * seconds / Math.expm1(drag * seconds);
  const rolling = Math.max(prior[2], now[2]) <= radius + 15;
  return [(now[0] - prior[0]) * scale / seconds, (now[1] - prior[1]) * scale / seconds,
    rolling ? 0 : (now[2] - prior[2]) * scale / seconds - gravity * (1 - scale) / drag];
}

// The final frame is the decision. Only pass a measured, contiguous prefix
// ending there. Never estimate a velocity across a touch, goal or tracking gap.
export function predictBallFlight(frames: Frame[], events: Event[], horizonMs = 3000): BallFlight | undefined {
  const now = frames.at(-1), prior = frames.at(-2);
  if (!now || now.cut || !Number.isFinite(now.t) || !inPlay(now.ball)) return;
  const step = prior ? now.t - prior.t : 0;
  if (prior && (prior.cut || !(step >= 100 && step <= 1100) || !inPlay(prior.ball) ||
    Math.hypot(...move(now.ball, prior.ball, -1)) > maxSpeed * step / 1000 + 25)) return;
  const recent = events.filter(e => e.t <= now.t && (prior ? e.t > prior.t : e.t === now.t));
  if (recent.some(e => phaseBoundary.test(e.label))) return;
  let velocity = now.ballVelocity, span = horizonMs;
  if (velocity === undefined) {
    if (!prior || !inPlay(prior.ball)) return;
    // A replay can sample the ball more often than the other cars. Keep
    // those readings inside the last uninterrupted team-tracking step.
    let start = prior.t, ball = prior.ball;
    for (const reading of now.ballLeadIn ?? []) {
      const age = now.t - reading.t;
      if (reading.t > start && age >= 140 && age <= 500 && inPlay(reading.ball)) {
        start = reading.t;
        ball = reading.ball;
      }
    }
    if (recent.some(e => e.t > start && /touch|shot/i.test(e.label))) return;
    const dt = (now.t - start) / 1000;
    velocity = estimate(ball, now.ball, dt);
    span = Math.min(span, dt > 0.55 ? 1250 : dt > 0.3 ? 1800 : 2400);
  }
  if (!valid(velocity) || Math.hypot(...velocity) > maxSpeed + 10) return;
  const flight = simulateBallFlight(now.ball, velocity, span, now.ballSpin);
  if (flight) flight.source = now.ballVelocity ? "measured" : "estimated";
  return flight;
}
