import type { Point } from "./walkthroughCoaching";
import { simulateBallFlight, type BallFlight } from "./walkthroughBallFlight";
import {
  arrival, drive, estimatePosition, flat, offGround, type Arrival, type Driver, type Step,
} from "./walkthroughIntercept";

export type Branch = {
  label: string;
  firstInput?: string;
  cue?: string;
  path: Step[];
  car: Step[];
  contactAt?: number;
  launchAt?: number;
  bounces?: BallFlight["bounces"];
  goal?: BallFlight["goal"];
};

const gap = (p: Point, q: Point) => Math.hypot(flat(p, q), p[2]! - q[2]!);
const cap = (x: number, limit: number) => Math.max(-limit, Math.min(x, limit));
const near = (track: Step[], t: number) => {
  let i = 0;
  while (i + 1 < track.length && track[i].t < t) i++;
  const b = track[i], a = track[i - 1];
  if (!a || t === b.t) return b.p;
  const f = (t - a.t) / (b.t - a.t);
  return a.p.map((v, axis) => v! + (b.p[axis]! - v!) * f) as Point;
};

// Stop before another player's projected line intersects this example.
// After one second the uncertainty in that line is too high for a block.
function traffic(others: Driver[], p: Point, t: number) {
  if (t > 1100) return false;
  const dt = t / 1000;
  return others.some(d => {
    const { car, v, prediction } = d;
    const line: Point = [car.p[0] + dt * v[0], car.p[1] + dt * v[1], car.p[2]! + dt * v[2]];
    if (gap(p, line) < 170) return true;
    if (d.trend && gap(p, estimatePosition(d, t).p) < 170) return true;
    if (!prediction || prediction.probability < 0.55 || prediction.uncertainty > 600) return false;
    const estimated: Point = [car.p[0] + dt * (prediction.x - car.p[0]),
      car.p[1] + dt * (prediction.y - car.p[1]), line[2]];
    return gap(p, estimated) < 170 + dt * prediction.uncertainty;
  });
}

export function tryTouch(hit: Arrival, flight: BallFlight, others: Driver[], sign: number,
  kind: "carry" | "strike" | "block", deadline: number): Branch | undefined {
  if (kind === "carry") {
    const rolling = Math.hypot(flight.velocity[0], flight.velocity[1]);
    const soft = arrival(hit.driver, flight, Math.min(1550, rolling + 520));
    if (!soft || soft.t + 160 >= deadline || soft.t - hit.t > 420) return;
    hit = soft;
  }
  const { velocity, driver } = hit;
  if (driver.uncertain || hit.t > 2000 || hit.path.length < 2) return;
  // Fast oncoming shots can cross the contact envelope between two
  // samples. Find its entry, not a normal through the car at the endpoint.
  let t = hit.t;
  while (t > 50 && gap(near(hit.path, t - 5), near(flight.path, t - 5)) < 170) t -= 5;
  if (t < hit.launch && hit.mode !== "drive" || flight.bounces.some(b => Math.abs(b.t - t) < 55)) return;
  const p = near(flight.path, t);
  const car = hit.path.filter(s => s.t < t);
  car.push({ p: near(hit.path, t), t });
  const prior = flight.path.findLast(r => r.t <= t - 40);
  if (!prior || car.some(s => traffic(others, s.p, s.t) ||
    s.t < t - 55 && gap(s.p, near(flight.path, s.t)) < 155)) return;
  const end = car.at(-1)!.p, length = gap(end, p);
  if (length < 85) return;
  // The impulse is normal to the contact. A grounded nose meets the ball
  // above the car centre. Preserve tangential velocity and cap the impulse.
  const normal = [(p[0] - end[0]) / length, (p[1] - end[1]) / length,
    (p[2]! - end[2]!) / length * (hit.mode === "drive" ? 0.45 : 1)];
  const scale = Math.hypot(...normal);
  const n = normal.map(x => x / scale);
  const incoming = p.map((x, i) => (x! - prior.p[i]!) * 1000 / (t - prior.t));
  const closing = n.reduce((s, x, i) => s + x * (velocity[i] - incoming[i]), 0);
  if (closing < 55 || kind === "carry" && (closing > 870 || hit.mode !== "drive")) return;
  const impulse = Math.min(3100, closing * (kind === "carry" ? 1.04 : 1.38));
  const outgoing = incoming.map((x, i) => x + impulse * n[i]) as [number, number, number];
  if (sign * outgoing[1] < (kind === "block" ? -80 : 140)) return;
  const rebound = simulateBallFlight(p, outgoing, 950);
  if (!rebound || rebound.goal?.side === (sign === 1 ? 0 : 1)) return;
  const path: Step[] = flight.path.filter(s => s.t < t);
  path.push({ p, t });
  for (const s of rebound.path.slice(1)) {
    if (traffic(others, s.p, t + s.t)) break;
    path.push({ p: s.p, t: s.t + t });
  }
  const last = path.at(-1)!.t;
  if (last - t < 200) return;
  const bounces = [...flight.bounces.filter(b => b.t < t),
    ...rebound.bounces.filter(b => b.t + t <= last).map(b => ({ ...b, t: b.t + t }))];
  const goal = rebound.goal && rebound.goal.t + t <= last ? { ...rebound.goal, t: rebound.goal.t + t } : undefined;
  const label = kind === "block" ? "Block the shot" : kind === "carry" ? "Controlled touch" :
    hit.mode === "aerial" ? "Aerial touch" : "Play upfield";
  const launchAt = hit.mode !== "drive" && !offGround(driver.car) ? hit.launch : undefined;
  return { bounces, car, contactAt: t, firstInput: hit.firstInput, goal, label, launchAt, path };
}

// Pace the approach to a falling ball without boosting through the drop.
// Stop at the contact envelope. A bonnet catch and a bounce can diverge
// on small changes of speed and we cannot assert which one follows.
export function tryCatch(me: Driver, drop: Step, flight: BallFlight, others: Driver[]): Branch | undefined {
  if (me.uncertain || offGround(me.car) || drop.t < 150) return;
  const pace = Math.min(2299, flat(me.car.p, drop.p) * 1000 / drop.t);
  const route = drive(me, drop.p, drop.t, true, pace);
  if (route?.mode !== "drive" || flat(route.path.at(-1)!.p, drop.p) > 140) return;
  const index = route.path.findIndex(s => gap(s.p, near(flight.path, s.t)) <= 170);
  if (index < 1) return;
  const car = route.path.slice(0, index + 1);
  if (car.some(s => traffic(others, s.p, s.t))) return;
  const end = car.at(-1)!.t;
  const path: Step[] = flight.path.filter(s => s.t < end);
  path.push({ p: near(flight.path, end), t: end });
  return { car, label: "Drive to the drop", path };
}

export function tryCover(me: Driver, line: Point, flight: BallFlight, others: Driver[], sign: number,
  wide: boolean): Branch | undefined {
  if (me.uncertain || offGround(me.car)) return;
  const wing = Math.sign(me.car.p[0] - line[0]) || -Math.sign(line[0]) || sign;
  const target: Point = wide ? [cap(line[0] + wing * 1650, 3300), cap(line[1] - sign * 800, 4450), 17]
    : [line[0] * 0.55, cap(line[1] - sign * 1550, 4580), 17];
  const driveTime = Math.min(1300, flight.path.at(-1)!.t);
  const route = drive(me, target, driveTime, false);
  if (!route || route.path.length < 2 || route.path.some(s => traffic(others, s.p, s.t) ||
    gap(s.p, near(flight.path, s.t)) < 240)) return;
  const end = route.path.at(-1)!;
  if (end.t < 400 || flat(end.p, target) + 180 > flat(me.car.p, target) ||
    (line[1] - end.p[1]) * sign < 320 || wide && Math.abs(line[0] - end.p[0]) < 720) return;
  const path: Step[] = flight.path.filter(s => s.t < end.t);
  path.push({ p: near(flight.path, end.t), t: end.t });
  return { bounces: flight.bounces.filter(b => b.t <= end.t), car: route.path,
    firstInput: route.firstInput, label: wide ? "Open a passing lane" : "Recover inside", path };
}

// A quick touch across the field can leave the ball beyond immediate
// reach. Show the recovery and chase without inventing a second contact.
export function tryFollow(me: Driver, flight: BallFlight, others: Driver[], sign: number): Branch | undefined {
  if (me.uncertain || me.car.p[2]! > 240 || offGround(me.car) && me.v[2] > 240) return;
  const end = Math.min(1500, flight.path.at(-1)!.t);
  const landing: Step[] = [];
  let pilot = me, delay = 0;
  const [x, y, z] = me.car.p, [vx, vy, vz] = me.v;
  if (z! > 45) {
    if (!me.car.v) return;
    delay = Math.ceil(1000 * (vz + Math.sqrt(vz ** 2 + 1300 * (z! - 17))) / 650);
    if (delay > 800 || delay + 300 > end) return;
    for (let t = 0; t < delay; t += 80) {
      const dt = t / 1000;
      landing.push({ p: [x + vx * dt, y + vy * dt, z! + vz * dt - 325 * dt ** 2].map(Math.round) as Point, t });
    }
    // Assume a wheels-down landing along the current line of travel.
    const p: Point = [Math.round(x + vx * delay / 1000), Math.round(y + vy * delay / 1000), 17];
    pilot = { ...me, car: { ...me.car, p }, v: [vx, vy, 0], yaw: Math.atan2(vy, vx) };
  }
  const ball = near(flight.path, end);
  const target: Point = [cap(ball[0] * 0.9, 3590), cap(ball[1] - sign * 250, 4660), 17];
  const route = drive(pilot, target, end - delay, false);
  if (!route) return;
  const car = [...landing, ...route.path.map(s => ({ p: s.p, t: s.t + delay }))];
  const last = car.at(-1)!;
  if (last.t < 400 || flat(last.p, target) + 250 > flat(me.car.p, target) ||
    car.some(s => traffic(others, s.p, s.t) || gap(s.p, near(flight.path, s.t)) < 185)) return;
  const path: Step[] = flight.path.filter(s => s.t < last.t);
  path.push({ p: near(flight.path, last.t), t: last.t });
  return { bounces: flight.bounces.filter(b => b.t <= last.t), car, label: "Follow the ball", path };
}
