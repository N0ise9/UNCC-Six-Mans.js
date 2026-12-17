import type { Point, WalkthroughCoachFrame as Frame } from "./walkthroughCoaching";
import type { BallFlight } from "./walkthroughBallFlight";
import type { MotionForecast } from "./walkthroughForecast";

export type Car = Frame["cars"][number];
export type Step = { t: number; p: Point };
export type Driver = { car: Car; v: Vec; yaw: number; uncertain: boolean; prediction?: MotionForecast };
type Vec = [number, number, number];
export type Arrival = Step & {
  driver: Driver; mode: "drive" | "jump" | "aerial"; launch: number; path: Step[]; velocity: Vec;
  firstInput?: string;
};
export const flat = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const limit = (x: number, n: number) => Math.max(-n, Math.min(n, x));
const angle = (r: number) => Math.atan2(Math.sin(r), Math.cos(r));
const inside = (x: number, y: number) => Math.abs(x) <= 3990 && Math.abs(y) <= 5040 &&
  Math.abs(x) + Math.abs(y) <= 7910;

export function driver(car: Car, prior: Frame, time: number, prediction?: MotionForecast): Driver | undefined {
  const before = prior.cars.find(c => c.id === car.id);
  if (!before || before.p[2] == null || car.p[2] == null || time <= prior.t || time - prior.t > 1100) return;
  const dt = (time - prior.t) / 1000;
  const v: Vec = car.v ?? [(car.p[0] - before.p[0]) / dt, (car.p[1] - before.p[1]) / dt,
    (car.p[2] - before.p[2]) / dt];
  if (!(Math.hypot(...v) <= 2500)) return;
  const face = car.facing ?? v;
  const yaw = Math.atan2(face[1], face[0]);
  if (!Number.isFinite(yaw)) return;
  const uncertain = !car.facing && Math.hypot(v[0], v[1]) < 180;
  return { car, prediction, uncertain, v, yaw };
}

// Ground acceleration, braking, boost use and takeoff approximations.
// https://wiki.rlbot.org/v5/botmaking/useful-game-values/
// https://wiki.rlbot.org/v5/botmaking/jumping-physics/
// Treat the standard upright jump as a reach envelope. Never assume an
// available flip, wall takeoff, recovery, boost pickup or a second jump.
function lift(age: number, boosting: number) {
  const held = Math.min(0.2, age), burn = Math.min(boosting, Math.max(0, age - 0.2));
  return 282 * age + 1460 * held * (age - held / 2) - 325 * age ** 2 +
    890 * burn * (age - 0.2 - burn / 2);
}

function takeoff(height: number, airtime: number) {
  if (height <= 125) return 0;
  for (let i = 1; i <= 36; i++) {
    const age = i * 0.05;
    if (lift(age, i <= 11 ? 0 : airtime) >= height - 85) return age;
  }
  return Infinity;
}

// Integrate steering and expenditure to a fixed intercept. A look at each
// future ball position is necessary: the earliest reachable one can be
// behind a wall bounce, well away from the ball's current line.
export function drive(d: Driver, target: Point, ms: number, intercept: boolean, pace = 2300) {
  const { car, v } = d;
  const [cx, cy, cz] = car.p;
  if (cz == null || target[2] == null || !inside(cx, cy) || ms < 50 || ms > 3000) return;
  const duration = ms / 1000, airborne = cz > 75;
  if (airborne && (duration > 0.75 || !car.v)) return;
  const height = target[2] - cz;
  const air = airborne ? duration : intercept ? takeoff(height, (car.boost ?? 0) / 33.3) : 0;
  const launch = duration - air;
  if (launch < -1e-6 || (air && !airborne && air > 0.55 && (car.boost ?? 0) < 12)) return;
  const mode: Arrival["mode"] = airborne || air > 0.55 ? "aerial" : air > 0 ? "jump" : "drive";
  let x = cx, y = cy, z = cz, yaw = d.yaw, vx = v[0], vy = v[1], vz = v[2];
  let budget = (car.boost ?? 0) / 33.3;
  let firstInput: string | undefined, initialBoost = 0;
  const reserve = mode === "aerial" ? Math.max(0, air - 0.2) : 0;
  if (d.uncertain) yaw = Math.atan2(target[1] - y, target[0] - x);
  const steps = Math.ceil(ms / 40), dt = duration / steps;
  const path: Step[] = [{ p: car.p, t: 0 }];
  for (let i = 1; i <= steps; i++) {
    const time = dt * i, dx = target[0] - x, dy = target[1] - y;
    const gap = Math.hypot(dx, dy), turn = angle(Math.atan2(dy, dx) - yaw);
    if (airborne) {
      // No pitch/roll measurement here. Continue an existing flight under
      // gravity rather than granting a new takeoff or steering in midair.
      vz -= 650 * dt;
      z += (vz + 325 * dt) * dt;
      if (z < 15) return;
    } else if (time > launch + 1e-6) {
      const next = cz + lift(time - launch, mode === "aerial" ? budget : 0);
      vz = (next - z) / dt;
      z = next;
    } else {
      let speed = vx * Math.cos(yaw) + vy * Math.sin(yaw);
      if (Math.abs(speed) + 300 < Math.hypot(vx, vy)) return;
      const rate = Math.min(2.65, 0.6 + Math.abs(speed) * 0.004, 3.4 - Math.abs(speed) * 0.0009);
      yaw += limit(turn, rate * dt) * (speed < -100 ? -1 : 1);
      // Carry and recovery previews save boost. They cannot claim the
      // arrival time of a full-speed challenge.
      const boost = intercept && pace === 2300 && budget > reserve + dt &&
        Math.abs(turn) < 0.3 && speed < pace - 70;
      const stopping = !intercept && speed > Math.sqrt(5000 * Math.max(0, gap - 60));
      const braking = stopping || Math.abs(turn) > 1.1 && speed > 650 || speed > pace + 50;
      const throttle = speed < 0 ? 3500 : speed >= pace ? -525 : speed < 1410 ? Math.max(0, 1600 - speed * 1.03) : 0;
      const acceleration = braking ? -3500 : throttle + (boost ? 991 : 0);
      if (i === 1 && speed >= 0 && launch >= 0.18) {
        // In Rocket League +X points left while facing the orange goal.
        // A car can slide or reverse. Velocity alone cannot establish left.
        const side = car.facing && Math.abs(turn) > 0.28 && Math.abs(turn) < 2.95
          ? turn < 0 ? "left" : "right" : undefined;
        if (braking) firstInput = side ? "Brake as you turn " + side + "." : "Brake briefly.";
        else if (side) firstInput = "Steer " + side + " first.";
      }
      if (boost && !braking && initialBoost === i - 1) initialBoost++;
      if (boost && !braking) budget -= dt;
      speed = Math.min(2300, Math.max(braking ? 0 : -1410, speed + acceleration * dt));
      vx = Math.cos(yaw) * speed;
      vy = Math.sin(yaw) * speed;
      vz = 0;
    }
    const speed = Math.hypot(vx, vy, vz);
    if (speed > 2300.01) {
      if (airborne || air > 0 && time > launch) return;
      vx *= 2300 / speed;
      vy *= 2300 / speed;
    }
    x += vx * dt;
    y += vy * dt;
    if (!inside(x, y) || z < 0 || z > 2000) return;
    path.push({ p: [Math.round(x), Math.round(y), Math.round(z)], t: Math.round(time * 1000) });
    if (!intercept && gap < 125 && speed < 300) break;
  }
  if (!firstInput && initialBoost * dt >= 0.18 && car.facing)
    firstInput = "Boost for about " + Number((initialBoost * dt).toFixed(1)) + " s.";
  return { firstInput, launch: Math.max(0, Math.round(launch * 1000)), mode, path, velocity: [vx, vy, vz] as Vec };
}

// At maximum closing speed the ball and car can pass each other between
// two plotted samples. Subdivide those intervals, preserving rebound times.
function* targets(flight: BallFlight, speed: number) {
  for (let i = 1; i < flight.path.length; i++) {
    const a = flight.path[i - 1], b = flight.path[i];
    const crossing = flat(a.p, b.p) + speed * (b.t - a.t) / 1000;
    const steps = Math.max(1, Math.ceil(crossing / 160));
    for (let j = 1; j < steps; j++) {
      const p = a.p.map((x, axis) => x + (b.p[axis] - x) * j / steps) as [number, number, number];
      yield { p, t: Math.round(a.t + (b.t - a.t) * j / steps) };
    }
    yield b;
  }
}

export function arrival(d: Driver, flight: BallFlight, pace = 2300): Arrival | undefined {
  const origin = d.car.p, speed = Math.hypot(...d.v);
  for (const { p, t } of targets(flight, speed)) {
    if (t > 2450) break;
    if (t < 50 || Math.abs(p[1]) >= 5120) continue;
    const seconds = t / 1000, distance = flat(origin, p);
    if (distance > 170 + Math.min(2300 * seconds, speed * seconds + 1350 * seconds ** 2)) continue;
    const route = drive(d, p, t, true, pace);
    if (!route) continue;
    const end = route.path.at(-1)!.p;
    if (flat(end, p) > 155 || Math.abs(end[2]! - p[2]) > 125 ||
      Math.hypot(flat(end, p), end[2]! - p[2]) > 182) continue;
    return { ...route, driver: d, p, t };
  }
}

// The physics bound is deliberately separate from inferred intent. Validate
// movement on other matches before letting it widen a possible challenge.
export function onCourse(d: Driver, target: Step): boolean {
  const { prediction: m, car, v } = d, dt = target.t / 1000;
  const straight: Point = [car.p[0] + v[0] * dt, car.p[1] + v[1] * dt, car.p[2]];
  if (flat(straight, target.p) <= 250 + dt * 190) return true;
  if (!m || m.probability < 0.55 || dt > 1.3 || m.uncertainty > 600) return false;
  const predicted: Point = [car.p[0] + (m.x - car.p[0]) * dt, car.p[1] + (m.y - car.p[1]) * dt, car.p[2]];
  return flat(predicted, target.p) <= 200 + m.uncertainty * dt;
}
