import type { Choice, Point, Sample, WalkthroughCoachPlayer } from "./walkthroughCoaching";

// Positions are in centimetres. The climb is a conservative estimate for a grounded
// launch; it deliberately leaves time to pitch up. The preview uses the same envelope.
export function aerialHeight(startZ: number, targetZ: number, elapsedSeconds: number) {
  const air = Math.max(0, elapsedSeconds - 0.12);
  return Math.min(targetZ, startZ + 380 * air + 140 * air * air);
}

// Both tracks are linear between preview samples. Find when their contact envelopes
// first overlap, using the normal at entry even when the car has passed the ball
// by the end of the step. Unknown height cannot establish an aerial touch.
export function aerialImpact(startCar: Point, car: Point, startBall: Point, ball: Point, seconds: number) {
  if (seconds <= 0 || startCar[2] === null || car[2] === null || startBall[2] === null || ball[2] === null) return null;
  const rx = startBall[0] - startCar[0],
    ry = startBall[1] - startCar[1],
    rz = startBall[2] - startCar[2];
  const dx = ball[0] - car[0] - rx,
    dy = ball[1] - car[1] - ry,
    dz = ball[2] - car[2] - rz;
  const dot = rx * dx + ry * dy + rz * dz,
    speed2 = dx * dx + dy * dy + dz * dz;
  if (dot >= 0 || speed2 === 0) return null;
  const determinant = dot * dot - speed2 * (rx * rx + ry * ry + rz * rz - 195 ** 2);
  if (determinant < 0) return null;
  const fraction = Math.max(0, (-dot - Math.sqrt(determinant)) / speed2);
  if (fraction > 1) return null;
  const sx = rx + fraction * dx,
    sy = ry + fraction * dy,
    sz = rz + fraction * dz;
  const length = Math.hypot(sx, sy, sz);
  if (!length) return null;
  const impulse = Math.min(1800, (-1.25 * (sx * dx + sy * dy + sz * dz)) / (seconds * length));
  if (impulse < 100) return null;
  const contactCar: Point = [
    startCar[0] + (car[0] - startCar[0]) * fraction,
    startCar[1] + (car[1] - startCar[1]) * fraction,
    startCar[2] + (car[2] - startCar[2]) * fraction,
  ];
  const contactBall: Point = [contactCar[0] + sx, contactCar[1] + sy, contactCar[2]! + sz];
  const velocity = [
    (ball[0] - startBall[0]) / seconds + (impulse * sx) / length,
    (ball[1] - startBall[1]) / seconds + (impulse * sy) / length,
    (ball[2] - startBall[2]) / seconds + (impulse * sz) / length,
  ];
  return { ball: contactBall, car: contactCar, fraction, velocity };
}

function horizontal(a: Point, b: Point) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

// Test the extra horizontal displacement needed beyond the car's current momentum.
// Allow other cars a quicker turn/acceleration and a head start in a close race.
function canArrive(
  car: Point,
  prior: Point | undefined,
  dt: number,
  target: Point,
  seconds: number,
  acceleration: number,
  margin: number
) {
  if (horizontal(car, target) > 2300 * seconds + margin) return false;
  if (!prior) return true;
  const vx = (car[0] - prior[0]) / dt,
    vy = (car[1] - prior[1]) / dt;
  if (Math.hypot(vx, vy) > 2500) return true; // A discontinuous peer track gives no usable heading.
  const dx = target[0] - car[0] - vx * seconds,
    dy = target[1] - car[1] - vy * seconds;
  return Math.hypot(dx, dy) <= 0.5 * acceleration * seconds * seconds + margin;
}

export function aerialChallenge(
  before: Sample,
  now: Sample,
  side: 0 | 1,
  roster: ReadonlyMap<string, WalkthroughCoachPlayer>,
  id: string
): Choice | null {
  const { car, ball, boost } = now,
    dt = (now.t - before.t) / 1000,
    dir = side === 0 ? 1 : -1;
  const z = car[2],
    ballZ = ball[2],
    previousZ = before.ball[2];
  if (
    dt < 0.4 ||
    dt > 1.1 ||
    z === null ||
    z > 75 ||
    before.car[2] === null ||
    before.car[2] > 75 ||
    boost === undefined ||
    boost < 30 ||
    ballZ === null ||
    previousZ === null ||
    previousZ < 120 ||
    ballZ < 310 ||
    Math.abs(ball[0]) > 3750 ||
    Math.abs(ball[1]) > 4650 ||
    horizontal(before.car, car) > 2400 * dt ||
    dir * (car[1] - ball[1]) > 200
  )
    return null;

  // Estimate current vertical velocity from the secant across the two measured positions.
  // Standard Soccar gravity: https://wiki.rlbot.org/v5/botmaking/useful-game-values/
  const vx = (ball[0] - before.ball[0]) / dt,
    vy = (ball[1] - before.ball[1]) / dt;
  const vz = (ballZ - previousZ) / dt - 325 * dt;
  if (Math.hypot(vx, vy, vz) > 5500) return null;
  // Leave a ball already heading through the opponent's goal mouth alone.
  const goalTime = (dir * 5120 - ball[1]) / vy;
  if (
    dir * vy > 350 &&
    goalTime > 0 &&
    goalTime <= 2.5 &&
    Math.abs(ball[0] + vx * goalTime) < 890 &&
    ballZ + vz * goalTime - 325 * goalTime ** 2 < 640
  )
    return null;

  const peers = now.frame.cars.filter(
    (c) => c.id !== id && roster.get(c.id)?.team != null && Math.abs(c.p[0]) <= 4200 && Math.abs(c.p[1]) <= 5220
  );
  const coverLine = Math.min(dir * ball[1], dir * car[1]) - 700;
  const covering = peers.filter(
    (c) =>
      roster.get(c.id)!.team === side &&
      c.p[2] !== null &&
      c.p[2] < 120 &&
      Math.abs(c.p[0]) < 1900 &&
      dir * c.p[1] < coverLine
  );
  if (!covering.length) return null;
  const opponents = peers.filter((c) => roster.get(c.id)!.team !== side);
  if (!opponents.some((c) => horizontal(c.p, ball) < 3100)) return null;

  for (let seconds = 0.75; seconds <= 1.75; seconds += 0.25) {
    const height = ballZ + vz * seconds - 325 * seconds ** 2;
    const target: Point = [ball[0] + vx * seconds, ball[1] + vy * seconds, height];
    if (
      height < 320 ||
      height > 900 ||
      Math.abs(target[0]) > 3750 ||
      Math.abs(target[1]) > 4650 ||
      boost < 8 + 33.3 * (seconds - 0.12) ||
      aerialHeight(z, height, seconds) + 95 < height ||
      !canArrive(car, before.car, dt, target, seconds, 850, 85)
    )
      continue;
    const coveredAtIntercept = covering.some((c) => {
      const prior =
        roster.get(c.id)?.tracked === false ? undefined : before.frame.cars.find((peer) => peer.id === c.id)?.p;
      if (!prior || horizontal(c.p, prior) > 2400 * dt) return false;
      const y = c.p[1] + ((c.p[1] - prior[1]) * seconds) / dt;
      const x = c.p[0] + ((c.p[0] - prior[0]) * seconds) / dt;
      return dir * y < Math.min(dir * car[1], dir * target[1]) - 450 && Math.abs(x) < 2100;
    });
    if (!coveredAtIntercept) continue;
    // A reachable high ball is only a useful intervention if a visible opponent can
    // apply pressure and no teammate or opponent already has an equally good route.
    let pressure = false,
      beaten = false;
    for (const peer of peers) {
      const player = roster.get(peer.id)!;
      const previous = player.tracked === false ? undefined : before.frame.cars.find((c) => c.id === peer.id)?.p;
      if (horizontal(peer.p, target) < 400 || canArrive(peer.p, previous, dt, target, seconds + 0.18, 1700, 200)) {
        beaten = true;
        break;
      }
      if (player.team !== side && canArrive(peer.p, previous, dt, target, seconds + 1, 1700, 200)) pressure = true;
    }
    if (!pressure || beaten) continue;
    return {
      advanced: "Read the defender's approach. If the race tightens, save your boost and cover the landing.",
      detail: `The ball could be ${Math.round(height / 100)} m high in about ${Number(seconds.toFixed(1))} s.` +
        ` You had ${Math.round(boost)} boost, a teammate covering behind you and a lead over the nearest opponent.`,
      interceptAt: now.t + seconds * 1000,
      label: "Challenge the high ball early",
      tactic: "aerial",
      target,
      weight: 1.08,
    };
  }
  return null;
}
