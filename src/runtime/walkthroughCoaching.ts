import { aerialChallenge, aerialHeight, aerialImpact } from "./walkthroughAerial";
import { explainRoles, goalLaneOffset, reviewContext, type RoleWorkup } from "./walkthroughRoles";
import { contactDistance, outletLaneOpen, projectedPathBlocked, readPressure } from "./walkthroughPressure";
import { evaluateWalkthroughRoutes } from "./walkthroughRoutes";
import type { TouchReview } from "./walkthroughTouches";
import { readSituation, type Situation } from "./walkthroughSituation";
import { measuredPlay, phaseBoundary } from "./walkthroughMeasuredPlay";
import type { Sequence } from "./walkthroughSequences";
import type { DecisionCoach } from "./walkthroughDecisionCoach";
import type { PlayForecast } from "./walkthroughPlayForecast";

export { reviewContext } from "./walkthroughRoles";

// Walkthrough time is elapsed milliseconds. World coordinates are Unreal units, with
// Blue defending negative Y on a standard Soccar pitch. Older observations have no Z.
export type WalkthroughCoachPoint = [number, number, number | null];
export type WalkthroughCoachPlayer = { id: string; team: 0 | 1 | null; linked: boolean; tracked?: boolean };
export type WalkthroughCoachFrame = {
  t: number;
  ball: WalkthroughCoachPoint | null;
  ballVelocity?: [number, number, number];
  ballSpin?: [number, number, number];
  ballLeadIn?: { t: number; ball: Point }[];
  cars: { id: string; p: Point; boost?: number; v?: [number, number, number]; facing?: [number, number];
    q?: [number, number, number, number] }[];
  cut?: boolean;
};
export type WalkthroughCoachEvent = { t: number; label: string; playerId?: string };
export type Point = WalkthroughCoachPoint;
type Path = { t: number; car: Point; ball: Point }[];
type Option = {
  label: string; outcome: string; path: Path; tactic?: Tactic; target?: { label: string; p: Point };
  illustrated?: true; contactAt?: number;
};
export type WalkthroughSuggestion = {
  t: number;
  playerId: string;
  kind: "decision" | "execution";
  title: string;
  tactic?: Tactic;
  recordedChoice?: string;
  history?: string;
  pattern?: string;
  coach?: DecisionCoach;
  forecast?: PlayForecast;
  sequence?: Sequence;
  insight?: {
    forecast?: string;
    reference?: string;
    alternatives?: { action: string; detail: string }[];
    takeaway?: string;
    basis?: string;
  };
  decision?: "adapt";
  cue?: string;
  compare?: string;
  evidence?: Situation["evidence"];
  context?: ReturnType<typeof reviewContext>;
  roleWorkup?: RoleWorkup;
  detail: string;
  advanced?: string;
  options: Option[];
};

export type Sample = { t: number; car: Point; ball: Point; boost?: number; frame: WalkthroughCoachFrame };
type Tactic =
  "rotate" | "cover" | "support" | "challenge" | "jump" | "aerial" | "demolition" | "boostSteal" | "backPost";
export type Choice = {
  advanced?: string;
  tactic: Tactic;
  label: string;
  detail: string;
  target: Point;
  weight: number;
  interceptAt?: number;
};
export type Evaluation = { choice: Choice; score: number; option: Option };
const halfWidth = 4096,
  halfLength = 5120,
  goalHalfWidth = 893;
const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n));
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const meters = (uu: number) => Math.round(uu / 100);
const unit = (a: number, b: number): [number, number] => {
  const length = Math.hypot(a, b);
  return length ? [a / length, b / length] : [0, 0];
};

function onPitch(p: Point | null): p is Point {
  return (
    !!p &&
    Math.abs(p[0]) <= halfWidth + 200 &&
    Math.abs(p[1]) <= halfLength + 200 &&
    (p[2] === null || (p[2] >= -30 && p[2] <= 2150))
  );
}

function mix(a: Point, b: Point, f: number): Point {
  return [
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    a[2] === null || b[2] === null ? null : a[2] + (b[2] - a[2]) * f,
  ];
}

function continuousRuns(frames: WalkthroughCoachFrame[], playerId: string, breaks: number[], sampleMs: number) {
  const runs: Sample[][] = [];
  let run: Sample[] = [],
    cutIndex = 0;
  for (const frame of frames) {
    let cut = frame.cut;
    while (cutIndex < breaks.length && breaks[cutIndex] <= frame.t) {
      cut = true;
      cutIndex++;
    }
    const actor = frame.cars.find((c) => c.id === playerId);
    if (!actor || !onPitch(actor.p) || !onPitch(frame.ball)) {
      run = [];
      continue;
    }
    if (cut) run = [];
    const last = run[run.length - 1];
    if (last) {
      const dt = frame.t - last.t;
      if (
        dt <= 0 ||
        dt > Math.min(1100, sampleMs * 1.5) ||
        distance(actor.p, last.car) > 200 + 2.5 * dt ||
        distance(frame.ball, last.ball) > 220 + 6.2 * dt ||
        (actor.p[2] !== null && last.car[2] !== null && Math.abs(actor.p[2] - last.car[2]) > 200 + 2.5 * dt)
      )
        run = [];
    }
    if (!run.length) runs.push(run);
    run.push({ ball: frame.ball, boost: actor.boost, car: actor.p, frame, t: frame.t });
  }
  return runs;
}

// Estimate a ground race from approach speed, allowing acceleration up to a capped cruising speed.
// When an opponent has only one observation, give them the faster arrival bound.
function arrival(car: Point, prior: Point | undefined, ball: Point, dt: number) {
  const gap = Math.max(0, distance(car, ball) - 160);
  if (!prior) return gap / 2300;
  const [ux, uy] = unit(ball[0] - car[0], ball[1] - car[1]);
  const speed = clamp(((car[0] - prior[0]) * ux + (car[1] - prior[1]) * uy) / dt, -1500, 2050);
  const acceleration = 1250,
    cap = 2050;
  const toCap = (cap - speed) / acceleration,
    acceleratingDistance = ((speed + cap) * toCap) / 2;
  return gap < acceleratingDistance
    ? (Math.sqrt(speed * speed + 2 * acceleration * gap) - speed) / acceleration
    : toCap + (gap - acceleratingDistance) / cap;
}

// Compare the race to a moving ball, not just the initial distance. Check
// earlier points too, since a defender can cut the ball off before our target.
function groundRace(before: Sample, now: Sample, id: string, vx: number, vy: number, covered: boolean) {
  const dt = (now.t - before.t) / 1000;
  const peers = now.frame.cars
    .filter((c) => c.id !== id)
    .map((c) => ({
      car: c.p,
      prior: before.frame.cars.find((p) => p.id === c.id)?.p,
    }));
  const margin = covered ? 0.2 : 0.4;
  let lead = Infinity;
  for (let step = 1; step <= 15; step++) {
    const time = step / 10;
    const target: Point = [now.ball[0] + vx * time, now.ball[1] + vy * time, 20];
    if (Math.abs(target[0]) > halfWidth - 160 || Math.abs(target[1]) > halfLength - 160) return;
    const other = Math.min(...peers.map((p) => arrival(p.car, p.prior, target, dt)));
    lead = Math.min(lead, other - time);
    if (lead < margin) return;
    if (arrival(now.car, before.car, target, dt) <= time) return { lead, target, time };
  }
}

function choicesAt(
  before: Sample,
  now: Sample,
  side: 0 | 1,
  roster: Map<string, WalkthroughCoachPlayer>,
  id: string,
  size: number | null,
  reliable: boolean,
  scene: Situation
) {
  const dir = side === 0 ? 1 : -1;
  const { car, ball } = now,
    dt = (now.t - before.t) / 1000;
  const vx = (ball[0] - before.ball[0]) / dt,
    vy = (ball[1] - before.ball[1]) / dt;
  const ownDepth = -dir * ball[1],
    ahead = dir * (car[1] - ball[1]),
    incoming = -dir * vy;
  const leadX = clamp(ball[0] + vx * 0.65, -halfWidth + 150, halfWidth - 150);
  const leadY = clamp(ball[1] + vy * 0.65, -halfLength + 100, halfLength - 100);
  const gap = distance(car, ball),
    options: Choice[] = [];
  let nearestMate = Infinity,
    nearestOpponent = Infinity,
    hasCover = false;
  for (const other of now.frame.cars) {
    const known = roster.get(other.id),
      team = known?.team;
    if (other.id === id || team == null || !onPitch(other.p)) continue;
    const d = distance(other.p, ball);
    const prior = known?.tracked === false ? undefined : before.frame.cars.find((c) => c.id === other.id)?.p;
    if (team === side) {
      nearestMate = Math.min(nearestMate, d);
      if (prior && other.p[2] !== null && other.p[2] < 120 && Math.abs(other.p[0]) < 1500) {
        const line = Math.min(dir * car[1], dir * ball[1]) - 700;
        const projectedY = other.p[1] + (other.p[1] - prior[1]) / dt;
        const projectedX = other.p[0] + (other.p[0] - prior[0]) / dt;
        if (dir * other.p[1] < line && dir * projectedY < line && Math.abs(projectedX) < 1900) hasCover = true;
      }
    } else {
      nearestOpponent = Math.min(nearestOpponent, d);
    }
  }
  // A grounded car and a moving ball are necessary to infer these Soccar decisions.
  if ((car[2] !== null && car[2] > 190) || Math.hypot(vx, vy) < 160) return options;
  if (
    ahead > 850 &&
    ownDepth > -1200 &&
    !scene.relieved &&
    !scene.intervention &&
    !scene.teammateControl &&
    (incoming > 350 || nearestOpponent < gap - 350)
  ) {
    const pressure = incoming > 350 ? "It was moving toward your goal." : "An opponent was closer to it.";
    options.push({
      advanced:
        size === 1
          ? "Take the shortest turn back inside the ball’s path. Skip the corner boost if it gives up a direct shot."
          : size === 2
            ? "If your partner steps in, get between the ball and your goal before turning for a second touch."
            : size === 3 || size === 4
              ? "Check who is covering goal. Recover outside the challenge so the next teammate has a clear path in."
              : "Recover toward goal so you can face the next touch without cutting across the ball.",
      detail: `You were ${meters(ahead)} m upfield of the ball. ${pressure}`,
      label: "Rotate behind the play",
      tactic: "rotate",
      target: [leadX * 0.45, -dir * clamp(ownDepth + 1700, 1600, 4650), 20],
      weight: 0.85 + Math.min(ahead / 9000, 0.22),
    });
  }
  const movingTowardGoal =
    ownDepth > 1500 &&
    incoming > 350 &&
    Math.abs(leadX) < 2100 &&
    Math.abs(ball[0] + vx * clamp((halfLength - ownDepth) / incoming, 0, 1.8)) < 1500;
  const nearPostLine: Point = [clamp(leadX * 0.4, -700, 700), -dir * (halfLength - 480), 20];
  if (
    movingTowardGoal &&
    scene.threat &&
    !scene.intervention &&
    !scene.teammateControl &&
    scene.goalSeconds &&
    arrival(car, before.car, nearPostLine, dt) + 0.08 <= scene.goalSeconds &&
    gap > 550 &&
    !hasCover &&
    ownDepth < halfLength - 250 &&
    distance(car, nearPostLine) > 1100 &&
    (-dir * car[1] < halfLength - 1100 || Math.abs(car[0]) > goalHalfWidth + 280)
  ) {
    const coverGap = meters(distance(car, nearPostLine));
    options.push({
      advanced: "Line up with the open part of the net. Match the shot angle before turning for a rebound.",
      detail: `The ball was moving toward your goal. You were ${coverGap} m from cover inside the posts.`,
      label: "Cover the goal line",
      tactic: "cover",
      target: nearPostLine,
      weight: 0.92 + Math.min(incoming / 9000, 0.2),
    });
  }
  if (!reliable || scene.intervention || scene.threat) return options;
  if (
    nearestMate < 475 &&
    gap > nearestMate + 300 &&
    gap < 2000 &&
    ownDepth < 3000 &&
    (!movingTowardGoal || hasCover)
  ) {
    const sideOfBall = car[0] < ball[0] ? -1 : 1;
    let outlet = ball[0] + sideOfBall * 1700;
    if (Math.abs(outlet) > halfWidth - 400) outlet = ball[0] - sideOfBall * 1700;
    const target: Point = [outlet, clamp(leadY - dir * (hasCover ? 650 : 1350), -4650, 4650), 20];
    const current = readPressure(now.frame, roster, id, side, size);
    const previous = readPressure(before.frame, roster, id, side, size);
    // Do not promote a proximity snapshot to possession. Require room on
    // consecutive samples, the same carrier, an open pass lane, and cover.
    if (
      current?.room &&
      scene.teammateControl &&
      !scene.closing &&
      previous?.room &&
      current.mate.id === previous.mate.id &&
      outletLaneOpen(ball, target, current.enemy) &&
      outletLaneOpen(before.ball, target, previous.enemy) &&
      (hasCover ||
        (dir * (target[1] - car[1]) <= 250 && dir * (ball[1] - target[1]) >= 950 && Math.abs(target[0]) < 2200))
    )
      options.push({
        advanced: hasCover
          ? "Check the deeper player before turning upfield. If they move up, stay behind the next challenge."
          : "Keep the ball in front of you. If the defender turns toward the ball, narrow the gap to the middle first.",
        detail: "Your teammate stayed near the ball with room. Moving sideways gives them a passing lane.",
        label: hasCover ? "Give your teammate an outlet" : "Stay behind the play and open a passing lane",
        tactic: "support",
        target,
        weight: 0.9,
      });
  }
  if (
    gap >= 400 &&
    gap <= 2100 &&
    nearestOpponent < 3100 &&
    nearestOpponent > gap + 450 &&
    nearestMate > gap + 500 &&
    ahead < (hasCover ? 350 : -250) &&
    ball[2] !== null &&
    ball[2] < 240 &&
    before.ball[2] !== null &&
    before.ball[2] < 240
  ) {
    const race = groundRace(before, now, id, vx, vy, hasCover);
    if (!race) return options;
    const opponentMeters = meters(nearestOpponent);
    options.push({
      advanced:
        `At the current pace, the ball looks reachable in about ${race.time.toFixed(1)} s. ` +
        (hasCover
          ? "A teammate is deeper. Angle the touch away from the nearest defender."
          : "Keep your wheels down so you can turn back. If the opponent closes the gap, protect the shot first."),
      detail:
        `You were ${meters(gap)} m from the ball. The nearest opponent was ${opponentMeters} m away. ` +
        "Try taking the ball before they close in.",
      interceptAt: now.t + race.time * 1000,
      label: "Step into the challenge",
      tactic: "challenge",
      target: race.target,
      weight: 0.84 + Math.min(race.lead / 6, 0.23),
    });
  }
  return options;
}

// An execution note requires an actual high ball passing the grounded car in the goal
// lane. A missing Z coordinate or a lateral miss cannot establish a late takeoff.
function aerialChoice(run: Sample[], i: number, before: Sample, side: 0 | 1): Choice | null {
  const start = run[i],
    dir = side === 0 ? 1 : -1;
  if (
    -dir * start.car[1] < 3400 ||
    Math.abs(start.car[0]) > 1350 ||
    start.car[2] === null ||
    start.car[2] > 85 ||
    start.ball[2] === null ||
    dir * (before.ball[1] - start.ball[1]) < 0.35 * (start.t - before.t)
  )
    return null;
  let pass: Sample | undefined;
  for (let j = i + 1; j < run.length && run[j].t - start.t <= 1800; j++) {
    const p = run[j];
    if (
      p.t - start.t >= 500 &&
      p.ball[2] !== null &&
      p.ball[2] >= 240 &&
      p.ball[2] <= ((start.boost ?? 0) >= 10 ? 570 : 400) &&
      distance(p.car, p.ball) < 290 &&
      p.car[2] !== null &&
      p.car[2] < p.ball[2] - 180
    ) {
      pass = p;
      break;
    }
  }
  if (!pass || distance(start.car, pass.ball) > 820 || dir * (start.ball[1] - pass.ball[1]) < 360) return null;
  const height = meters(pass.ball[2]! - pass.car[2]!);
  return {
    advanced: "Compare a single jump with a boosted takeoff. Try to land facing the rebound.",
    detail: `You covered the shot line. The ball passed ${height} m above your car.`,
    label: "Try an earlier jump",
    tactic: "jump",
    target: pass.ball,
    weight: 1.17,
  };
}

// The tactical comparison is against continuing on the current line.
// A later bounce, a teammate turning or a missed save cannot supply the
// target for a decision that had to be made before any of that happened.
function projectedWindow(before: Sample, now: Sample, actor: string, duration: number): Sample[] {
  const dt = now.t - before.t;
  const samples = [now];
  for (let elapsed = 250; elapsed <= duration; elapsed += 250) {
    const t = now.t + elapsed;
    const advance = (p: Point, old: Point | undefined): Point => {
      const ratio = elapsed / dt;
      return old ? [p[0] + (p[0] - old[0]) * ratio, p[1] + (p[1] - old[1]) * ratio, p[2]] : [...p];
    };
    const ball = advance(now.ball, before.ball);
    if (!onPitch(ball)) break;
    const cars = now.frame.cars.map(c => {
      const p = advance(c.p, before.frame.cars.find(other => other.id === c.id)?.p);
      p[0] = clamp(p[0], -halfWidth, halfWidth);
      p[1] = clamp(p[1], -halfLength, halfLength);
      return { ...c, p };
    });
    samples.push({ ball, car: cars.find(c => c.id === actor)!.p, frame: { ball, cars, t }, t });
  }
  return samples;
}

function recordedWindow(run: Sample[], i: number): Sample[] {
  const end = Math.min(run[run.length - 1].t, run[i].t + 2500),
    result = [run[i]];
  let j = i + 1;
  for (let t = run[i].t + 250; t <= end; t += 250) {
    while (run[j].t < t) j++;
    const a = run[j - 1],
      b = run[j],
      f = (t - a.t) / (b.t - a.t);
    result.push({ ball: mix(a.ball, b.ball, f), car: mix(a.car, b.car, f), frame: t === b.t ? b.frame : a.frame, t });
  }
  return result;
}

// Require a measured gain at a standard large pad in adjacent recorded frames.
// Never infer a pickup just from a nearby pad or a projected trajectory.
export function recordedBoostChoice(window: Sample[], playerId: string): string | undefined {
  const pads: Point[] = [
    [-3072, -4096, 0],
    [3072, -4096, 0],
    [-3072, 4096, 0],
    [3072, 4096, 0],
    [-3584, 0, 0],
    [3584, 0, 0],
  ];
  let previous: { t: number; p: Point; boost: number } | undefined;
  for (const { frame } of window) {
    if (previous && frame.t <= previous.t) continue;
    const car = frame.cars.find((c) => c.id === playerId);
    if (car?.boost === undefined) {
      previous = undefined;
      continue;
    }
    if (
      previous &&
      frame.t - previous.t <= 1200 &&
      car.boost - previous.boost >= 35 &&
      pads.some((p) => Math.min(distance(car.p, p), distance(previous!.p, p)) <= 240)
    ) {
      return "Your boost rose near a large pad on the recorded route. Compare that pickup with the demo line.";
    }
    previous = { boost: car.boost, p: car.p, t: frame.t };
  }
}

function project(
  choice: Choice,
  before: Sample,
  window: Sample[],
  roster: Map<string, WalkthroughCoachPlayer>,
  actor: string
): Evaluation | null {
  const now = window[0],
    initialDt = (now.t - before.t) / 1000;
  let vx = (now.car[0] - before.car[0]) / initialDt,
    vy = (now.car[1] - before.car[1]) / initialDt;
  let x = now.car[0],
    y = now.car[1],
    z = now.car[2];
  const path: Path = [{ ball: now.ball, car: now.car, t: now.t }];
  const aerial = choice.tactic === "aerial";
  let bestAerialGap = Infinity,
    recordedAerialGap = Infinity;
  let actual = now;
  const speedLimit = now.boost !== undefined && now.boost >= 25 ? 2050 : 1600;
  let touched = false,
    ballVX = 0,
    ballVY = 0,
    ballVZ = 0;
  let closest = Infinity,
    actualClosest = Infinity;
  for (let i = 1; i < window.length; i++) {
    const observed = window[i],
      previous = window[i - 1],
      dt = (observed.t - previous.t) / 1000;
    // Steer toward a fixed tactical position, or track the ball until a possible intercept.
    const target = choice.tactic === "challenge" && !touched ? observed.ball : choice.target;
    const [ux, uy] = unit(target[0] - x, target[1] - y);
    const speed = Math.min(speedLimit, Math.sqrt(2 * 1250 * Math.hypot(target[0] - x, target[1] - y)));
    const deltaVX = ux * speed - vx,
      deltaVY = uy * speed - vy;
    const change = Math.min(1, (1250 * dt) / (Math.hypot(deltaVX, deltaVY) || 1));
    vx += deltaVX * change;
    vy += deltaVY * change;
    x = clamp(x + vx * dt, -halfWidth + 65, halfWidth - 65);
    y = clamp(y + vy * dt, -halfLength + 65, halfLength - 65);
    if (aerial && !touched && now.car[2] !== null && target[2] !== null)
      z = aerialHeight(now.car[2], target[2], (observed.t - now.t) / 1000);
    else if (z !== null) {
      const height = choice.tactic === "jump" && !touched ? (target[2] ?? 20) : 20;
      z += clamp(height - z, -420 * dt, 420 * dt);
    }
    const car: Point = [Math.round(x), Math.round(y), z === null ? null : Math.round(z)];
    let ball = observed.ball;
    let projectedFrom = path[path.length - 1].ball,
      flightSeconds = dt;
    if (aerial && choice.interceptAt !== undefined && previous.t <= choice.interceptAt + 300) {
      if (ball[2] === null || observed.car[2] === null || now.car[2] === null || z === null) return null;
      // A player already rising on the intercept line has made the aerial decision.
      const actualRange = distance(observed.car, target);
      if (observed.car[2] - now.car[2] > 110 && (actualRange < 420 || distance(now.car, target) - actualRange > 220))
        return null;
      const actualGap = Math.hypot(distance(observed.car, ball), observed.car[2] - ball[2]);
      if (actualGap < 240 || aerialImpact(previous.car, observed.car, previous.ball, ball, dt)) return null;
      if (Math.abs(observed.t - choice.interceptAt) <= 300) recordedAerialGap = Math.min(recordedAerialGap, actualGap);
      if (!touched) {
        const hit = aerialImpact(path[path.length - 1].car, car, previous.ball, ball, dt);
        if (hit) {
          const hitTime = previous.t + Math.round(hit.fraction * (observed.t - previous.t));
          // A predicted interception at the wrong height or on a different ball path isn't evidence.
          if (
            Math.abs(hitTime - choice.interceptAt) > 300 ||
            hit.ball[2]! < 300 ||
            distance(hit.ball, target) > 550 ||
            Math.abs(hit.ball[2]! - target[2]!) > 200
          )
            return null;
          touched = true;
          bestAerialGap = Math.hypot(distance(hit.car, hit.ball), hit.car[2]! - hit.ball[2]!);
          if (hitTime > previous.t && hitTime < observed.t) path.push({ ball: hit.ball, car: hit.car, t: hitTime });
          [ballVX, ballVY, ballVZ] = hit.velocity;
          projectedFrom = hit.ball;
          flightSeconds = dt * (1 - hit.fraction);
        }
      }
    }
    if (touched) {
      const p = projectedFrom;
      const bx = p[0] + ballVX * flightSeconds,
        by = p[1] + ballVY * flightSeconds;
      // Wall and goal collisions require geometry beyond this short contact model.
      if (Math.abs(bx) > halfWidth - 95 || Math.abs(by) > halfLength - 95) break;
      let bz: number | null = null;
      if (p[2] !== null) {
        bz = Math.max(93, p[2] + ballVZ * flightSeconds - 325 * flightSeconds * flightSeconds);
        ballVZ = bz === 93 ? Math.max(0, -0.5 * (ballVZ - 650 * flightSeconds)) : ballVZ - 650 * flightSeconds;
      }
      ball = [Math.round(bx), Math.round(by), bz === null ? null : Math.round(bz)];
    } else if (
      (choice.tactic === "challenge" || choice.tactic === "jump") &&
      z !== null &&
      ball[2] !== null &&
      Math.hypot(x - ball[0], y - ball[1], z - ball[2]) < 195
    ) {
      const bx = (ball[0] - previous.ball[0]) / dt,
        by = (ball[1] - previous.ball[1]) / dt;
      const [nx, ny] = unit(ball[0] - x, ball[1] - y);
      const impulse = clamp(((vx - bx) * nx + (vy - by) * ny) * 1.25, 0, 1800);
      if (impulse > 100) {
        if (
          choice.tactic === "challenge" &&
          choice.interceptAt !== undefined &&
          (observed.t > choice.interceptAt + 250 || distance(ball, choice.target) > 500)
        )
          return null;
        touched = true;
        ballVX = bx + nx * impulse;
        ballVY = by + ny * impulse;
        ballVZ = previous.ball[2] === null ? 0 : (ball[2] - previous.ball[2]) / dt;
      }
    }
    closest = Math.min(closest, distance(car, observed.ball));
    actualClosest = Math.min(actualClosest, distance(observed.car, observed.ball));
    path.push({ ball, car, t: observed.t });
    actual = observed;
  }
  const end = path[path.length - 1];
  if (end.t - now.t < 1000) return null;
  let gain = distance(actual.car, choice.target) - distance(end.car, choice.target);
  let outcome: string;
  if (aerial) {
    gain = recordedAerialGap - bestAerialGap;
    if (!touched || !Number.isFinite(gain) || recordedAerialGap < 320) return null;
    outcome =
      "Taking off here could reach the ball before it drops. The preview shows a possible touch at the intercept.";
  } else if (choice.tactic === "jump") {
    if (!touched) return null;
    gain = 500;
    outcome =
      "An earlier rise could put the car in contact with the high ball. The preview shows one possible deflection.";
  } else if (choice.tactic === "challenge") {
    gain = actualClosest - closest;
    if (!touched || actualClosest < 240) return null;
    outcome = "Closing sooner could bring a touch within reach. The preview shows one possible deflection.";
  } else if (choice.tactic === "support") {
    if (distance(end.car, choice.target) > 650 || actualClosest < 300) return null;
    outcome = `Moving wider could put you ${meters(gain)} m closer to the passing lane. Check that it stays open.`;
  } else if (choice.tactic === "cover") {
    outcome = `Dropping toward the posts could put you ${meters(gain)} m closer to cover by the end of the preview.`;
  } else {
    outcome = `Turning back could put you ${meters(gain)} m closer to the recovery position in the time shown.`;
  }
  if (gain < (aerial ? 220 : 380) || projectedPathBlocked(path, window, roster, actor)) return null;
  if (["rotate", "cover"].includes(choice.tactic) && window.some((s) => contactDistance(s.car, s.ball) <= 240))
    return null;
  // A player already making sustained progress down the suggested line has made that
  // decision. Unknown steering, boost or contact can account for a difference in speed.
  if (
    !aerial &&
    choice.tactic !== "jump" &&
    distance(now.car, choice.target) - distance(actual.car, choice.target) > 500
  ) {
    const [ax, ay] = unit(actual.car[0] - now.car[0], actual.car[1] - now.car[1]);
    const [tx, ty] = unit(choice.target[0] - now.car[0], choice.target[1] - now.car[1]);
    if (ax * tx + ay * ty > 0.85) return null;
  }
  return {
    choice,
    option: {
      label: choice.label,
      outcome,
      path,
      target: {
        label: aerial
          ? "Aerial intercept"
          : choice.tactic === "jump"
            ? "Jump contact"
            : choice.tactic === "support"
              ? "Outlet lane"
              : choice.tactic === "challenge"
                ? "Challenge line"
                : choice.tactic === "cover"
                  ? "Goal-line cover"
                  : "Recovery position",
        p: choice.target,
      },
    },
    score: choice.weight,
  };
}

export function analyzeWalkthrough(
  players: WalkthroughCoachPlayer[],
  frames: WalkthroughCoachFrame[],
  events: WalkthroughCoachEvent[],
  standardPitch = true,
  teamSize: number | null = null,
  touchQuality: TouchReview[] = [],
  sampleMs = 1000
): WalkthroughSuggestion[] {
  if (!standardPitch || frames.length < 3) return [];
  const roster = new Map(players.map((p) => [p.id, p])),
    linked = players.filter((p) => p.linked && p.team !== null);
  const play = teamSize && teamSize <= 4 ? measuredPlay(frames, events, roster, teamSize, sampleMs) : undefined;
  const indexes = new Map(frames.map((f, i) => [f, i]));
  const breaks = events
    .filter((e) => phaseBoundary.test(e.label))
    .map((e) => e.t)
    .sort((a, b) => a - b);
  const span = frames[frames.length - 1].t - frames[0].t;
  const spacing = Math.max(14000, (span * linked.length) / 48);
  const suggestions: WalkthroughSuggestion[] = [];
  for (const player of linked) {
    const side = player.team!;
    const touches = touchQuality.find((row) => row.playerId === player.id)?.touches ?? [];
    const credits = events.filter(
      (e) => e.playerId === player.id && /^(shot|save|epic save|assist|.*goal)$/i.test(e.label)
    );
    const candidates = new Map<string, { score: number; note: WalkthroughSuggestion }>();
    const circumstances = new Map<number, string>();
    for (const run of continuousRuns(frames, player.id, breaks, sampleMs)) {
      let preceding = 0,
        lastTest = -Infinity;
      for (let i = 1; i < run.length; i++) {
        const now = run[i];
        if (now.t - lastTest < 750 || run[run.length - 1].t - now.t < 1500) continue;
        while (preceding + 1 < i && run[preceding + 1].t <= now.t - 500) preceding++;
        const before = run[preceding];
        if (now.t - before.t < 450) continue;
        lastTest = now.t;
        if (credits.some(e => e.t >= now.t - 250 && e.t <= now.t)) continue;
        const index = indexes.get(now.frame)!;
        if (play?.inactive[index]) continue;
        const reliable = !!play && play.linked[index] &&
          play.linked.slice(indexes.get(before.frame)! + 1, index + 1).every(Boolean);
        // Only the preceding observations establish the field at this instant.
        // Later measurements are available for execution reviews and outcomes.
        let end = i;
        while (end + 1 < run.length && run[end + 1].t <= now.t + 2500) end++;
        const localTouches = touches.filter((h) => h.t >= before.t && h.t <= run[end].t);
        const scene = reliable ? play.at(index, player.id, side, touches) :
          readSituation([before.frame, now.frame], now.t, roster, player.id, side, null, localTouches);
        const context = reviewContext(now.frame, roster, player.id, side, teamSize);
        circumstances.set(now.t, [context?.role, context?.zone, scene.buildup?.lostCover, scene.secondChallenge,
          scene.closing, scene.opponentRetreat].join("/"));
        const roleWorkup = reliable ? explainRoles(now.frame, roster, player.id, side, teamSize, scene) : undefined;
        const interval = Math.floor((now.t - frames[0].t) / (spacing / 3));
        // A handoff can be clear even when the two cars are too close to
        // assign first and second. Do not invent a role to explain the play.
        if (scene.adjustment) {
          const { title, advanced, cue, compare, recordedChoice } = scene.adjustment;
          const bucket = [interval, "adapt", title].join("/");
          if (!candidates.has(bucket))
            candidates.set(bucket, {
              note: {
                advanced,
                compare,
                context,
                cue,
                decision: "adapt",
                detail: cue,
                evidence: scene.evidence,
                kind: "decision",
                options: [],
                playerId: player.id,
                recordedChoice,
                roleWorkup,
                t: now.t,
                title,
              },
              score: 1.16,
            });
          continue;
        }
        const choices = choicesAt(before, now, side, roster, player.id, teamSize, reliable, scene);
        const future = recordedWindow(run, i);
        let through = index;
        if (reliable) {
          while (play.linked[through + 1] && frames[through + 1].t - now.t <= 2500) through++;
        }
        const duration = reliable ? frames[through].t - now.t : future.at(-1)!.t - now.t;
        const forecast = projectedWindow(before, now, player.id, duration);
        const credited = credits.some(e => e.t > now.t && e.t <= future.at(-1)!.t);
        const covered = reliable && play.linked.slice(index + 1, indexes.get(run[end].frame)! + 1).every(Boolean);
        const jump = !credited && aerialChoice(run, i, before, side);
        const air =
          !credited && covered &&
          !scene.intervention &&
          !scene.teammateControl &&
          aerialChallenge(before, now, side, roster, player.id);
        const canRoute = reliable && !scene.intervention && !scene.threat;
        const routes = canRoute ? evaluateWalkthroughRoutes(before, now, forecast, side, roster, player.id, "decision")
          : [];
        let ranked = routes.concat(choices.map(c => project(c, before, forecast, roster, player.id))
          .filter((v): v is Evaluation => v !== null)).sort((a, b) => b.score - a.score);
        const roleTip = context?.role ? roleWorkup?.[context.role] : undefined;
        const decision = roleTip?.decision;
        if (scene.buildup?.lostCover)
          ranked = ranked.filter(v => ["rotate", "cover", "backPost"].includes(v.choice.tactic));
        if (scene.space || scene.intervention) ranked = [];
        if (decision === "contest" || decision === "contain") {
          ranked = ranked.filter((v) => ["cover", "rotate", "backPost"].includes(v.choice.tactic));
        }
        // A missed jump, pad pickup or line through a defender needs the actual
        // replay. Keep those retrospective comparisons out of tactical ranking.
        const execution = !ranked.length && !scene.intervention && !scene.buildup?.lostCover && !credited &&
          (!decision || decision === "outlet") && (!teamSize || covered);
        if (execution) {
          for (const option of [jump, air]) {
            const review = option && project(option, before, future, roster, player.id);
            if (review) ranked.push(review);
          }
          if (canRoute) ranked.push(...evaluateWalkthroughRoutes(before, now, future, side, roster, player.id,
            "execution"));
          ranked.sort((a, b) => b.score - a.score);
        }
        const bucket = [interval, circumstances.get(now.t), ranked[0]?.choice.tactic ?? decision].join("/");
        if (!ranked.length) {
          // Specific reads are useful even without a reachable alternate route.
          // A passing lane needs space on consecutive observations for the same teammate.
          if (!decision || !roleTip) continue;
          if (decision === "outlet") {
            const prior = readPressure(before.frame, roster, player.id, side, teamSize);
            if (
              !reliable ||
              !scene.teammateControl ||
              scene.closing ||
              !prior?.room ||
              !outletLaneOpen(before.ball, now.car, prior.enemy) ||
              prior.mate.id !== readPressure(now.frame, roster, player.id, side, teamSize)?.mate.id
            )
              continue;
          }
          if (decision === "contest" && contactDistance(now.car, now.ball) > (context?.role === "last" ? 4700 : 3100))
            continue;
          const next = run.slice(i + 1, end + 1).find((s) => s.t >= now.t + 750);
          let recordedChoice: string | undefined;
          if (decision === "control") {
            // Prefer one attributed touch to a proximity estimate. A teammate
            // receiving the ball can be a good reason to let it leave the car.
            const near = localTouches.filter(t => t.t <= now.t && now.t - t.t <= 350);
            if (!scene.space && !scene.closing && !near.length) continue;
            const recorded = localTouches.filter(t => Math.abs(t.t - now.t) <= 350 && t.t <= frames[through].t);
            if (recorded.length === 1 && recorded[0].nextTeam !== undefined) {
              recordedChoice =
                recorded[0].nextTeam === side
                  ? (teamSize === 1 ? "You reached the ball again." : "Your side made the next touch.")
                  : "An opponent made the next touch.";
            }
          } else if (next && next.t <= frames[through].t && (decision === "contain" || decision === "contest")) {
            const sign = side === 0 ? 1 : -1;
            const protectedLine = run
              .slice(i, end + 1)
              .filter((s) => s.t <= next.t)
              .every(
                (s) =>
                  s.car[2] !== null &&
                  s.car[2] <= 220 &&
                  sign * (s.ball[1] - s.car[1]) > 350 &&
                  goalLaneOffset(s.car, s.ball, sign) < 850
              );
            if (protectedLine)
              recordedChoice =
                "You stayed between the ball and goal at both observations. " + "Keep that angle as you close the gap.";
          }
          const score = {
            adapt: 1.16,
            contain: 0.94,
            contest: 1.02,
            control: scene.space && scene.opponentRetreat ? 1.24 : 0.98,
            outlet: 0.65,
            shot: 0.85,
          }[decision];
          if ((candidates.get(bucket)?.score ?? -Infinity) < score) {
            candidates.set(bucket, {
              note: {
                context,
                detail: roleTip.cue,
                evidence: scene.evidence,
                kind: "decision",
                options: [],
                playerId: player.id,
                recordedChoice,
                roleWorkup,
                t: now.t,
                title: roleTip.title,
              },
              score,
            });
          }
          continue;
        }
        const best = ranked[0],
          options = [{ ...best.option, tactic: best.choice.tactic }];
        // A second option must offer a materially different route with similar tactical merit.
        const second = ranked.find(
          (v) =>
            v !== best &&
            best.choice.tactic !== "jump" &&
            v.choice.tactic !== "jump" &&
            (best.score - v.score < 0.08 ||
              (["demolition", "boostSteal"].includes(best.choice.tactic) &&
                ["demolition", "boostSteal"].includes(v.choice.tactic) &&
                v.choice.tactic !== best.choice.tactic)) &&
            distance(best.choice.target, v.choice.target) > 1100
        );
        if (second) options.push({ ...second.option, tactic: second.choice.tactic });
        if ((candidates.get(bucket)?.score ?? -Infinity) >= best.score) continue;
        candidates.set(bucket, {
          note: {
            advanced: [scene.buildup?.caution, best.choice.advanced, execution
              ? "This comparison uses recorded movement after the play began."
              : "The preview assumes the other cars and ball continue on their current lines until contact."]
              .filter(Boolean).join(" "),
            context,
            detail: best.choice.detail,
            evidence: scene.evidence,
            kind: execution ? "execution" : "decision",
            options,
            playerId: player.id,
            ...(options.some((option) => option.tactic === "demolition")
              ? { recordedChoice: recordedBoostChoice(future, player.id) }
              : {}),
            roleWorkup,
            t: now.t,
            tactic: best.choice.tactic,
            title: best.choice.tactic === "jump" ? "You covered the line. Could you jump sooner?" : best.choice.label,
          },
          score: best.score,
        });
      }
    }
    const selected: WalkthroughSuggestion[] = [];
    const ranked = [...candidates.values()].sort((a, b) => b.score - a.score || a.note.t - b.note.t);
    const diverse = new Set<string>();
    for (const { note } of ranked) {
      const role = note.context?.role;
      if (!role || diverse.has(role) || !note.roleWorkup?.[role]) continue;
      if (selected.every((n) => Math.abs(n.t - note.t) >= Math.min(4000, spacing))) {
        diverse.add(role);
        selected.push(note);
      }
    }
    // A defender backing off and a second challenger arriving can share a
    // title. Keep another example when the actual read changes.
    for (const limit of [1, 2]) {
      for (const { note } of ranked) {
        const repeats = selected.filter((n) => n.title === note.title);
        if (repeats.length >= limit || (!note.options.length &&
          repeats.some(n => circumstances.get(n.t) === circumstances.get(note.t)))) continue;
        if (selected.every((n) => Math.abs(n.t - note.t) >= spacing)) selected.push(note);
      }
    }
    suggestions.push(...selected);
  }
  return suggestions.sort((a, b) => a.t - b.t || a.playerId.localeCompare(b.playerId));
}
