import { aerialChallenge, aerialHeight, aerialImpact } from "./walkthroughAerial";
import { explainRoles, reviewContext, type RoleWorkup } from "./walkthroughRoles";
import { outletLaneOpen, projectedPathBlocked, readPressure } from "./walkthroughPressure";
import { evaluateWalkthroughRoutes } from "./walkthroughRoutes";

export { reviewContext } from "./walkthroughRoles";

// Walkthrough time is elapsed milliseconds. World coordinates are Unreal units, with
// Blue defending negative Y on a standard Soccar pitch. Older observations have no Z.
export type WalkthroughCoachPoint = [number, number, number | null];
export type WalkthroughCoachPlayer = { id: string; team: 0 | 1 | null; linked: boolean; tracked?: boolean };
export type WalkthroughCoachFrame = {
  t: number;
  ball: WalkthroughCoachPoint | null;
  cars: { id: string; p: WalkthroughCoachPoint; boost?: number }[];
  cut?: boolean;
};
export type WalkthroughCoachEvent = { t: number; label: string };
export type Point = WalkthroughCoachPoint;
type Path = { t: number; car: Point; ball: Point }[];
type Option = { label: string; outcome: string; path: Path; tactic?: Tactic; target?: { label: string; p: Point } };
export type WalkthroughSuggestion = {
  t: number;
  playerId: string;
  kind: "decision" | "execution";
  title: string;
  tactic?: Tactic;
  recordedChoice?: string;
  context?: ReturnType<typeof reviewContext>;
  roleWorkup?: RoleWorkup;
  detail: string;
  options: Option[];
};

export type Sample = { t: number; car: Point; ball: Point; boost?: number; frame: WalkthroughCoachFrame };
type Tactic =
  "rotate" | "cover" | "support" | "challenge" | "jump" | "aerial" | "demolition" | "boostSteal" | "backPost";
export type Choice = {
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

function continuousRuns(frames: WalkthroughCoachFrame[], playerId: string, breaks: number[]) {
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
        dt > 1500 ||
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

function choicesAt(
  before: Sample,
  now: Sample,
  side: 0 | 1,
  roster: Map<string, WalkthroughCoachPlayer>,
  id: string,
  size: number | null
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
    opponentArrival = Infinity,
    teammateArrival = Infinity,
    hasCover = false;
  for (const other of now.frame.cars) {
    const known = roster.get(other.id),
      team = known?.team;
    if (other.id === id || team == null || !onPitch(other.p)) continue;
    const d = distance(other.p, ball);
    const prior = known?.tracked === false ? undefined : before.frame.cars.find((c) => c.id === other.id)?.p;
    if (team === side) {
      nearestMate = Math.min(nearestMate, d);
      teammateArrival = Math.min(teammateArrival,arrival(other.p,prior,ball,dt));
      if (dir * (other.p[1] - ball[1]) < -1000 && Math.abs(other.p[0]) < 1500) hasCover = true;
    } else {
      nearestOpponent = Math.min(nearestOpponent, d);
      opponentArrival = Math.min(opponentArrival, arrival(other.p, prior, ball, dt));
    }
  }
  // A grounded car and a moving ball are necessary to infer these Soccar decisions.
  if ((car[2] !== null && car[2] > 190) || Math.hypot(vx, vy) < 160) return options;
  if (ahead > 850 && ownDepth > -1200 && (incoming > 350 || nearestOpponent < gap - 350)) {
    const pressure = incoming > 350 ? "It was moving toward your goal." : "An opponent was closer to it.";
    options.push({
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
    ownDepth < halfLength - 250 &&
    distance(car, nearPostLine) > 1100 &&
    (-dir * car[1] < halfLength - 1100 || Math.abs(car[0]) > goalHalfWidth + 280)
  ) {
    const coverGap = meters(distance(car, nearPostLine));
    options.push({
      detail: `The ball was moving toward your goal. You were ${coverGap} m from cover inside the posts.`,
      label: "Cover the goal line",
      tactic: "cover",
      target: nearPostLine,
      weight: 0.92 + Math.min(incoming / 9000, 0.2),
    });
  }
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
    const target: Point = [outlet, clamp(leadY - dir * 650, -4650, 4650), 20];
    const current = readPressure(now.frame, roster, id, side, size);
    const previous = readPressure(before.frame, roster, id, side, size);
    // Do not promote a proximity snapshot to possession. Require room on
    // consecutive samples, the same carrier, an open pass lane, and cover.
    if (
      current?.room &&
      previous?.room &&
      current.mate.id === previous.mate.id &&
      outletLaneOpen(ball, target, current.enemy) &&
      outletLaneOpen(before.ball, target, previous.enemy) &&
      (hasCover || dir * (target[1] - car[1]) <= 500)
    )
      options.push({
        detail: "Your teammate stayed near the ball with room, and the wide passing lane looks open.",
        label: "Give your teammate an outlet",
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
    Math.min(opponentArrival,teammateArrival) > arrival(car, before.car, ball, dt) + 0.18 &&
    nearestMate > gap + 500 &&
    ahead < 350 &&
    (ball[2] === null || ball[2] < 240)
  ) {
    const opponentMeters = meters(nearestOpponent);
    options.push({
      detail: `You were ${meters(gap)} m from the ball. The closest visible opponent was ${opponentMeters} m away.`,
      label: "Step into the challenge",
      tactic: "challenge",
      target: [leadX, leadY, 20],
      weight: 0.84 + Math.min((nearestOpponent - gap) / 7500, 0.23),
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
    detail: `You covered the shot line. The ball passed ${height} m above your car.`,
    label: "Start the aerial earlier",
    tactic: "jump",
    target: pass.ball,
    weight: 1.17,
  };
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

function project(choice: Choice, before: Sample, window: Sample[], roster: Map<string, WalkthroughCoachPlayer>,
  actor: string): Evaluation | null {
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
    if (closest > 620) return null;
    outcome = touched
      ? "Closing sooner could bring a touch within reach. The preview shows one possible deflection."
      : `You could get ${meters(gain)} m closer to the ball. It follows its recorded path in this preview.`;
  } else if (choice.tactic === "support") {
    outcome = `The wider line could put you ${meters(gain)} m closer to the outlet while the passing lane stays clear.`;
  } else if (choice.tactic === "cover") {
    outcome = `Dropping toward the posts could put you ${meters(gain)} m closer to cover by the end of the preview.`;
  } else {
    outcome = `Turning back could put you ${meters(gain)} m closer to the recovery position in the time shown.`;
  }
  if (gain < (aerial ? 220 : 380) || projectedPathBlocked(path,window,roster,actor)) return null;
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
        label: aerial ? "Aerial intercept" : choice.tactic==="jump" ? "Jump contact" :
          choice.tactic==="support" ? "Outlet lane" : choice.tactic==="challenge" ? "Challenge line" :
            choice.tactic==="cover" ? "Goal-line cover" : "Recovery position",
        p: choice.target,
      },
    },
    score: choice.weight + Math.min(0.16, gain / 11000),
  };
}

export function analyzeWalkthrough(
  players: WalkthroughCoachPlayer[],
  frames: WalkthroughCoachFrame[],
  events: WalkthroughCoachEvent[],
  standardPitch = true,
  teamSize: number | null = null
): WalkthroughSuggestion[] {
  if (!standardPitch || frames.length < 3) return [];
  const roster = new Map(players.map((p) => [p.id, p])),
    linked = players.filter((p) => p.linked && p.team !== null);
  const breaks = events
    .filter((e) => /goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i.test(e.label))
    .map((e) => e.t)
    .sort((a, b) => a - b);
  const span = frames[frames.length - 1].t - frames[0].t;
  const spacing = Math.max(14000, (span * linked.length) / 48);
  const suggestions: WalkthroughSuggestion[] = [];
  for (const player of linked) {
    const side = player.team!;
    const candidates = new Map<string, { score: number; note: WalkthroughSuggestion }>();
    for (const run of continuousRuns(frames, player.id, breaks)) {
      let preceding = 0,
        lastTest = -Infinity;
      for (let i = 1; i < run.length; i++) {
        const now = run[i];
        if (now.t - lastTest < 750 || run[run.length - 1].t - now.t < 1500) continue;
        while (preceding + 1 < i && run[preceding + 1].t <= now.t - 500) preceding++;
        const before = run[preceding];
        if (now.t - before.t < 450) continue;
        lastTest = now.t;
        const choices = choicesAt(before, now, side, roster, player.id, teamSize);
        const jump = aerialChoice(run, i, before, side);
        if (jump) choices.push(jump);
        const air = aerialChallenge(before, now, side, roster, player.id);
        if (air) choices.push(air);
        const future = recordedWindow(run, i);
        let ranked = evaluateWalkthroughRoutes(before, now, future, side, roster, player.id)
          .concat(choices.map((c) => project(c, before, future, roster, player.id))
            .filter((v): v is Evaluation => v !== null))
          .sort((a, b) => b.score - a.score);
        const context = reviewContext(now.frame, roster, player.id, side, teamSize);
        const roleWorkup = explainRoles(now.frame, roster, player.id, side, teamSize);
        const roleTip = context?.role ? roleWorkup?.[context.role] : undefined;
        const contestedSupport =
          context?.role === "support" && readPressure(now.frame, roster, player.id, side, teamSize)?.contested;
        if (contestedSupport) {
          ranked = ranked.filter((v) => ["cover", "rotate", "backPost"].includes(v.choice.tactic));
        }
        const interval = Math.floor((now.t - frames[0].t) / (spacing / 3));
        const bucket = interval + "/" + (context?.role ?? "unknown");
        if (!ranked.length) {
          // Keep clearly open shot and second-player decisions even when no path
          // can be projected. This is a comparison cue, not a simulated outcome.
          const shot = roleTip?.title === "Shoot now or keep possession?";
          const support = context?.role === "support" && roleTip?.guide && distance(now.car, now.ball) < 2400;
          const score = contestedSupport ? 1.24 : shot ? 0.85 : support ? 0.58 : 0;
          if (score && roleTip?.guide && (candidates.get(bucket)?.score ?? -Infinity) < score) {
            candidates.set(bucket, {
              note: {
                context,
                detail: roleTip.cue,
                kind: "decision",
                options: [],
                playerId: player.id,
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
            context,
            detail: best.choice.detail,
            kind: best.choice.tactic === "jump" ? "execution" : "decision",
            options,
            playerId: player.id,
            ...(options.some((option) => option.tactic === "demolition")
              ? { recordedChoice: recordedBoostChoice(future, player.id) }
              : {}),
            roleWorkup,
            t: now.t,
            tactic: best.choice.tactic,
            title: best.choice.tactic === "jump" ? "Good positioning, late takeoff" : best.choice.label,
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
    for (const candidate of ranked) {
      if (selected.every((n) => Math.abs(n.t - candidate.note.t) >= spacing)) selected.push(candidate.note);
    }
    suggestions.push(...selected);
  }
  return suggestions.sort((a, b) => a.t - b.t || a.playerId.localeCompare(b.playerId));
}
