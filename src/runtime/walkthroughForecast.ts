import type {
  Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
} from "./walkthroughCoaching";
import { fullRoster, measuredPlay, validStep } from "./walkthroughMeasuredPlay";
import { validRoleSize } from "./walkthroughRoles";

// One game, with the two teams pooled. Each row contains a context/action
// code, count, sums of two relative displacement errors and squared error.
// Neither car identities nor ordered or absolute positions are stored.
export type MotionSample = { version: 1; size: number; rows: number[][] };
export type MotionForecast = {
  x: number;
  y: number;
  action: string;
  probability: number;
  alternative?: string;
  uncertainty: number;
};
type Roster = ReadonlyMap<string, Player>;
type Car = Frame["cars"][number];
const limit = 384, unit = 50; // Half-metre resolution in the stored residuals.
const actions = ["continue along the same line", "slow down or turn back",
  "veer toward the ball side", "veer away from the ball side"];
const gap = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2]! - b[2]!);
const frozen = (a: Frame, b: Frame) =>
  (Math.hypot(b.ball![0], b.ball![1]) < 150 && b.ball![2]! < 130 && gap(a.ball!, b.ball!) < 50) ||
  (gap(a.ball!, b.ball!) < 20 && b.cars.every(c => gap(c.p, a.cars.find(p => p.id === c.id)!.p) < 20));

// Measure the turn relative to momentum. Mirror the transverse axis toward
// the ball's side so both teams and both wings share the same examples.
// A car can face across its velocity, particularly during a sharp turn.
function read(before: Frame, now: Frame, roster: Roster, car: Car) {
  const prior = before.cars.find(c => c.id === car.id)!;
  const dt = (now.t - before.t) / 1000;
  if (car.p[2]! > 180 || prior.p[2]! > 300 || Math.abs(car.v?.[2] ?? 0) > 500) return;
  const vx = car.v?.[0] ?? (car.p[0] - prior.p[0]) / dt;
  const vy = car.v?.[1] ?? (car.p[1] - prior.p[1]) / dt;
  const speed = Math.hypot(vx, vy);
  if (!Number.isFinite(speed) || speed > 2400) return;
  const face = car.facing;
  if (face && !(Math.abs(Math.hypot(...face) - 1) < 0.02)) return;
  if (speed < 180 && !face) return;
  const ux = speed < 180 ? face![0] : vx / speed, uy = speed < 180 ? face![1] : vy / speed;
  const ball = now.ball!, last = before.ball!;
  // Short lead using only the ball motion already observed.
  const bx = ball[0] - car.p[0] + 0.3 * (ball[0] - last[0]) / dt;
  const by = ball[1] - car.p[1] + 0.3 * (ball[1] - last[1]) / dt;
  const mirror = ux * by < uy * bx ? -1 : 1;
  const rx = -mirror * uy, ry = mirror * ux;
  const alignment = (ux * bx + uy * by) / Math.max(1, Math.hypot(bx, by));
  const heading = !face ? 0 : ux * face[0] + uy * face[1] > 0.9 ? 1 :
    ux * face[0] + uy * face[1] < -0.65 ? 2 : rx * face[0] + ry * face[1] > 0 ? 3 : 4;
  const pace = speed < 600 ? 0 : speed < 1250 ? 1 : speed < 1800 ? 2 : 3;
  const direction = alignment > 0.5 ? 0 : alignment < -0.5 ? 1 : 2;
  const family = ((pace * 3 + direction) * 5 + heading) * 2 + Number(!!car.v);
  const side = roster.get(car.id)!.team;
  const distance = gap(car.p, ball);
  let covered = false, pressure = false;
  for (const other of now.cars) {
    if (other === car) continue;
    const d = gap(other.p, ball);
    if (roster.get(other.id)?.team === side) covered ||= d + 300 < distance;
    else pressure ||= d < 1350;
  }
  const key = family * 16 + Number(covered) * 8 + Number(pressure) * 4 +
    Number(distance < 1250) * 2 + Number((car.boost ?? 100) < 15);
  return { key, rx, ry, speed, ux, uy, vx, vy };
}
function behavior(forward: number, lateral: number, speed: number) {
  if (forward < -100 || Math.hypot(forward, lateral) < Math.max(300, speed * 0.5)) return 1;
  if (Math.abs(lateral) > Math.max(275, 0.45 * forward)) return lateral > 0 ? 2 : 3;
  return 0;
}

// Keep this comparison outside predict(). The caller supplies the next
// frame only after checking that the same play and roster continued.
export function observedMove(before: Frame, now: Frame, after: Frame, roster: Roster, id: string) {
  const car = now.cars.find(c => c.id === id), end = after.cars.find(c => c.id === id);
  if (!car || !end || after.t - now.t !== 1000 || frozen(now, after)) return;
  const state = read(before, now, roster, car);
  if (!state) return;
  const dx = end.p[0] - car.p[0], dy = end.p[1] - car.p[1];
  const observed = behavior(dx * state.ux + dy * state.uy, dx * state.rx + dy * state.ry, state.speed);
  return ["continued along the same line", "slowed down or turned back", "veered toward the ball side",
    "veered away from the ball side"][observed];
}

export function learnMotion(players: Player[], frames: Frame[], events: Event[], size: number | null,
  sampleMs: number): MotionSample | undefined {
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || frames.length < 3) return;
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length) return;
  const { linked } = measuredPlay(frames, events, roster, size, sampleMs);
  const ordered = [...events].sort((a, b) => a.t - b.t);
  const windows: number[][] = [];
  let marker = 0, paused = false, start = 0, first = 0, next = -Infinity;
  // Nonoverlapping one-second targets, each preceded by a full measured
  // second. Never connect a position across a cut, restart or substitution.
  for (let i = 0; i < frames.length; i++) {
    const t = frames[i].t;
    while (marker < ordered.length && ordered[marker].t <= t) {
      const label = ordered[marker++].label;
      if (/pause|countdown/i.test(label)) paused = true;
      if (/play resumed|kickoff|round start/i.test(label)) paused = false;
    }
    if (!linked[i] || paused || frozen(frames[i - 1], frames[i])) start = i;
    first = Math.max(start, first);
    while (first < i && frames[first].t < t - 2000) first++;
    if (t < next || t - frames[first].t !== 2000) continue;
    let middle = first + 1;
    while (middle < i && frames[middle].t < t - 1000) middle++;
    if (t - frames[middle].t !== 1000) continue;
    windows.push([first, middle, i]);
    next = t + 1000;
  }
  const grouped = new Map<number, number[]>();
  const count = Math.min(windows.length, limit / (size * 2));
  for (let i = 0; i < count; i++) {
    const [a, b, c] = windows[Math.floor((i + 0.5) * windows.length / count)];
    for (const car of frames[b].cars) {
      const state = read(frames[a], frames[b], roster, car);
      if (!state) continue;
      const { key, ux, uy, rx, ry, vx, vy, speed } = state;
      const end = frames[c].cars.find(p => p.id === car.id)!.p;
      const dx = end[0] - car.p[0], dy = end[1] - car.p[1];
      if (Math.hypot(dx, dy) > 2450) continue;
      const code = key * 4 + behavior(dx * ux + dy * uy, dx * rx + dy * ry, speed);
      const x = Math.round(((dx - vx) * ux + (dy - vy) * uy) / unit);
      const y = Math.round(((dx - vx) * rx + (dy - vy) * ry) / unit);
      const row = grouped.get(code) ?? [code, 0, 0, 0, 0];
      row[1]++;
      row[2] += x;
      row[3] += y;
      row[4] += x * x + y * y;
      grouped.set(code, row);
    }
  }
  if (grouped.size) return { rows: [...grouped.values()].sort((a, b) => a[0] - b[0]), size, version: 1 };
}

type Cell = { n: number; x: number; y: number; square: number };
const cell = (): Cell => ({ n: 0, square: 0, x: 0, y: 0 });
const group = () => ({ actions: actions.map(cell), games: 0, last: -1, total: cell() });
type Group = ReturnType<typeof group>;
type Table = Map<number, Group>;
function add(table: Table, key: number, row: number[], game: number) {
  const bucket = table.get(key) ?? group();
  if (bucket.last !== game) { bucket.games++; bucket.last = game; }
  for (const c of [bucket.total, bucket.actions[row[0] % 4]]) {
    c.n += row[1];
    c.x += row[2];
    c.y += row[3];
    c.square += row[4];
  }
  table.set(key, bucket);
}

const trainingCoverage = (local: Group, family: Group) =>
  Math.min(1, local.total.n / 3, local.games / 2, family.total.n / 16, family.games / 3);
// A detailed team situation borrows ten observations from its broader
// speed, heading and ball-bearing group. Sparse cases still abstain.
function estimate(local: Group, family: Group) {
  if (trainingCoverage(local, family) < 1) return;
  const probabilities = local.actions.map((a, i) => (a.n + 0.5 + 10 * (family.actions[i].n + 1) /
    (family.total.n + 4)) / (local.total.n + 12));
  const [first, second] = [0, 1, 2, 3].sort((a, b) => probabilities[b] - probabilities[a]);
  if (probabilities[first] < 0.45) return;
  const adjust = (axis: "x" | "y") => {
    const pooled = family.total[axis] / (family.total.n + 3);
    return (local.total[axis] + 10 * pooled) / (local.total.n + 10);
  };
  return { first, probabilities, second, x: adjust("x"), y: adjust("y") };
}
type Estimate = NonNullable<ReturnType<typeof estimate>>;

function score() {
  return { brier: 0, correct: 0, error: 0, expected: 0, n: 0, velocity: 0 };
}
type Score = ReturnType<typeof score>;
function check(s: Score, test: Group, model: Estimate) {
  const { n, square, x, y } = test.total;
  s.n += n;
  s.correct += test.actions[model.first].n;
  s.expected += n * model.probabilities[model.first];
  // Exact held-out squared error from the quantized moments. The baseline
  // keeps the measured velocity for one second with no learned correction.
  s.velocity += square;
  s.error += Math.max(0, square - 2 * (model.x * x + model.y * y) + n * (model.x ** 2 + model.y ** 2));
  s.brier += n + model.probabilities.reduce((v, p, i) => v + n * p * p - 2 * p * test.actions[i].n, 0);
}
const rms = (squared: number, n: number) => Math.round(unit * Math.sqrt(squared / Math.max(1, n)));

function validGame(g: MotionSample, size: number) {
  if (g?.version !== 1 || g.size !== size || !validRoleSize(size) || !Array.isArray(g.rows) ||
      !g.rows.length || g.rows.length > limit) return false;
  let previous = -1, total = 0;
  for (const row of g.rows) {
    if (!Array.isArray(row) || row.length !== 5 || !row.every(Number.isSafeInteger)) return false;
    const [code, n, x, y, square] = row;
    total += n;
    if (code <= previous || code >= 120 * 16 * 4 || n < 1 || total > limit ||
        square < 0 || square > n * 10000 || x * x + y * y > n * square) return false;
    previous = code;
  }
  return true;
}

export function fitMotion(games: MotionSample[]) {
  // The caller supplies prior same-format games newest first. Entire recent
  // games are reserved for validation, including every player in those games.
  const size = games[0]?.size;
  const history = games.filter(g => validGame(g, size));
  const held = Math.ceil(history.length / 3);
  const families: Table = new Map(), detail: Table = new Map(), validation: Table = new Map();
  let eligible = 0;
  history.forEach((game, i) => {
    for (const row of game.rows) {
      const key = Math.floor(row[0] / 4);
      if (i < held) {
        eligible += row[1];
        add(validation, key, row, i);
      } else {
        add(families, key >> 4, row, i);
        add(detail, key, row, i);
      }
    }
  });
  const fitted = new Map<number, Estimate>(), groups = new Map<number, Score>();
  const total = score(), calibration = Array.from({ length: 10 }, score);
  for (const [key, local] of detail) {
    const model = estimate(local, families.get(key >> 4)!);
    const test = validation.get(key);
    if (!model || !test) continue;
    const group = groups.get(key >> 4) ?? score();
    groups.set(key >> 4, group);
    check(total, test, model);
    check(group, test, model);
    check(calibration[Math.min(9, Math.floor(10 * model.probabilities[model.first]))], test, model);
    fitted.set(key, model);
  }
  const n = Math.max(1, total.n);
  const metrics = {
    accuracy: total.correct / n, brier: total.brier / n,
    calibrationError: calibration.reduce((v, c) => v + Math.abs(c.correct - c.expected), 0) / n,
    confidence: total.expected / n, eligible, examples: total.n, rmse: rms(total.error, n),
    trainingGames: history.length - held, validatedContexts: 0, validationGames: held,
    velocityRmse: rms(total.velocity, n),
  };
  const passes = (s: Score) => s.error < s.velocity * 0.96 && rms(s.error, s.n) <= 1100;
  const overall = Math.min(1, held / 2, total.n / 24);
  const enough = overall === 1;
  const passed = enough && passes(total) && metrics.accuracy >= 0.5 && metrics.calibrationError <= 0.15 &&
    metrics.rmse + unit < metrics.velocityRmse;
  const testCoverage = (family: Score, sample: Group) =>
    Math.min(1, family.n / 10, sample.games / 2, sample.total.n / 3);
  const accepted = new Map<number, Estimate & { uncertainty: number; alternative?: string }>();
  // Report the original test population, including failed contexts. Do not
  // inflate displayed accuracy by rescoring only the entries that passed.
  if (passed) {
    for (const [key, model] of fitted) {
      const family = groups.get(key >> 4)!, sample = validation.get(key)!;
      if (testCoverage(family, sample) < 1 || !passes(family) ||
        Math.abs(family.correct - family.expected) / family.n > 0.19 || family.correct / family.n < 0.45) continue;
      const local = score();
      check(local, sample, model);
      if (!passes(local) || Math.abs(local.correct - local.expected) / local.n > 0.25) continue;
      const alternative = model.probabilities[model.second] >= 0.18 && sample.actions[model.second].n >= 2
        ? actions[model.second] : undefined;
      const uncertainty = Math.max(unit, rms(family.error, family.n), rms(local.error, local.n));
      accepted.set(key, { ...model, alternative, uncertainty });
    }
  }
  metrics.validatedContexts = accepted.size;
  const validationText = accepted.size ?
    `In ${held} recent games kept out of training, the predicted move matched what happened ` +
    `${Math.round(metrics.accuracy * 100)}% of the time across ${total.n.toLocaleString("en-US")} checks. ` +
    `After one second, position error (root mean square) was ${(metrics.rmse / 100).toFixed(1)} m, ` +
    `compared with ${(metrics.velocityRmse / 100).toFixed(1)} m assuming unchanged speed and direction.` : undefined;

  function predict(before: Frame, now: Frame, roster: Roster, id: string): MotionForecast | undefined {
    if (!accepted.size || now.t - before.t < 800 || !validStep(before, now, 1000) ||
      !fullRoster(before, roster, size) || !fullRoster(now, roster, size) || frozen(before, now)) return;
    const car = now.cars.find(c => c.id === id);
    if (!car) return;
    const state = read(before, now, roster, car);
    if (!state) return;
    const model = accepted.get(state.key);
    if (!model) return;
    const dx = state.vx + unit * (model.x * state.ux + model.y * state.rx);
    const dy = state.vy + unit * (model.x * state.uy + model.y * state.ry);
    const x = Math.round(car.p[0] + dx), y = Math.round(car.p[1] + dy);
    if (Math.hypot(dx, dy) > 2350 || Math.abs(x) > 4010 || Math.abs(y) > 5040 ||
      Math.abs(x) + Math.abs(y) > 8080) return;
    // A split between two opposite turns can leave the average endpoint
    // pointing straight ahead. Only show a path that matches the stated move.
    if (behavior(dx * state.ux + dy * state.uy, dx * state.rx + dy * state.ry, state.speed) !== model.first) return;
    return {
      action: actions[model.first], alternative: model.alternative,
      probability: model.probabilities[model.first], uncertainty: model.uncertainty, x, y,
    };
  }
  // Count what happened by observed action. Attribute tests and accepted
  // contexts to the move predicted before the held-out result was known.
  function readiness() {
    const rows = actions.map((action, i) => {
      let training = 0, held = 0, train = 0;
      for (const [key, g] of detail) {
        training += g.actions[i].n;
        if (g.actions[i].n) train = Math.max(train, trainingCoverage(g, families.get(key >> 4)!));
      }
      for (const g of validation.values()) held += g.actions[i].n;
      return {
        action, correct: 0, held, observed: training + held, ready: false, sufficientContexts: 0,
        test: 0, testedContexts: 0, tests: 0, train, training, validatedContexts: 0,
      };
    });
    for (const [key, model] of fitted) {
      const row = rows[model.first], sample = validation.get(key)!;
      row.tests += sample.total.n;
      row.correct += sample.actions[model.first].n;
      row.testedContexts++;
      const fraction = testCoverage(groups.get(key >> 4)!, sample);
      row.test = Math.max(row.test, Math.min(overall, fraction));
      if (fraction === 1) row.sufficientContexts++;
      if (accepted.has(key)) {
        row.validatedContexts++;
        row.ready = true;
      }
    }
    return { enough, passed, rows };
  }
  return { metrics, predict, readiness, validation: validationText };
}
