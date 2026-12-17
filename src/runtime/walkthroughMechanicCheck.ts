import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import type { LiveRead, Moment } from "./walkthroughPlayForecast";
import { reviewContext, validRoleSize, type ReplayRole } from "./walkthroughRoles";

type Controls = Partial<Record<"Jump" | "DoubleJump" | "Dodge" | "Boosting" | "Powerslide", boolean> &
  Record<"Steer" | "Throttle", number>>;
type Car = Frame["cars"][number] & { omega?: [number, number, number]; controls?: Controls };
type Sample = Omit<Frame, "cars"> & { cars: Car[] };
type Kind = "flight" | "landing" | "wall" | "turn" | "powerslide" | "carry" | "dodge" | "touch";
type Episode = {
  t: number; end: number; kind: Kind; title: string; evidence: string; role: ReplayRole | null;
  norm?: Pick<Moment, "t" | "title" | "action">;
  touches: number; heightM?: number; speedMps?: number; angleDeg?: number; peakSpinRadS?: number;
  boostMs?: number; steerChanges?: number; throttleChanges?: number; jumpAt?: number; doubleJumpAt?: number;
};
const round = (n: number) => Math.round(n * 100) / 100;
const metres = (n: number) => round(n / 100);
const seconds = (ms: number) => round(ms / 1000) + " s";
const degrees = (r: number) => Math.round(r * 180 / Math.PI);
const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const delta = (r: number) => Math.atan2(Math.sin(r), Math.cos(r));

function pose(car: Car) {
  const { p, q, omega } = car;
  const x = Math.abs(p[0]), y = Math.abs(p[1]), z = p[2]!;
  // Replay orientation is xyzw. The roof vector and nose heading describe
  // the rigid body, independently of its direction of travel or team role.
  let roof: number[] | undefined, facing: number[] | undefined = car.facing;
  if (q && Math.abs(Math.hypot(...q) - 1) < 0.015) {
    const [a, b, c, w] = q;
    roof = [2 * (a * c + b * w), 2 * (b * c - a * w), 1 - 2 * (a * a + b * b)];
    facing = [1 - 2 * (b * b + c * c), 2 * (a * b + c * w)];
  }
  const yaw = facing && Math.hypot(...facing) >= 0.7 ? Math.atan2(facing[1], facing[0]) : undefined;
  const spin = omega && omega.every(Number.isFinite) ? Math.hypot(...omega) : undefined;
  const interior = x <= 3750 && y <= 4770 && x + y <= 7570 && z < 1750;
  const ground = interior && z >= 0 && z <= 45 && roof != null && roof[2] >= 0.87;
  // Standard pitch flat sections only. Reject the goal mouth, curved ramps
  // and cars flying beside the wall without an inward-facing roof.
  const wall = roof && z >= 235 && z < 1740 && x + y < 7980 &&
    (Math.abs(4096 - x) <= 55 && -Math.sign(p[0]) * roof[0] > 0.9 ||
    Math.abs(5120 - y) <= 55 && (x >= 980 || z >= 750) && -Math.sign(p[1]) * roof[1] > 0.9);
  return { ground, interior, spin, wall: !!wall, yaw, z };
}

type Row = ReturnType<typeof pose> & {
  frame: Sample; car: Car; ball: Point; t: number; hits: number[]; interrupted: boolean;
};

// Every action edge needs two observations in this same connected segment.
// A first observed true flag might already have been held before the cut.
function edge(rows: Row[], i: number, key: "Jump" | "DoubleJump" | "Dodge") {
  return rows[i - 1]?.car.controls?.[key] === false && rows[i].car.controls?.[key] === true;
}

function execution(rows: Row[], start: number, end: number, flight: boolean) {
  let peakSpinRadS: number | undefined, boostMs: number | undefined;
  let steerChanges: number | undefined, throttleChanges: number | undefined;
  let jumpAt: number | undefined, doubleJumpAt: number | undefined;
  // A replicated jump can switch on while the car is still low. Look
  // back only over the last quarter second of upright ground observations
  // in this same run. Do not move the measured airborne interval earlier.
  if (flight) {
    for (let i = start - 1; i > 0 && rows[i].ground && rows[start].t - rows[i].t <= 250; i--) {
      if (edge(rows, i, "Jump")) { jumpAt = rows[i].t; break; }
    }
  }
  for (let i = start; i <= end; i++) {
    const row = rows[i];
    if (row.spin != null) peakSpinRadS = Math.max(peakSpinRadS ?? 0, round(row.spin));
    if (edge(rows, i, "Jump")) jumpAt ??= row.t;
    if (edge(rows, i, "DoubleJump")) doubleJumpAt ??= row.t;
    if (i === start) continue;
    const a = rows[i - 1].car.controls, b = row.car.controls;
    if (a?.Boosting != null && b?.Boosting != null)
      boostMs = (boostMs ?? 0) + (a.Boosting && b.Boosting ? row.t - rows[i - 1].t : 0);
    if (a?.Steer != null && b?.Steer != null) steerChanges = (steerChanges ?? 0) + Number(a.Steer !== b.Steer);
    if (a?.Throttle != null && b?.Throttle != null)
      throttleChanges = (throttleChanges ?? 0) + Number(a.Throttle !== b.Throttle);
  }
  return { boostMs, doubleJumpAt, jumpAt, peakSpinRadS, steerChanges, throttleChanges };
}

type Add = (kind: Kind, i: number, j: number, title: string, evidence: string,
  metrics?: Pick<Episode, "angleDeg" | "speedMps" | "heightM">) => void;

function study(rows: Row[], add: Add) {
  // A run uses only adjacent eligible samples. It may overlap a different
  // observation such as an attributed ball contact or a dodge in flight.
  function runs(eligible: (row: Row) => boolean, record: (start: number, end: number) => void) {
    for (let i = 0; i < rows.length; i++) {
      if (!eligible(rows[i])) continue;
      const start = i;
      while (rows[i + 1] && eligible(rows[i + 1])) i++;
      record(start, i);
    }
  }
  const elapsed = (i: number, j: number) => rows[j].t - rows[i].t;
  const travel = (i: number, j: number) => distance(rows[i].car.p, rows[j].car.p);
  runs(r => r.interior && r.z > 45, (i, j) => {
    const heightM = metres(Math.max(...rows.slice(i, j + 1).map(r => r.z)));
    if (j - i < 2 || elapsed(i, j) < 220 || heightM < 3) return;
    add("flight", i, j, "Airborne over the field", "Above the floor for " + seconds(elapsed(i, j)) +
      " between samples, reaching " + heightM + " m.", { heightM });
    const k = j + 1;
    if (!rows[k]?.ground || rows[j].z <= rows[k].z) return;
    let end = k;
    while (rows[end + 1]?.ground && elapsed(k, end) < 250) end++;
    const { v } = rows[end].car, yaw = rows[end].yaw;
    if (elapsed(k, end) < 240 || !v || yaw == null || Math.hypot(v[0], v[1]) < 500) return;
    const angleDeg = Math.abs(degrees(delta(yaw - Math.atan2(v[1], v[0]))));
    if (angleDeg > 30) return;
    const speedMps = metres(Math.hypot(v[0], v[1]));
    add("landing", k, end, "Upright recovery", "Stayed upright near the floor for " + seconds(elapsed(k, end)) +
      ". The car was moving at " + speedMps + " m/s within " + angleDeg + "° of its nose.", { angleDeg, speedMps });
  });
  function wallLeg(i: number, j: number) {
    const rise = rows[j].z - rows[i].z;
    if (elapsed(i, j) < 100 || Math.abs(rise) < 130) return;
    const heightM = metres(Math.max(...rows.slice(i, j + 1).map(r => r.z)));
    add("wall", i, j, rise > 0 ? "Moving up the wall" : "Moving down the wall",
      "The roof faced in toward the field as the car moved " + metres(Math.abs(rise)) +
      " m vertically near the wall in " + seconds(elapsed(i, j)) + ".", { heightM });
  }
  runs(r => r.wall, (i, j) => {
    // An ascent and descent can end at the same height. Require a 1.3 m
    // reversal from the previous extreme before counting a separate leg.
    let start = i, extreme = i, direction = 0;
    for (let k = i + 1; k <= j; k++) {
      if (!direction && Math.abs(rows[k].z - rows[start].z) >= 130)
        direction = Math.sign(rows[k].z - rows[start].z);
      const change = direction * (rows[k].z - rows[extreme].z);
      if (change <= -130) {
        wallLeg(start, extreme);
        start = extreme;
        direction *= -1;
        extreme = k;
      } else if (change > 0) extreme = k;
    }
    wallLeg(start, extreme);
  });
  runs(r => r.ground && r.car.controls?.Powerslide === true, (i, j) => {
    if (elapsed(i, j) >= 100 && travel(i, j) >= 60)
      add("powerslide", i, j, "Powerslide recorded", "The powerslide flag stayed on across " +
        seconds(elapsed(i, j)) + " while the car moved " + metres(travel(i, j)) + " m on the floor.");
  });
  runs(r => r.car.controls?.Dodge === true, (i, j) => {
    if (edge(rows, i, "Dodge"))
      add("dodge", i, j, "Dodge recorded", "The dodge flag switched on between two samples " +
        seconds(elapsed(i - 1, i)) + " apart.");
  });
  runs(r => !r.interrupted && r.ground && r.ball[2]! <= 250 && distance(r.car.p, r.ball) <= 265, (i, j) => {
    const a = rows[i], b = rows[j], move = travel(i, j), ballMove = distance(a.ball, b.ball);
    if (elapsed(i, j) < 600 || move < 350 || ballMove < 350 ||
      !rows.slice(i, j + 1).some(r => r.hits.some(t => t >= a.t))) return;
    const alignment = ((b.car.p[0] - a.car.p[0]) * (b.ball[0] - a.ball[0]) +
      (b.car.p[1] - a.car.p[1]) * (b.ball[1] - a.ball[1])) / (move * ballMove);
    if (alignment >= 0.85)
      add("carry", i, j, "Close ground carry", "The ball and car moved together for " + seconds(elapsed(i, j)) +
        " with a recorded touch. Their horizontal gap stayed within 2.65 m over " + metres(move) + " m.");
  });
  let start = 0, angle = 0;
  function finish(j: number) {
    const angleDeg = Math.abs(degrees(angle));
    if (elapsed(start, j) >= 240 && angleDeg >= 30 && travel(start, j) >= 100)
      add("turn", start, j, "Sustained ground turn", "The car’s nose turned " + angleDeg +
        "° over " + seconds(elapsed(start, j)) + " near the floor.", { angleDeg });
  }
  for (let i = 1; i < rows.length; i++) {
    const a = rows[i - 1], b = rows[i];
    const change = a.ground && b.ground && a.yaw != null && b.yaw != null ? delta(b.yaw - a.yaw) : 0;
    const rate = Math.abs(change) * 1000 / (b.t - a.t);
    const turning = rate >= 0.65 && rate < 5.5;
    if (angle && (!turning || change * angle < 0)) { finish(i - 1); angle = 0; }
    if (turning) {
      if (!angle) start = i - 1;
      angle += change;
    }
  }
  if (angle) finish(rows.length - 1);
}

export function checkMechanics(players: Player[], frames: Sample[], events: Event[], size: number | null,
  sampleMs: number, reads: LiveRead[]) {
  const counts: Record<Kind, number> =
    { carry: 0, dodge: 0, flight: 0, landing: 0, powerslide: 0, touch: 0, turn: 0, wall: 0 };
  const episodes: Episode[] = [];
  const method = "Categories can overlap. A flight needs 0.22 s above the floor and 3 m peak height away from walls. " +
    "Landing counts require sustained upright motion after one of those flights. Contact needs an attributed event. " +
    "Control flags can lag. A jump edge up to 0.25 s before lift can be included. " +
    "Boost time counts only intervals with both samples active. Spin measures body motion in radians per second. " +
    "Role describes team position. Norm’s read uses only the play up to the start.";
  const selected = players.filter(p => p.linked && p.tracked !== false);
  const roster = new Map(players.map(p => [p.id, p]));
  if (selected.length !== 1 || selected[0].team == null || players.length !== roster.size || !validRoleSize(size) ||
      !(sampleMs > 0 && sampleMs <= 250) || frames.some((f, i) => !Number.isFinite(f.t) || i && f.t <= frames[i - 1].t))
    return { counts, episodes, method, total: 0 };
  const { id, team } = selected[0];
  const { playing } = measuredPlay(frames, events, roster, size, sampleMs);
  const moments = new Map(reads.find(r => r.playerId === id)?.moments.map(m => [m.t, m]));
  const hits = new Map<number, boolean>();
  for (const e of events) if (/^(touch|ball ?hit)$/i.test(e.label) && Number.isFinite(e.t))
    hits.set(e.t, hits.get(e.t) !== false && e.playerId === id);
  const ordered = [...hits].sort(([a], [b]) => a - b);
  let cursor = 0;
  for (let k = 1; k < frames.length; k++) {
    if (!playing[k]) continue;
    const rows: Row[] = [];
    for (; playing[k]; k++) {
      const frame = frames[k], car = frame.cars.find(c => c.id === id)!;
      const row: Row = { ...pose(car), ball: frame.ball!, car, frame, hits: [], interrupted: false, t: frame.t };
      while (cursor < ordered.length && ordered[cursor][0] <= frame.t) {
        const [t, own] = ordered[cursor++];
        if (t <= frames[k - 1].t) continue;
        if (own) row.hits.push(t);
        else row.interrupted = true;
      }
      rows.push(row);
    }
    function add(kind: Kind, i: number, j: number, title: string, evidence: string,
      metrics: Pick<Episode, "angleDeg" | "speedMps" | "heightM"> = {}, t = rows[i].t) {
      const touch = kind === "touch";
      const before = touch ? rows[i - 1] : rows[i];
      const m = before && moments.get(before.t);
      const norm = m && { action: m.action, t: m.t, title: m.title };
      const role = before && reviewContext(before.frame, roster, id, team!, size)?.role;
      const touches = touch ? 1 : rows.slice(i, j + 1).reduce((n, r) => n + r.hits.filter(h => h >= t).length, 0);
      const controls = !touch || t === rows[i].t ? execution(rows, i, j, kind === "flight") : undefined;
      episodes.push({ ...controls, ...metrics, end: touch ? t : rows[j].t, evidence, kind,
        norm, role: role ?? null, t, title, touches });
      counts[kind]++;
    }
    study(rows, add);
    for (const [i, row] of rows.entries()) for (const t of row.hits)
      add("touch", i, i, "Ball contact", "The replay attributes this touch to the selected car.", {}, t);
  }
  episodes.sort((a, b) => a.t - b.t);
  return { counts, episodes, method, total: episodes.length };
}
