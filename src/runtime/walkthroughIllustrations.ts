import type {
  Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player, WalkthroughSuggestion as Note,
} from "./walkthroughCoaching";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { readSituation } from "./walkthroughSituation";
import { contactDistance, outletLaneOpen } from "./walkthroughPressure";
import { goalLaneOffset, reviewContext, roleSituation, validRoleSize, type RoleTip } from "./walkthroughRoles";

type Option = Note["options"][number];
type Car = Frame["cars"][number];
type Peer = { mate: boolean; p: Point; vx: number; vy: number };
type Start = {
  t: number; sign: number; me: Car; heading: number; speed: number;
  ball: Point; bx: number; by: number; peers: Peer[];
};
type Decision = NonNullable<RoleTip["decision"]>;
const gap = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const metres = (n: number) => Math.round(n / 100);
const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));
const inside = ([x, y]: Point) => Math.abs(x) < 3950 && Math.abs(y) < 4950 && Math.abs(x) + Math.abs(y) < 8000;
const at = (p: Point, vx: number, vy: number, seconds: number): Point =>
  [p[0] + vx * seconds, p[1] + vy * seconds, p[2]];
const round = (p: Point): Point => [Math.round(p[0]), Math.round(p[1]), p[2]];

// Same two possible ground touches as the one-second comparisons. These
// are illustrative exit speeds along the contact normal, never a replay hit.
export const touchWeights = (forward: number) => ({ hard: forward + 1050, soft: forward + 90 });

function setup(before: Frame, now: Frame, roster: Map<string, Player>, id: string, side: 0 | 1,
  size: number): Start | undefined {
  const scene = roleSituation(now, roster, id, side, size);
  if (!scene || !before.ball) return;
  const { me, ball } = scene, dt = (now.t - before.t) / 1000;
  if (dt < 0.35 || dt > 1.1 || !inside(ball) || !inside(me.p) || me.p[2]! < 0 || me.p[2]! > 70 ||
      ball[2]! < 65 || ball[2]! > 135 || Math.abs(ball[2]! - before.ball[2]!) > 45) return;
  const bx = (ball[0] - before.ball[0]) / dt, by = (ball[1] - before.ball[1]) / dt;
  if (Math.hypot(bx, by) > 1900) return;
  const motion = (c: Car) => {
    const start = before.cars.find(other => other.id === c.id)!.p;
    return { vx: c.v?.[0] ?? (c.p[0] - start[0]) / dt, vy: c.v?.[1] ?? (c.p[1] - start[1]) / dt };
  };
  const { vx, vy } = motion(me), speed = Math.hypot(vx, vy);
  const heading = me.facing ? Math.atan2(me.facing[1], me.facing[0]) : Math.atan2(vy, vx);
  // A reverse, slide, takeoff or unknown heading cannot establish the turn.
  if (!Number.isFinite(speed + heading) || speed > 2300 || Math.abs(me.v?.[2] ?? 0) > 150 ||
      (!me.facing && speed < 140) || (speed > 180 && Math.cos(heading - Math.atan2(vy, vx)) < 0.85)) return;
  const peers = now.cars.filter(c => c !== me).map(c => ({
    mate: roster.get(c.id)?.team === side, p: c.p, ...motion(c),
  }));
  if (peers.some(c => !Number.isFinite(c.vx + c.vy) || Math.hypot(c.vx, c.vy) > 2400)) return;
  return { ball, bx, by, heading, me, peers, sign: side ? -1 : 1, speed, t: now.t };
}

// Predict peers from the decision frame. Never steer toward a gap that
// only opened later. Check the paths more often than we send display points.
function blocked(peers: Peer[], car: Point, ball: Point, elapsed: number, onBall: boolean) {
  for (const peer of peers) {
    const p = at(peer.p, peer.vx, peer.vy, elapsed);
    if (gap(p, car) < 205 || gap(p, ball) < (onBall ? 210 + elapsed * 800 : 145)) return true;
    if (!inside(p) && Math.min(gap(p, car), gap(p, ball)) < 1400) return true;
  }
  return false;
}

// A low touch requires approaching the front of the ball from behind. Keep
// lateral momentum, and reject glancing contacts, bounces and fast clearances.
function strike(s: Start, car: Point, ball: Point, speed: number, heading: number, hard: boolean, shot: boolean) {
  const d = gap(car, ball);
  if (d < 110 || speed < 240 || speed > 1750 || contactDistance(car, ball) > 190) return;
  const nx = (ball[0] - car[0]) / d, ny = (ball[1] - car[1]) / d;
  const alignment = nx * Math.cos(heading) + ny * Math.sin(heading);
  const forward = alignment * speed, rolling = nx * s.bx + ny * s.by;
  if (ny * s.sign < 0.35 || alignment < 0.9 || rolling > forward + 10 || forward - rolling > 1250 ||
      Math.abs(ny * s.bx - nx * s.by) > 400) return;
  const weights = touchWeights(forward);
  const impulse = (hard ? weights.hard : weights.soft) - rolling;
  const vx = s.bx + impulse * nx, vy = s.by + impulse * ny;
  if (vy * s.sign < 100) return;
  if (shot && Math.abs(ball[0] + vx * (5120 * s.sign - ball[1]) / vy) > 785) return;
  return { vx, vy };
}

function anchor(s: Start, outlet: boolean): Point {
  const x = s.ball[0] + s.bx, y = s.ball[1] + s.by;
  if (outlet) {
    const wing = Math.sign(s.me.p[0] - s.ball[0]);
    return [clamp(x + wing * 1600, -3450, 3450), y - s.sign * 450, 17];
  }
  return [clamp(0.62 * x, -2450, 2450), clamp(y - s.sign * 1450, -4600, 4600), 17];
}

// Integrate the grounded car every 25 ms, including braking, speed-dependent
// steering and measured boost. Publish ten samples plus the contact instant.
function trace(s: Start, decision: Decision, hard = false): Option | undefined {
  const touch = decision === "control" || decision === "shot", outlet = decision === "outlet";
  const aim = anchor(s, outlet), shot = hard && decision === "shot";
  let { heading, speed, ball, bx, by } = s;
  let car = s.me.p, boost = s.me.boost ?? 0, contactAt: number | undefined;
  const path: Option["path"] = [];
  const dt = 0.025;
  for (let i = 0; i <= 40; i++) {
    const t = s.t + i * 25, elapsed = i * dt;
    if (!inside(car) || !inside(ball) || blocked(s.peers, car, ball, elapsed, touch)) return;
    if (contactAt === undefined && gap(car, ball) <= 155) {
      if (!touch || elapsed > 0.7) return;
      const hit = strike(s, car, ball, speed, heading, hard, shot);
      if (!hit) return;
      contactAt = t;
      bx = hit.vx;
      by = hit.vy;
    }
    if (!(i % 4) || contactAt === t) path.push({
      ball: i ? round(ball) : [...ball], car: i ? round(car) : [...car], t,
    });
    if (i === 40) break;
    if (contactAt === undefined) {
      const target = touch ? at(ball, bx, by, 0.15) : aim;
      const angle = Math.atan2(target[1] - car[1], target[0] - car[0]) - heading;
      const turn = Math.atan2(Math.sin(angle), Math.cos(angle));
      const steer = dt * (3.6 - 0.0011 * speed);
      heading += clamp(turn, -steer, steer);
      const brake = Math.abs(turn) > 1.05 || (!touch && gap(car, aim) < speed * 0.35 + 140);
      const use = !brake && boost >= 33.3 * dt && Math.abs(turn) < 0.3 &&
        (touch ? hard && speed < 1400 : gap(car, aim) > 1450);
      if (use) boost -= 33.3 * dt;
      const accel = brake ? -3500 : Math.max(0, 1450 - speed) + (use ? 990 : 0);
      speed = clamp(speed + dt * accel, 0, 2300);
    }
    car = at(car, speed * Math.cos(heading), speed * Math.sin(heading), dt);
    ball = at(ball, bx, by, dt);
  }
  const separation = gap(car, ball), end = path.at(-1)!;
  if (touch) {
    if (contactAt === undefined || separation < 145 || (!hard && separation > 470) ||
        (hard && separation < 620) || gap(ball, s.ball) < 280) return;
    const label = hard ? shot ? "Drive toward goal" : "Play it ahead" : "Keep it close";
    const distance = metres(gap(s.ball, ball)), space = metres(separation);
    const outcome = `After one second, the ball could be ${distance} m up the lane and ${space} m from your car. ` +
      (hard ? "Check whether a defender can get there before you." : "Stay close enough to change direction.");
    return { contactAt, illustrated: true, label, outcome, path,
      target: { label: "Ball after the touch", p: end.ball } };
  }
  if (gap(s.me.p, car) < 180 || gap(car, aim) > gap(s.me.p, aim) - 100) return;
  const depth = (ball[1] - car[1]) * s.sign;
  if (outlet) {
    const others = s.peers.map(c => ({ ...c, p: at(c.p, c.vx, c.vy, 1) }));
    const defenders = others.filter(c => !c.mate).map(c => ({ id: "", p: c.p }));
    if (Math.abs(ball[0] - car[0]) < 750 || !outletLaneOpen(ball, car, defenders) ||
        !others.some(c => c.mate && s.sign * (car[1] - c.p[1]) > 550 && goalLaneOffset(c.p, ball, s.sign) < 1250))
      return;
  } else if (depth < 500 || goalLaneOffset(car, ball, s.sign) > 1300) return;
  const label = outlet ? "Offer a passing lane" : decision === "adapt" ? "Give your teammate room"
    : decision === "contain" ? "Contain the attacker" : "Keep cover";
  const outcome = outlet
    ? `Moving wide could leave a ${metres(separation)} m passing lane. Turn back if a defender cuts across it.`
    : `This line could leave you ${metres(depth)} m behind the ball after one second. Watch for a loose touch.`;
  return { illustrated: true, label, outcome, path, target: { label: outlet ? "Outlet" : "Cover", p: end.car } };
}

// Later frames supply only the playback boundary. All movement, contact and
// clearance estimates use observations at or before the selected decision.
export function illustrateDecisions(players: Player[], frames: Frame[], events: Event[], teamSize: number | null,
  sampleMs: number, notes: Note[]): void {
  const pending = notes.filter(n => n.kind === "decision" && !n.options.length);
  if (!pending.length || !validRoleSize(teamSize) || !(sampleMs > 0 && sampleMs <= 1000)) return;
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length || frames.some((f, i) => i && f.t <= frames[i - 1].t)) return;
  const play = measuredPlay(frames, events, roster, teamSize, sampleMs);
  const index = new Map(frames.map((f, i) => [f.t, i]));
  for (const note of pending) {
    const { playerId: id, t } = note, player = roster.get(id), side = player?.team, i = index.get(t);
    if (!player?.linked || side == null || !i || !play.playing[i]) continue;
    const now = frames[i], role = note.context?.role;
    if (role && reviewContext(now, roster, id, side, teamSize)?.role !== role) continue;
    const decision = note.decision ?? (role && note.roleWorkup?.[role]?.decision);
    if (!decision) continue;
    let first = i, end = i;
    while (play.playing[first] && t - frames[first].t < 350) first--;
    while (play.linked[end + 1] && frames[end].t - t < 1000) end++;
    if (frames[end].t - t < 1000) continue;
    const s = setup(frames[first], now, roster, id, side, teamSize);
    if (!s) continue;
    // The generic cover and touch illustrations don't model a forced
    // save or a winning block in a 50/50. Keep that decision's own guide.
    while (play.playing[first] && t - frames[first - 1].t <= 1100) first--;
    const read = readSituation(frames.slice(first, i + 1), t, roster, id, side, teamSize);
    if (read.threat || (read.closing && (decision === "control" || decision === "shot"))) continue;
    const short = trace(s, decision);
    if (short) note.options.push(short);
    if (decision !== "control" && decision !== "shot") continue;
    if (decision === "control" && (!short || play.buildup(i, id, side)?.lostCover)) continue;
    const long = trace(s, decision, true);
    if (long) {
      if (decision === "shot") note.options.unshift(long);
      else note.options.push(long);
    }
  }
}
