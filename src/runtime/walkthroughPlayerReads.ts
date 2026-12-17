import type { Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import { contactDistance, hasContestedTouch } from "./walkthroughPressure";
import { goalLaneOffset, nearGround, validRoleSize } from "./walkthroughRoles";

type Kind = "join" | "cover" | "press" | "drop" | "follow" | "commit";
export type PlayerRead = {
  kind: Kind;
  count: number;
  total: number;
  evidence: string;
  cue: string;
};
type Car = Frame["cars"][number];
type Role = "support" | "defender" | "carrier" | "backup" | "challenger" | "lead";
type Setup = { actor: Car; viewer: Car; role: Role; sign: number };
type Episode = { start: Frame; pair: Setup; last: number; done: boolean };
type History = {
  episode?: Episode;
  opened: number;
  results: { at: number; kind?: Kind }[];
};
type Lookup = (t: number, carId: string, viewerId: string) => PlayerRead | undefined;

function remember(history: History, at: number, kind?: Kind) {
  // Keep the last four completed opportunities plus the active one. A
  // measured but inconclusive reaction still counts toward the denominator.
  history.results.push({ at, kind });
  if (history.results.length > 5) history.results.shift();
}

const gap = (car: Car, ball: Point) => contactDistance(car.p, ball);
const get = (frame: Frame, id: string) => frame.cars.find(c => c.id === id)!;
const grounded = (car: Car) => car.p[2] !== null && car.p[2] < 235;
const depth = (car: Car, ball: Point, sign: number) => sign * (ball[1] - car.p[1]);
const covers = (car: Car, ball: Point, sign: number) =>
  depth(car, ball, sign) >= 550 && goalLaneOffset(car.p, ball, sign) <= 1100;

// Use the car's own displacement toward the old ball position. A ball
// rolling toward a parked player is not evidence that they challenged.
function approach(before: Car, now: Car, ball: Point, seconds: number) {
  const x = ball[0] - before.p[0], y = ball[1] - before.p[1];
  return ((now.p[0] - before.p[0]) * x + (now.p[1] - before.p[1]) * y) /
    (Math.max(1, Math.hypot(x, y)) * seconds);
}

// These are opportunities, not conclusions. The first and second players
// must be distinguishable, especially with several cars behind a 3v3 play.
function setups(frame: Frame, roster: Map<string, Player>): Setup[] {
  const ball = frame.ball!;
  if (!nearGround(ball) || Math.abs(ball[1]) > 3900 || Math.abs(ball[0]) > 3650) return [];
  const teams = [0, 1].map(side => frame.cars.filter(c => roster.get(c.id)?.team === side)
    .sort((a, b) => gap(a, ball) - gap(b, ball)));
  const result: Setup[] = [];
  for (const side of [0, 1]) {
    const [lead, mate, third] = teams[side], [foe, next] = teams[1 - side];
    const sign = side === 0 ? 1 : -1, mine = gap(lead, ball), enemy = gap(foe, ball);
    if (mine > 1100 || !grounded(lead) || !grounded(foe) || mate && gap(mate, ball) < mine + 260) continue;
    if (mate && grounded(mate) && gap(mate, ball) >= 850 && (!third || gap(third, ball) > gap(mate, ball) + 260)) {
      result.push({ actor: lead, role: "lead", sign, viewer: mate });
      if (hasContestedTouch(mine, enemy) && covers(mate, ball, sign) && gap(mate, ball) <= 2450)
        result.push({ actor: mate, role: "support", sign, viewer: lead });
      else result.push({ actor: mate, role: "backup", sign, viewer: lead });
    }
    if (enemy > 3400 || next && gap(next, ball) < enemy + 260) continue;
    if (mine <= 525 && enemy >= 900 && enemy <= 2600 && depth(foe, ball, -sign) >= 320) {
      result.push({ actor: foe, role: "defender", sign: -sign, viewer: lead });
      result.push({ actor: lead, role: "carrier", sign, viewer: foe });
    }
    result.push({ actor: foe, role: "challenger", sign: -sign, viewer: lead });
  }
  return result;
}

// At one sample per second a challenge may be over at the next measurement.
// Track how players arrived separately from what they did after arriving.
function arrival({ actor, role, sign }: Setup, prior: Frame, now: Frame): Kind | undefined {
  if (role === "backup") return depth(actor, now.ball!, sign) >= 550 ? "cover" : undefined;
  const before = get(prior, actor.id), dt = (now.t - prior.t) / 1000;
  const drive = approach(before, actor, prior.ball!, dt);
  const gain = (gap(before, prior.ball!) - gap(actor, now.ball!)) / dt;
  if (!grounded(before)) return;
  if (role === "lead") return drive > 400 && gain > 200 ? "commit" : undefined;
  if (drive > 400) return "press";
  if (drive < -220 && (actor.p[1] - before.p[1]) * sign < -240 * dt && gain < -100) return "drop";
}

function response({ start, pair }: Episode, frame: Frame): Kind | undefined {
  const { actor, viewer, role, sign } = pair;
  const now = get(frame, actor.id), other = get(frame, viewer.id), ball = frame.ball!;
  const dt = (frame.t - start.t) / 1000;
  const drive = approach(actor, now, start.ball!, dt), progress = (now.p[1] - actor.p[1]) * sign;
  const distance = gap(now, ball), closed = gap(actor, start.ball!) - distance;
  if (role === "carrier") {
    // A close drive is observable even if individual touches were not recorded.
    if (distance <= 570 && progress > 350 && (ball[1] - start.ball![1]) * sign > 350) return "follow";
  } else if (role === "defender") {
    if (drive > 350 && closed > 220 && distance < 1350) return "press";
    if (drive < -220 && progress < -240 && closed < 200) return "drop";
  } else if (gap(other, ball) <= 850) {
    if (drive > 330 && progress > 200 && closed > 200 && distance < 750) return "join";
    if (covers(now, ball, sign) && distance >= 850) return "cover";
  }
}

function describe(kind: Kind, count: number, total: number, size: number, role: Role): PlayerRead {
  const times = `${count} of the last ${total}`;
  const mate = size === 2 ? "Your partner" : "Your nearest teammate";
  const phrases = {
    commit: [`${mate} drove to meet the ball on ${times} similar plays.`,
      "Leave them room for the first touch. Be ready if the ball comes loose."],
    cover: [role === "backup" ? `${mate} was behind the ball on ${times} similar approaches.` :
      `${mate} held the middle behind ${times} similar challenges.`,
      "Check that they’re still behind you before you go."],
    drop: [`The closest opponent backed off on ${times} similar plays.`,
      "If they give you room again, take a short touch forward."],
    follow: [`This opponent stayed close to the ball as it moved upfield on ${times} similar plays.`,
      "Keep them in front of you until the ball gets beyond their reach."],
    join: [`${mate} joined ${times} similar challenges.`,
      "If they move in beside you, turn out and cover the middle."],
    press: [role === "challenger" ? `The closest opponent drove toward the ball on ${times} similar plays.` :
      `The closest opponent closed in on ${times} similar plays.`,
      "Keep the ball close enough to block an early challenge."],
  };
  const [evidence, cue] = phrases[kind];
  return { count, cue, evidence, kind, total };
}

function tendency(history: History, pair: Setup, prior: Frame, now: Frame, size: number) {
  // Never include the current exchange, even if the same setup is still
  // visible a second later. An inconsistent latest read cancels a pattern.
  const results = history.results.filter(r => r.at < history.episode!.start.t && now.t - r.at <= 180000).slice(-4);
  const kind = results.at(-1)?.kind;
  if (!kind || results.length < 3) return;
  const count = results.filter(r => r.kind === kind).length;
  if (count < 3) return;
  // The current car has priority over its habits. For example, do not
  // recommend preparing for an early challenge once it has turned away.
  const previous = get(prior, pair.actor.id), dt = (now.t - prior.t) / 1000;
  const { p, v } = pair.actor, ball = now.ball!;
  const dx = ball[0] - p[0], dy = ball[1] - p[1];
  const drive = v ? (v[0] * dx + v[1] * dy) / Math.max(1, Math.hypot(dx, dy)) :
    approach(previous, pair.actor, prior.ball!, dt);
  const gain = (gap(previous, prior.ball!) - gap(pair.actor, ball)) / dt;
  if (kind === "cover" && !covers(pair.actor, ball, pair.sign) ||
      (kind === "press" || kind === "join" || kind === "commit") && (drive < -150 || gain < -400) ||
      (kind === "drop" || kind === "cover") && drive > 350 ||
      kind === "follow" && (pair.sign * (v?.[1] ?? (p[1] - previous.p[1]) / dt) < -100 || gain < -500)) return;
  return describe(kind, count, results.length, size, pair.role);
}

// A separate history per car and role, local to this recording. An unlinked
// player can provide context only with a stable measured track. Only anonymous
// words and counts leave the lookup, never the keys or the observations.
export function createPlayerReads(players: Player[], frames: Frame[], events: Event[],
  size: number, sampleMs: number): Lookup {
  const roster = new Map(players.map(p => [p.id, p]));
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || roster.size !== players.length)
    return () => undefined;
  const { playing } = measuredPlay(frames, events, roster, size, sampleMs);
  const books: Record<Role, Map<string, History>> = {
    backup: new Map(), carrier: new Map(), challenger: new Map(),
    defender: new Map(), lead: new Map(), support: new Map(),
  };
  const active = new Set<History>();
  const reads = new Map<number, { actor: string; viewer: string; read: PlayerRead }[]>();
  for (const [i, frame] of frames.entries()) {
    const { t, ball } = frame;
    if (!playing[i] || !ball) {
      for (const history of active) history.episode = undefined;
      active.clear();
      continue;
    }
    for (const history of active) {
      const episode = history.episode!, { actor, viewer, role } = episode.pair;
      const car = get(frame, actor.id), other = get(frame, viewer.id);
      const elapsed = t - episode.start.t;
      if (!episode.done) {
        // Rejection or completion happens only as the observations arrive.
        if (!nearGround(ball) || !grounded(car) || !grounded(other) || elapsed > 1150) episode.done = true;
        else if (elapsed >= 700) {
          remember(history, t, response(episode, frame));
          episode.done = true;
        }
      }
      // Re-entering the distance band during one continuous attack must
      // not generate a second opportunity. Wait for the play to move on.
      const lead = role === "carrier" || role === "lead" ? car : other;
      if (nearGround(ball) && gap(lead, ball) < 1300) episode.last = t;
      if (t - episode.last > 1250) {
        active.delete(history);
        history.episode = undefined;
      }
    }
    let first = i;
    while (playing[first] && t - frames[first].t < 700) first--;
    for (const pair of setups(frame, roster)) {
      const { actor, viewer, role } = pair, book = books[role];
      const history: History = book.get(actor.id) ?? { opened: -Infinity, results: [] };
      if (!history.episode) {
        if (t - history.opened < 3000) continue;
        history.opened = t;
        const done = role === "challenger" || role === "backup" || role === "lead";
        history.episode = { done, last: t, pair, start: frame };
        if (done && t - frames[first].t >= 700 && t - frames[first].t <= 1150)
          remember(history, t, arrival(pair, frames[first], frame));
        book.set(actor.id, history);
        active.add(history);
      }
      const read = tendency(history, pair, frames[i - 1], frame, size);
      if (!read) continue;
      const rows = reads.get(t) ?? [];
      rows.push({ actor: actor.id, read, viewer: viewer.id });
      reads.set(t, rows);
    }
  }
  return (t, actor, viewer) => reads.get(t)?.find(r => r.actor === actor && r.viewer === viewer)?.read;
}
