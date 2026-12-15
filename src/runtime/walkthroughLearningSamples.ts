import type {
  Point, WalkthroughCoachEvent as Event, WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player,
} from "./walkthroughCoaching";
import { measuredPlay, phaseBoundary } from "./walkthroughMeasuredPlay";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, nearGround, type ReplayRole, reviewContext, roleSituation, validRoleSize }
  from "./walkthroughRoles";
import type { TouchReview } from "./walkthroughTouches";
import type { CounterSample } from "./walkthroughCounterLearning";
import type { MotionSample } from "./walkthroughForecast";
import type { LongResult } from "./walkthroughSequences";
import type { DecisionState } from "./walkthroughOutcomes";

export type Scenario = "onBall" | "pressure" | "teammatePush" | "support";
export type Choice = "keepClose" | "release" | "closeDown" | "hold" | "push" | "cover";
export type Observation = {
  t: number;
  role: ReplayRole;
  scenario: Scenario;
  choice: Choice;
  outcome: "positive" | "negative" | "neutral";
  confirmed?: true;
  followUp?: LongResult;
  state?: DecisionState;
};
export type MatchSample = {
  playerId: string;
  tempo: number | null;
  observations: Observation[];
  counters?: CounterSample;
  motion?: MotionSample;
};

type State = NonNullable<ReturnType<typeof roleSituation>>;
type LearningEvent = Event & { since?: number };
type Contact = { id: string; t: number; side: 0 | 1; nextTeam?: 0 | 1 };
type Result = Pick<Observation, "outcome" | "confirmed">;
type Car = Frame["cars"][number];
const nearest = (cars: Car[], ball: Point) => Math.min(...cars.map(c => contactDistance(c.p, ball)));
const toward = (from: Point, to: Point, target: Point) => {
  const dx = target[0] - from[0], dy = target[1] - from[1];
  return ((to[0] - from[0]) * dx + (to[1] - from[1]) * dy) / Math.max(1, Math.hypot(dx, dy));
};

// Only what was observable at t. In particular, neither the next touch nor a
// future role span can turn a contested ball into an uncontested opportunity.
export function situation(before: State, now: State, sign: number): Scenario | undefined {
  const { ball, me, team, opponents } = now;
  if (!nearGround(me.p) || !nearGround(ball)) return;
  const mine = contactDistance(me.p, ball), mate = nearest(team, ball), enemy = nearest(opponents, ball);
  const depth = (ball[1] - me.p[1]) * sign;
  if (mine > 4200) return;
  const closing = opponents.some(car => {
    const prior = before.opponents.find(c => c.id === car.id);
    const d = contactDistance(car.p, ball);
    return prior && d < 1650 && toward(prior.p, car.p, ball) > 350 && contactDistance(prior.p, before.ball) - d > 300;
  });
  if (mine < 530 && mate > mine + 300 && !closing && enemy > Math.max(900, mine + 550)) return "onBall";
  if (mine < 2850 && enemy < 1750 && team.some(car => {
    const prior = before.team.find(c => c.id === car.id);
    if (!prior || !nearGround(car.p) || !nearGround(prior.p)) return false;
    const d = contactDistance(car.p, ball);
    return d < 1750 && (car.p[1] - prior.p[1]) * sign > 350 &&
      toward(prior.p, car.p, ball) > 300 && contactDistance(prior.p, before.ball) - d > 250;
  })) return "teammatePush";
  if (mate < 580 && mate + 400 < mine && !closing && enemy > Math.max(900, mate + 500) && depth > 250) return "support";
  if (enemy < 825 && enemy + 300 < Math.min(mate, mine) && mine < 3150 && depth > 220) return "pressure";
}

// Describe the player's movement over the first beat. Closing distance just
// because the ball comes to a stationary car is not a push or a challenge.
export function action(scenario: Scenario, now: State, next: State, sign: number,
  touched: boolean): Choice | undefined {
  const { ball, me } = now;
  const p = next.me.p, approach = toward(me.p, p, ball);
  if (scenario === "onBall") {
    const separation = contactDistance(p, next.ball), travel = contactDistance(ball, next.ball);
    if (travel >= 330 && contactDistance(p, me.p) >= 300 && separation < 560 && nearGround(next.ball) &&
      toward(me.p, p, next.ball) > 180) return "keepClose";
    if (touched && travel >= 850 && separation > 950 && sign * (next.ball[1] - ball[1]) >= 400) return "release";
    return;
  }
  const behind = sign * (next.ball[1] - p[1]);
  if (scenario === "pressure") {
    if (approach > 400 && contactDistance(p, next.ball) + 200 < contactDistance(me.p, ball)) return "closeDown";
    if (approach < 200 && behind > 300 && nearGround(p) && goalLaneOffset(p, next.ball, sign) < 1250) return "hold";
    return;
  }
  const forward = sign * (p[1] - me.p[1]);
  if (forward > 450 && (scenario === "support" || approach > 300)) return "push";
  if (forward < 200 && behind > 550 && nearGround(p) && goalLaneOffset(p, next.ball, sign) < 1850) return "cover";
}

// A result belongs to the team and is not a causal grade for the player's
// action. Only use events AFTER the choice window. A confirmed goal ends the
// phase and is the only result that can shorten the required follow-through.
function result(now: State, finish: State, tail: State[], events: Event[], roster: Map<string, Player>,
  side: 0 | 1, sign: number, complete: boolean, contacts: Contact[], chosen: number): Result | undefined {
  const stop = events.find(e => phaseBoundary.test(e.label));
  if (stop) {
    if (stop.label !== "Blue goal" && stop.label !== "Orange goal") return;
    const scored = (stop.label === "Blue goal" ? 0 : 1) === side;
    return { confirmed: true, outcome: scored ? "positive" : "negative" };
  }
  if (!complete || tail.length < 2) return;
  const shots = events.filter(e => /^shot$/i.test(e.label)).map(e => e.playerId ? roster.get(e.playerId)?.team : null);
  if (shots.some(s => s == null)) return;
  if (shots.length) {
    const mixed = new Set(shots).size > 1;
    return { confirmed: true, outcome: mixed ? "neutral" : shots[0] === side ? "positive" : "negative" };
  }
  // Require repeat evidence of uncontested access. A solitary proximity
  // reading, a loose high ball or a change of territory alone is ambiguous.
  const access = tail.map(s => {
    if (!nearGround(s.ball)) return 0;
    const ally = Math.min(contactDistance(s.me.p, s.ball), nearest(s.team, s.ball));
    const foe = nearest(s.opponents, s.ball);
    if (ally < 550 && ally + 350 < foe) return 1;
    if (foe < 550 && foe + 350 < ally) return -1;
    return 0;
  });
  const depth = sign * finish.ball[1], gain = depth - sign * now.ball[1];
  // The replay's nextTeam has no timestamp and can look up to eight seconds
  // ahead. Only a subsequent dated impact can bound it to this play. A single
  // timed impact can also corroborate measured access in the closing samples.
  const last = contacts.at(-1), prior = contacts.at(-2);
  if (last && last.t > chosen && (!prior || last.t - prior.t >= 40)) {
    const team = last.side === side ? 1 : -1;
    if (access.every(a => !a || a === team) && (prior?.nextTeam === last.side || access.includes(team))) {
      if (team === 1 && gain > -500) return { confirmed: true, outcome: "positive" };
      // A defender touching a successful clearance upfield is not a setback.
      if (team === -1 && depth < -1200 && gain < 0) return { confirmed: true, outcome: "negative" };
    }
  }
  if (access.every(a => a === -1) && depth < -1200 && gain < 500) return { outcome: "negative" };
  if (access.every(a => a === 1) && gain > -500) return { outcome: "positive" };
  const clear = sign * now.ball[1] < -1400 && gain > 1500 && depth > -700;
  if (clear && tail.every(s => sign * s.ball[1] > -1400 && nearest(s.opponents, s.ball) > 950))
    return { outcome: "positive" };
  return { outcome: "neutral" };
}

function median(speeds: number[], duration: number) {
  if (duration < 10000 || speeds.length < 10) return null;
  speeds.sort((a, b) => a - b);
  const mid = Math.floor(speeds.length / 2);
  return Math.round((speeds[mid] + speeds[Math.floor((speeds.length - 1) / 2)]) / 2);
}

export function learnMatch(players: Player[], frames: Frame[], events: LearningEvent[], size: number | null,
  sampleMs: number, touches: TouchReview[]): MatchSample[] {
  if (!validRoleSize(size) || !(sampleMs > 0 && sampleMs <= 1000) || frames.length < 3) return [];
  const roster = new Map(players.map(p => [p.id, p]));
  if (roster.size !== players.length) return [];
  const contacts = touches.flatMap(({ playerId: id, touches: hits }): Contact[] => {
    const player = roster.get(id);
    if (!player?.linked || player.tracked === false || player.team === null) return [];
    const side = player.team;
    return hits.filter(h => !h.approximate).map(({ t, nextTeam }) => ({ id, nextTeam, side, t }));
  }).sort((a, b) => a.t - b.t);
  const ordered = [...events].sort((a, b) => a.t - b.t);
  const { linked } = measuredPlay(frames, ordered, roster, size, sampleMs);
  let pause = false, marker = 0, restart = -Infinity;
  const active = frames.map((f, i) => {
    while (marker < ordered.length && ordered[marker].t <= f.t) {
      const event = ordered[marker++];
      if (/^pause$/i.test(event.label)) pause = true;
      if (/kickoff|countdown|round start|play resumed/i.test(event.label)) {
        pause = false;
        restart = event.t;
      }
    }
    if (!linked[i] || pause || f.t - restart <= 1000) return false;
    const prior = frames[i - 1];
    // Exclude countdown freezes even when no kickoff marker was supplied.
    if (Math.hypot(f.ball![0], f.ball![1]) < 150 && f.ball![2]! < 130 &&
      contactDistance(prior.ball!, f.ball!) < 50) return false;
    return contactDistance(prior.ball!, f.ball!) > 20 || f.cars.some(car =>
      contactDistance(car.p, prior.cars.find(c => c.id === car.id)!.p) > 20);
  });
  const samples: MatchSample[] = [];
  for (const player of players) {
    if (!player.linked || player.tracked === false || player.team === null) continue;
    const id = player.id, side = player.team, sign = side === 0 ? 1 : -1;
    const states = frames.map(f => roleSituation(f, roster, id, side, size));
    const hits = touches.find(row => row.playerId === id)?.touches ?? [];
    const observations: Observation[] = [], speeds: number[] = [];
    let duration = 0, next = -Infinity, episode = "", seen = -Infinity, cursor = 0;
    for (let i = 1; i < frames.length; i++) {
      const now = states[i], prev = states[i - 1], t = frames[i].t;
      if (!active[i] || !now || !prev) { episode = ""; continue; }
      const dt = t - frames[i - 1].t;
      const speed = now.me.v ? Math.hypot(...now.me.v) : 1000 * contactDistance(prev.me.p, now.me.p) / dt;
      if (speed <= 2400) { speeds.push(speed); duration += dt; }
      let prior = i - 1;
      while (prior > 0 && active[prior] && t - frames[prior].t < 500) prior--;
      const before = states[prior];
      if (!before || t - frames[prior].t < 450) continue;
      const scenario = situation(before, now, sign);
      if (!scenario) continue;
      const role = reviewContext(frames[i], roster, id, side, size)?.role;
      if (!role) continue;
      const key = role + "/" + scenario;
      if (episode === key && t - seen <= 1100) { seen = t; continue; }
      if (t < next) continue;
      let choiceAt = i;
      while (active[choiceAt + 1] && frames[choiceAt].t - t < 750) choiceAt++;
      const chosen = frames[choiceAt].t, later = states[choiceAt];
      if (!later || chosen - t < 700 || chosen - t > 1200) continue;
      // The sampled position can land just after contact. A counter only
      // dates the end of the interval and never confirms a specific instant.
      const timed = scenario === "onBall" && hits.some(h => !h.approximate && Math.abs(h.t - t) <= 350);
      const counted = scenario === "onBall" && chosen - t >= 950 && hits.some(h => h.approximate && h.t === chosen);
      const choice = action(scenario, now, later, sign, timed || counted);
      if (!choice) continue;
      let end = choiceAt;
      while (linked[end + 1] && frames[end + 1].t <= t + 3000) end++;
      const finish = states[end];
      if (!finish) continue;
      while (cursor < ordered.length && ordered[cursor].t <= chosen) cursor++;
      const through = frames[end].t, following: Event[] = [];
      const after = frames[end + 1];
      for (let j = cursor; j < ordered.length && ordered[j].t <= t + 3000; j++) {
        const event = ordered[j];
        if (event.since !== undefined && (event.since < chosen || !frames[i].cars.some(c => c.id === event.playerId)))
          continue;
        if (event.t > through) {
          // A phase boundary can fall between the final two measured samples.
          if (event.t - through > sampleMs * 1.1 || after && (after.t < event.t || after.cut)) break;
          if (!phaseBoundary.test(event.label)) continue;
        }
        following.push(event);
        if (phaseBoundary.test(event.label)) break;
      }
      const tail: State[] = [];
      for (let j = end; j > choiceAt && through - frames[j].t <= 1100; j--) {
        if (states[j]) tail.push(states[j]!);
      }
      const complete = through - t >= 3000 - sampleMs * 0.4 && (!after || after.t > t + 3000);
      const local = contacts.filter(h => h.t >= t - 350 && h.t <= through && frames[i].cars.some(c => c.id === h.id));
      const outcome = result(now, finish, tail, following, roster, side, sign, complete, local, chosen);
      if (!outcome) continue;
      if (timed) outcome.confirmed = true;
      observations.push({ choice, ...outcome, role, scenario, t });
      episode = key;
      seen = t;
      next = t + 3000;
    }
    const tempo = median(speeds, duration);
    if (observations.length || tempo !== null) samples.push({ observations, playerId: id, tempo });
  }
  return samples;
}
