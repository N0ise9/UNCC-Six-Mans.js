import { object, type PlayerContext } from "../services/companionProtocol";
import { ballMotion, type CoachEvent, type CoachFrame, isSide, type Side } from "./analyticsCoachIndex";
import { standardArenas } from "./analyticsField";
import { analyzeWalkthrough, type WalkthroughCoachFrame } from "./walkthroughCoaching";
import { WalkthroughTouches } from "./walkthroughTouches";
import { analyzeRoleDecisions, reviewLastBack } from "./walkthroughRoleAnalysis";
import { reviewRotations, validRoleSize } from "./walkthroughRoles";
import { fieldPoint, fullRoster } from "./walkthroughMeasuredPlay";
import { learnMatch, type MatchSample } from "./walkthroughLearningSamples";
import { WalkthroughCounterLearning } from "./walkthroughCounterLearning";
import type { StoredContextCar } from "./walkthroughIdentity";
import { WalkthroughFormat } from "./walkthroughFormat";
import { learnMotion } from "./walkthroughForecast";
import { reviewSequences } from "./walkthroughSequences";
import { attachDecisionStates } from "./walkthroughOutcomes";

type Point = [number, number, number | null];
type Car = WalkthroughCoachFrame["cars"][number];
type Player = { id: string; name: string; team: Side | null; linked: boolean; tracked: boolean };
type Motion = Pick<WalkthroughCoachFrame, "ballVelocity" | "ballSpin" | "ballLeadIn">;
type Frame = Motion & { t: number; ball: Point | null; cars: Car[]; cut?: true };
type Marker = { t: number; label: string; playerId?: string };
type Pad = { x: number; y: number; large: boolean };
type Context = Omit<PlayerContext, "gameKey" | "source">;
type Bucket = Motion & {
  personalAt?: number;
  readings?: (Motion & { t: number; ball: Point; scope: string })[];
  cars: Map<string, Car>;
  ball: Point | null;
  cut: boolean;
  context?: { guests: Car[]; scope: string; activeOwner?: string; activeSize: number };
  live?: { id: string; scope: string; side: Side; size: number; measured: boolean };
  seriesScope?: string;
};

// Standard Soccar reference sites in world units. https://wiki.rlbot.org/v5/botmaking/useful-game-values/
const halfPitch = [
  [0, 4240],
  [1792, 4184],
  [3072, 4096],
  [940, 3308],
  [0, 2816],
  [3584, 2484],
  [1788, 2302],
  [2048, 1036],
  [0, 1024],
  [3584, 0],
  [1024, 0],
];
const standardPads: Pad[] = halfPitch.flatMap(([x, y]) =>
  (x ? [-x, x] : [0]).flatMap((px) =>
    (y ? [-y, y] : [0]).map((py) => ({
      large: (x === 3072 && y === 4096) || (x === 3584 && y === 0), x: px, y: py,
    }))
  )
);
const labels: Record<string, string> = {
  Assist: "Assist",
  CountdownBegin: "Countdown",
  Demolish: "Demolition",
  EpicSave: "Epic save",
  FirstTouch: "First touch",
  Goal: "Goal",
  GoalScored: "Goal",
  MatchPaused: "Pause",
  MatchUnpaused: "Play resumed",
  RoundStarted: "Kickoff",
  Save: "Save",
  Shot: "Shot",
  goal: "Goal",
  kickoff: "Kickoff",
  shot: "Shot",
};
const teamName = (team: Side) => (team === 0 ? "Blue" : "Orange");
function position(value: unknown): Point | null {
  if (
    !object(value) ||
    typeof value.X !== "number" ||
    typeof value.Y !== "number" ||
    !Number.isFinite(value.X) ||
    !Number.isFinite(value.Y)
  )
    return null;
  return [
    Math.round(value.X),
    Math.round(value.Y),
    typeof value.Z === "number" && Number.isFinite(value.Z) ? Math.round(value.Z) : null,
  ];
}
function carAt(id: string, p: Point, boost: unknown, physics?: Record<string, unknown>): Car {
  const car: Car = { id, p };
  if (typeof boost === "number" && boost >= 0 && boost <= 100) car.boost = Math.round(boost);
  const v = position(physics?.Velocity);
  if (v && v[2] !== null && Math.hypot(v[0], v[1], v[2]) <= 2600) car.v = [v[0], v[1], v[2]];
  const rotation = physics?.Rotation;
  if (object(rotation)) {
    const { X: x, Y: y, Z: z, W: w } = rotation;
    // Horizontal projection of the car's forward axis. A flipped or
    // near-vertical car can move in a different direction from its nose.
    if (typeof x === "number" && typeof y === "number" && typeof z === "number" && typeof w === "number" &&
      Math.abs(Math.hypot(x, y, z, w) - 1) < 0.01) {
      car.q = [x, y, z, w];
      const dx = 1 - 2 * (y * y + z * z), dy = 2 * (x * y + w * z);
      if (Math.hypot(dx, dy) >= 0.7) car.facing = [dx, dy];
    }
  }
  return car;
}

export class WalkthroughTimeline {
  readonly format = new WalkthroughFormat();
  private readonly buckets = new Map<number, Bucket>();
  private nonstandardArena = false;
  readonly players = new Map<string, Player>();
  private readonly markers = new Map<string, Marker>();
  private readonly replayGoals: { t: number; team: Side }[] = [];
  private readonly primaryActions = new Map<string, Set<number>>();
  private readonly matchedActions = new Set<string>();
  private readonly observedPads = new Map<string, Pad>();
  private readonly segment = new Map<string, number>();
  private readonly touches = new WalkthroughTouches();
  private readonly counterLearning = new WalkthroughCounterLearning();
  private readonly shotIntervals: { since: number; t: number; label: string; playerId: string }[] = [];
  private readonly previousCounters = new Map<string, {
    at: number; goals?: number; demos?: number; touches?: number; shots?: number;
    saves?: number; score?: number; team: Side | null;
  }>();
  arena: string | null = null;
  constructor(
    readonly durationMs: number,
    readonly sampleMs: number,
    readonly teamSize: number | null = null
  ) {}
  player(id: string, name: string, team: Side | null, linked: boolean, tracked = true) {
    const prev = this.players.get(id);
    if (!prev) this.players.set(id, { id, linked, name, team, tracked });
    else if (prev.team === null && team !== null) prev.team = team;
    return id;
  }
  private bucket(t: number) {
    const tick = Math.min(this.durationMs, Math.max(0, Math.round(t / this.sampleMs) * this.sampleMs));
    let frame = this.buckets.get(tick);
    if (!frame) this.buckets.set(tick, (frame = { ball: null, cars: new Map(), cut: false }));
    return frame;
  }
  event(t: number, label: string, playerId?: string) {
    if (t < 0 || t > this.durationMs + 1000) return;
    t = Math.min(this.durationMs, Math.round(t));
    const key = [t, label, playerId ?? ""].join("/");
    this.markers.set(key, playerId ? { label, playerId, t } : { label, t });
  }
  private action(t: number, label: string, id: string | undefined, subject: string | undefined,
    stream: string, secondary: boolean) {
    if (subject) {
      const key = label + "/" + subject;
      let times = this.primaryActions.get(key);
      if (!times) this.primaryActions.set(key, (times = new Set()));
      if (secondary) {
        const prefix = stream + "/" + key + "/";
        const matches = [...times].filter(at => Math.abs(t - at) <= 2200 && !this.matchedActions.has(prefix + at));
        if (matches.length === 1) {
          this.matchedActions.add(prefix + matches[0]);
          return;
        }
      } else times.add(t);
    }
    this.event(t, label, id);
  }
  personal(t: number, f: CoachFrame, id: string, name: string, scope: string, secondary = false) {
    if (t < -1000 || t > this.durationMs + 1000) return;
    this.format.observe(f.blue, f.orange);
    this.format.observe(f.format, f.format, f.source === "live");
    if (f.arena && (!this.arena || this.arena === "Unknown")) this.arena = f.arena;
    if (f.arena && f.arena !== "Unknown" && !standardArenas.has(f.arena.toLowerCase())) this.nonstandardArena = true;
    this.player(id, name, f.side ?? null, true);
    this.touches.frame(t, f, id, scope);
    const segmentChange = f.segment !== undefined && this.segment.has(scope) && this.segment.get(scope) !== f.segment;
    this.counterLearning.frame(scope, t, id, f, segmentChange);
    if (secondary && !f.ball && !f.car) return;
    const frame = this.bucket(t);
    // The live arena allowlist can omit a standard map. collectCoach marks
    // that as a barrier, but also suppresses the car on replays, demos and
    // final scoreboards. Only defer the barrier for an active Soccar car.
    if (!secondary && f.source === "live" && !f.arena && f.car && isSide(f.side) &&
        f.format !== undefined && validRoleSize(f.format)) {
      const measured = !!f.ball && fieldPoint([...f.car, f.carZ ?? null]) && fieldPoint([...f.ball, f.ballZ ?? null]);
      frame.live = { id, measured, scope, side: f.side, size: f.format };
    } else if (f.barrier && !secondary) frame.cut = true;
    if (segmentChange) frame.cut = true;
    if (f.segment !== undefined) this.segment.set(scope, f.segment);
    if (f.car && !(secondary && frame.cars.has(id))) frame.cars.set(id, carAt(id, [...f.car, f.carZ ?? null], f.boost));
    const tick = Math.round(t / this.sampleMs) * this.sampleMs;
    if (f.ball && !(secondary && frame.ball)) {
      const point: Point = [...f.ball, f.ballZ ?? null];
      if (!(frame.context && frame.ball) && (frame.personalAt == null ||
          (frame.personalAt > tick ? t < frame.personalAt : t <= tick && t >= frame.personalAt))) {
        frame.personalAt = t;
        frame.ball = point;
        frame.ballVelocity = t <= tick ? f.ballVelocity : undefined;
        frame.ballSpin = t <= tick ? f.ballSpin : undefined;
      }
      // The whole-field context is often sampled at 1 Hz. Retain earlier
      // ball measurements in this bucket even if the last sample is later
      // than the context tick. These observations never leave the bot.
      if (!secondary && f.source === "replay" && this.sampleMs === 1000 && f.ballZ != null &&
        t <= tick) {
        (frame.readings ??= []).push({ ball: point, ballSpin: f.ballSpin, ballVelocity: f.ballVelocity,
          scope, t });
      }
    }
  }
  coachEvent(t: number, e: CoachEvent, id: string, scope = id, hideMarker = false, secondary = false) {
    if (t >= 0 && t <= this.durationMs) this.touches.event(Math.round(t), e, id, scope);
    if (hideMarker) return;
    const kind = e.event ?? e.stat ?? e.kind;
    if (kind === "pickup" && e.xy && e.pad)
      this.observedPads.set(e.xy.join("/"), { large: e.pad === "big", x: e.xy[0], y: e.xy[1] });
    let label = labels[kind];
    if (!label) return;
    if (e.event === "goal" && isSide(e.side) && t >= 0 && t <= this.durationMs)
      this.replayGoals.push({ t: Math.round(t), team: e.side });
    if (label === "Goal" && isSide(e.side ?? e.team)) label = teamName((e.side ?? e.team) as Side) + " goal";
    const personal = e.kind === "StatfeedEvent" || e.event === "shot";
    if (personal && (label === "Shot" || label === "Demolition")) {
      this.action(t, label, id, id, scope + "/official", secondary);
      return;
    }
    this.event(t, label, personal ? id : undefined);
  }
  counters(t: number, key: string, car: Record<string, unknown>, team: Side | null,
    id?: string, scope = key, secondary = false, actor = id ?? key) {
    const prior = this.previousCounters.get(key);
    if (prior && t <= prior.at) return;
    const goals = typeof car.Goals === "number" ? car.Goals : undefined;
    const demos = typeof car.Demos === "number" ? car.Demos : undefined;
    const touches = typeof car.Touches === "number" ? car.Touches : undefined;
    const shots = typeof car.Shots === "number" ? car.Shots : undefined;
    const saves = typeof car.Saves === "number" ? car.Saves : undefined;
    const score = typeof car.Score === "number" ? car.Score : undefined;
    // Anonymous opponents have no personal stat feed. A single shot increment
    // on a stable track can still count for that team inside a bounded window.
    if (!secondary && prior && prior.team === team && team !== null && t - prior.at <= 1100 &&
        shots !== undefined && prior.shots === shots - 1) {
      this.shotIntervals.push({ label: "Shot", playerId: actor, since: prior.at, t });
    }
    // A single touch alongside a single credited action in adjacent samples supports a rating.
    // Multiple touches in an interval contribute to coverage only.
    if (id && t >= 0 && t <= this.durationMs && prior && prior.team === team && t - prior.at <= 1100 &&
      touches !== undefined && prior.touches !== undefined &&
      Number.isSafeInteger(touches - prior.touches) && touches > prior.touches) {
      const credit = saves !== undefined && prior.saves === saves - 1 ? "save" :
        shots !== undefined && prior.shots === shots - 1 ? "shot" : undefined;
      this.touches.counter(Math.round(t), id, key, touches - prior.touches, prior.at, credit);
    }
    // A scoreboard-only replay header has no event timing. Changes between adjoining measured
    // frames can locate an observed goal or demo to this sample interval.
    if (prior && t - prior.at <= 2200) {
      if (prior.goals !== undefined && goals === prior.goals + 1)
        this.event(t, team === null ? "Goal" : teamName(team) + " goal", id);
      if (prior.demos !== undefined && demos !== undefined && demos > prior.demos) {
        const count = demos - prior.demos;
        // Anonymous slots differ between recordings. Corroborate the side,
        // score on both sides of the increment, count change, and nearby time.
        const subject = id ?? (team !== null && prior.score !== undefined && score !== undefined
          ? [team, prior.score, score].join("/") : undefined);
        const label = count === 1 ? "Demolition" : count + " demolitions";
        this.action(t, label, id, subject, scope + "/counters", secondary);
      }
    }
    this.previousCounters.set(key, { at: t, demos, goals, saves, score, shots, team, touches });
  }
  context(t: number, f: Context, id: string, name: string, scope: string,
    names: Map<string, {id:string;name:string}>, secondary = false) {
    if (t < -1000 || t > this.durationMs + 1000) return;
    this.format.context(f);
    if (t >= 0 && t <= this.durationMs) this.counterLearning.context(scope, t, id, f, names);
    const frame = this.bucket(t),
      guests: Car[] = [];
    this.player(id, name, f.selfTeam, true);
    const own = position(f.self);
    const active = own && f.self.car?.bDemolished !== true && f.self.car?.bHasCar !== false;
    if (active && !(secondary && frame.cars.has(id)))
      frame.cars.set(id, carAt(id, own, f.self.car?.Boost, f.self.car));
    if (f.self.car) this.counters(t, scope + "/self", f.self.car, f.selfTeam, id, scope, secondary);
    const ball = position(f.ball);
    if (ball && !(secondary && frame.ball)) {
      // Position-only context can be sampled at another instant. Never
      // attach a velocity from a different ball position to that instant.
      const tick = Math.round(t / this.sampleMs) * this.sampleMs;
      const past = frame.readings?.filter(r => r.scope === scope && r.t <= tick) ?? [];
      const same = past.findLast(r => tick - r.t <= 80 && ball.every((v, axis) => v === r.ball[axis]));
      frame.ballVelocity = same?.ballVelocity;
      frame.ballSpin = same?.ballSpin;
      const lead = past.filter(r => tick - r.t >= 140 && tick - r.t <= 500)
        .map(r => ({ ball: r.ball, t: r.t }));
      frame.ballLeadIn = lead.length ? lead : undefined;
      frame.ball = ball;
    }
    let friendly = 1, opposing = 0;
    for (const [side, cars] of [
      [f.selfTeam, f.teammates],
      [1 - f.selfTeam, f.opponents],
    ] as [Side, StoredContextCar[]][]) {
      for (let i = 0; i < cars.length; i++) {
        const c = cars[i],
          p = position(c);
        const playing = p && c.car?.bDemolished !== true && c.car?.bHasCar !== false;
        if (playing) {
          if (side === f.selfTeam) friendly++;
          else opposing++;
        }
        const named = c.walkthroughPlayer && names.get(c.walkthroughPlayer);
        if (named) {
          this.player(named.id, named.name, side, true);
          if (playing && !frame.cars.has(named.id))
            frame.cars.set(named.id, carAt(named.id, p, c.car?.Boost, c.car));
          if (c.car) this.counters(t, scope + "/" + named.id, c.car, side, named.id, scope, secondary);
          continue;
        }
        // Older uploads have no stable slots. Their markers are instantaneous observations.
        const id = scope + "-" + side + (c.slot === undefined ? "u" + i : "s" + c.slot);
        if (c.slot !== undefined && c.car) this.counters(t, id, c.car, side, undefined, scope, secondary);
        if (!playing) continue;
        this.player(id, teamName(side) + " car " + ((c.slot ?? i) + 1), side, false, c.slot !== undefined);
        guests.push(carAt(id, p, c.car?.Boost, c.car));
      }
    }
    // Keep one simultaneous anonymous roster per tick. Other matched recorders contribute only
    // their own verified tracks, even if anonymous slots disagree between cameras.
    if (!frame.context || (!secondary || !frame.context.guests.length) && guests.length > frame.context.guests.length) {
      const activeOwner = !secondary && active && this.players.get(id)?.team === f.selfTeam &&
        fieldPoint(own) && fieldPoint(ball) ? id : undefined;
      frame.context = { activeOwner, activeSize: friendly === opposing ? friendly : 0, guests, scope };
    }
  }
  series(
    t: number,
    id: string,
    name: string,
    linked: boolean,
    data: Record<string, unknown>,
    game: Record<string, unknown>,
    scope = "series"
  ) {
    const team = isSide(data.TeamNum) ? data.TeamNum : null;
    this.player(id, name, team, linked);
    if (typeof game.Arena === "string") this.arena = game.Arena;
    if (game.bReplay === true || game.bHasWinner === true) return;
    const frame = this.bucket(t);
    frame.seriesScope = scope;
    const p = position(data.Location) ?? position(data.Position);
    if (p && data.bDemolished !== true && data.bHasCar !== false) frame.cars.set(id, carAt(id, p, data.Boost, data));
    const ball = position(game.BallLocation);
    if (ball) {
      frame.ball = ball;
      Object.assign(frame, ballMotion(game));
    }
    this.counters(t, scope + "/" + id, data, team, linked ? id : undefined, scope, false, id);
    for (const [key, side] of [
      ["blueScore", 0],
      ["orangeScore", 1],
    ] as const)
      if (typeof game[key] === "number") this.counters(t, key, { Goals: game[key] }, side);
  }
  finish(historyOnly = false, observe?: (samples: MatchSample[]) => void,
    inspect?: (frames: WalkthroughCoachFrame[], evidence: Marker[]) => void) {
    const frames: Frame[] = [];
    const used = new Set<string>();
    const teamSize = this.teamSize ?? this.format.size;
    let measuredSoccar = false;
    let last = -Infinity;
    let lastScope: string | undefined;
    for (const [t, b] of [...this.buckets].sort(([a], [b]) => a - b)) {
      const scope = b.seriesScope ?? b.context?.scope;
      if (scope && lastScope && scope !== lastScope) b.cut = true;
      lastScope = scope;
      const cars = [...b.cars.values()];
      for (const guest of b.context?.guests ?? []) {
        // Co-located linked self measurements from the same identified replay already have
        // a marker. Compare individual observations only, without assigning the anonymous slot.
        const side = this.players.get(guest.id)!.team;
        if (
          cars.some(
            (c) =>
              this.players.get(c.id)?.linked &&
              this.players.get(c.id)?.team === side &&
              c.p[0] === guest.p[0] &&
              c.p[1] === guest.p[1] &&
              c.p[2] === guest.p[2]
          )
        )
          continue;
        cars.push(guest);
      }
      for (const car of cars) used.add(car.id);
      // Personal live samples usually store the ball only in playerContext.
      // Never borrow it from a different recording, a nearby tick or a
      // scoreboard-only roster to lift a missing-arena barrier.
      const live = b.live;
      if (live) {
        const measured = b.context ? b.context.scope === live.scope && b.context.activeOwner === live.id &&
          b.context.activeSize === live.size && fullRoster({ ball: b.ball, cars, t }, this.players, live.size)
          : live.measured;
        if (live.size !== teamSize || this.players.get(live.id)?.team !== live.side || !measured)
          b.cut = true;
        else if (!b.cut) measuredSoccar = true;
      }
      frames.push({
        ball: b.ball,
        ...(b.ballVelocity && { ballVelocity: b.ballVelocity }),
        ...(b.ballSpin && { ballSpin: b.ballSpin }),
        ...(b.ballLeadIn && { ballLeadIn: b.ballLeadIn }),
        cars,
        t,
        ...(b.cut || (frames.length && t - last > this.sampleMs * 2) ? { cut: true as const } : {}),
      });
      last = t;
    }
    const players = [...this.players.values()].filter((p) => p.linked || used.has(p.id));
    const events: Marker[] = [];
    const previous = new Map<string, Marker>();
    const markers = [...this.markers.values()];
    for (const e of markers) {
      const team = e.playerId ? this.players.get(e.playerId)?.team : null;
      if (e.label === "Goal" && isSide(team)) e.label = teamName(team) + " goal";
      // The scorer's stat and one-second scoreboard samples can precede or
      // follow the network goal. Keep the decoded goal's timestamp and scorer.
      if (e.label === "Blue goal" || e.label === "Orange goal") {
        const side = e.label === "Blue goal" ? 0 : 1;
        const closest = this.replayGoals.filter(g => g.team === side && Math.abs(e.t - g.t) <= 2000)
          .sort((a, b) => Math.abs(e.t - a.t) - Math.abs(e.t - b.t))[0];
        if (closest) e.t = closest.t;
      }
    }
    for (const e of markers.sort((a, b) => a.t - b.t)) {
      // Replay and live team-score events can arrive alongside the scorer's personal stat.
      // One team can only score one goal at this instant. Keep its identified scorer.
      const goal = e.label === "Blue goal" || e.label === "Orange goal";
      const key = goal ? e.label : e.label + "/" + (e.playerId ?? "");
      const last = previous.get(key);
      // Consecutive, separately measured demolitions can be a second apart.
      // Exact duplicates already share one marker key.
      if (last && e.t - last.t < 1100 && !/demolition/i.test(e.label)) {
        if (goal && e.playerId && !last.playerId) last.playerId = e.playerId;
        continue;
      }
      previous.set(key, e);
      events.push(e);
    }
    const arena = this.arena;
    const missingArena = !arena || arena === "Unknown";
    const standard = !this.nonstandardArena &&
      (missingArena ? measuredSoccar : standardArenas.has(arena.toLowerCase()));
    if (standard && missingArena) {
      for (const frame of frames) if (!this.buckets.get(frame.t)?.live) frame.cut = true;
    }
    const stops = events.filter((e) =>
      /goal|kickoff|demo|countdown|pause|respawn|round start|play resumed/i.test(e.label));
    const roles = standard && !historyOnly ? reviewRotations(players, frames, events, teamSize, this.sampleMs) : [];
    const touchQuality = this.touches.finish(players, [...stops, ...frames.filter(f => f.cut)], standard);
    const suggestions = standard && !historyOnly
      ? analyzeWalkthrough(players, frames, events, standard, teamSize, touchQuality, this.sampleMs) : [];
    const evidence = [...events, ...this.shotIntervals];
    const samples = standard && (observe || !historyOnly)
      ? learnMatch(players, frames, evidence, teamSize, this.sampleMs, touchQuality) : [];
    const lastBack = standard && !historyOnly
      ? reviewLastBack(players, frames, events, teamSize, this.sampleMs, touchQuality) : [];
    const roleAnalysis = standard && !historyOnly
      ? analyzeRoleDecisions(players, frames, events, roles, teamSize, this.sampleMs, touchQuality) : [];
    const examples = [
      ...lastBack.flatMap(r => r.examples.map(({ t, evidence }) => ({ evidence, playerId: r.playerId, t }))),
      ...roleAnalysis.flatMap(r => r.groups.flatMap(g => g.examples.map(({ t, evidence }) =>
        ({ evidence, playerId: r.playerId, t })))),
    ];
    const sequences = standard ? reviewSequences(players, frames, evidence, teamSize, this.sampleMs,
      samples, suggestions, historyOnly, examples) : [];
    if (standard && !historyOnly) inspect?.(frames, evidence);
    if (observe && (standard || (missingArena && !this.nonstandardArena))) {
      if (samples.length) attachDecisionStates(players, frames, teamSize, samples, evidence, this.sampleMs);
      if (historyOnly && samples.length) {
        // A single anonymous summary covers the field, even with multiple linked players.
        const motion = learnMotion(players, frames, evidence, teamSize, this.sampleMs);
        if (motion) samples[0].motion = motion;
      }
      for (const [playerId, counters] of this.counterLearning.finish(this.players, teamSize, !missingArena, stops)) {
        const sample = samples.find(s => s.playerId === playerId);
        if (sample) sample.counters = counters;
        else samples.push({ counters, observations: [], playerId, tempo: null });
      }
      if (samples.length || standard) observe(samples);
    }
    return {
      arena: this.arena,
      events,
      // Full motion is needed only while analysing the recording. Keep the
      // original compact playback format for the relay and older clients.
      frames: frames.map(f => ({ ball: f.ball, t: f.t, ...(f.cut && { cut: f.cut }),
        cars: f.cars.map(({ id, p, boost }) =>
        boost === undefined ? { id, p } : { boost, id, p }) })),
      lastBack,
      pads: standard ? standardPads : [...this.observedPads.values()],
      players,
      roleAnalysis,
      roles,
      sampleMs: this.sampleMs,
      sequences,
      standardPitch: standard,
      suggestions,
      teamSize,
      touchQuality,
    };
  }
}
