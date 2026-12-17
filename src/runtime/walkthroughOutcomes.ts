import type { WalkthroughCoachEvent, WalkthroughCoachFrame as Frame,
  WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { buildupDistance, type Buildup } from "./walkthroughBuildup";
import { measuredPlay } from "./walkthroughMeasuredPlay";
import type { LearnedGame } from "./walkthroughLearning";
import { combineSamples } from "./walkthroughLearning";
import type { Choice, MatchSample, Scenario } from "./walkthroughLearningSamples";
import { contactDistance } from "./walkthroughPressure";
import { goalLaneOffset, nearGround, roleSituation, type ReplayRole } from "./walkthroughRoles";

// All distances and speeds use the attacking side's perspective. Store a
// coarse snapshot of the situation, never a trajectory or another car's ID.
export type DecisionState = number[];
type Scene = NonNullable<ReturnType<typeof roleSituation>>;
type Car = Frame["cars"][number];
export function decisionState(before: Scene, now: Scene, sign: number, seconds: number): DecisionState {
  const { ball, me, opponents, team } = now;
  const gap = (c: Car) => contactDistance(c.p, ball);
  const nearest = (cars: Car[]) => cars.reduce((a, b) => gap(a) < gap(b) ? a : b);
  const opponent = nearest(opponents);
  const old = before.opponents.find(c => c.id === opponent.id)!;
  const cover = team.some(c => nearGround(c.p) && sign * (ball[1] - c.p[1]) >= 550 &&
    goalLaneOffset(c.p, ball, sign) <= 1100);
  const priorGap = contactDistance(before.me.p, before.ball);
  const values = [
    sign * ball[1] / 2000, Math.abs(ball[0]) / 2000, gap(me) / 1400,
    Math.min(3, gap(opponent) / 1100), team.length ? Math.min(3, gap(nearest(team)) / 1400) : 0,
    cover ? 1 : 0, (priorGap - gap(me)) / seconds / 1600,
    (contactDistance(old.p, before.ball) - gap(opponent)) / seconds / 1500,
    sign * (ball[1] - before.ball[1]) / seconds / 1700,
    Math.min(2, goalLaneOffset(me.p, ball, sign) / 1500),
    me.boost == null ? 0.5 : Math.min(1, me.boost / 45),
  ];
  return values.map(n => Math.round(10 * Math.max(-3, Math.min(n, 3))) / 10);
}

// learnMatch has already checked these points for continuity. Use the same
// pre-decision window as the original scenario classifier.
export function attachDecisionStates(players: Player[], frames: Frame[], size: number | null, samples: MatchSample[],
  events: WalkthroughCoachEvent[] = [], sampleMs = 1000) {
  const roster = new Map(players.map(p => [p.id, p]));
  const play = size && measuredPlay(frames, events, roster, size, sampleMs);
  const index = new Map(frames.map((f, i) => [f.t, i]));
  for (const { playerId, observations } of samples) {
    const side = roster.get(playerId)?.team;
    if (side == null) continue;
    for (const o of observations) {
      delete o.buildup;
      const i = index.get(o.t);
      if (!i) continue;
      let j = i - 1;
      while (j && o.t - frames[j].t < 500) j--;
      const prior = roleSituation(frames[j], roster, playerId, side, size);
      const here = roleSituation(frames[i], roster, playerId, side, size);
      if (prior && here) {
        o.state = decisionState(prior, here, side ? -1 : 1, (o.t - frames[j].t) / 1000);
        const buildup = play && play.buildup(i, playerId, side);
        if (buildup) o.buildup = buildup.vector;
      }
    }
  }
}

// Series and personal reports can describe the same match. Keep one motion
// summary and one set of outcomes per participant inside a single split.
export function trainingGames(games: LearnedGame[], size: number) {
  const sorted = games.filter(g => g.size === size && g.samples.length).sort((a, b) => b.at - a.at);
  const unique = new Set<LearnedGame>();
  const latest = new Map<string, LearnedGame>();
  for (const g of sorted) {
    const overlapping = new Set<LearnedGame>();
    for (const { playerId } of g.samples) {
      const last = latest.get(playerId);
      if (last && Math.min(last.at + last.duration, g.at + g.duration) - last.at >
        Math.min(last.duration, g.duration) / 2) overlapping.add(last);
    }
    // A later series recording can connect two otherwise separate uploads.
    const merged = new Map<string, MatchSample>();
    let motion: MatchSample["motion"];
    let end = g.at + g.duration;
    for (const source of [...overlapping, g]) {
      unique.delete(source);
      end = Math.max(end, source.at + source.duration);
      for (const s of source.samples) {
        const best = merged.get(s.playerId);
        if (s.motion?.size === size && (!motion || s.motion.rows.length > motion.rows.length)) motion = s.motion;
        merged.set(s.playerId, best ? combineSamples(best, s) : s);
      }
    }
    const samples = [...merged.values()].map(s => ({ ...s }));
    for (const s of samples) delete s.motion;
    if (motion) samples[0].motion = motion;
    const match = { ...g, duration: end - g.at, samples };
    unique.add(match);
    for (const s of samples) latest.set(s.playerId, match);
  }
  return [...unique];
}

export type Position = { role: ReplayRole; scenario: Scenario; state: DecisionState; buildup?: Buildup };
type Example = Position & { choice: Choice; game: number; label: number };
type Prediction = { games: number; probabilities: number[] };
const group = (x: Position, choice: Choice) => [x.role, x.scenario, choice].join("/");
const valid = (s?: DecisionState): s is DecisionState =>
  Array.isArray(s) && s.length === 11 && s.every(v => Number.isFinite(v) && Math.abs(v) <= 3);

function examples(games: LearnedGame[], long: boolean) {
  const rows: Example[] = [];
  for (const [game, g] of games.entries()) {
    for (const s of g.samples) for (const o of s.observations) {
      const result = long ? o.followUp?.outcome : o.outcome;
      if (!result || !valid(o.state)) continue;
      const label = result === "positive" ? 0 : result === "negative" ? 1 : 2;
      rows.push({
        buildup: o.buildup, choice: o.choice, game, label, role: o.role, scenario: o.scenario, state: o.state,
      });
    }
  }
  return rows;
}

function index(rows: Example[]) {
  const groups = new Map<string, Example[]>();
  for (const row of rows) {
    const key = group(row, row.choice);
    const bucket = groups.get(key) ?? [];
    bucket.push(row);
    groups.set(key, bucket);
  }
  return groups;
}

// A local classifier for three distinct outcomes. Compare the same role,
// read and action. One game gets at most one vote. Shrink toward the
// matching action's base rates, especially near the edge of support.
const minimumGames = 10;
function estimate(rows: Example[], { state, buildup }: Position) {
  if (rows.length < minimumGames || !valid(state)) return;
  const prior = [1, 1, 1];
  const best = new Map<number, { d: number; label: number }>();
  for (const row of rows) {
    prior[row.label]++;
    let d = buildupDistance(buildup, row.buildup);
    for (let i = 0; i < state.length; i++) d += (state[i] - row.state[i]) ** 2;
    if (d > 8 || Math.abs(state[0] - row.state[0]) > 1.4 || Math.abs(state[3] - row.state[3]) > 1.5) continue;
    if (d < (best.get(row.game)?.d ?? Infinity)) best.set(row.game, { d, label: row.label });
  }
  if (best.size < minimumGames) return;
  const base = prior.map(n => n / (rows.length + 3));
  const nearby = [...best.values()].sort((a, b) => a.d - b.d).slice(0, 40);
  const counts = base.map(x => 5 * x);
  let total = 5;
  for (const { d, label } of nearby) {
    const weight = 1 / (1 + 0.25 * d);
    counts[label] += weight;
    total += weight;
  }
  const probabilities = counts.map(n => n / total);
  return { base, games: nearby.length, probabilities };
}

// Reserve the newest quarter of *matches* for scoring. Purge all overlaps
// at the boundary. A lower multiclass Brier score means less probability
// was assigned to outcomes that did not occur. No validation on the match
// being reviewed, and no policy claims from a raw success rate.
export function fitOutcomes(games: LearnedGame[], long: boolean) {
  const usable = games.filter(g => g.samples.some(s => s.observations.some(o => valid(o.state) &&
    (!long || o.followUp))));
  const split = Math.min(64, Math.floor(usable.length / 4));
  const cutoff = usable[split - 1]?.at;
  const training = usable.slice(split).filter(g => g.at + g.duration < cutoff);
  const model = index(examples(training, long));
  const metrics = { base: 0, brier: 0, examples: 0, games: 0 };
  const checked = new Set<number>();
  const groups = new Map<string, { loss: number; count: number; games: Set<number> }>();
  for (const row of examples(usable.slice(0, split), long)) {
    const k = group(row, row.choice);
    const predicted = estimate(model.get(k) ?? [], row);
    if (!predicted) continue;
    const score = (p: number[]) => p.reduce((sum, n, i) => sum + (n - Number(i === row.label)) ** 2, 0);
    const loss = score(predicted.probabilities), base = score(predicted.base);
    const bucket = groups.get(k) ?? { count: 0, games: new Set<number>(), loss: 0 };
    bucket.games.add(row.game);
    bucket.count++;
    bucket.loss += loss - base;
    groups.set(k, bucket);
    metrics.brier += loss;
    metrics.base += base;
    metrics.examples++;
    checked.add(row.game);
  }
  metrics.games = checked.size;
  if (metrics.examples) {
    metrics.brier /= metrics.examples;
    metrics.base /= metrics.examples;
  }
  const overall = Math.min(1, metrics.games / 8, metrics.examples / 30);
  const enough = overall === 1;
  const passed = enough && metrics.brier < metrics.base * 0.98;
  const final = passed ? index(examples(usable, long)) : undefined;
  const testCoverage = (key: string) => {
    const tested = groups.get(key);
    return tested ? Math.min(1, tested.count / 8, tested.games.size / 5) : 0;
  };
  const ready = (key: string) => passed && testCoverage(key) === 1 && groups.get(key)!.loss < 0;
  function predict(position: Position, choice: Choice): Prediction | undefined {
    const key = group(position, choice);
    if (!final || !ready(key)) return;
    const result = estimate(final.get(key) ?? [], position);
    if (result) return { games: result.games, probabilities: result.probabilities };
  }
  // Report all observed actions, including those too sparse to score.
  // Holdout counts include unmatched examples. Only matched tests count
  // toward validation, and future predictions still need a nearby position.
  function readiness() {
    const available = final ?? index(examples(usable, long));
    const held = index(examples(usable.slice(0, split), long));
    const distinct = (rows: Example[]) => new Set(rows.map(row => row.game)).size;
    const rows = Array.from(available, ([key, all]) => {
      const { role, scenario, choice } = all[0];
      const train = model.get(key) ?? [], test = held.get(key) ?? [], scored = groups.get(key);
      return {
        choice, enough: testCoverage(key) === 1, games: distinct(all), held: test.length, heldGames: distinct(test),
        loss: scored ? scored.loss / scored.count : null, observed: all.length, ready: ready(key), role, scenario,
        test: Math.min(overall, testCoverage(key)), testGames: scored?.games.size ?? 0, tests: scored?.count ?? 0,
        train: Math.min(1, distinct(train) / minimumGames),
        training: train.length, trainingGames: distinct(train),
      };
    });
    return { enough, games: usable.length, heldGames: split, passed, rows, trainingGames: training.length };
  }
  return { metrics, passed, predict, readiness };
}
