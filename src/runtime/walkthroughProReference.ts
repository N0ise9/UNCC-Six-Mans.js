import type { WalkthroughCoachFrame as Frame, WalkthroughCoachPlayer as Player } from "./walkthroughCoaching";
import { fitMotion, type MotionSample } from "./walkthroughForecast";
import type { Choice, MatchSample, Observation, Scenario } from "./walkthroughLearningSamples";
import type { DecisionState, Position } from "./walkthroughOutcomes";
import { validRoleSize } from "./walkthroughRoles";
import { buildupDistance } from "./walkthroughBuildup";

export type TrainingSource = "pro" | "ssl" | "elite";
export type ProGame = {
  at: number;
  duration: number;
  size: number;
  source?: TrainingSource;
  observations: Observation[];
  motion?: MotionSample;
};
type ProExample = Pick<Observation, "t" | "role" | "scenario" | "choice"> & {
  playerId: string;
  common: Choice;
  count: number;
  total: number;
};

const priority: TrainingSource[] = ["ssl", "elite", "pro"];
const labels: Record<TrainingSource, string> = {
  elite: "high-level matches", pro: "the pro reference", ssl: "SSL ranked matches",
};
const choices: Record<Scenario, Choice[]> = {
  onBall: ["keepClose", "release"],
  pressure: ["closeDown", "hold"],
  support: ["push", "cover"],
  teammatePush: ["push", "cover"],
};
const cues: Record<Choice, [string, string]> = {
  closeDown: ["closed the gap to the attacker", "Watch for a heavy touch before committing."],
  cover: ["stayed behind the ball", "Check where a blocked touch could go."],
  hold: ["stayed between the ball and goal", "Practice matching the attacker’s pace while covering the middle."],
  keepClose: ["kept the ball close", "Check how soon a defender could reach the next touch."],
  push: ["moved upfield", "Check who can get back if the challenge is lost."],
  release: ["played the ball ahead", "Look for a lane the defender cannot cut off."],
};

function valid(s?: DecisionState): s is DecisionState {
  return Array.isArray(s) && s.length === 11 && s.every(n => Number.isFinite(n) && Math.abs(n) <= 3) &&
    (s[5] === 0 || s[5] === 1);
}

function comparable({ role, scenario, state }: Position, size: number) {
  if (!valid(state) || !Object.hasOwn(choices, scenario)) return false;
  if (size === 1) return role === "solo" && scenario !== "support" && scenario !== "teammatePush";
  return role === "first" || role === "last" || (role === "support" && size >= 3);
}

type Example = Pick<Observation, "choice" | "outcome" | "t" | "buildup"> & {
  state: DecisionState;
  later?: Observation["outcome"];
};
const key = (p: Position) => [p.role, p.scenario, p.state[5]].join("/");

// Keep each game's examples together. Discard the source rows and unused
// fields after indexing, including any group too small for a comparison.
function train(games: ProGame[], size: number) {
  const groups = new Map<string, Example[][]>();
  const motion: MotionSample[] = [];
  for (const game of games.sort((a, b) => b.at - a.at)) {
    if (game.motion?.size === size) motion.push(game.motion);
    const rows = new Map<string, Example[]>();
    for (const o of game.observations) {
      if (!o || !valid(o.state) || !Number.isFinite(o.t) || o.t < 0 || o.t >= game.duration ||
          !Object.hasOwn(choices, o.scenario) || !choices[o.scenario].includes(o.choice) ||
          !["positive", "negative", "neutral"].includes(o.outcome)) continue;
      const { choice, outcome, role, scenario, state, t } = o;
      const k = key({ role, scenario, state });
      const examples = rows.get(k) ?? [];
      examples.push({ buildup: o.buildup, choice, later: o.followUp?.outcome, outcome, state, t });
      rows.set(k, examples);
    }
    for (const [k, examples] of rows) {
      const group = groups.get(k) ?? [];
      group.push(examples);
      groups.set(k, group);
    }
  }
  for (const [k, group] of groups) if (group.length < 12) groups.delete(k);
  const fitted = motion.length ? fitMotion(motion) : undefined;
  return { groups, metrics: fitted?.metrics, predict: fitted?.predict };
}

// The same role can be played with or without cover. Match that exactly,
// then check field position, opponent distance and movement using the
// normalized, pre-decision measurements from decisionState.
const reversed = (a: number, b: number) => a >= 0.3 && b <= -0.3 || a <= -0.3 && b >= 0.3;
function closest(examples: Example[], { state, buildup }: Position) {
  let best: Example | undefined, distance = 4;
  for (const o of examples) {
    const s = o.state;
    if (Math.abs(s[0] - state[0]) > 1 || Math.abs(s[3] - state[3]) > 1 || Math.abs(s[8] - state[8]) > 1) continue;
    // Similar spacing can conceal opposite actions. A closing defender and
    // one retreating at speed offer very different second-touch windows.
    if (reversed(s[6], state[6]) || reversed(s[7], state[7]) || reversed(s[8], state[8])) continue;
    let d = buildupDistance(buildup, o.buildup);
    for (let i = 0; i < s.length; i++) d += (s[i] - state[i]) ** 2;
    if (d < distance || d === distance && best && o.t < best.t) {
      best = o;
      distance = d;
    }
  }
  return best;
}

// The choice must recur and have consistent short-term team outcomes in
// both older games and the newest third. Neutral plays count in the totals.
function consistent(votes: Example[], choice: Choice) {
  const selected = votes.filter(o => o.choice === choice);
  return selected.length * 3 >= votes.length * 2 &&
    selected.filter(o => o.outcome === "positive").length * 2 >= selected.length &&
    selected.filter(o => o.outcome === "negative").length * 4 <= selected.length;
}

function tendency(examples: Example[][], position: Position) {
  const { role, scenario, state } = position;
  const votes: Example[] = [];
  for (const game of examples) {
    const vote = closest(game, position);
    if (vote) votes.push(vote);
    if (votes.length === 48) break;
  }
  if (votes.length < 12) return;
  const split = Math.ceil(votes.length / 3);
  const choice = choices[scenario].find(c =>
    consistent(votes.slice(split), c) && consistent(votes.slice(0, split), c));
  if (!choice) return;
  // Never suggest joining the same challenge or abandoning the last line.
  if (choice === "push" && (scenario === "teammatePush" || !state[5] || role === "last")) return;
  if (choice === "closeDown" && (!state[5] || role === "last" || role === "solo")) return;
  const selected = votes.filter(o => o.choice === choice);
  const later = selected.filter(o => o.later);
  if (later.length >= 5 && later.filter(o => o.later === "negative").length >
      later.filter(o => o.later === "positive").length) return;
  return { choice, count: selected.length, total: votes.length };
}

// Prefer independent agreement, then the clearer split. Show each distinct
// decision once and alternate matches and contrasts so neither crowds out the
// other. No outcome from the reviewed game enters this ranking.
function highlights(points: ProExample[]) {
  points.sort((a, b) => b.count - a.count || a.total - b.total || a.t - b.t);
  const seen = new Set<string>(), same: ProExample[] = [], different: ProExample[] = [];
  for (const point of points) {
    const k = [point.role, point.scenario, point.choice, point.common].join("/");
    if (seen.has(k)) continue;
    seen.add(k);
    (point.choice === point.common ? same : different).push(point);
  }
  const result: ProExample[] = [];
  for (let i = 0; i < 6 && result.length < 6; i++) {
    if (same[i]) result.push(same[i]);
    if (different[i] && result.length < 6) result.push(different[i]);
  }
  return result;
}

export function proReference(games: ProGame[], size: number, startedAt: number) {
  const bySource: Record<TrainingSource, ProGame[]> = { elite: [], pro: [], ssl: [] };
  if (validRoleSize(size) && Number.isFinite(startedAt)) {
    for (const g of games) {
      const source = g.source === undefined ? "pro" : g.source;
      if (Object.hasOwn(bySource, source) && g.size === size && Number.isFinite(g.at) &&
          Number.isFinite(g.duration) && g.duration > 0 && g.at + g.duration < startedAt &&
          Array.isArray(g.observations)) bySource[source].push(g);
    }
  }
  const models = priority.filter(source => bySource[source].length)
    .map(source => ({ source, ...train(bySource[source], size) }));

  function compare(position: Position, allowed?: (choice: Choice) => boolean, groupLabel?: string): string | undefined {
    if (!comparable(position, size)) return;
    const { scenario } = position;
    const group = key(position);
    const teamRead = scenario === "support" || scenario === "teammatePush";
    let pick: { source: TrainingSource; choice: Choice; count: number; total: number } | undefined;
    for (const model of models) {
      // A pro example of keeping cover is useful for team rotations.
      // Coordinated pushes never displace a supported ranked comparison.
      if (pick && (!teamRead || model.source !== "pro")) continue;
      const examples = model.groups.get(group);
      const result = examples && tendency(examples, position);
      if (result && (!pick || result.choice === "cover")) pick = { ...result, source: model.source };
    }
    if (!pick || allowed && !allowed(pick.choice)) return;
    const [move, cue] = cues[pick.choice];
    return `In ${groupLabel ?? labels[pick.source]}, players ${move} in ${pick.count} of ${pick.total} ` +
      `similar ${size}v${size} plays. ${cue}`;
  }

  function proExamples(players: Player[], samples: MatchSample[]): ProExample[] {
    // Other coaching can use ranked groups. A pro comparison must stand on
    // its own and can never fill missing support with ranked examples.
    const groups = models.find(m => m.source === "pro")?.groups;
    if (!groups?.size) return [];
    const linked = new Set(players.filter(p => p.linked && p.tracked !== false && p.team != null).map(p => p.id));
    const points: ProExample[] = [];
    for (const { playerId, observations } of samples) {
      if (!linked.delete(playerId)) continue;
      const candidates: ProExample[] = [];
      for (const { t, role, scenario, choice, state, buildup } of observations) {
        if (!state || !Number.isFinite(t) || t < 0) continue;
        const position = { buildup, role, scenario, state };
        if (!comparable(position, size) || !choices[scenario].includes(choice)) continue;
        const games = groups.get(key(position));
        // Only pre-decision measurements enter matching. The observed first
        // beat is reported next to the historical action after voting.
        const vote = games && tendency(games, position);
        if (vote) candidates.push({
          choice, common: vote.choice, count: vote.count, playerId, role, scenario, t, total: vote.total,
        });
      }
      points.push(...highlights(candidates));
    }
    return points.sort((a, b) => a.t - b.t);
  }

  function forecast(before: Frame, now: Frame, roster: ReadonlyMap<string, Player>, id: string,
    groupLabel?: string): string | undefined {
    for (const model of models) {
      const move = model.predict?.(before, now, roster, id);
      if (move) return `In ${groupLabel ?? labels[model.source]}, a common move from a similar approach was to ` +
        `${move.action} over the next second.`;
    }
  }
  // Report only decisions retained after the per-format and minimum-game
  // checks. Movement fitting and held-out testing are disjoint within a source.
  const usage = { decisions: 0, fitted: 0, heldOut: 0, sampled: 0 };
  for (const model of models) {
    usage.sampled += bySource[model.source].length;
    usage.fitted += model.metrics?.trainingGames ?? 0;
    usage.heldOut += model.metrics?.validationGames ?? 0;
    for (const group of model.groups.values()) for (const game of group) usage.decisions += game.length;
  }
  return { compare, forecast, proExamples, usage };
}
