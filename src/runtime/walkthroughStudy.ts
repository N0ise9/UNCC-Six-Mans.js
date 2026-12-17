import { open } from "node:fs/promises";
import { isAbsolute, join } from "node:path";
import { fitMotion, type MotionSample } from "./walkthroughForecast";
import type { LearnedGame } from "./walkthroughLearning";
import type { Observation } from "./walkthroughLearningSamples";
import { fitOutcomes } from "./walkthroughOutcomes";

export type StudyGame = {
  at: number; end: number; size: number; motion?: MotionSample; observations: Observation[];
};
const modes = [1, 2, 3];
const limit = 240;
const keys = (value: object, fields: string[]) => value && typeof value === "object" &&
  !Array.isArray(value) && Object.keys(value).every(k => fields.includes(k));
const outcomes = ["positive", "negative", "neutral"];
const choices = {
  onBall: ["keepClose", "release"], pressure: ["closeDown", "hold"],
  support: ["push", "cover"], teammatePush: ["push", "cover"],
};

function validObservation(o: Observation, g: StudyGame) {
  if (!keys(o, ["choice", "role", "scenario", "t", "state", "outcome", "buildup", "confirmed", "followUp"]) ||
    !Number.isSafeInteger(o.t) || o.t < 0 || o.t >= g.end - g.at ||
    !outcomes.includes(o.outcome) || (o.confirmed !== undefined && o.confirmed !== true) ||
    !Object.hasOwn(choices, o.scenario) || !choices[o.scenario].includes(o.choice)) return false;
  if (g.size === 1 ? o.role !== "solo" || o.scenario === "support" || o.scenario === "teammatePush"
    : o.role !== "first" && o.role !== "last" && !(g.size === 3 && o.role === "support")) return false;
  const { state, buildup, followUp } = o;
  if (!Array.isArray(state) || state.length !== 11 || !state.every(x => Number.isFinite(x) && Math.abs(x) <= 3) ||
    !(state[5] === 0 || state[5] === 1)) return false;
  if (buildup !== undefined && (!Array.isArray(buildup) || buildup.length !== 6 ||
    !buildup.every((x, i) => Number.isFinite(x) && (i === 0 ? x >= 3 && x <= 15 : Math.abs(x) <= 1)))) return false;
  return followUp === undefined || (keys(followUp, ["kind", "outcome", "seconds"]) &&
    ["goal", "shot", "pressure", "settled"].includes(followUp.kind) && outcomes.includes(followUp.outcome) &&
    Number.isFinite(followUp.seconds) && followUp.seconds > 0 && followUp.seconds <= 15);
}

function validGame(g: StudyGame) {
  if (!keys(g, ["at", "end", "size", "motion", "observations"]) || !modes.includes(g.size) ||
    !Number.isSafeInteger(g.at) || g.at < 0 || !Number.isSafeInteger(g.end) || g.end <= g.at ||
    !Array.isArray(g.observations) || g.observations.length > 512 ||
    !g.observations.every(o => validObservation(o, g))) return false;
  return g.motion === undefined ? !!g.observations.length :
    keys(g.motion, ["size", "version", "rows"]) && g.motion.size === g.size && g.motion.version === 1 &&
    Array.isArray(g.motion.rows) && g.motion.rows.length > 0 && g.motion.rows.length <= 384;
}

// Keep entire games together on each side of each chronological holdout.
// End includes the last observation, even for late imports. Never hand
// these anonymous samples to personal learning, guild history or Pro.
export function fitStudy(games: StudyGame[], size: number, before: number) {
  if (!modes.includes(size) || !Number.isSafeInteger(before) || !Array.isArray(games) ||
    !games.length || !games.every(validGame)) return;
  const ordered = games.filter(g => g.size === size).sort((a, b) => b.at - a.at || b.end - a.end);
  const history: LearnedGame[] = [];
  const moves: MotionSample[] = [];
  let cutoff = before;
  for (const [i, g] of ordered.entries()) {
    if (g.at === ordered[i - 1]?.at || g.end >= cutoff) continue;
    cutoff = g.at;
    if (g.motion) moves.push(g.motion);
    history.push({
      at: g.at, duration: g.end - g.at,
      samples: [{ observations: g.observations, playerId: "", tempo: null }], size, source: "study",
    });
    if (history.length === limit) break;
  }
  if (!history.length) return;
  const motion = fitMotion(moves);
  // fitMotion checks count, ordering, bounds and consistency of each row.
  if (motion.metrics.trainingGames + motion.metrics.validationGames !== moves.length) return;
  const movement = moves.reduce((n, g) => n + g.rows.reduce((m, r) => m + r[1], 0), 0);
  const observations = history.reduce((n, g) => n + g.samples[0].observations.length, 0);
  return {
    games: history.length, long: fitOutcomes(history, true), motion, movement, observations,
    short: fitOutcomes(history, false),
  };
}

export type StudyModel = NonNullable<ReturnType<typeof fitStudy>>;

export async function readStudy(size: number | null, before: number,
  root = process.platform === "win32" && process.env.NODE_ENV !== "test" ? process.env.LOCALAPPDATA : undefined) {
  if (!root || !isAbsolute(root) || size == null || !modes.includes(size)) return;
  try {
    const file = await open(join(root, "Norm Replay Study", "model.json"), "r");
    try {
      const stat = await file.stat();
      if (!stat.isFile() || !stat.size || stat.size > 48 * 1024 * 1024) return;
      const data = JSON.parse(await file.readFile("utf8"));
      if (!keys(data, ["version", "games"]) || data.version !== 1 ||
        !Array.isArray(data.games) || data.games.length > modes.length * limit) return;
      return fitStudy(data.games, size, before);
    } finally { await file.close(); }
  } catch {
    // An absent, incomplete or unreadable optional study must never block a review.
    return;
  }
}
