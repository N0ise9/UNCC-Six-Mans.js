// Project only the local, aggregate outcomes. Internal errors, paths, model
// files, process ids and per-attempt training data stay off the dashboard.
import { retainedMemory } from "./practice-match.mjs";

const runningPhases = ["starting", "learning", "placement", "exam", "retention"];
const count = n => Number.isSafeInteger(n) && n >= 0;
const record = value => !!value && typeof value === "object" && !Array.isArray(value);
const label = text => typeof text === "string" && text.length <= 140 &&
  /^[\p{L}\p{N}][\p{L}\p{N}(),. %°'’+·×<>=≤≥:/&!?–—_-]*$/u.test(text) &&
  !text.replace(/(?<=\d)\/(?=\d)|uu\/s/gi, "").includes("/");

const opponents = ["self", "champion", "nexto", "history"];
const pairings = ["headToHead", "candidateNexto", "championNexto"];
const modes = ["1", "2", "3"];
const limits = { self:[30,50], champion:[20,45], nexto:[15,30], history:[5,15] };
const outcomes = [
  ["challenges", "challengeWins"], ["kickoffs", "kickoffWins"], ["shots", "conversions"],
  ["threats", "interventions"], ["boostTicks", "usefulBoostTicks"], ["recoveries", "quickRecoveries"],
  ["aerials", "aerialHits"],
];
const measures = ["ticks", "possessionTicks", "opposingPossessionTicks", "touches", "opposingTouches",
  "goalsFor", "goalsAgainst", ...outcomes.flat()];

function allocationMix(row, target) {
  if (!record(row)) return null;
  const mix = {};
  let total = 0;
  for (const name of opponents) {
    const n = row[name], [low, high] = limits[name];
    if (!Number.isFinite(n) || n < low || n > high || (target && n % 5 !== 0)) return null;
    mix[name] = n;
    total += n;
  }
  return Math.abs(total - 100) <= 0.25 ? mix : null;
}

function practiceSample(row) {
  if (!record(row) || !measures.every(k => count(row[k])) ||
      outcomes.some(([attempts, successful]) => row[successful] > row[attempts])) return null;
  return Object.fromEntries(measures.map(k => [k, row[k]]));
}

function allocation(row, updates) {
  if (!record(row)) return null;
  const actual = allocationMix(row.actual, false), target = allocationMix(row.target, true);
  const { cycles, required } = row;
  if (!actual || !target || !count(cycles) || !count(required) || !required || cycles > required) return null;
  const result = { actual, target, cycles, required, changes:[] };
  if (label(row.reason)) result.reason = row.reason;
  if (Array.isArray(row.changes)) for (const change of row.changes.slice(-6)) {
    if (!record(change)) continue;
    const { update, from, to, reason } = change;
    if (!count(update) || update > updates || from === to || !opponents.includes(from) || !opponents.includes(to)) continue;
    result.changes.push({ update, from, to, ...(label(reason) ? { reason } : {}) });
  }
  if (record(row.sample) && typeof row.sampleComplete === "boolean") {
    result.sampleComplete = row.sampleComplete;
    result.sample = Object.fromEntries(opponents.map(name => [name, practiceSample(row.sample[name])]));
  }
  return result;
}

function result(row, self = false, practice = false) {
  if (!record(row)) return null;
  const fields = self ? ["games", "draws", "goals", "touches"] :
    ["games", "draws", "wins", "losses", "goalsFor", "goalsAgainst"];
  if (practice) {
    fields.push("overtimes");
    if (!self) fields.push("touchesFor", "touchesAgainst");
  }
  if (!fields.every(k => count(row[k])) || row.draws > row.games ||
      (!self && row.wins + row.losses + row.draws !== row.games)) return null;
  return Object.fromEntries(fields.map(k => [k, row[k]]));
}

function matchups(row, practice) {
  const output = {};
  for (const name of practice ? opponents : pairings) {
    const score = result(row?.[name], name === "self", practice);
    if (!score) return null;
    output[name] = score;
  }
  return output;
}

function byMode(rows, practice) {
  const output = {};
  for (const key of modes) {
    const scores = matchups(rows?.[key], practice);
    if (!scores) return null;
    output[key] = scores;
  }
  return output;
}

function evaluation(row, updates) {
  if (!record(row)) return null;
  const { candidateUpdate, championUpdate, completed, total, reason, promote } = row;
  if (![candidateUpdate, championUpdate, completed, total].every(count) ||
      candidateUpdate > updates || championUpdate > candidateUpdate || completed > total || !total ||
      ![null, true, false].includes(promote) || (promote !== null && completed !== total)) return null;
  const summary = { candidateUpdate, championUpdate, completed, total, promote };
  if (label(reason)) summary.reason = reason;
  const scores = matchups(row, false);
  if (scores) Object.assign(summary, scores);
  const groups = byMode(row.modes, false);
  if (groups) summary.modes = groups;
  return summary;
}

function leagueSnapshot(row) {
  const metrics = { league:true, phase:row.phase, updatedAt:row.updatedAt };
  // An incomplete first report still needs live stop controls.
  if (count(row.parentGeneration)) metrics.parentGeneration = row.parentGeneration;
  if (label(row.device)) metrics.device = row.device;
  if (!count(row.updates) || !count(row.championUpdate) || row.championUpdate > row.updates) return metrics;
  for (const key of ["updates", "championUpdate", "historyUpdate", "historyAcademyUpdate", "workers", "nextExam",
    "sessions", "promotions", "fields", "window", "waves", "decisions", "fineDecisions", "moveUpdates", "moveChosen", "moveOffered"])
    if (count(row[key])) metrics[key] = row[key];
  if (typeof row.precision === "boolean") metrics.precision = row.precision;
  if (Number.isFinite(row.exploration) && row.exploration >= .1 && row.exploration <= 1)
    metrics.exploration = row.exploration;
  if (Number.isFinite(row.anchorWeight) && row.anchorWeight >= 0 && row.anchorWeight <= 1)
    metrics.anchorWeight = row.anchorWeight;
  if (label(row.explorationReason)) metrics.explorationReason = row.explorationReason;
  const memory = retainedMemory(row.memory, (metrics.parentGeneration ?? 0) + row.updates);
  if (memory) metrics.memory = memory;
  if ([1, 2, 3].includes(row.mode)) metrics.mode = row.mode;
  for (const key of ["seconds", "fieldSeconds", "fieldSecondsPerSecond"])
    if (Number.isFinite(row[key]) && row[key] >= 0) metrics[key] = row[key];
  metrics.modes = byMode(row.modes, true);
  if (row.allocation !== undefined)
    metrics.allocation = Object.fromEntries(modes.map(size => [size, allocation(row.allocation?.[size], row.updates)]));
  const exam = evaluation(row.exam, row.updates), last = evaluation(row.lastExam, row.updates);
  metrics.exam = exam?.promote === null ? exam : null;
  metrics.lastExam = last && last.promote !== null ? last : null;
  metrics.examHistory = Array.isArray(row.examHistory) ? row.examHistory.slice(-12)
    .map(e => evaluation(e, row.updates)).filter(e => e && e.promote !== null) : [];
  return metrics;
}

export function competitiveSnapshot(row) {
  if (!record(row) || !count(row.pid) || !row.pid ||
      ![...runningPhases, "paused", "complete", "review", "error"].includes(row.phase) ||
      typeof row.updatedAt !== "string" || !Number.isFinite(Date.parse(row.updatedAt))) return null;
  if (row.version === 2 && row.league === true) return { pid:row.pid, metrics:leagueSnapshot(row) };
  if (row.version !== 1) return null;
  // A previous trainer may need to be paused after an upgrade. Only expose
  // its liveness and the generation needed to switch to the league.
  const metrics = { phase:row.phase, updatedAt:row.updatedAt };
  if (count(row.parentGeneration)) metrics.parentGeneration = row.parentGeneration;
  return { pid: row.pid, metrics };
}

export function competitiveTraining(snapshot, paused, enabled, alive, now = Date.now()) {
  const metrics = snapshot?.metrics ?? { phase: "idle" };
  const age = now - Date.parse(metrics.updatedAt);
  const running = runningPhases.includes(metrics.phase) && age >= -1000 && age < 120000 && alive(snapshot.pid);
  return { ...metrics, enabled, running, paused: paused || metrics.phase === "paused", stopping: running && paused };
}
