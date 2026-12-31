// Only publish metrics and simulation previews. Policy keys, weights and the replay corpus stay in Norm Practice.
import fs from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { builds, runtimeReceipt } from "./practice-versions.mjs";
import { historicWindows } from "./practice-trends.mjs";
import { academyPractice, academySnapshot } from "./practice-academy.mjs";
import { competitiveSnapshot, competitiveTraining } from "./practice-competitive.mjs";
import { completedAcademy, matchPlaySnapshot, matchTraining, matchSnapshot } from "./practice-match.mjs";
import { neuralDrills, neuralSkills } from "./practice-skills.mjs";
export { watchSkills } from "./practice-skills.mjs";

const actions = ["strike", "control", "challenge", "shadow", "support", "cover"];
const sizes = [1, 2, 3];
const trials = ["drills", "scored", "conceded", "with_touch"];
const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const valid = (n) => Number.isSafeInteger(n) && n >= 0;
const count = (n) => (valid(n) ? n : 0);
const counts = (row, keys) => Object.fromEntries(keys.map((key) => [key, count(row?.[key])]));

function replays(data, updated) {
  if (!record(data.models) || !valid(data.library) || !valid(data.local)) return null;
  const modes = [];
  for (const size of sizes) {
    const model = data.models[size];
    if (!record(model?.metrics) || !record(model.tactics)) continue;
    const { forecast } = model.metrics;
    const winners = counts(null, actions);
    for (const row of Object.values(model.tactics)) {
      if (!Array.isArray(row) || row.length !== 3) continue;
      const [win, other, bonus] = row;
      if (actions.includes(win) && actions.includes(other) && win !== other && Number.isFinite(bonus) && bonus > 0)
        winners[win]++;
    }
    modes.push({
      size,
      ...counts(model.metrics, ["trained", "held", "decisions", "followups", "movements", "compared", "validated"]),
      forecast: {
        ...counts(forecast, ["examples", "contexts", "validatedContexts", "transferredContexts"]),
        rmse: valid(forecast?.rmse) ? forecast.rmse : null,
        velocityRmse: valid(forecast?.velocityRmse) ? forecast.velocityRmse : null,
      },
      actions: winners,
    });
  }
  return { library: data.library, local: data.local, updated, modes };
}

function checkpoint(data, updated) {
  if (!record(data.counts) || !record(data.values)) return null;
  return {
    updated,
    ...counts(data.counts, ["updates", "drills", "scored", "conceded", "projected", "comparisons", "adjustments"]),
    situations: Object.keys(data.values).length,
  };
}

function byMode(rows, totals) {
  // Before team drills the entire simulation checkpoint came from 1v1.
  if (rows === undefined) rows = { 1: totals };
  return sizes
    .filter((size) => record(rows?.[size]))
    .map((size) => ({ size, ...counts(rows[size], ["drills", "updates"]) }));
}

function revision(value = "legacy") {
  return typeof value === "string" && /^(?:legacy|[a-f0-9]{32})$/.test(value) ? value : null;
}

function skillTotals(rows, measure) {
  const totals = { touch: 0, read: 0 };
  if (!record(rows)) return totals;
  for (const [key, row] of Object.entries(rows)) {
    const skill = /^(touch|read)\/.+/.exec(key)?.[1];
    if (!skill || key.length > 32 || totals[skill] === null) continue;
    const n = totals[skill] + measure(row);
    totals[skill] = valid(n) ? n : null;
  }
  return totals;
}

// Each row contains training and held-out counts, sums and squared sums.
function samples(row) {
  if (!Array.isArray(row) || row.length !== 6 || !row.every(Number.isSafeInteger)) return 0;
  for (const i of [0, 3]) {
    const n = row[i], sum = row[i + 1], squares = row[i + 2];
    if (n < 0 || squares < 0 || squares > n * 350 ** 2 || sum ** 2 > n * squares) return 0;
  }
  return row[0] + row[3];
}

function skillReport(training, matches, accepted) {
  function report(skill) {
    const simulated = training ? training.samples[skill] : 0;
    const live = matches ? matches.samples[skill] : 0;
    const total = valid(simulated) && valid(live) ? simulated + live : null;
    return {
      simulated,
      live,
      samples: valid(total) ? total : null,
      uses: matches?.uses[skill] ?? 0,
      accepted: sizes.map((size) => ({ size, count: accepted?.tuning[size][skill] ?? 0 })),
    };
  }
  return { touch: report("touch"), read: report("read") };
}

function simulation(data, updated) {
  const metrics = checkpoint(data, updated);
  if (!metrics) return null;
  metrics.byMode = byMode(data.by_mode, metrics);
  const tuning = {};
  for (const size of sizes) {
    tuning[size] = skillTotals(data.tuning?.[size], (bias) => Number.isSafeInteger(bias) && Math.abs(bias) <= 80 ? 1 : 0);
  }
  return { revision: revision(data.revision), metrics, samples: skillTotals(data.skills, samples), tuning };
}

function matches(data, updated) {
  const metrics = checkpoint(data, updated);
  if (!metrics) return null;
  metrics.simComparisons = count(data.counts.sim_comparisons);
  metrics.simChanges = count(data.counts.sim_changes);
  if (valid(data.counts.self_play_goals)) metrics.selfGoals = data.counts.self_play_goals;
  return {
    metrics,
    samples: skillTotals(data.skills, samples),
    uses: { touch: count(data.counts.touch_uses), read: count(data.counts.read_uses) },
  };
}

function telemetry({ pid, counts: totals, situations, samples, copies }, updated) {
  if (!valid(pid) || !pid || !valid(situations) || !valid(samples?.touch) || !valid(samples?.read) ||
      !record(totals) || !Object.values(totals).every(valid)) return null;
  const view = matches({ counts: totals, values: {} }, updated);
  view.metrics.situations = situations;
  view.samples = { touch: samples.touch, read: samples.read };
  const verified = valid(copies?.blue) && valid(copies?.orange) && copies.blue <= 4 && copies.orange <= 4 &&
    copies.blue + copies.orange > 0 ? { blue: copies.blue, orange: copies.orange } : null;
  return { pid, view, verified };
}

function latest(saved, pulse, loaded, alive) {
  if (!pulse || (loaded && pulse.pid !== loaded.pid) || !alive(pulse.pid)) return saved;
  const { view, verified } = pulse;
  const current = view.metrics;
  const age = Date.now() - Date.parse(current.updated);
  // NTFS can timestamp a write slightly ahead of Date.now() on the same PC.
  const fresh = age >= -500 && age < 5000;
  // A delayed writer must never roll back a completed goal or match save.
  const newerSave = saved && (current.updated <= saved.metrics.updated ||
      ["updates", "scored", "conceded", "simComparisons", "simChanges", "comparisons", "adjustments", "selfGoals"]
        .some((k) => count(current[k]) < count(saved.metrics[k])));
  const result = newerSave ? saved : { ...view, metrics: { ...current, live: fresh } };
  if (!fresh || !verified) return result;
  return { ...result, metrics: { ...result.metrics, copies: verified } };
}

function driver(data, updated) {
  const id = revision(data.revision);
  if (!id || !valid(data.pid) || !data.pid || !valid(data.drills) || !valid(data.updates)) return null;
  return {
    pid: data.pid,
    revision: id,
    metrics: { updated, drills: data.drills, updates: data.updates, byMode: byMode(data.by_mode, data) },
  };
}

function batch({ pid, phase, size, completed, total, workers, activeSizes, replayDrills, proDrills, replayScenes }, updated) {
  if (!valid(pid) || !pid || !["training", "evaluating", "benchmarking"].includes(phase) || !sizes.includes(size))
    return null;
  if (!valid(total) || !total || !valid(completed) || completed > total) return null;
  const metrics = { updated, phase, size, completed, total };
  if (valid(workers) && workers >= 1 && workers <= 6) metrics.workers = workers;
  if (Array.isArray(activeSizes) && activeSizes.length <= sizes.length) {
    const modes = sizes.filter((n) => activeSizes.includes(n));
    if (modes.length === activeSizes.length) metrics.activeSizes = modes;
  }
  // Evaluation and benchmark totals count test plays, not training drills.
  if (valid(replayDrills) && (phase !== "training" || replayDrills <= completed)) {
    metrics.replayDrills = replayDrills;
    if (valid(proDrills) && proDrills <= replayDrills) metrics.proDrills = proDrills;
  }
  if (valid(replayScenes) && replayScenes <= 1536) metrics.replayScenes = replayScenes;
  return { pid, metrics };
}

const neuralCounters = ["generation", "steps", "episodes", "updates", "imitation", "teacher", "clips", "heldClips"];
const matchCounters = ["wins", "losses", "draws", "goalsFor", "goalsAgainst"];

function assessmentModes(rows, pending) {
  if (!Array.isArray(rows) || rows.length > sizes.length || (!pending && !rows.length)) return null;
  const modes = [];
  for (const size of sizes) {
    const row = rows.find((m) => m?.size === size);
    if (!row) continue;
    if (!matchCounters.every((key) => valid(row[key])) || (!pending && !(row.wins + row.losses + row.draws))) return null;
    modes.push({ size, ...counts(row, matchCounters) });
  }
  return modes.length === rows.length ? modes : null;
}

const approvalReasons = [
  "Too few opponents", "Incomplete paired matches", "Insufficient evidence of improvement",
  "No overall match gain", "Head-to-head loss", "Overall goal difference fell sharply",
  "No gain in confirmation", "Multiple skill declines",
  ...["aggressive", "defensive", "direct"].map(name => `Regression against ${name}`),
  ...neuralSkills.flatMap(name => [`Regression in ${name}`, `Too few ${name} trials`]),
];

function approvalChecks({ checks, approvedModes, approvalVersion, confirmation }) {
  if (!Array.isArray(checks) || checks.length !== sizes.length) return null;
  const rows = [];
  for (const size of sizes) {
    const check = checks.find(row => row?.size === size);
    if (check?.accepted !== approvedModes.includes(size) || !Array.isArray(check.reasons)) return null;
    const { accepted, better, worse, tied, p } = check;
    if (![better, worse, tied].every(valid) || !Number.isFinite(p) || p < 0 || p > 1) return null;
    const reasons = approvalReasons.filter(reason => check.reasons.includes(reason));
    const row = { size, accepted, better, worse, tied, p, reasons };
    const rivals = ["aggressive", "defensive", "direct"].map(key => check.opponents?.[key]);
    const starts = better + worse + tied;
    if (starts && rivals.every(rival => rival?.pairs === starts &&
        [rival.pointsBefore, rival.pointsAfter].every(n => Number.isFinite(n) && valid(n * 2) && n <= 2 * starts))) {
      row.pointsBefore = rivals.reduce((sum, rival) => sum + rival.pointsBefore, 0);
      row.pointsAfter = rivals.reduce((sum, rival) => sum + rival.pointsAfter, 0);
    }
    if (approvalVersion === 4) {
      if (!valid(check.extraMatches) || accepted !== (check.reasons.length === 0)) return null;
      row.extraMatches = check.extraMatches;
      for (const key of ["retested", "tolerated"]) {
        if (!Array.isArray(check[key])) return null;
        row[key] = neuralSkills.filter(name => check[key].includes(name));
      }
      if (!!(row.extraMatches || row.retested.length) !== !!confirmation?.modes.includes(size)) return null;
    }
    rows.push(row);
  }
  if (confirmation && (rows.reduce((sum, row) => sum + row.extraMatches, 0) !== confirmation.total ||
      rows.some(row => row.retested.length) !== (confirmation.skillTotal > 0))) return null;
  return rows;
}

function neuralAssessment(test, generation) {
  if (!record(test) || !valid(test.generation)) return null;
  const { completed, total, skillTrials, skillTotal } = test;
  const progress = completed !== undefined || total !== undefined;
  if (progress && (!valid(total) || !total || !valid(completed) || completed > total)) return null;
  const drills = skillTrials !== undefined || skillTotal !== undefined;
  if (drills && (!valid(skillTotal) || !skillTotal || !valid(skillTrials) || skillTrials > skillTotal)) return null;
  let pending = (progress && completed < total) || (drills && skillTrials < skillTotal);
  let confirmation;
  if (test.confirmation !== undefined) {
    const follow = test.confirmation;
    if (test.approvalVersion !== 4 || !Array.isArray(follow?.modes) || !follow.modes.length ||
        follow.modes.length > sizes.length || new Set(follow.modes).size !== follow.modes.length ||
        !follow.modes.every(size => sizes.includes(size))) return null;
    const keys = ["completed", "total", "skillTrials", "skillTotal"];
    if (!keys.every(key => valid(follow[key])) || !(follow.total || follow.skillTotal) ||
        follow.completed > follow.total || follow.skillTrials > follow.skillTotal) return null;
    confirmation = { modes: follow.modes, ...counts(follow, keys) };
    pending ||= follow.completed < follow.total || follow.skillTrials < follow.skillTotal;
  }
  if (!pending && (test.generation > generation || typeof test.passed !== "boolean")) return null;
  const modes = assessmentModes(test.modes, pending);
  if (!modes || (!pending && test.passed && modes.length !== sizes.length)) return null;
  const result = { generation: test.generation, passed: pending ? null : test.passed, modes };
  const run = test.execution;
  const stats = qualityTotals(run, ["fields", "seconds", "gpuCalls", "gpuRows", "rechecks"]);
  if (pending && stats && stats.fields > 0 && stats.fields <= 12 && stats.seconds <= 360 &&
      stats.rechecks <= stats.gpuRows && stats.gpuCalls <= stats.gpuRows &&
      typeof run.fallback === "boolean" && ["cpu", "cuda"].includes(run.device))
    result.execution = { device: run.device, fallback: run.fallback, ...stats };
  if (test.approvalVersion === 4) result.approvalVersion = 4;
  if (confirmation) result.confirmation = confirmation;
  const baseline = assessmentModes(test.baseline, pending);
  if (baseline?.length && baseline.length === modes.length && baseline.every((row, i) => row.size === modes[i].size))
    result.baseline = baseline;
  const direct = assessmentModes(test.direct, pending);
  if (direct?.length === sizes.length) result.direct = direct;
  // A legacy global verdict has no mode list. A per-mode result also
  // needs completed match, head-to-head and skill evidence.
  const approvals = test.approvedModes;
  if (!pending && approvals !== undefined) {
    if (progress && drills && result.direct && modes.length === sizes.length &&
        Array.isArray(approvals) && new Set(approvals).size === approvals.length &&
        approvals.every(size => sizes.includes(size)) && test.passed === (approvals.length === sizes.length))
      result.approvedModes = approvals;
    else if (test.passed) return null;
  }
  if (result.approvedModes) {
    const checks = approvalChecks(test);
    if (checks) result.checks = checks;
  }
  if (!pending && result.approvalVersion === 4 && !result.checks) return null;
  if (progress) Object.assign(result, { completed, total });
  if (drills) Object.assign(result, { skillTrials, skillTotal });
  return result;
}

function assessedSkills(checks) {
  if (!Array.isArray(checks) || checks.length !== sizes.length) return [];
  const modes = sizes.map((size) => checks.find((row) => row?.size === size)?.skills);
  if (!modes.every(record)) return [];
  const skills = [];
  for (const name of neuralSkills) {
    const rows = modes.map((mode) => mode[name]);
    // Never present totals for fewer than three modes as an all-mode result.
    if (!rows.every((row) => valid(row?.trials) && row.trials > 0 && valid(row.before) && valid(row.after) &&
        row.before <= row.trials && row.after <= row.trials)) continue;
    const totals = { before: 0, after: 0, trials: 0 };
    const byMode = rows.map((row, i) => {
      for (const key of Object.keys(totals)) totals[key] += row[key];
      return { size: sizes[i], before: row.before, after: row.after, trials: row.trials };
    });
    if (valid(totals.trials)) skills.push({ name, ...totals, byMode });
  }
  return skills;
}

function previousAssessment(data) {
  const result = neuralAssessment(data, data.generation);
  if (typeof result?.passed !== "boolean") return null;
  const { generation, passed, approvedModes, direct, checks, approvalVersion } = result;
  return { generation, passed, ...(approvedModes && { approvedModes }), ...(direct && { direct }),
    ...(checks && { checks }), ...(approvalVersion && { approvalVersion }), skills: assessedSkills(data.checks) };
}

// Only expose numbered Norm seats. An incomplete lineup cannot establish
// which controller is assigned to each car.
function exhibitionRoster(data) {
  if (!record(data) || !valid(data.generation) || !data.generation ||
      !Array.isArray(data.cars) || ![2, 4, 6].includes(data.cars.length)) return null;
  const cars = [];
  for (const car of data.cars) {
    if (!record(car) || !valid(car.number) || car.number < 1 || car.number > data.cars.length ||
        ![0, 1].includes(car.team) || typeof car.neural !== "boolean") return null;
    cars.push({ number: car.number, team: car.team, neural: car.neural });
  }
  if (new Set(cars.map(car => car.number)).size !== cars.length ||
      cars.filter(car => car.team === 0).length !== cars.length / 2 ||
      (cars.length < 6 && cars.some(car => !car.neural))) return null;
  return { generation: data.generation, cars: cars.sort((a, b) => a.number - b.number) };
}

// The driver can retain exhibition assignments during a replay even when
// no generation is currently supplying control inputs.
function neuralReceipt({ pid, generation, updated, exhibition, size, preview, assigned }) {
  if (!valid(pid) || !pid || !valid(updated) || (generation !== null && (!valid(generation) || !generation))) return null;
  const receipt = { pid, generation, updated };
  if (generation && !exhibition && sizes.includes(size)) receipt.size = size;
  if (generation && !exhibition && preview === true) receipt.preview = true;
  if (!exhibition && Array.isArray(assigned) && assigned.length === 2 && assigned.some(Boolean) &&
      assigned.every(value => value === null || (valid(value) && value > 0))) receipt.assigned = assigned;
  if (exhibition != null) {
    receipt.exhibition = exhibitionRoster(exhibition);
    if (!receipt.exhibition) return null;
  }
  return receipt;
}

function neuralLive(receipt, owner, alive) {
  if (!receipt || (owner && owner.pid !== receipt.pid) || !alive(receipt.pid)) return null;
  const { updated, generation, exhibition } = receipt;
  const age = Date.now() - updated;
  if (age < -500 || age >= 5000 || (owner?.started && updated < Date.parse(owner.started))) return null;
  return { generation, updated, ...(receipt.size && { size: receipt.size }), ...(receipt.preview && { preview: true }),
    ...(receipt.assigned && { assigned: receipt.assigned }), ...(exhibition && { exhibition }) };
}

function neuralTiming(timing) {
  if (!record(timing)) return null;
  const { rolloutMs, updateMs, totalMs, workers } = timing;
  if (!valid(workers) || workers < 1 || workers > 12 ||
      ![rolloutMs, updateMs, totalMs].every((ms) => Number.isFinite(ms) && ms > 0 && ms <= Number.MAX_SAFE_INTEGER) ||
      rolloutMs + updateMs > totalMs + 1) return null; // Allow one millisecond of rounding.
  return { rolloutMs, updateMs, totalMs, workers };
}

function gpuPractice(sample, keys) {
  if (!record(sample) || typeof sample.active !== "boolean") return null;
  const metrics = { active: sample.active };
  for (const key of [...keys, "batchSize"]) {
    if (valid(sample[key])) metrics[key] = sample[key];
  }
  for (const key of ["horizonMs", "elapsedMs"]) {
    const ms = sample[key];
    if (Number.isFinite(ms) && ms >= 0 && ms <= Number.MAX_SAFE_INTEGER) metrics[key] = ms;
  }
  return metrics;
}

function matchPractice(data, generation) {
  const repair = data?.repairs;
  const keys = ["compared", "student", "verified", "frames", "used"];
  if (!record(data) || !valid(data.averaged) || !data.averaged || data.averaged > generation ||
      !record(repair) || !keys.every(k => valid(repair[k])) ||
      repair.verified + repair.student > repair.compared || repair.frames < repair.verified ||
      (repair.used > 0 && !repair.frames)) return null;
  return { averaged: data.averaged, repairs: counts(repair, keys) };
}

function highAerials(data) {
  const keys = ["attempts", "verified", "frames", "used"];
  const heights = [800, 1000, 1300, 1600];
  if (!record(data) || !keys.every(k => valid(data[k])) || data.verified > data.attempts ||
      (data.used > 0 && !data.frames) || !Array.isArray(data.bands) || data.bands.length !== heights.length)
    return null;
  const bands = [];
  let total = 0;
  for (const height of heights) {
    const row = data.bands.find(r => r?.height === height);
    if (!valid(row?.verified) || !valid(row.student) || row.student > row.verified) return null;
    total += row.verified;
    bands.push({ height, verified: row.verified, student: row.student });
  }
  return total === data.verified ? { ...counts(data, keys), bands } : null;
}

function matchLessons(data) {
  if (!record(data)) return null;
  const metrics = {};
  for (const [key, fields] of [
    ["branch", ["cases", "attempts", "verified", "used"]],
    ["air", ["attempts", "verified", "momentum", "used"]],
    ["ground", ["tries", "wide", "fixed", "used"]],
  ]) {
    if (!record(data[key]) || !fields.every(field => valid(data[key][field]))) return null;
    metrics[key] = counts(data[key], fields);
  }
  const { branch, air, ground } = metrics;
  if (branch.verified > branch.attempts || branch.attempts > branch.cases ||
      air.momentum > air.verified || air.verified > air.attempts ||
      ground.fixed > ground.wide || ground.wide > ground.tries) return null;
  const { high, upper } = data.branch;
  if (valid(high) && valid(upper) && upper <= high && high <= branch.verified)
    Object.assign(branch, { high, upper });
  const loft = highAerials(data.loft);
  if (loft) metrics.loft = loft;
  return metrics;
}

function libraryPass(data) {
  const fields = ["pass", "scanned", "trained", "held", "duplicates", "unmatched", "invalid",
    "rows", "pro", "ssl", "elite", "heldRows", "heldCorrect", "heldControls", "eligible"];
  if (!record(data) || !["starting", "learning", "retrying", "complete", "paused"].includes(data.phase) ||
      !fields.every(key => valid(data[key])) || data.pass < 1 ||
      data.pro + data.ssl + data.elite !== data.trained || data.trained + data.held > data.scanned ||
      data.heldCorrect > data.heldControls) return null;
  return { phase: data.phase, ...counts(data, fields) };
}

function movementForecast(data) {
  if (!record(data)) return null;
  const rows = {};
  for (const side of ["teammates", "opponents"]) {
    const row = data[side];
    if (!record(row)) continue;
    const { samples, correct, baseline } = row;
    if (valid(samples) && samples > 0 && valid(correct) && correct <= samples &&
        valid(baseline) && baseline <= samples) rows[side] = { samples, correct, baseline };
  }
  return Object.keys(rows).length ? rows : null;
}

// Only these training prompts may cross the local dashboard boundary.
const milestoneLabels = new Set([
  "balance on one side", "transfer wheel contact", "descend with a dodge", "land the first dash",
  "pitch down off the ceiling", "backflip toward the ball", "descend nose up", "touch down on partial wheels",
  "complete a forward dodge", "land and jump again", "jump off the wall", "dodge back to the wall",
  "cushion the first touch", "connect the second touch", "lift the ball", "get the first airborne touch",
  "pop the ball", "follow the next bounce", "earn the first reset", "use the first dodge",
  "load the carry", "lift under the ball", "leave the surface", "time the nose-down dodge",
  "get the first touch", "reach the backboard rebound",
]);

function drillMode({ size, attempts, successes, level, stage, stagedAttempts, milestones }) {
  const mode = { size, attempts, successes };
  if (Number.isFinite(level) && level >= 0 && level <= 1) mode.level = level;
  if ([1, 2, 3].includes(stage) && valid(stagedAttempts) && stagedAttempts <= attempts &&
      Array.isArray(milestones) && milestones.length === 2 &&
      milestones.every(m => milestoneLabels.has(m?.name) && valid(m.reached) && m.reached <= stagedAttempts) &&
      milestones[1].reached <= milestones[0].reached) {
    Object.assign(mode, { stage, stagedAttempts, milestones: milestones.map(({ name, reached }) => ({ name, reached })) });
  }
  return mode;
}

function practiceDrills(rows) {
  if (!Array.isArray(rows)) return [];
  const drills = [];
  for (const name of neuralDrills) {
    const matches = rows.filter((row) => row?.name === name);
    if (matches.length !== 1) continue;
    const { level, attempts, successes, byMode } = matches[0];
    if (!Number.isFinite(level) || level < 0 || level > 1 || !valid(attempts) || !valid(successes) ||
        !Array.isArray(byMode) || byMode.length !== sizes.length) continue;
    const modes = sizes.map((size) => byMode.find((row) => row?.size === size));
    if (!modes.every((row) => valid(row?.attempts) && valid(row.successes) && row.successes <= row.attempts) ||
        modes.reduce((n, row) => n + row.attempts, 0) !== attempts ||
        modes.reduce((n, row) => n + row.successes, 0) !== successes) continue;
    drills.push({ name, attempts, successes, level,
      byMode: modes.map(drillMode) });
  }
  return drills;
}

const outcomeFields = ["scored", "conceded", "received", "retained", "saved", "danger",
  "turnover", "recovered", "neutral", "interrupted"];
const panelSkills = ["ground", "wall", "aerial", "defense", "kickoff"];
const checkSkills = ["joint_pass", "powerslide", "ground_dribble", "air_dribble", "aerial", "wall"];
const transferFields = ["guided", "guidedWon", "independent", "independentWon", "retryRows",
  "compared", "selected", "declined", "situations", "beneficial", "airStarts", "airTouches", "wallStarts", "wallTouches"];
const leagueStyles = ["current", "aggressive", "defensive", "control", "mixed", "recent", "archive", "champion"];
const focusSkills = new Set([...neuralSkills, ...neuralDrills]);

function qualityTotals(row, fields) {
  if (record(row) && fields.every(key => valid(row[key]))) return counts(row, fields);
}

// Reject duplicate slices rather than double counting when combining modes.
function qualityRows(rows, key, labels, fields, check, details = () => ({})) {
  if (!Array.isArray(rows) || rows.length > labels.length * sizes.length) return [];
  const slices = new Set();
  const result = [];
  for (const row of rows) {
    const totals = qualityTotals(row, fields);
    if (!totals || !sizes.includes(row.size) || (key && !labels.includes(row[key])) || !check(row)) continue;
    const slice = row.size + "/" + (key ? row[key] : "");
    if (slices.has(slice)) return [];
    slices.add(slice);
    result.push({ size: row.size, ...(key && { [key]: row[key] }), ...totals, ...details(row) });
  }
  return result;
}

function trainingFocus(data) {
  const fields = qualityTotals(data, ["matches", "situations", "drills", "replayStarts", "fallbackStarts"]);
  if (fields && typeof data.gameplay === "boolean" && (!data.gameplay || fields.drills === 0))
    return { gameplay: data.gameplay, ...fields };
}

function retentionReport(data) {
  const totals = qualityTotals(data, ["gameplay", "mechanics", "retries", "held", "attempts", "compared", "verified", "used"]);
  const names = ["recovery", "aerial", "wall"];
  if (!totals || !valid(totals.gameplay + totals.mechanics + totals.retries) ||
      totals.held > totals.attempts || totals.attempts > totals.retries || totals.verified > totals.compared ||
      !Array.isArray(data.skills) || data.skills.length !== names.length) return;
  const skills = [];
  for (const name of names) {
    const row = qualityTotals(data.skills.find(s => s?.name === name), ["decisions", "attempts", "successes"]);
    if (!row || row.successes > row.attempts || row.attempts > row.decisions) return;
    skills.push({ name, ...row });
  }
  // Decisions cover every learning car. Only one car is scored per situation.
  if (skills.reduce((n, row) => n + row.decisions, 0) === totals.mechanics)
    return { ...totals, skills };
}

function attackPlayReport(data) {
  const totals = qualityTotals(data, ["verified", "used"]);
  if (!totals) return;
  // Events can overlap or occur independently. Only a goal requires a shot.
  const events = ["controlled", "advanced", "received", "shots", "goals"];
  const rows = qualityRows(data.rows, null, [null], ["plays", "replays", "generated", ...events],
    r => r.replays + r.generated === r.plays && events.every(key => r[key] <= r.plays) &&
      r.goals <= r.shots && (r.size > 1 || r.received === 0));
  if (rows.length !== sizes.length || !valid(rows.reduce((n, row) => n + row.plays, 0))) return;
  return { rows: rows.sort((a, b) => a.size - b.size), ...totals };
}

function positioningReport(data) {
  const p = qualityTotals(data, ["reads", "redirects", "conceded", "retried", "rescued", "early", "frames", "used"]);
  if (p && p.redirects <= p.reads && p.retried <= p.conceded && p.rescued <= p.retried &&
      p.early <= p.rescued && p.frames >= p.rescued && (!p.frames || p.rescued) && (!p.used || p.frames))
    return p;
}

function networkSample(data, generation) {
  const totals = qualityTotals(data, ["generation", "decisions", "updates", "workerMatches", "driverMatches", "units", "varying"]);
  const parts = ["trunk", "context", "actor", "value", "future"];
  if (!totals || !totals.decisions || !totals.units || totals.generation > generation ||
      totals.driverMatches > totals.decisions || totals.workerMatches > totals.decisions ||
      totals.varying > totals.units || !parts.every(key => typeof data.changed?.[key] === "boolean")) return;
  return { ...totals, changed: Object.fromEntries(parts.map(key => [key, data.changed[key]])) };
}

function paceReport(data) {
  if (!record(data)) return;
  const pursuit = qualityTotals(data.pursuit, ["cases", "attempts", "verified", "powered", "frames", "used"]);
  const refuel = qualityTotals(data.refuel, ["attempts", "student", "verified", "big", "frames", "used"]);
  if (!pursuit || !refuel || pursuit.attempts > pursuit.cases || pursuit.verified > pursuit.attempts ||
      pursuit.powered > pursuit.verified || refuel.student + refuel.verified > refuel.attempts ||
      refuel.big > refuel.verified) return;
  for (const row of [pursuit, refuel]) {
    if (row.frames < row.verified || (row.frames && !row.verified) || (row.used && !row.frames)) return;
  }
  return { pursuit, refuel };
}

function matchResult(row) {
  if (row === null) return null; // The test hasn't finished yet.
  const totals = qualityTotals(row, ["iteration", "games", ...matchCounters, "shots", "touches", "small", "large"]);
  // The probe plays every start on both sides.
  if (!totals || !totals.games || totals.games % 2 || totals.wins + totals.draws + totals.losses !== totals.games ||
      totals.goalsFor < totals.wins || totals.goalsAgainst < totals.losses ||
      !Number.isFinite(row.speed) || row.speed < 0 || row.speed > 2300 ||
      !Number.isFinite(row.emptyRate) || row.emptyRate < 0 || row.emptyRate > 1) return;
  return { ...totals, speed: row.speed, emptyRate: row.emptyRate };
}

function fieldReport(data, totals) {
  const usage = qualityTotals(data, ["start", "decisions"]);
  if (!usage || usage.start !== totals.baseGeneration || usage.decisions > totals.decisions ||
      !Number.isFinite(data.traceSeconds) || data.traceSeconds <= 0) return;
  const field = { ...usage, traceSeconds: data.traceSeconds };
  if (valid(data.labels) && data.labels <= usage.decisions) field.labels = data.labels;
  const rows = qualityRows(data.sequences, null, [null],
    ["approaches", "controlled", "advanced", "shots", "goals", "recoveries"],
    r => r.advanced <= r.controlled && r.controlled <= r.approaches &&
      r.goals <= r.shots && r.shots <= r.approaches && r.recoveries <= Math.min(r.approaches, r.advanced + r.shots));
  if (rows.length === sizes.length) field.sequences = rows.sort((a, b) => a.size - b.size);
  return field;
}

function contestTeam(data) {
  const totals = qualityTotals(data, ["touches", "shots", "small", "large", "highTouches",
    "highWindows", "wonHighWindows", "landings", "movingLandings"]);
  if (!totals || totals.highTouches > totals.touches || totals.wonHighWindows > totals.highWindows ||
      totals.movingLandings > totals.landings) return;
  if (valid(data.closestDecisions)) totals.closestDecisions = data.closestDecisions;
  if (valid(data.usefulHighWindows) && data.usefulHighWindows <= totals.wonHighWindows)
    totals.usefulHighWindows = data.usefulHighWindows;
  for (const [key, max] of Object.entries({ closestShare: 1, emptyRate: 1, speed: 2300, meanBoost: 100 })) {
    if (!Number.isFinite(data[key]) || data[key] < 0 || data[key] > max) return;
    totals[key] = data[key];
  }
  return totals;
}

function competitiveGameplay(data) {
  const { pid, updated, phase, levels } = data;
  const totals = qualityTotals(data, ["baseGeneration", "updates", "decisions"]);
  const refuel = qualityTotals(data.refuel, ["attempts", "verified", "big", "used"]);
  if (!valid(pid) || !pid || !valid(updated) || !updated || !Number.isFinite(new Date(updated).getTime()) ||
      !["warming", "learning", "testing", "waiting", "paused", "error"].includes(phase) ||
      !totals || totals.baseGeneration > totals.updates ||
      !refuel || refuel.verified > refuel.attempts || refuel.big > refuel.verified || (refuel.used && !refuel.verified) ||
      !Array.isArray(levels) || levels.length !== sizes.length ||
      !levels.every(level => valid(level) && level >= 1 && level <= 5)) return null;
  const baseline = matchResult(data.baseline), candidate = matchResult(data.candidate);
  if (baseline === undefined || candidate === undefined || (baseline && baseline.iteration !== totals.baseGeneration) ||
      (candidate && (candidate.games !== baseline?.games || candidate.iteration <= totals.baseGeneration ||
        candidate.iteration > totals.updates)))
    return null;
  const metrics = { updated, phase, ...totals, refuel, levels, baseline, candidate };
  if (valid(data.testingGeneration) && data.testingGeneration > (candidate?.iteration ?? totals.baseGeneration) &&
      data.testingGeneration <= totals.updates) metrics.testingGeneration = data.testingGeneration;
  // Training is independent of the slower matched tests. Only pair statistics
  // that belong to the same completed generation and number of games.
  const field = fieldReport(data.field, totals);
  if (field) metrics.field = field;
  if (data.ladder?.enabled === true) {
    const rows = qualityRows(data.ladder.rows, "level", [1, 2, 3, 4, 5],
      ["starts", "earned", "conceded"], r => r.earned + r.conceded <= r.starts);
    if (rows.length && rows.length === data.ladder.rows.length)
      metrics.ladder = rows.sort((a, b) => a.size - b.size || a.level - b.level);
  } else if (data.ladder?.enabled === false) metrics.ladder = null;
  const contest = data.contest;
  if (candidate && contest?.iteration === candidate.iteration && contest.games === candidate.games) {
    const norm = contestTeam(contest.norm), nexto = contestTeam(contest.nexto);
    if (norm && nexto && ["speed", "touches", "shots", "small", "large", "emptyRate"].every(k => norm[k] === candidate[k]))
      metrics.contest = { iteration: contest.iteration, games: contest.games, norm, nexto };
  }
  if (candidate && Array.isArray(data.history) && data.history.length && data.history.length <= 64) {
    const history = data.history.map(matchResult);
    if (history.every((r, i) => r && r.games === candidate.games && r.iteration <= candidate.iteration &&
        r.iteration > (i ? history[i-1].iteration : totals.baseGeneration)) &&
        Object.keys(candidate).every(k => history.at(-1)[k] === candidate[k])) metrics.history = history.slice(-5);
  }
  if (data.fresh != null) {
    const base = matchResult(data.fresh.baseline), learned = matchResult(data.fresh.candidate);
    if (candidate && base && learned && base.iteration === totals.baseGeneration &&
        learned.iteration === candidate.iteration && base.games === learned.games)
      metrics.fresh = { baseline: base, candidate: learned };
  }
  return { pid, metrics };
}

function sparringReport(data) {
  if (!record(data) || typeof data.enabled !== "boolean" || !valid(data.failures) || !Array.isArray(data.rows))
    return null;
  const rows = qualityRows(data.rows, null, [null], [
    "games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "starts", "forwards", "scored", "conceded",
    "retries", "held",
  ], r => r.wins + r.draws + r.losses === r.games && r.goalsFor >= r.wins && r.goalsAgainst >= r.losses &&
    (r.games || (!r.goalsFor && !r.goalsAgainst)) && r.scored <= r.forwards &&
    r.forwards <= r.starts && r.scored + r.conceded <= r.starts && r.held <= r.retries && r.retries <= r.starts &&
    r.retries - r.held <= r.conceded && r.held <= r.starts - r.conceded);
  if (rows.length !== data.rows.length) return null;
  const result = { enabled: data.enabled, failures: data.failures, rows: rows.sort((a, b) => a.size - b.size) };
  // High saves are an independent drill. Never include corrections in Norm's own results.
  const saves = qualityTotals(data.saves, ["attempts", "student", "verified", "frames", "used"]);
  if (saves && saves.student + saves.verified <= saves.attempts && saves.frames >= saves.verified &&
      (!saves.used || saves.frames)) result.saves = saves;
  return result;
}

const passFields = ["tracked", "released", "intercepted", "completed", "followed", "retained", "pressured", "lowBoost"];
const receptionFields = ["continued", "cushioned", "carried", "shot", "onward", "converted"];

function passDetails(r) {
  if (r.level === undefined) return {};
  const detail = { level: r.level, ...counts(r, passFields) };
  // Earlier drills end after the retention check. They don't contribute
  // to the denominator for the longer observation window.
  if (receptionFields.every(key => valid(r[key]) && r[key] <= r.continued) &&
      r.continued <= r.completed && r.converted <= r.shot) {
    Object.assign(detail, counts(r, receptionFields));
  }
  return detail;
}

function validPass(row) {
  if (row.size < 2 || row.received > row.attempts) return false;
  if (row.level === undefined && !passFields.some(key => key in row)) return true;
  return Number.isFinite(row.level) && row.level >= 0 && row.level <= 1 &&
    passFields.every(key => valid(row[key])) && row.tracked <= row.attempts &&
    row.released <= row.tracked && row.completed + row.intercepted <= row.released &&
    row.completed <= row.received && row.received - row.completed <= row.attempts - row.tracked &&
    row.followed <= row.completed && row.retained <= row.followed &&
    row.lowBoost <= row.tracked && row.pressured <= row.tracked;
}

function validPlay(r) {
  return Number.isFinite(r.level) && r.level >= 0 && r.level <= 1 &&
    r.controlled <= r.starts && r.advanced <= r.starts && r.assisted <= r.advanced &&
    (r.size > 1 || r.assisted === 0) && r.goals <= r.shots && r.shots <= r.advanced;
}

const teamFields = ["teamStarts", "possession", "available", "supported", "attempted", "received",
  "short", "long", "back", "wall"];

function playDetails(r) {
  const detail = { level: r.level };
  // Team tracking began after attack drills. Preserve the original totals
  // even when these additional counters are absent or inconsistent.
  if (r.size === 1 || !teamFields.every(key => valid(r[key])) || r.teamStarts > r.starts ||
      r.possession > r.teamStarts || r.available > r.possession || r.supported > r.available ||
      r.attempted > r.teamStarts || r.received > Math.min(r.attempted, r.assisted) ||
      r.short + r.long + r.back + r.wall !== r.received) return detail;
  if (r.size === 3) {
    if (!valid(r.covered) || r.covered > r.teamStarts) return detail;
    detail.covered = r.covered;
  }
  return { ...detail, ...counts(r, teamFields) };
}

function validButton(r) {
  if (r.matched > Math.min(r.active, r.predicted) || r.active + r.predicted - r.matched > r.observed ||
      r.timed > Math.min(r.starts, r.predictedStarts, r.matched) ||
      r.starts > r.active || r.predictedStarts > r.predicted) return false;
  if (r.near === undefined && r.falseStarts === undefined) {
    // Earlier reports used the same recorded release for both starts.
    return r.starts - r.timed <= r.active - r.matched && r.predictedStarts - r.timed <= r.predicted - r.matched;
  }
  return valid(r.near) && valid(r.falseStarts) && r.timed <= r.near &&
    r.near <= Math.min(r.starts, r.predictedStarts) && r.falseStarts === r.predictedStarts - r.near;
}

function validCurriculum(r) {
  if (r.setbacks !== undefined && (!valid(r.setbacks) || !valid(r.paired) || !valid(r.corrected) ||
      r.corrected > r.paired || r.paired > r.setbacks)) return false;
  if (r.resolved > r.changed || r.changed > r.retries || r.retained > r.reviews ||
      r.anchors > focusSkills.size || !Array.isArray(r.focus) || r.focus.length > 4) return false;
  return r.focus.every(f => focusSkills.has(f?.name) && ["review", "practice"].includes(f.reason) &&
    Number.isFinite(f.weight) && f.weight > 0 && f.weight <= 5 && valid(f.attempts) &&
    Number.isFinite(f.recent) && f.recent >= 0 && f.recent <= 1) &&
    new Set(r.focus.map(f => f.name)).size === r.focus.length;
}

function qualityPanel(panel, generation) {
  if (!valid(panel?.generation) || panel.generation > generation) return null;
  const fields = [...outcomeFields, "missed"];
  const rows = qualityRows(panel.rows, "skill", panelSkills, fields,
    row => fields.reduce((sum, key) => sum + row[key], 0) === 6);
  // A fixed set of 90 starts is needed for a fair generation comparison.
  return rows.length === sizes.length * panelSkills.length ? { generation: panel.generation, rows } : null;
}

function validTransfer(r) {
  return r.guidedWon <= r.guided && r.independentWon <= r.independent &&
    r.selected + r.declined <= r.compared && r.beneficial <= r.situations &&
    r.airTouches <= r.airStarts && r.wallTouches <= r.wallStarts;
}

function practiceCheck(panel, generation, current = null) {
  const expected = 2 * checkSkills.length;
  if (!valid(panel?.generation) || !panel.generation || panel.generation > generation ||
      !Array.isArray(panel.rows) || panel.rows.length !== expected) return null;
  const fields = ["pairs", "cued", "uncued", "both", "cueOnly", "uncuedOnly", "neither"];
  const rows = qualityRows(panel.rows, "skill", checkSkills, fields, r =>
    r.size > 1 && r.pairs > 0 && r.cued === r.both + r.cueOnly && r.uncued === r.both + r.uncuedOnly &&
    r.pairs === r.both + r.cueOnly + r.uncuedOnly + r.neither &&
    (!current || current.rows.some(c => c.size === r.size && c.skill === r.skill && c.pairs === r.pairs)));
  return rows.length === expected ? { generation: panel.generation, rows } : null;
}

function qualityReport(data, generation) {
  if (!record(data)) return null;
  const quality = {};
  const outcomes = qualityTotals(data.outcomes, outcomeFields);
  if (outcomes) quality.outcomes = outcomes;
  const replay = qualityTotals(data.replay, ["rows", "downweighted", "pairs", "confirmed", "corrected"]);
  if (replay && replay.downweighted <= replay.rows && replay.pairs <= replay.rows &&
      replay.confirmed + replay.corrected <= replay.pairs) quality.replay = replay;
  const demos = qualityTotals(data.demonstrations, ["paths", "skills", "prerequisites"]);
  if (demos && demos.skills <= demos.paths) quality.demonstrations = demos;
  const league = qualityRows(data.league, "style", leagueStyles, ["wins", "draws", "losses"], () => true);
  if (league.length) quality.league = league;
  const joint = qualityRows(data.joint, null, [null], ["attempts", "received"], validPass, passDetails);
  if (joint.length) quality.joint = joint;
  const plays = qualityRows(data.plays, null, [null],
    ["starts", "controlled", "advanced", "assisted", "shots", "goals"], validPlay, playDetails);
  if (plays.length) quality.plays = plays;
  const curriculum = qualityRows(data.curriculum, null, [null],
    ["anchors", "retries", "changed", "resolved", "reviews", "retained", "unmatched"], validCurriculum,
    r => ({ ...(r.setbacks === undefined ? {} : counts(r, ["setbacks", "paired", "corrected"])),
      focus: r.focus.map(({ name, reason, weight, attempts, recent }) => ({ name, reason, weight, attempts, recent })) }));
  if (curriculum.length) quality.curriculum = curriculum;
  const { buttons } = data;
  if (valid(buttons?.generation) && buttons.generation <= generation) {
    const rows = qualityRows(buttons.rows, "button", ["jump", "boost", "powerslide"],
      ["observed", "active", "predicted", "matched", "starts", "timed", "predictedStarts"],
      validButton, r => r.near === undefined ? {} : counts(r, ["near", "falseStarts"]));
    if (rows.length) quality.buttons = { generation: buttons.generation, rows };
  }
  const panel = data.panel?.version === 1 && qualityPanel(data.panel, generation);
  if (panel) quality.panel = { ...panel, previous: qualityPanel(data.panel.previous, panel.generation - 1) };
  const transfer = qualityRows(data.transfer, null, [null], transferFields, validTransfer);
  if (transfer.length) quality.transfer = transfer;
  const check = data.practiceCheck?.version === 1 && practiceCheck(data.practiceCheck, generation);
  if (check) quality.practiceCheck = { ...check,
    previous: practiceCheck(data.practiceCheck.previous, check.generation - 1, check) };
  return Object.keys(quality).length ? quality : null;
}

function neural(data) {
  const { pid, updated, phase, device, rate, validation, champion, generation } = data;
  if (!valid(pid) || !pid || !valid(updated) || !Number.isFinite(new Date(updated).getTime()) ||
      !["warming", "learning", "testing", "paused", "waiting", "error"].includes(phase) ||
      !["cpu", "cuda"].includes(device) || !neuralCounters.every((key) => valid(data[key])) ||
      !Number.isFinite(rate) || rate < 0 || !Array.isArray(data.skills)) return null;
  const skills = [];
  for (const name of neuralSkills) {
    const row = data.skills.find((item) => item?.name === name);
    if (valid(row?.attempts) && valid(row.successes) && row.successes <= row.attempts)
      skills.push({ name, attempts: row.attempts, successes: row.successes });
  }
  const drills = practiceDrills(data.drills);
  const timing = neuralTiming(data.timing);
  const gpu = gpuPractice(data.gpuPractice, ["branches", "used", "batches"]);
  const gpuTeam = gpuPractice(data.gpuTeam, ["worlds", "steps", "lessons"]);
  const library = libraryPass(data.library);
  const stability = matchPractice(data.stability, generation);
  const lessons = matchLessons(data.matchLessons);
  const sparring = sparringReport(data.sparring);
  const pace = paceReport(data.pace);
  const positioning = positioningReport(data.positioning);
  const focus = trainingFocus(data.focus);
  const retention = focus?.gameplay && retentionReport(data.retention);
  const attackPlay = attackPlayReport(data.attackPlay);
  const network = networkSample(data.network, generation);
  const intent = movementForecast(data.intent);
  const quality = qualityReport(data.quality, generation);
  const { trainingRevision, revisionStart } = data;
  const champions = {};
  if (record(data.champions)) {
    for (const size of sizes) {
      const gen = data.champions[size];
      if (valid(gen) && gen && gen <= generation) champions[size] = gen;
    }
  }
  return { pid, metrics: {
    updated, phase, device, rate, ...counts(data, neuralCounters), skills,
    ...(data.neuralOnly === true && { neuralOnly: true }),
    ...(quality && { quality }),
    ...(drills.length && { drills }),
    ...(timing && { timing }),
    ...(gpu && { gpuPractice: gpu }),
    ...(gpuTeam && { gpuTeam }),
    ...(stability && { stability }),
    ...(lessons && { matchLessons: lessons }),
    ...(sparring && { sparring }),
    ...(pace && { pace }),
    ...(positioning && { positioning }),
    ...(network && { network }),
    ...(focus && { focus }),
    ...(retention && { retention }),
    ...(attackPlay && { attackPlay }),
    ...(library && { library }),
    ...(intent && { intent }),
    ...(valid(data.teamSteps) && data.teamSteps <= data.steps && { teamSteps: data.teamSteps }),
    ...(valid(trainingRevision) && trainingRevision > 0 && { trainingRevision }),
    ...(valid(data.demonstrated) && { demonstrated: data.demonstrated }),
    ...(valid(revisionStart) && revisionStart > 0 && revisionStart <= generation + 1 && { revisionStart }),
    validation: Number.isFinite(validation) && validation >= 0 && validation <= 1 ? validation : null,
    champion: valid(champion) && champion > 0 && champion <= generation ? champion : null,
    ...(record(data.champions) && { champions }),
    assessment: neuralAssessment(data.assessment, generation),
  } };
}

function comparison({ accepted, before, after }) {
  for (const row of [before, after]) {
    if (!record(row) || !trials.every((key) => valid(row[key]))) return null;
    if (!row.drills || row.scored + row.conceded > row.drills || row.with_touch > row.drills) return null;
  }
  if (typeof accepted !== "boolean" || before.drills !== after.drills) return null;
  return { accepted, before: counts(before, trials), after: counts(after, trials) };
}

function generations({ benchmark, rows }) {
  if (benchmark !== 1 || !Array.isArray(rows)) return [];
  const history = [];
  for (const row of rows) {
    if (!record(row?.by_mode) || !valid(row.at) || !valid(row.generation) ||
        row.generation <= (history.at(-1)?.generation ?? 0)) continue;
    const date = new Date(row.at);
    if (!Number.isFinite(date.getTime())) continue;
    const byMode = [];
    for (const size of sizes) {
      const mode = row.by_mode[size];
      if (!record(mode) || typeof mode.timing !== "boolean") break;
      const result = comparison({ accepted: mode.accepted, before: mode.current, after: mode.next });
      if (!result || result.before.drills !== 96) break;
      const pair = { size, current: result.before, next: result.after, accepted: result.accepted, timing: mode.timing };
      if (valid(mode.better) && valid(mode.worse) && mode.better + mode.worse <= result.before.drills) {
        pair.better = mode.better;
        pair.worse = mode.worse;
      }
      byMode.push(pair);
    }
    // Omitting a mode would change the mix of plays in the combined benchmark.
    if (byMode.length === sizes.length) {
      const entry = { generation: row.generation, updated: date.toISOString(), byMode };
      if (valid(row.elapsedMs) && row.elapsedMs > 0) entry.elapsedMs = row.elapsedMs;
      history.push(entry);
    }
  }
  return history.slice(-1000);
}

function evaluation(data, updated) {
  if (data.by_mode === undefined) {
    const result = comparison(data);
    return result && { updated, ...result };
  }
  if (!record(data.by_mode)) return null;
  const byMode = [];
  for (const size of sizes) {
    const row = data.by_mode[size];
    const result = record(row) && comparison(row);
    if (!result) continue;
    const skills = record(row.skills) && comparison(row.skills);
    if (skills) result.skills = skills;
    byMode.push({ size, ...result });
  }
  return byMode.length ? { updated, byMode } : null;
}

// Check new snapshots every scan, including scans with no Companion activity.
// Cache only the projected metrics. A missing or unreadable file affects just its own panel.
export function practiceReader(studyRoot, alive) {
  const folder = path.join(path.dirname(studyRoot), "Norm Practice");
  const cache = new Map();
  const versions = builds();
  function read(name, project) {
    try {
      const file = path.join(folder, name + ".json");
      const stat = fs.statSync(file, { throwIfNoEntry: false });
      if (!stat?.isFile() || !stat.size || stat.size > 2_000_000) return null;
      const stamp = [stat.ino, stat.mtimeMs, stat.size].join("/");
      if (cache.get(name)?.stamp === stamp) return cache.get(name).metrics;
      const bytes = fs.readFileSync(file);
      const data = JSON.parse(bytes.toString("utf8"));
      // The evaluator also archives its unwrapped assessment independently of the trainer.
      const archived = name === "neural/last-result" && record(data) && data.version === undefined;
      const league = name === "competitive/status" && data?.version === 2 && data.league === true;
      const metrics = data?.version === 1 || archived || league ? project(data, stat.mtime.toISOString(), bytes) : null;
      cache.set(name, { stamp, metrics });
      return metrics;
    } catch {
      return null;
    }
  }

  function readPid(file) {
    try {
      const lock = path.join(folder, file);
      const stat = fs.statSync(lock, { throwIfNoEntry: false });
      if (!stat?.isFile() || stat.size > 32) return null;
      const pid = fs.readFileSync(lock, "utf8").trim();
      return /^[1-9]\d*$/.test(pid) && valid(Number(pid)) ? Number(pid) : null;
    } catch {
      return null;
    }
  }

  function replaySnapshot(data, updated, bytes) {
    const metrics = replays(data, updated);
    return metrics && { metrics, hash: createHash("sha256").update(bytes).digest("hex") };
  }
  return () => {
    if (fs.existsSync(path.join(folder, "academy", "enabled"))) {
      const archive = academyPractice(read("academy/status", academySnapshot),
        fs.existsSync(path.join(folder, "academy", "paused")), alive);
      if (completedAcademy(archive.academy) && fs.existsSync(path.join(folder, "match", "enabled"))) {
        let play = read("match/play-status", matchPlaySnapshot);
        // An already running LAN watcher may only relay the generation.
        // Keep its ownership checks. Add metadata from the matching live driver.
        if (play?.phase === "playing" && play.generation > 0 &&
            (!play.controlMode || (play.controlMode === "learner" && !play.autonomous))) {
          const driver = read("match/playing", row => matchPlaySnapshot({ ...row, phase: "playing" }));
          if (driver?.controlMode && driver.generation === play.generation && alive(driver.pid) &&
              (!play.controlMode || (driver.controlMode === play.controlMode && driver.autonomous &&
                driver.controlUpdates === play.controlUpdates && driver.foundationGeneration === play.foundationGeneration)) &&
              Math.abs(driver.updated - play.updated) < 10000 && Math.abs(Date.now() - driver.updated) < 10000)
            play = { ...play, controlMode: driver.controlMode, controlUpdates: driver.controlUpdates,
              foundationGeneration: driver.foundationGeneration, autonomous: driver.autonomous };
        }
        const training = matchTraining(archive, read("match/status", matchSnapshot),
          fs.existsSync(path.join(folder, "match", "paused")), alive, play);
        // Lifetime driving time survives the LAN process and its short-lived heartbeat.
        const lanMs = read("match/lan-playtime", row => valid(row.activeMs) ? row.activeMs : null);
        if (lanMs !== null) training.match.lanPlayMs = lanMs;
        training.competitive = competitiveTraining(read("competitive/status", competitiveSnapshot),
          fs.existsSync(path.join(folder, "competitive", "paused")),
          fs.existsSync(path.join(folder, "competitive", "enabled")), alive);
        const saved = historicWindows(read("match/performance-baselines", row => row),
          training.match.freedom?.matchPlay);
        if (saved) training.match.baselines = saved;
        return training;
      }
      return archive;
    }
    // A promotion or a process exit can change status without another driver write.
    const challenger = read("neural/status", neural);
    const trainer = challenger && { ...challenger.metrics, active: alive(challenger.pid) };
    // Leave archived rule-based results on disk. In particular, avoid sending
    // a thousand retired comparisons on every one-second dashboard update.
    const archived = trainer?.neuralOnly === true;
    const accepted = archived ? null : read("validated", simulation);
    const training = archived ? null : read("training", simulation);
    const loaded = archived ? null : read("driver", driver);
    const receipt = read("runtime", runtimeReceipt);
    const runtime = receipt && alive(receipt.pid) ? receipt : null;
    const current = loaded && (!runtime || loaded.pid === runtime.pid) && alive(loaded.pid) ? loaded : null;
    const live = latest(read("matches", matches), read("live", telemetry), runtime ?? loaded, alive);
    const replay = archived ? null : read("replays", replaySnapshot);
    const progress = archived ? null : read("batch", batch);
    if (trainer) {
      const gameplay = read("neural/gameplay", competitiveGameplay);
      if (gameplay && gameplay.pid === challenger.pid && gameplay.metrics.updates <= trainer.generation) {
        const age = Date.now() - gameplay.metrics.updated;
        trainer.gameplay = { ...gameplay.metrics, active: age >= -500 && age < 120_000 && trainer.active };
      }
      const completed = read("neural/last-result", previousAssessment);
      if (completed && completed.generation <= trainer.generation) {
        const { skills, ...previous } = completed;
        if (!trainer.assessment || (trainer.assessment.passed === null && previous.generation < trainer.assessment.generation))
          trainer.previous = previous;
        if (skills.length) trainer.lastSkills = { generation: previous.generation, skills };
      }
    }
    const pid = readPid("replays.pid");
    const watching = pid !== null && alive(pid);
    return {
      ...(replay?.metrics ?? { library: 0, local: 0, updated: null, modes: [] }),
      versions: versions(runtime, current, accepted, replay?.hash),
      watching,
      paused: fs.existsSync(path.join(folder, "training.paused")),
      stopping: watching && fs.existsSync(path.join(folder, "replays.stop")),
      continuous: watching && readPid("continuous.pid") === pid,
      neural: trainer,
      neuralLive: neuralLive(read("neural/live", neuralReceipt), runtime ?? current, alive),
      training: training?.metrics ?? null,
      validated: accepted?.metrics ?? null,
      matches: live?.metrics ?? null,
      skills: archived ? null : skillReport(training, live, accepted),
      evaluation: archived ? null : read("evaluation", evaluation),
      generations: archived ? [] : read("generations", generations) ?? [],
      driver: loaded && {
        ...loaded.metrics,
        active: !!current,
        current:
          loaded.revision === accepted?.revision &&
          loaded.metrics.drills === accepted.metrics.drills &&
          loaded.metrics.updates === accepted.metrics.updates,
      },
      batch: progress && alive(progress.pid) ? progress.metrics : null,
    };
  };
}
