// Project only the local, aggregate outcomes. Internal errors, paths, model
// files, process ids and per-attempt training data stay off the dashboard.
import { watchSkills } from "./practice-skills.mjs";

const original = new Set(["driving", ...watchSkills]);
const areas = new Set(["kickoff", "defense", "challenge", "boost", "dribble", "shooting", "aerial", "passing"]);
const runningPhases = ["starting", "learning", "placement", "exam", "retention"];
const count = n => Number.isSafeInteger(n) && n >= 0;
const rate = n => Number.isFinite(n) && n > 0 && n <= 1;
const record = value => !!value && typeof value === "object" && !Array.isArray(value);
const label = text => typeof text === "string" && text.length <= 140 &&
  /^[\p{L}\p{N}][\p{L}\p{N}(),. %°'’+·×<>=≤≥:/&!?–—_-]*$/u.test(text) &&
  !text.replace(/(?<=\d)\/(?=\d)|uu\/s/gi, "").includes("/");

function sample(row, exam = false) {
  if (!record(row)) return null;
  const { passed, total, requiredRate, needed, qualified } = row;
  if (!count(total) || !count(passed) || passed > total || !record(row.checks) || !record(row.modes)) return null;
  const entries = Object.entries(row.checks);
  if (entries.length > 24 || !entries.every(([key, n]) => label(key) && count(n) && n <= total)) return null;
  const modes = {};
  let attempts = 0, successes = 0;
  for (const [key, group] of Object.entries(row.modes)) {
    if (!["1", "2", "3"].includes(key) || !count(group?.total) || !count(group.passed) ||
        group.passed > group.total) return null;
    modes[key] = { passed: group.passed, total: group.total };
    attempts += group.total;
    successes += group.passed;
  }
  if (attempts !== total || successes !== passed) return null;
  const result = { passed, total, modes, checks: Object.fromEntries(entries) };
  if (exam) {
    if (!count(needed) || !needed || needed < total || !rate(requiredRate) ||
        ![null, true, false].includes(qualified) || (qualified && (total < needed || passed < requiredRate * total))) return null;
    Object.assign(result, { requiredRate, needed, qualified });
    if (count(row.tier) && row.tier >= 1 && row.tier <= 7) result.tier = row.tier;
    if (count(row.update)) result.update = row.update;
  }
  return result;
}

function skill(row) {
  if (!record(row)) return null;
  const { area, name, tier, delayMs, qualified, attempts, passed, requiredRate, windowSize } = row;
  if (!areas.has(area) || !label(name) || !count(tier) || tier < 1 || tier > 7 ||
      !count(delayMs) || delayMs > 400 || typeof qualified !== "boolean" ||
      !count(attempts) || !count(passed) || passed > attempts || !rate(requiredRate) ||
      !count(windowSize) || !windowSize) return null;
  const recent = sample(row.recent);
  if (!recent || recent.total > windowSize) return null;
  const modes = area === "passing" ? [2, 3] : [1, 2, 3];
  const focusMode = modes.includes(row.focusMode) ? row.focusMode : null;
  return { area, name, tier, delayMs, qualified, attempts, passed, requiredRate, windowSize, recent, focusMode,
    gpuStarts: count(row.gpuStarts) ? row.gpuStarts : 0, lastPlacement: sample(row.lastPlacement, true),
    placement: sample(row.placement, true), exam: sample(row.exam, true), retention: sample(row.retention, true) };
}

function gpuPractice(row) {
  if (!record(row) || typeof row.enabled !== "boolean") return null;
  const { enabled, fields, starts, decisions, updates, seconds, mode } = row;
  // Never forward the trainer's failure reason, which can include a local path.
  if (![fields, starts, decisions, updates].every(count) || !Number.isFinite(seconds) ||
      seconds < 0 || (enabled && !fields) || ![1, 2, 3, 0, null].includes(mode)) return null;
  const gpu = { enabled, fields, starts, decisions, updates, seconds, mode: mode || null };
  if (row.continuous === true && enabled) {
    gpu.continuous = true;
    for (const key of ["duringTests", "moveOffered", "moveChosen", "launchChosen", "moveUpdates", "acceptedSequences"])
      if (count(row[key])) gpu[key] = row[key];
    if (Number.isFinite(row.startsPerSecond) && row.startsPerSecond >= 0) gpu.startsPerSecond = row.startsPerSecond;
  }
  return gpu;
}

export function competitiveSnapshot(row) {
  if (!record(row) || row.version !== 1 || !count(row.pid) || !row.pid ||
      ![...runningPhases, "paused", "complete", "review", "error"].includes(row.phase) ||
      typeof row.updatedAt !== "string" || !Number.isFinite(Date.parse(row.updatedAt))) return null;
  const { phase, updatedAt, parentGeneration, updates, attempts, active, workers, certificates } = row;
  const metrics = { phase, updatedAt };
  if (Array.isArray(row.skills) && row.skills.length === areas.size && count(parentGeneration) &&
      count(updates) && count(attempts) && count(workers) && count(certificates)) {
    const skills = row.skills.map(skill);
    if (skills.every(Boolean) && new Set(skills.map(s => s.area)).size === areas.size &&
        (areas.has(active) || (active === null && skills.every(s => s.qualified)))) {
      Object.assign(metrics, { parentGeneration, updates, attempts, active, workers, certificates, skills });
      if (areas.has(row.assessing)) metrics.assessing = row.assessing;
      for (const key of ["testingUpdate", "qualifiedUpdate"])
        if (count(row[key]) && row[key] <= updates) metrics[key] = row[key];
      if (count(row.testedStarts)) metrics.testedStarts = row.testedStarts;
      if (count(row.decisions)) metrics.decisions = row.decisions;
      if (Number.isFinite(row.lastBatchSeconds) && row.lastBatchSeconds > 0 && row.lastBatchSeconds < 3600)
        metrics.lastBatchSeconds = row.lastBatchSeconds;
      if (label(row.device)) metrics.device = row.device;
      const gpu = gpuPractice(row.gpuPractice);
      if (gpu) metrics.gpuPractice = gpu;
      const audit = row.mechanical;
      if (count(audit?.total) && count(audit.checked) && audit.checked <= audit.total &&
          Array.isArray(audit.failed) && audit.failed.length <= audit.checked + 1 && audit.failed.every(id => original.has(id))) {
        metrics.mechanical = { checked: audit.checked, total: audit.total, failed: audit.failed.slice() };
        const { lastSkill, lastTest, lastPassed, lastTotal, lastQualified } = audit;
        if (original.has(lastSkill) && [1, 2, 3].includes(lastTest) && count(lastPassed) &&
            count(lastTotal) && lastTotal && lastPassed <= lastTotal && typeof lastQualified === "boolean")
          Object.assign(metrics.mechanical, { lastSkill, lastTest, lastPassed, lastTotal, lastQualified });
      }
    }
  }
  // Keep the stop control available during startup and if the details cannot
  // be validated. Never infer a pass from incomplete results.
  return { pid: row.pid, metrics };
}

export function competitiveTraining(snapshot, paused, enabled, alive, now = Date.now()) {
  const metrics = snapshot?.metrics ?? { phase: "idle" };
  const age = now - Date.parse(metrics.updatedAt);
  const running = runningPhases.includes(metrics.phase) && age >= -1000 && age < 120000 && alive(snapshot.pid);
  return { ...metrics, enabled, running, paused: paused || metrics.phase === "paused", stopping: running && paused };
}
