// Publish lesson measurements and one simulation trace. PID, paths, arbitrary
// diagnostics and checkpoint data must stay out of the local page.
const count = n => Number.isSafeInteger(n) && n >= 0;
const bounded = (n, limit) => Number.isFinite(n) && Math.abs(n) <= limit;
const validCounts = (passed, total) => count(passed) && count(total) && total > 0 && passed <= total;
const measurement = n => Number.isFinite(n) && n >= 0;
const date = text => typeof text === "string" && Number.isFinite(Date.parse(text))
  ? new Date(text).toISOString() : null;
const activePhases = ["starting", "learning", "exam"];
// Kept in sync with practice/academy_curriculum.py by the launcher tests.
export const drivingLevels = 7;

function curriculum(course) {
  if (!course || !count(course.levels) || course.levels > 12 ||
      !count(course.level) || !course.level || course.level > course.levels)
    return null;
  const label = (s, limit) => typeof s === "string" && s.length <= limit &&
    /^[\p{L}\p{N}][\p{L}\p{N} .,'’()+%°×–—/-]*$/u.test(s) ? s : "";
  const name = row => label(row.name, 64) || "Level " + row.level;
  const { level, radius, accuracy, timeLimit, allowance, successes, needed,
    practiceRadius, practiceAllowance } = course;
  const slack = n => (level === 1 && n === null) || (Number.isFinite(n) && n >= 0);
  if (![radius, accuracy, timeLimit, practiceRadius].every(n => Number.isFinite(n) && n > 0) ||
      !slack(allowance) || !slack(practiceAllowance) || !count(successes) || !count(needed) ||
      (!needed && level !== 1))
    return null;
  function results(rows, retention) {
    const seen = new Set(), out = [];
    if (!Array.isArray(rows) || rows.length > level) return [];
    for (const row of rows) {
      if (!count(row?.level) || !row.level || row.level > level || seen.has(row.level) ||
          !validCounts(row.passed, row.total)) return [];
      seen.add(row.level);
      const item = { level: row.level, name: name(row), passed: row.passed, total: row.total };
      if (retention) {
        if (row.level === level || typeof row.qualified !== "boolean") return [];
        item.qualified = row.qualified;
      } else {
        if (!count(row.generation)) return [];
        item.generation = row.generation;
        for (const key of ["miss", "p95", "radius", "maxSpeed"])
          if (measurement(row[key])) item[key] = row[key];
      }
      out.push(item);
    }
    return out;
  }
  const target = {
    // Prior passes remain valid. Re-enable progression when a newer lesson
    // adds levels beyond the last checkpoint's original finish line.
    level, levels: Math.max(course.levels, drivingLevels), name: name(course),
    description: label(course.description, 256),
    radius, accuracy, timeLimit, allowance, successes, needed, practiceRadius, practiceAllowance,
    cleared: results(course.cleared, false), retention: results(course.retention, true),
  };
  for (const key of ["maxSpeed", "practiceSpeed", "practiceAccuracy"])
    if (measurement(course[key])) target[key] = course[key];
  for (const key of ["tail", "practiceTail"])
    if (course[key] === null || measurement(course[key])) target[key] = course[key];
  for (const key of ["overall", "direction"])
    if (measurement(course[key]) && course[key] > 0 && course[key] <= 1) target[key] = course[key];
  if (Array.isArray(course.graduation) && course.graduation.length <= 3) {
    const rows = course.graduation.map(score);
    target.graduation = rows.every(row => typeof row?.qualified === "boolean") ? rows : [];
  }
  return target;
}

function score(row) {
  if (!row || !validCounts(row.passed, row.total)) return null;
  const groups = {};
  let successes = 0, attempts = 0;
  for (const name of ["straight", "turn", "reverse"]) {
    const pair = row.groups?.[name];
    if (!Array.isArray(pair) || pair.length !== 2 || !validCounts(...pair)) return null;
    groups[name] = pair;
    successes += pair[0];
    attempts += pair[1];
  }
  if (successes !== row.passed || attempts !== row.total) return null;
  const measured = n => successes && measurement(n) ? n : null;
  const result = { passed: successes, total: attempts, groups, seconds: measured(row.seconds), miss: measured(row.miss) };
  if (row.p95 === null || measurement(row.p95)) result.p95 = measured(row.p95);
  if (row.worst === null || measurement(row.worst)) result.worst = measured(row.worst);
  if (count(row.insideLate) && row.insideLate <= attempts - successes) result.insideLate = row.insideLate;
  if (measurement(row.timeBudget)) result.timeBudget = row.timeBudget;
  if (typeof row.qualified === "boolean") result.qualified = row.qualified;
  return result;
}

function trace(row) {
  const target = pair => Array.isArray(pair) && pair.length === 2 && pair.every(n => bounded(n, 6000));
  if (!row || typeof row.passed !== "boolean" || !target(row.target) ||
      !Array.isArray(row.frames) || !row.frames.length || row.frames.length > 600) return null;
  for (const frame of row.frames) {
    if (!Array.isArray(frame) || frame.length !== 6) return null;
    const [x, y, yaw, throttle, steer, speed] = frame;
    if (!bounded(x, 6000) || !bounded(y, 6000) || !bounded(yaw, 7) ||
        !bounded(throttle, 1) || !bounded(steer, 1) || !bounded(speed, 2400) || speed < 0) return null;
  }
  const result = { passed: row.passed, target: row.target, frames: row.frames };
  if (row.targets !== undefined) {
    if (!Array.isArray(row.targets) || !row.targets.length || row.targets.length > row.frames.length) return null;
    let previous = -1;
    for (const change of row.targets) {
      if (!Array.isArray(change) || change.length !== 3 || !count(change[0]) ||
          change[0] <= previous || (previous === -1 && change[0] !== 0) ||
          change[0] >= row.frames.length || !target(change.slice(1))) return null;
      previous = change[0];
    }
    result.targets = row.targets;
  } else if (row.initialTarget !== undefined || row.retargetFrame !== undefined) {
    if (!target(row.initialTarget) || !count(row.retargetFrame) || row.retargetFrame === 0 ||
        row.retargetFrame >= row.frames.length) return null;
    result.initialTarget = row.initialTarget;
    result.retargetFrame = row.retargetFrame;
  }
  return result;
}

export function academySnapshot(row) {
  if (row.skill !== "Ground driving" || !count(row.pid) || !row.pid || !date(row.updatedAt) ||
      ![...activePhases, "paused", "mastered", "error"].includes(row.phase)) return null;
  const counters = {};
  for (const key of ["generation", "steps", "examples", "attempts", "batchSize", "bestGeneration"])
    counters[key] = count(row[key]) ? row[key] : 0;
  const history = [];
  if (Array.isArray(row.history)) {
    for (const item of row.history.slice(-100)) {
      if (count(item?.generation) && item.generation <= counters.generation &&
          item.generation > (history.at(-1)?.generation ?? -1) && validCounts(item.passed, item.total))
        history.push({ generation: item.generation, passed: item.passed, total: item.total });
    }
  }
  const exams = Array.isArray(row.exams) ? row.exams.slice(0, 3).map(score) : [];
  const course = curriculum(row.curriculum);
  return {
    pid: row.pid,
    metrics: {
      version: 1, skill: row.skill, phase: row.phase,
      ...(course && { curriculum: course }),
      updatedAt: date(row.updatedAt), startedAt: date(row.startedAt), ...counters,
      gpu: typeof row.gpu === "string" && /^[\w ().+-]{1,96}$/.test(row.gpu) ? row.gpu : "",
      examplesPerSecond: Number.isFinite(row.examplesPerSecond) && row.examplesPerSecond > 0
        ? row.examplesPerSecond : 0,
      baseline: score(row.baseline), blind: score(row.blind), teacher: score(row.teacher),
      current: score(row.current), best: score(row.best),
      history, exams: exams.every(Boolean) ? exams : [], trace: trace(row.trace),
      ...(row.phase === "error" && { error: "Trainer interrupted. Check academy.log." }),
    },
  };
}

export function academyPractice(snapshot, paused, alive) {
  const lesson = snapshot?.metrics ?? {
    skill: "Ground driving", phase: paused ? "paused" : "starting", history: [], exams: [],
  };
  const age = Date.now() - Date.parse(lesson.updatedAt);
  const watching = activePhases.includes(lesson.phase) && age >= -1000 && age < 120_000 && alive(snapshot.pid);
  return {
    academy: { ...lesson, active: watching },
    watching, continuous: watching, stopping: paused && watching, paused: paused || lesson.phase === "paused",
    library: 0, local: 0, updated: null, modes: [],
    neural: null, neuralLive: null, training: null, validated: null, matches: null,
  };
}
