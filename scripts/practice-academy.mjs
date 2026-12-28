// Publish lesson measurements and bounded simulation traces. PID, paths, arbitrary
// diagnostics and checkpoint data must stay out of the local page.
import { watchSkills } from "./practice-skills.mjs";

const count = n => Number.isSafeInteger(n) && n >= 0;
const bounded = (n, limit) => Number.isFinite(n) && Math.abs(n) <= limit;
const validCounts = (passed, total) => count(passed) && count(total) && total > 0 && passed <= total;
const measurement = n => Number.isFinite(n) && n >= 0;
const date = text => typeof text === "string" && Number.isFinite(Date.parse(text))
  ? new Date(text).toISOString() : null;
const activePhases = ["starting", "learning", "exam"];
// Kept in sync with practice/academy_curriculum.py by the launcher tests.
export const drivingLevels = 7;

const label = (s, limit) => typeof s === "string" && s.length <= limit &&
  /^[\p{L}\p{N}][\p{L}\p{N} .,'’()+%°×–—/&≤≥:-]*$/u.test(s) ? s : "";

function roadmap(plan, skill) {
  if (!Array.isArray(plan?.lessons) || plan.lessons.length !== watchSkills.length + 1 ||
      plan.lessons[0]?.id !== "driving" || !Array.isArray(plan.completed) ||
      plan.completed.length > plan.lessons.length ||
      plan.finished !== (plan.completed.length === plan.lessons.length)) return null;
  const { active, finished, completed } = plan;
  const available = new Set(["driving", ...watchSkills]);
  const lessons = [];
  for (const item of plan.lessons) {
    if (!available.delete(item?.id) || !label(item.name, 64) || !label(item.category, 64) ||
        !label(item.metric, 256) || !label(item.units, 32)) return null;
    const { id, name, category, metric, units } = item;
    lessons.push({ id, name, category, metric, units });
  }
  const current = lessons[finished ? lessons.length - 1 : completed.length];
  if (current.id !== active || current.name !== skill ||
      completed.some((id, index) => id !== lessons[index].id)) return null;
  return { active, finished, completed, lessons };
}

function curriculum(course, driving, generation, project) {
  if (!course || !count(course.levels) || course.levels > 12 ||
      !count(course.level) || !course.level || course.level > course.levels)
    return null;
  const name = row => label(row.name, 64) || "Level " + row.level;
  const { level, radius, accuracy, timeLimit, allowance, successes, needed,
    practiceRadius, practiceAllowance } = course;
  const slack = n => ((!driving || level === 1) && n === null) || measurement(n);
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
        if (row.groups !== undefined) {
          const measured = project(row);
          if (!measured) return [];
          Object.assign(item, measured);
        }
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
    const rows = course.graduation.map(project);
    target.graduation = rows.every(row => typeof row?.qualified === "boolean") ? rows : [];
  }
  const correction = correctivePractice(course.correction, target, project, generation);
  if (correction) target.correction = correction;
  return target;
}

const mechanicsGroups = ["standard", "varied", "pressure"];
const requirements = ["completion", "precision", "speed", "efficiency", "stability"];

function score(row, skill) {
  if (!row || !validCounts(row.passed, row.total)) return null;
  const driving = skill === "driving";
  const groups = {};
  let successes = 0, attempts = 0;
  for (const name of driving ? ["straight", "turn", "reverse"] : mechanicsGroups) {
    const pair = row.groups?.[name];
    if (!Array.isArray(pair) || pair.length !== 2 || !validCounts(...pair)) return null;
    groups[name] = pair;
    successes += pair[0];
    attempts += pair[1];
  }
  if (successes !== row.passed || attempts !== row.total) return null;
  const measured = n => successes && measurement(n) ? n : null;
  const result = { passed: successes, total: attempts, groups, seconds: measured(row.seconds), miss: measured(row.miss) };
  if (skill === "wave_dash" && row.starts) {
    // A second breakdown of the same starts, independent of scenario difficulty.
    const { ground, airborne } = row.starts;
    if ([ground, airborne].every(pair => Array.isArray(pair) && pair.length === 2 && validCounts(...pair)) &&
        Math.abs(ground[1] - airborne[1]) <= 1 &&
        ground[0] + airborne[0] === successes && ground[1] + airborne[1] === attempts)
      result.starts = { ground, airborne };
  }
  if (row.proficiency !== undefined) {
    result.proficiency = {};
    for (const key of requirements) {
      const n = row.proficiency?.[key];
      if (!count(n) || n < successes || n > attempts || n > row.proficiency.completion) return null;
      result.proficiency[key] = n;
    }
  }
  if (row.p95 === null || measurement(row.p95)) result.p95 = measured(row.p95);
  if (row.worst === null || measurement(row.worst)) result.worst = measured(row.worst);
  if (count(row.insideLate) && row.insideLate <= attempts - (result.proficiency?.completion ?? successes))
    result.insideLate = row.insideLate;
  if (driving && count(row.holdRestarts) && row.holdRestarts <= attempts)
    result.holdRestarts = row.holdRestarts;
  if (driving && count(row.shortHolds) && row.shortHolds <= result.insideLate)
    result.shortHolds = row.shortHolds;
  if (measurement(row.timeBudget)) result.timeBudget = row.timeBudget;
  if (typeof row.qualified === "boolean") result.qualified = row.qualified;
  return result;
}

// Allow comparison signs in drill descriptions only as numeric operators.
// These labels never contain HTML, source paths or multiline diagnostics.
function executionLabel(text, limit) {
  return typeof text === "string" && text.length <= limit &&
    /^[\p{L}\p{N}][\p{L}\p{N} .,'’()+%°×–—/≤≥·−|<>-]*$/u.test(text) && !/[<>](?! ?[−-]?\d)/u.test(text);
}

function executionQuality(data, current, course) {
  if (!data || !current?.proficiency || !course || !(current.timeBudget > 0)) return null;
  const { minimum, difficulty, checks, averages } = data;
  if (!measurement(minimum) || minimum < .25 || minimum > .5 ||
      !Array.isArray(difficulty) || difficulty.length !== 2 ||
      !difficulty.every(measurement) || difficulty[0] > difficulty[1] || difficulty[1] > 1 ||
      !Array.isArray(checks) || !checks.length || checks.length > 14 ||
      !averages || typeof averages !== "object" || Array.isArray(averages)) return null;
  const rows = [], means = {};
  for (const row of checks) {
    if (!executionLabel(row?.target, 160) || rows.some(item => item.target === row.target) ||
        !validCounts(row.passed, current.total) || !count(row.unreached) ||
        !Array.isArray(row.misses) || row.misses.length > 14) return null;
    const { target, passed, unreached } = row, misses = [];
    let remaining = current.total - passed - unreached;
    for (const miss of row.misses) {
      if (!executionLabel(miss?.reason, 180) || misses.some(item => item.reason === miss.reason) ||
          !count(miss.count) || !miss.count || miss.count > remaining) return null;
      remaining -= miss.count;
      misses.push({ reason: miss.reason, count: miss.count });
    }
    if (remaining !== 0) return null;
    rows.push({ target, passed, unreached, misses });
  }
  // Only completed attempts can register a measured miss on a quality gate.
  for (const key of ["precision", "speed", "efficiency", "stability"]) {
    const value = averages[key];
    if (current.proficiency[key] === current.proficiency.completion) {
      if (value !== undefined) return null;
      continue;
    }
    if (!measurement(value) || (key === "precision" ? value < course.radius :
      key === "speed" ? value < current.timeBudget : value > minimum)) return null;
    means[key] = value;
  }
  return { minimum, difficulty, checks: rows, averages: means };
}

// A readiness check measures a practice policy. Never mix its scores into
// the frozen candidate's qualification exams or earlier-level retests.
function correctivePractice(row, course, project, generation) {
  if (!row || course.level !== course.levels) return null;
  const { active, level, misses, startedGeneration, practice, focused, target, checks, checking } = row;
  if (typeof active !== "boolean" || typeof checking !== "boolean" || (!active && checking) ||
      !count(level) || !level || level >= course.level || misses !== 2 ||
      !count(startedGeneration) || startedGeneration > generation ||
      !count(practice) || !count(focused) || focused > practice || !count(target) || !target || !count(checks))
    return null;
  // Driving alternates whole batches. Both halves must finish before testing.
  if ((checking || !active) && (focused < target || practice - focused < target)) return null;
  const mark = entry => {
    const result = project(entry);
    if (!result?.proficiency || result.total !== 300 || !(result.timeBudget > 0) ||
        Object.values(result.groups).some(([, n]) => n !== 100)) return null;
    return result;
  };
  const trigger = mark(row.trigger);
  if (trigger?.qualified !== false || row.trigger.level !== level) return null;
  const name = label(row.name, 64) || "Level " + level;
  const status = { active, level, name, misses, startedGeneration, practice, focused, target, checks, checking,
    trigger: { ...trigger, level, name } };
  if (!checks) return active && row.result == null && row.checkedGeneration == null ? status : null;
  const { checkedGeneration } = row;
  const result = mark(row.result);
  if (!count(checkedGeneration) || checks > checkedGeneration - startedGeneration || checkedGeneration > generation ||
      typeof result?.qualified !== "boolean" || active === result.qualified) return null;
  if (result.qualified && (checkedGeneration !== generation || result.passed < 294 ||
      Object.values(result.groups).some(([n]) => n < 98) || !(result.seconds > 0 && result.seconds <= result.timeBudget) ||
      ![result.miss, result.p95, result.worst, course.tail].every(measurement) ||
      result.miss > course.accuracy || result.p95 > course.tail || result.worst > course.radius)) return null;
  return { ...status, checkedGeneration, result };
}

// Retained scores describe the course at the time of the exam. A newly
// unlocked mechanic may use different groups and units from its predecessor.
function previousExam(row, suite, course, current) {
  if (!row || !course || !suite) return null;
  const { skill, level, generation, overall, direction, accuracy, tail, radius } = row;
  if ((skill !== suite.active && !suite.completed.includes(skill)) ||
      !count(generation) || generation > current || !count(level) || !level ||
      level > (skill === suite.active ? course.level : course.levels) ||
      ![overall, direction].every(n => measurement(n) && n > 0 && n <= 1) ||
      ![accuracy, tail, radius].every(n => measurement(n) && n > 0) || accuracy > tail || tail >= radius ||
      !Array.isArray(row.exams) || !row.exams.length || row.exams.length > 3 ||
      !Array.isArray(row.retention) || row.retention.length >= level ||
      !Array.isArray(row.graduation) || row.graduation.length > 3) return null;
  const project = entry => score(entry, skill);
  const exams = row.exams.map(project), graduation = row.graduation.map(project), retention = [];
  if (![...exams, ...graduation].every(item => typeof item?.qualified === "boolean")) return null;
  const seen = new Set();
  for (const check of row.retention) {
    const result = project(check);
    if (typeof result?.qualified !== "boolean" || !count(check.level) || !check.level ||
        check.level >= level || seen.has(check.level)) return null;
    seen.add(check.level);
    retention.push({ ...result, level: check.level, name: label(check.name, 64) || "Level " + check.level });
  }
  return { skill, level, generation, overall, direction, accuracy, tail, radius, exams, retention, graduation };
}

// Practice runs precede the weight update. Never carry their reward into a
// different generation or a newly unlocked level with the same generation ID.
function practiceReward(row, course, generation, driving) {
  if (!course || !generation || row?.level !== course.level || row.generation !== generation ||
      !validCounts(row.passed, row.attempts) || !count(row.comparisons) || row.comparisons > row.attempts ||
      !count(row.improved) || row.improved > row.comparisons ||
      !Number.isFinite(row.slope) || row.slope < 1 || row.slope > 2 ||
      !measurement(row.mean) || row.mean > 1) return null;
  const { level, attempts, passed, comparisons, improved, mean, slope } = row;
  const result = { level, generation, attempts, passed, comparisons, improved, mean, slope };
  if (row.profile !== undefined) {
    if (row.profile !== "controlled-stop" || !driving || level !== drivingLevels || level !== course.levels)
      return null;
    result.profile = row.profile;
  }
  // Failed runs only retain a quarter of their precision and efficiency points.
  const rate = passed / attempts, quality = rate + (1 - rate) / 4;
  const caps = { completion: (result.profile ? .6 : .4) * rate, precision: (result.profile ? .05 : .3) * quality,
    speed: .15 * rate, efficiency: .1 * quality, stability: (result.profile ? .1 : .05) * rate };
  let sum = 0;
  for (const [key, cap] of Object.entries(caps)) {
    if (!measurement(row[key]) || row[key] > cap + 1e-9) return null;
    result[key] = row[key];
    sum += row[key];
  }
  if (Math.abs(sum - mean) > 1e-9 || Math.abs(result.completion - caps.completion) > 1e-9)
    return null;
  // Optional training priorities are independent of the raw point totals.
  if (row.focus && typeof row.focus === "object" && !Array.isArray(row.focus)) {
    const entries = Object.keys(caps).map(key => [key, row.focus[key]]);
    if (entries.every(([, n]) => Number.isFinite(n) && n >= .1 && n <= .6) &&
        Math.abs(entries.reduce((total, [, n]) => total + n, 0) - 1) <= 1e-9)
      result.focus = Object.fromEntries(entries);
  }
  return result;
}

function practiceGuidance(row, course, generation) {
  if (!row || !course || row.level !== course.level || row.generation !== generation) return null;
  const { level, window, starts, passed, completed, alternatives, rescued, verified, stalled } = row;
  if (!validCounts(window, Math.min(30, generation)) || !window || !validCounts(completed, starts) ||
      !count(passed) || passed > completed || !validCounts(verified, starts) || verified < passed ||
      !count(alternatives) || alternatives > 6 * starts || !count(rescued) ||
      rescued > Math.min(alternatives, passed) || typeof stalled !== "boolean") return null;
  const { weakGroup, repairCount, reviewLevel, reviewStarts, reviewPassed } = row;
  const review = validCounts(reviewLevel, level - 1) && reviewLevel > 0 &&
    reviewStarts === 9 && validCounts(reviewPassed, reviewStarts);
  const targeted = stalled && mechanicsGroups.includes(weakGroup) && validCounts(repairCount, 8);
  return { level, generation, window, starts, passed, completed, alternatives, rescued, verified, stalled,
    ...(review && { reviewLevel, reviewStarts, reviewPassed }),
    ...(targeted && { weakGroup, repairCount }) };
}

function trainingSpeed(row, generation, driving) {
  if (!row || row.kind !== (driving ? undefined : "mechanics")) return null;
  const { generationsPerMinute, secondsPerGeneration, window, workers, updateSeconds, accepted, practicePerMinute } = row;
  if (!validCounts(accepted, window) || window > generation || !count(workers) || !workers || workers > 16 ||
      ![generationsPerMinute, secondsPerGeneration, updateSeconds].every(n => Number.isFinite(n) && n > 0) ||
      updateSeconds > secondsPerGeneration) return null;
  return { generationsPerMinute, secondsPerGeneration, window, workers, updateSeconds, accepted,
    ...(!driving && measurement(practicePerMinute) && practicePerMinute > 0 && { practicePerMinute }),
    ...(!driving && { kind: "mechanics" }) };
}

function trainingResources(row) {
  if (!row) return null;
  const { workers, practiceWorkers, evaluationWorkers, workerMiB, largestWorkerMiB, trainerMiB, restarts } = row;
  if (!validCounts(practiceWorkers, workers) || !validCounts(evaluationWorkers, workers) || workers > 16 ||
      ![workerMiB, largestWorkerMiB, trainerMiB, restarts].every(count) || largestWorkerMiB > workerMiB)
    return null;
  return { workers, practiceWorkers, evaluationWorkers, workerMiB, largestWorkerMiB, trainerMiB, restarts };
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

function replayPosition(row) {
  return bounded(row[0], 4500) && bounded(row[1], 6500) && bounded(row[2], 2400) && row[2] >= -100;
}

function replayBall(row) {
  return Array.isArray(row) && row.length === 3 && replayPosition(row);
}

// Outcomes describe different objectives. An upfield hit or a clearance
// can be successful without ever entering the opposing goal.
const goals = new Set([
  "ground", "chip_shoot", "redirect", "backboard", "double_touch", "triple_touch", "quad_touch",
  "ceiling_musty_double",
]);
const lanes = new Set([
  "direction", "aerial", "wall", "double_jump", "fast_aerial", "speed", "pathing", "boost",
  "car_control", "powerslide", "air_control", "air_dribble", "ground_air", "bounce_dribble",
  "flick", "flick_45", "flick_90", "delayed_flick", "musty_wall", "musty_ceiling",
  "wall_pinch", "ground_pinch", "ceiling_pinch", "flip_reset", "chain_reset",
]);
const clears = new Set([
  "defense", "low_boost_save", "squishy_save", "backboard_clear", "challenge", "fake_challenge",
  "reaction", "trajectory", "positioning", "pass_play",
]);

// Only known shot and approach outcomes can appear in a replay.
const shotReasons = new Set([
  "The ball went away from the attacking goal", "The ball went into the side wall or ceiling",
  "The shot was wide or hit a post", "The shot was high or hit the crossbar", "The shot was high",
  "The shot was wide", "The ball stopped or rebounded short",
  "The full ball did not cross the goal line within 6 seconds",
  "The ball did not clear the posts and crossbar",
  "Norm jumped before finishing the ground shot",
  "The car or ball was too high for a ground shot",
  "Norm coasted into the ball without driving",
  "Norm did not adjust his steering enough before contact",
  "The original driver did not finish the shot",
  "Contact fell outside the 0.2 to 3.5 second window",
  "Contact changed ball velocity by less than 250 uu/s",
  "The shot needed more than 700 uu/s toward goal",
  "The ball did not travel far enough upfield", "The ball left the open lane",
  "The ball hit a wall or ceiling before reaching the target",
  "The original shot would miss the goal", "The ball still went into the own goal",
  "The ball returned across the goal mouth", "The ball did not escape the goal mouth",
  "The ball came back toward the defense",
  "The ball escaped beyond reach after the touch",
]);

function replayFlight(skill, shot, success, frames) {
  if (!shot) return;
  const end = frames.at(-1);
  if (skill === "challenge") {
    // The 50/50 drill requires Norm and the assigned rival to touch within
    // 0.20 s. Either may have the last hit, or both in the same decision.
    const window = frames.slice(-4);
    if (!(end[1][8] || end[2][8]) || !window.some(f => f[1][8]) || !window.some(f => f[2][8]) ||
        window.some(f => f.slice(3, -1).some(car => car[8]))) return;
  } else if (!end[1][8] || end.slice(2, -1).some(car => car[8])) return;
  if (skill === "pass_play" && end.length !== 4) return;
  const expected = goals.has(skill) ? "goal" : lanes.has(skill) ? "lane" : clears.has(skill) ? "clear" : null;
  const { kind = "goal", scored, met, points, seconds, reason } = shot;
  if (!expected || kind !== expected || typeof scored !== "boolean" ||
      ((kind !== "goal" || met !== undefined) && typeof met !== "boolean") ||
      (success && (met === false || (kind === "goal" && !scored))) ||
      !Array.isArray(points) || !points.length || points.length > 90 || !points.every(replayBall)) return;
  const result = { points, scored };
  if (shot.kind !== undefined) result.kind = kind;
  if (met !== undefined) result.met = met;
  if (!success && shotReasons.has(reason)) result.reason = reason;
  // The terminal sample can land between 15 Hz steps.
  if (Number.isFinite(seconds) && seconds > (points.length - 1) / 15 &&
      seconds <= points.length / 15) result.seconds = seconds;
  return result;
}

// Each 15 Hz sample has a ball, alternating blue/orange slots, then the
// learner's controls. A demolished car can respawn far from its last pose.
function replayFrame(frame, size) {
  const bit = n => n === 0 || n === 1;
  if (!Array.isArray(frame) || frame.length !== 2 * size + 2 ||
      !replayBall(frame[0])) return false;
  for (let i = 1; i <= 2 * size; i++) {
    const car = frame[i];
    if (!Array.isArray(car) || car.length !== 10 || !replayPosition(car) ||
        !bounded(car[3], 3.2) || !bounded(car[4], 1.6) || !bounded(car[5], 3.2) ||
        !measurement(car[6]) || car[6] > 2400 || !measurement(car[7]) || car[7] > 100 ||
        !bit(car[8]) || !bit(car[9])) return false;
  }
  const controls = frame.at(-1);
  return Array.isArray(controls) && controls.length === 8 &&
    controls.every((value, i) => i < 5 ? bounded(value, 1) : bit(value));
}

function airBumpEvents(events, { frames, size, success }) {
  if (!events) return;
  const { keeperSlot, touches, release, bump, seconds, scored, failure } = events;
  // Slot numbers start at zero in the simulator. The ball precedes the
  // cars in a replay, so the learner's contact flag is at [1][8].
  const last = frames.length - 1;
  if (!count(keeperSlot) || keeperSlot % 2 !== 1 || keeperSlot >= 2 * size ||
      !Array.isArray(touches) || touches.length > last ||
      !touches.every((i, j) => count(i) && i > (touches[j - 1] ?? 0) && i <= last && frames[i][1][8]) ||
      typeof scored !== "boolean" || (success && (!scored || bump === undefined)) ||
      (bump !== undefined && (!count(bump) || touches.length < 2 || bump <= touches.at(-1) || bump > last))) return;
  const result = { keeperSlot, touches, scored };
  if (count(release) && touches.length >= 2 && release > touches.at(-1) &&
      release <= last && (bump === undefined || release < bump)) result.release = release;
  if (bump !== undefined) result.bump = bump;
  if (Number.isFinite(seconds) && seconds > (last - 1) / 15 && seconds <= last / 15) result.seconds = seconds;
  if (!success && executionLabel(failure, 180)) result.failure = failure;
  return result;
}

function practiceReplays(rows, active, course, current) {
  if (!course || !Array.isArray(rows)) return [];
  const clips = new Map();
  for (const row of rows.slice(0, 2)) {
    if (row?.skill !== active || row.level !== course.level) continue;
    const { skill, level, generation, group, size, passed, success, error, radius, failed, frames } = row;
    // The actor predates the update. Keep the original tolerance of a
    // retained attempt even after practice has tightened within this level.
    if (!count(generation) || generation >= current || !mechanicsGroups.includes(group) ||
        ![1, 2, 3].includes(size) || typeof passed !== "boolean" || typeof success !== "boolean" ||
        !measurement(error) || !measurement(radius) || !radius || radius > 10000 ||
        !Array.isArray(failed) || failed.length > requirements.length || failed.length !== new Set(failed).size ||
        !failed.every(key => requirements.includes(key)) || passed !== (failed.length === 0) ||
        success === failed.includes("completion") || (!success && failed.length !== 1) ||
        (success && (error > radius) !== failed.includes("precision")) ||
        !Array.isArray(frames) || frames.length < 2 || frames.length > 136 ||
        !frames.every(frame => replayFrame(frame, size))) continue;
    if (clips.has(passed) && generation <= clips.get(passed).generation) continue;
    const clip = { skill, level, generation, group, size, passed, success, error, radius, failed, frames };
    // Only the ball is simulated after the shot. A malformed projection
    // must never invalidate the actual approach or add fabricated car data.
    const shot = replayFlight(skill, row.shot, success, frames);
    if (shot) clip.shot = shot;
    if (["kuxir", "ground_pinch", "wall_pinch", "ceiling_pinch"].includes(skill) && row.pinch) {
      const { speeds, seconds, horizontal, scored } = row.pinch;
      if ((skill !== "kuxir" || horizontal === true) && Array.isArray(speeds) && speeds.length === frames.length &&
          speeds.every(n => measurement(n) && n <= 6000.1)) {
        clip.pinch = { speeds };
        if (skill === "kuxir") {
          // A slow goal may fail the drill. A final frame alone is never evidence of a score.
          clip.pinch.horizontal = true;
          clip.pinch.scored = scored === true && frames.at(-1)[0][1] > 5120;
        }
        // A score can end the last decision early, before all eight ticks.
        if (Number.isFinite(seconds) && seconds > (frames.length - 2) / 15 &&
            seconds <= (frames.length - 1) / 15) clip.pinch.seconds = seconds;
      }
    }
    if (skill === "air_bump") {
      const events = airBumpEvents(row.airBump, clip);
      if (events) clip.airBump = events;
    }
    if (skill === "joint_pass" && (row.receiverSlot === 2 || (size === 3 && row.receiverSlot === 4)))
      clip.receiverSlot = row.receiverSlot;
    if ((skill === "pass_play" || skill === "joint_pass") && !success && executionLabel(row.passFailure, 180))
      clip.passFailure = row.passFailure;
    clips.set(passed, clip);
  }
  return [...clips.values()];
}

export function academySnapshot(row) {
  const suite = roadmap(row.suite, row.skill);
  const driving = suite ? suite.active === "driving" : row.skill === "Ground driving";
  if ((!suite && !driving) || !count(row.pid) || !row.pid || !date(row.updatedAt) ||
      ![...activePhases, "paused", "mastered", "error"].includes(row.phase)) return null;
  const counters = {};
  for (const key of ["generation", "steps", "examples", "attempts", "batchSize", "bestGeneration"])
    counters[key] = count(row[key]) ? row[key] : 0;
  // Mechanics can train several generations between measured results. Never
  // extend the development history to the latest practice update by inference.
  const scheduled = !driving && (row.developmentGeneration !== undefined || row.assessmentInterval !== undefined);
  const assessed = scheduled && count(row.developmentGeneration) && row.developmentGeneration <= counters.generation;
  const through = assessed ? row.developmentGeneration : counters.generation;
  const history = [];
  if (Array.isArray(row.history)) {
    for (const item of row.history.slice(-100)) {
      if (count(item?.generation) && item.generation <= through &&
          item.generation > (history.at(-1)?.generation ?? -1) && validCounts(item.passed, item.total))
        history.push({ generation: item.generation, passed: item.passed, total: item.total });
    }
  }
  const project = entry => score(entry, suite?.active ?? "driving");
  const current = !scheduled || assessed ? project(row.current) : null;
  const exams = Array.isArray(row.exams) ? row.exams.slice(0, 3).map(project) : [];
  const course = curriculum(row.curriculum, driving, counters.generation, project);
  // Never attribute the current development breakdown to a different model or exam.
  const execution = assessed && executionQuality(row.current?.execution, current, course);
  if (execution) current.execution = execution;
  const lastExam = row.phase !== "exam" && !exams.length &&
    previousExam(row.lastExam, suite, course, counters.generation);
  const replays = driving ? [] : practiceReplays(row.replays, suite.active, course, counters.generation);
  const reward = practiceReward(row.reward, course, counters.generation, driving);
  const spot = row.recall;
  const recall = !driving && spot && suite?.completed.includes(spot.skill) &&
    spot.skill !== "driving" && spot.skill !== suite.active &&
    spot.total === 9 && validCounts(spot.passed, spot.total) &&
    validCounts(spot.generation, counters.generation) && validCounts(spot.certified, spot.generation) &&
    { skill: spot.skill, passed: spot.passed, total: spot.total, generation: spot.generation, certified: spot.certified };
  const guidance = !driving && row.phase === "learning" && practiceGuidance(row.guidance, course, counters.generation);
  const throughput = row.phase === "learning" && trainingSpeed(row.throughput, counters.generation, driving);
  const resources = activePhases.includes(row.phase) && trainingResources(row.resources);
  return {
    pid: row.pid,
    metrics: {
      version: 1, skill: row.skill, phase: row.phase,
      ...(suite && { suite }),
      ...(assessed && current && { developmentGeneration: through }),
      ...(scheduled && count(row.assessmentInterval) && row.assessmentInterval > 0 &&
        { assessmentInterval: row.assessmentInterval }),
      ...(course && { curriculum: course }),
      ...(lastExam && { lastExam }),
      ...(replays.length && { replays }),
      ...(reward && { reward }),
      ...(guidance && { guidance }),
      ...(recall && { recall }),
      ...(throughput && { throughput }),
      ...(resources && { resources }),
      ...(row.phase === "paused" && row.pauseReason === "memory" && { pauseReason: "memory" }),
      updatedAt: date(row.updatedAt), startedAt: date(row.startedAt), ...counters,
      gpu: typeof row.gpu === "string" && /^[\w ().+-]{1,96}$/.test(row.gpu) ? row.gpu : "",
      examplesPerSecond: Number.isFinite(row.examplesPerSecond) && row.examplesPerSecond > 0
        ? row.examplesPerSecond : 0,
      baseline: project(row.baseline), blind: project(row.blind),
      teacher: driving ? project(row.teacher) : null,
      current, best: project(row.best),
      history, exams: exams.every(Boolean) ? exams : [], trace: driving ? trace(row.trace) : null,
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
  const academy = { ...lesson, active: watching };
  if (!watching || paused) {
    delete academy.throughput;
    delete academy.resources;
    delete academy.guidance;
  }
  return {
    academy,
    watching, continuous: watching, stopping: paused && watching, paused: paused || lesson.phase === "paused",
    library: 0, local: 0, updated: null, modes: [],
    neural: null, neuralLive: null, training: null, validated: null, matches: null,
  };
}
