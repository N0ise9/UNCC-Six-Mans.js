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
const rewardKeys = ["team", "touch", "boost", "speed", "demo", "pickup", "movement", "mechanic",
  "wrongSide", "rotation", "spacing", "challenge", "fifty", "possession", "save", "ownGoal", "bonus"];
const offenseKeys = ["shot", "forcedSave", "beat", "pass", "assist", "rebound", "pressure", "chance"];
const points = n => Number.isFinite(n) && n >= 0 && n <= Number.MAX_SAFE_INTEGER;

function rewardTotals(rows, keys) {
  if (!record(rows)) return;
  const totals = {};
  for (const key of keys) {
    const row = rows[key];
    if (!record(row) || !points(row.earned) || !points(row.cost)) return;
    totals[key] = { earned:row.earned, cost:row.cost };
  }
  return totals;
}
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

function initialDirect(headToHead, groups) {
  if (headToHead?.games !== 24 || modes.some(m => groups[m]?.games !== 8) ||
      Object.keys(headToHead).some(k => modes.reduce((sum, m) => sum + groups[m][k], 0) !== headToHead[k])) return null;
  return { headToHead, modes:groups };
}

function driverHandoff(row) {
  if (!record(row) || !record(row.kickoffs)) return;
  const { decisions, midpoints, buttonDifferences, maxAnalogError } = row;
  const { direct, attempts, contested } = row.kickoffs;
  if (!count(decisions) || decisions > 64 || !count(attempts) || !attempts ||
      !count(contested) || contested > attempts || !Array.isArray(direct) || direct.length > 5 ||
      new Set(direct).size !== direct.length || !direct.every(n => [-2048,-256,0,256,2048].includes(n))) return;
  const result = { decisions, directSpawns:direct.length, attempts, contested };
  if (!decisions) return result;
  if (!count(midpoints) || midpoints > decisions || !count(buttonDifferences) ||
      buttonDifferences > 3*decisions || !points(maxAnalogError) || maxAnalogError > .0001) return;
  return { ...result, midpoints, buttonDifferences, maxAnalogError };
}

function evaluation(row, updates, showRounds = false) {
  if (!record(row)) return null;
  const { candidateUpdate, championUpdate, completed, total, reason, promote } = row;
  if (![candidateUpdate, championUpdate, completed, total].every(count) ||
      candidateUpdate > updates || championUpdate > candidateUpdate || completed > total || !total ||
      ![null, true, false].includes(promote) || (promote !== null && completed !== total)) return null;
  const summary = { candidateUpdate, championUpdate, completed, total, promote };
  const handoff = driverHandoff(row.handoff);
  if (handoff) summary.handoff = handoff;
  if (Number.isFinite(row.activeSeconds) && row.activeSeconds >= 0) summary.activeSeconds = row.activeSeconds;
  if ((row.phase === "screen" && total === 72) ||
      (row.phase === "confirmation" && total === 144 && completed >= 72)) summary.phase = row.phase;
  if (label(reason)) summary.reason = reason;
  const scores = matchups(row, false);
  if (scores) Object.assign(summary, scores);
  const groups = byMode(row.modes, false);
  if (groups) summary.modes = groups;
  if (showRounds && summary.phase === "confirmation" && row.initial && groups && scores) {
    // Keep just the direct result needed to separate fresh games from the total.
    const first = initialDirect(result(row.initial.headToHead), Object.fromEntries(
      modes.map(k => [k, result(row.initial.modes?.[k]?.headToHead)])));
    const included = (a,b) => Object.keys(a).every(key => a[key] <= b[key]);
    if (first && included(first.headToHead, scores.headToHead) &&
        modes.every(m => included(first.modes[m], groups[m].headToHead))) summary.initial = first;
  }
  return summary;
}

function strengthHistory(rows, updates) {
  // Count every candidate exactly once, using only the initial 24 games.
  // Confirmation rounds deliberately sample stronger candidates more often.
  const points = [];
  for (const row of rows.slice(-96)) {
    if (!record(row)) continue;
    const { candidateUpdate, championUpdate, promote } = row;
    if (!count(candidateUpdate) || !count(championUpdate) || championUpdate >= candidateUpdate ||
        candidateUpdate > updates || candidateUpdate <= (points.at(-1)?.candidateUpdate ?? -1) ||
        typeof promote !== "boolean") continue;
    const headToHead = result(row.headToHead);
    const groups = Object.fromEntries(modes.map(key => [key, result(row.modes?.[key])]));
    if (!initialDirect(headToHead, groups)) continue;
    points.push({ candidateUpdate, championUpdate, promote, headToHead, modes:groups });
  }
  return points;
}

function sparring(row, updates, champion) {
  if (!record(row)) return null;
  const { recent, retained, capacity, distinct, selected } = row;
  if (![recent, retained, distinct].every(count) || capacity !== 6 || retained > capacity ||
      !Array.isArray(row.updates) || row.updates.length !== retained || new Set(row.updates).size !== retained ||
      !row.updates.every(n => count(n) && n <= updates && n !== champion) ||
      distinct < Math.max(recent, retained) || distinct > recent + retained ||
      !["recent", "retained", "specialist"].includes(selected)) return null;
  return { recent, retained, capacity, distinct, selected, updates:[...row.updates] };
}

function skillRecords(rows, updates) {
  const output = {};
  for (const mode of modes) {
    const records = output[mode] = {};
    for (const skill of ["kickoffs", "defense", "attack", "shots", "control", "finishing"]) {
      const entry = rows[mode]?.[skill];
      if (!record(entry)) continue;
      const { update, value, games } = entry;
      if (!count(update) || update > updates || games !== 8 || !Number.isFinite(value) || value < 0 ||
          (["kickoffs", "control", "finishing"].includes(skill) && value > 100)) continue;
      records[skill] = { update, value, games };
    }
  }
  return output;
}

function controlTransfer(rows) {
  const output = {};
  const keys = ["waves", "commands", "opportunities", "sampledLaunch", "directLaunch", "launchAgreement",
    "sampledJump", "directJump", "jumpAgreement", "sampledBoost", "directBoost", "boostAgreement",
    "sampledSlide", "directSlide", "slideAgreement"];
  // Both sides must be able to produce the reported agreement on the same inputs.
  function valid(total, practice, match, agree) {
    const both = (practice + match - (total - agree)) / 2;
    return count(both) && both <= Math.min(practice, match, agree) && agree <= total;
  }
  for (const mode of modes) {
    const v = rows[mode];
    if (!record(v) || !keys.every(k => count(v[k])) || !v.waves || v.waves > 64 ||
        !valid(v.commands, v.sampledBoost, v.directBoost, v.boostAgreement) ||
        !valid(v.commands, v.sampledSlide, v.directSlide, v.slideAgreement) ||
        !valid(v.opportunities, v.sampledLaunch, v.directLaunch, v.launchAgreement) ||
        // Launch inputs are a subset of the jump inputs.
        !valid(v.commands - v.opportunities, v.sampledJump - v.sampledLaunch,
          v.directJump - v.directLaunch, v.jumpAgreement - v.launchAgreement)) continue;
    output[mode] = Object.fromEntries(keys.map(k => [k, v[k]]));
  }
  return output;
}

function fuelUsage(rows) {
  const usage = {};
  for (const mode of modes) {
    const row = rows?.[mode];
    const keys = ["waves","decisions","empty","low","burns","capped","cappedBurns","pickups",
      "dryPickups","dryFollowed","dryBurned","commands","requests","dryCommands","dryRequests"];
    if (!record(row) || !keys.every(k=>count(row[k])) || !row.waves || row.waves>64 ||
        row.commands!==2*row.decisions || row.empty>row.low || row.low>row.decisions ||
        row.burns>row.decisions || row.capped>row.decisions || row.cappedBurns>Math.min(row.capped,row.burns) ||
        row.pickups>row.decisions || row.dryPickups>Math.min(row.pickups,row.empty) ||
        row.dryFollowed>row.dryPickups || row.dryBurned>row.dryFollowed ||
        row.dryCommands>row.commands || row.requests>row.commands ||
        row.dryRequests>Math.min(row.dryCommands,row.requests)) continue;
    usage[mode] = Object.fromEntries(keys.map(k=>[k,row[k]]));
  }
  return usage;
}

function practiceProfiles(rows, updates, champion) {
  const output = {};
  for (const mode of modes) {
    const row = rows[mode];
    if (!record(row) || !record(row.skills)) continue;
    const { waves, firstUpdate, lastUpdate, previousWaves, previousFirstUpdate, previousLastUpdate } = row;
    if (!count(waves) || !waves || waves > 64 || !count(firstUpdate) || !count(lastUpdate) ||
        firstUpdate < champion || firstUpdate > lastUpdate || lastUpdate > updates) continue;
    if (previousWaves === 0) {
      if (previousFirstUpdate !== null || previousLastUpdate !== null) continue;
    } else if (previousWaves !== 64 || waves !== 64 ||
        !count(previousFirstUpdate) || !count(previousLastUpdate) ||
        previousFirstUpdate < champion || previousFirstUpdate > previousLastUpdate ||
        previousLastUpdate > firstUpdate) continue;
    const skills = {};
    for (const key of ["defense", "finishing", "challenge", "kickoff", "aerial", "recovery", "boost"]) {
      const skill = row.skills[key];
      if (!record(skill)) continue;
      const { hits, attempts, previousHits, previousAttempts } = skill;
      if (![hits, attempts, previousHits, previousAttempts].every(count) ||
          hits > attempts || previousHits > previousAttempts || (!previousWaves && previousAttempts)) continue;
      skills[key] = { hits, attempts, previousHits, previousAttempts };
    }
    if (Object.keys(skills).length) output[mode] = {
      waves, firstUpdate, lastUpdate, previousWaves, previousFirstUpdate, previousLastUpdate, skills,
    };
  }
  return output;
}

function playMemory(row, updates) {
  if (!record(row) || !count(row.since) || row.since > updates || !record(row.modes)) return null;
  const output = { since:row.since, modes:{} };
  for (const mode of modes) {
    const plays = row.modes[mode];
    if (!record(plays)) continue;
    const entries = output.modes[mode] = {};
    for (const key of ["save", "shot", "aerial", "challenge", "recovery", "pass", "control", "pressure"]) {
      const play = plays[key];
      if (!record(play) || (mode === "1" && key === "pass")) continue;
      const { kept, fromUpdate, offers, uses, successes, failures, retired } = play;
      if (![kept, offers, uses, successes, failures, retired].every(count) || kept > 3 ||
          uses > offers || successes + failures > uses || 3 * retired > failures ||
          (kept ? !count(fromUpdate) || fromUpdate < row.since || fromUpdate > updates : fromUpdate !== null)) continue;
      entries[key] = { kept, fromUpdate, offers, uses, successes, failures, retired };
    }
  }
  return output;
}

function fundamentals(rows, updates) {
  const checks = [];
  const attempts = { left:60, right:60, recovery:18, positioning:24, defense:24 };
  for (const row of rows.slice(-51)) {
    if (!record(row) || row.version !== 1 || !count(row.update) || row.update > updates ||
        row.update <= (checks.at(-1)?.update ?? -1)) continue;
    const result = { update:row.update };
    for (const [key, total] of Object.entries(attempts)) {
      const score = row[key];
      if (score?.total !== total || !count(score.hits) || score.hits > total) break;
      result[key] = { hits:score.hits, total };
    }
    if (result.defense) checks.push(result);
  }
  return checks;
}

function imitationScores(row) {
  const analog = ["steer", "throttle"], percent = ["jumpF1", "boostF1", "slideF1", "score"];
  if (!record(row) || analog.some(k => !points(row[k]) || row[k] > 2) ||
      percent.some(k => !points(row[k]) || row[k] > 100)) return null;
  return Object.fromEntries([...analog, ...percent].map(k => [k, row[k]]));
}

function playStudy(study, updates) {
  const row = study.playStudy;
  const keys = ["since", "examples", "distinct", "setups", "contacts", "outcomes"];
  if (!record(row) || !keys.every(k => count(row[k])) || row.since < study.since || row.since > updates ||
      row.examples > study.examples || row.distinct > row.examples || row.setups > row.examples ||
      row.contacts > row.examples || row.outcomes > row.contacts) return;
  const result = Object.fromEntries(keys.map(k => [k, row[k]]));
  const run = row.execution;
  if (!record(run) || !count(run.attempts) || !run.attempts || !count(run.baselineUpdate) ||
      !count(run.candidateUpdate) || run.baselineUpdate > run.candidateUpdate || run.candidateUpdate > updates)
    return result;
  const execution = { attempts:run.attempts, baselineUpdate:run.baselineUpdate, candidateUpdate:run.candidateUpdate };
  for (const driver of ["baseline", "candidate"]) {
    const scores = run[driver];
    if (!record(scores) || !count(scores.contacts) || scores.contacts > run.attempts ||
        !count(scores.directions) || scores.directions > scores.contacts) return result;
    execution[driver] = { contacts:scores.contacts, directions:scores.directions };
  }
  result.execution = execution;
  return result;
}

function replayStudy(row, updates) {
  const fields = ["since", "epoch", "index", "total", "trained", "validation", "skipped",
    "duplicates", "frames", "examples", "passes", "batches", "replayPct"];
  if (!record(row) || !fields.every(k => count(row[k])) || row.since > updates ||
      !row.epoch || row.index > row.total || row.replayPct > 100) return;
  const result = Object.fromEntries(fields.map(k => [k, row[k]]));
  for (const [key, names] of [["bySource", ["pro", "ssl", "elite"]], ["byMode", modes]]) {
    if (!record(row[key]) || names.some(k => !count(row[key][k]))) return;
    result[key] = Object.fromEntries(names.map(k => [k, row[key][k]]));
  }
  for (const key of ["baseline", "heldOut", "knownControlsBaseline", "knownControls", "noHistoryBaseline", "noHistory"])
    result[key] = imitationScores(row[key]);
  const plays = playStudy(row, updates);
  if (plays) result.playStudy = plays;
  if (points(row.filesPerSecond) && row.filesPerSecond > 0 && count(row.examplesPerSecond))
    Object.assign(result, { filesPerSecond:row.filesPerSecond, examplesPerSecond:row.examplesPerSecond });
  if (row.epoch === 1 && row.replayPct === 100 && [75,40,10].includes(row.resumeReplayPct))
    result.resumeReplayPct = row.resumeReplayPct;
  return result;
}

export const architectures = Object.freeze(["baseline", "residual", "attention", "motion", "gru", "joint", "large"]);

function designMatch(row) {
  if (!record(row) || !record(row.byMode)) return null;
  const read = entry => record(entry) && result({ ...entry, games:entry.games ?? entry.wins + entry.draws + entry.losses });
  const combined = read(row);
  if (!combined) return null;
  const byMode = {};
  for (const mode of modes) {
    const part = row.byMode[mode];
    if (part == null) continue;
    const score = read(part);
    if (!score) return null;
    byMode[mode] = score;
  }
  if (Object.keys(combined).some(k =>
      Object.values(byMode).reduce((sum, entry) => sum + entry[k], 0) !== combined[k])) return null;
  return { ...combined, byMode };
}

function championDecisions(rows, learner, activeCandidate) {
  if (!Array.isArray(rows) || !count(learner)) return [];
  const decisions = [];
  for (const row of rows.slice(0, 5)) {
    if (!record(row)) continue;
    const { candidateUpdate, championUpdate, promote, phase, reason, activeSeconds } = row;
    const headToHead = result(row.headToHead);
    if (!count(candidateUpdate) || !count(championUpdate) || championUpdate >= candidateUpdate ||
        candidateUpdate > learner || candidateUpdate === activeCandidate ||
        decisions.some(d => d.candidateUpdate === candidateUpdate) || typeof promote !== "boolean" ||
        !headToHead || !(phase === "screen" && headToHead.games === 24 && !promote ||
                          phase === "confirmation" && headToHead.games === 72)) continue;
    const decision = { candidateUpdate, championUpdate, promote, phase, headToHead };
    if (label(reason)) decision.reason = reason;
    if (points(activeSeconds)) decision.activeSeconds = activeSeconds;
    decisions.push(decision);
  }
  return decisions.sort((a, b) => b.candidateUpdate - a.candidateUpdate);
}

function independentMatches(row, output) {
  const {stage, games, planned, candidate, champion} = output;
  const qualifying = stage === "confirmation", benchmark = stage === "assessment";
  const design = output.designs[0];
  output.independentNexto = true;
  output.nexto = null;
  if (row.nextoUnavailable === true) output.nextoUnavailable = true;
  // Keep the trainer visible even if a stale mixed-game counter is reported.
  const validPlan = qualifying ? planned === 24 || (planned === 72 && games >= 24) :
    planned === (benchmark ? 12 : 0);
  if (!validPlan) {
    output.games = output.planned = 0;
    design.match = null;
    return;
  }
  // The LAN champion may have changed before the benchmark started.
  if (count(row.challengedChampion) && row.challengedChampion < candidate &&
      (row.challengedChampion === champion || (!qualifying && candidate === champion)))
    output.challengedChampion = row.challengedChampion;
  const fits = (score, total, completed) => score && score.games === completed &&
    modes.every(m => (score.byMode[m]?.games ?? 0) <= total / modes.length);
  const direct = design.match;
  if (qualifying) {
    if (!fits(direct, planned, games)) design.match = null;
    return;
  }
  if (![24,72].includes(direct?.games) || !fits(direct, direct.games, direct.games)) design.match = null;
  const nexto = designMatch(row.nexto);
  const expected = benchmark ? games : output.nextoUnavailable ? nexto?.games : 12;
  if (fits(nexto, 12, expected)) output.nexto = nexto;
}

function planningValidation(row) {
  if (!record(row) || !count(row.games) || !row.games || row.games > 32 ||
      !Array.isArray(row.horizons) || row.horizons.length !== 5 || !record(row.timing)) return;
  const horizons = [], timing = {};
  for (const ms of [100, 250, 500, 1000, 3000]) {
    const h = row.horizons.find(entry => entry?.ms === ms);
    if (!count(h?.count) || (h.count && ![h.brier, h.base].every(n => points(n) && n <= 1))) return;
    horizons.push({ ms, count:h.count, brier:h.count ? h.brier : null, base:h.count ? h.base : null });
  }
  for (const key of ["jump", "boost", "handbrake"]) {
    const b = row.timing[key];
    if (!record(b) || ![b.presses, b.matched, b.predicted, b.late].every(count) ||
        b.matched > b.predicted || b.matched + b.late > b.presses) return;
    timing[key] = { presses:b.presses, matched:b.matched, predicted:b.predicted, late:b.late };
    const r = b.retry;
    if (record(r) && [r.trials,r.withPlayer,r.withNorm].every(count) && r.trials > 0 &&
        r.trials <= b.presses-b.matched && r.withPlayer <= Math.min(r.trials,b.late) && r.withNorm <= r.trials) {
      timing[key].retry = { trials:r.trials, withPlayer:r.withPlayer, withNorm:r.withNorm };
    }
  }
  const planning = { games:row.games, horizons, timing };
  if (count(row.channelGames) && row.channelGames > 0 && row.channelGames <= row.games &&
      Array.isArray(row.channels) && row.channels.length === 48 &&
      row.channels.every(h => count(h?.samples) && count(h.positives) && h.positives <= h.samples &&
        (!h.samples || [h.brier,h.base].every(n => points(n) && n <= 1)))) {
    planning.channelGames = row.channelGames;
    planning.channels = row.channels.map(({samples, positives, brier, base}) =>
      ({samples, positives, brier:samples ? brier : null, base:samples ? base : null}));
  }
  const window = {};
  for (const key of Object.keys(timing)) {
    const w = row.window?.[key], b = timing[key];
    if (!record(w) || ![w.presses,w.exact,w.early,w.after].every(count) ||
        w.presses > b.presses || w.exact > b.matched || w.early+w.after+w.exact > w.presses ||
        w.after > (b.retry?.withNorm ?? 0)) continue;
    window[key] = { presses:w.presses, exact:w.exact, early:w.early, after:w.after };
  }
  if (Object.keys(window).length) planning.window = window;
  return planning;
}

function planningPractice(row) {
  const keys = ["replay", "regulation", "alternatives", "targeted", "unavailable", "groups", "diverged",
    "opportunities", "attempts", "completed", "retained", "pressureAttempts", "pressureCompleted", "better"];
  if (row?.version !== 1 || !keys.every(k => count(row[k])) ||
      !Array.isArray(row.mix) || row.mix.length !== 4 || !row.mix.every(count) ||
      row.mix.reduce((a,b) => a+b,0) !== 100 || row.diverged > row.groups ||
      !count(4 * row.groups) || row.better > 4 * row.groups || row.opportunities > 4 * row.groups ||
      row.attempts > row.opportunities || row.completed > row.attempts || row.retained > row.completed ||
      row.pressureAttempts > row.attempts || row.pressureCompleted > row.pressureAttempts ||
      row.pressureCompleted > row.completed) return;
  const focus = ["jump", "boost", "handbrake", "air"].includes(row.focus) ? row.focus : null;
  const selected = ["observed", "contrasts",
    ...["replayDefense","replayAttack","replayPressure"].filter(k => row[k] !== undefined)];
  if (selected.every(k => count(row[k])) && selected.reduce((sum,k) => sum+row[k],0) === row.groups) {
    keys.push(...selected);
  }
  return { version:1, mix:[...row.mix], focus, ...Object.fromEntries(keys.map(k => [k, row[k]])) };
}

function worldValidation(row, simulated) {
  const times = [400,1000,2000];
  if (!record(row) || !count(row.batches) || !row.batches || row.batches > 64 || !Array.isArray(row.horizons) ||
      row.horizons.length !== times.length) return null;
  const horizons = [];
  for (const ms of times) {
    const h = row.horizons.find(item => item?.ms === ms);
    if (!count(h?.samples) || !count(h.touches)) return null;
    const result = { ms, samples:h.samples, touches:h.touches };
    for (const key of ["ball","car","touch"]) {
      const n = key === "touch" ? h.touches : h.samples;
      const base = key+"Base";
      // Both models must be scored on the same examples for a comparison.
      const paired = n && [h[key],h[base]].every(v => points(v) && (key !== "touch" || v <= 2));
      result[key] = paired ? h[key] : null;
      result[base] = paired ? h[base] : null;
    }
    horizons.push(result);
  }
  const paired = simulated && count(row.pairs) && points(row.correct) && row.correct <= row.pairs &&
    count(2*row.correct);
  return { batches:row.batches, horizons, pairs:paired ? row.pairs : 0, correct:paired ? row.correct : 0 };
}

export function shadowAudit(row) {
  if (row?.version !== 1) return;
  const { origins, changed, won, lost, tied } = row;
  if ([origins, changed, won, lost, tied].every(count) && changed <= origins &&
      won+lost+tied === changed) return { version:1, origins, changed, won, lost, tied };
}

function pairedImpact(rows, totals, kinds) {
  if (!record(rows)) return;
  const output = {};
  for (const kind of kinds) {
    const row = rows[kind], all = totals[kind];
    if (!record(row)) return;
    const { origins, changed, gain, loss, goalsFor, goalsAgainst, driverFor, driverAgainst,
      created, lost, prevented, conceded, avoidable } = row;
    // Some decisions predate the scoreboard. Require a matched subset of
    // actual switches and stays, with both changes in score accounted for.
    const counts = { origins, changed, goalsFor, goalsAgainst, driverFor, driverAgainst,
      created, lost, prevented, conceded, avoidable };
    if (!Object.values(counts).every(count) || !points(gain) || !points(loss) ||
        changed > origins || changed > all.changed || origins-changed > all.origins-all.changed ||
        (!changed && (gain || loss)) || goalsFor+goalsAgainst > origins || driverFor+driverAgainst > origins ||
        goalsFor-created !== driverFor-lost || created > goalsFor ||
        goalsAgainst-conceded !== driverAgainst-prevented || conceded > avoidable || avoidable > goalsAgainst ||
        Math.max(prevented, created)+Math.max(conceded, lost) > changed) return;
    output[kind] = { ...counts, gain, loss };
  }
  return output;
}

// A test scores the driver and all seven alternatives. Only a selected
// alternative enters the pick record. Never treat a rejected play as a pick.
export function shadowReview(row) {
  if (row?.version !== 1) return;
  const result = {version:1};
  const kinds = ["ground","aerial","defense"];
  for (const key of ["replayDefense","replayAttack","replayPressure"]) {
    if (row[key] !== undefined) kinds.push(key);
  }
  let starts = 0;
  for (const key of kinds) {
    const data = row[key];
    if (!record(data)) return;
    const {training,origins,changed,won,lost,tied,rejected,better,equal,worse,missed,regret} = data;
    if (![training,origins,changed,won,lost,tied,rejected,better,equal,worse,missed].every(count)) return;
    starts += origins;
    if (!count(7*starts) || changed > origins || won+lost+tied !== changed ||
        rejected !== 7*origins-changed || better+equal+worse !== rejected ||
        missed > origins-changed || missed > better || better > 6*changed+7*missed ||
        !points(regret) || (!origins && regret) || (!regret && (better || lost))) return;
    result[key] = {training,origins,changed,won,lost,tied,rejected,better,equal,worse,missed,regret};
  }
  const impact = pairedImpact(row.impact, result, kinds);
  if (impact) result.impact = impact;
  return result;
}

export function rankingProgress(row) {
  if (!count(row?.updates) || !count(row.groups) || typeof row.ready !== "boolean") return;
  const { updates, groups, ready, minUpdates, minGroups } = row;
  const progress = { updates, groups, ready };
  if ([minUpdates,minGroups].every(n => count(n) && n > 0)) Object.assign(progress, { minUpdates, minGroups });
  return progress;
}

function forecastRows(rows) {
  if (!Array.isArray(rows) || rows.length !== 3) return [];
  const ordered = [400,1000,2000].map(ms => rows.find(item => item?.ms === ms));
  return ordered.every(record) ? ordered : [];
}

function ballForecast(row) {
  if (row?.version !== 1 || !count(row.updates) || !count(row.batches) || row.batches > 64 ||
      !Array.isArray(row.horizons)) return;
  const horizons = [];
  for (const h of forecastRows(row.horizons)) {
    const result = { ms:h.ms };
    for (const key of ["flight","rebound","self","ally","rival","unknown"]) {
      const metric = h[key];
      if (!record(metric) || !count(metric.samples) || (!row.batches && metric.samples)) return;
      const { samples, ball, action, base } = metric;
      if (![ball,action,base].every(n => n === null || (samples && points(n)))) return;
      result[key] = { samples, ball, action, base };
    }
    horizons.push(result);
  }
  if (!horizons.length && (row.batches || row.horizons.length)) return;
  return { version:1, updates:row.updates, batches:row.batches, horizons };
}

function interactionForecast(row) {
  if (row?.version !== 1 || ![row.updates,row.samples,row.batches].every(count) ||
      row.batches > 64 || !Array.isArray(row.horizons)) return;
  const horizons = [];
  const score = (n, value, max=Infinity) => value === null || (n && points(value) && value <= max);
  for (const h of forecastRows(row.horizons)) {
    const { ms, samples, first, base, velocity, velocityBase, hits, ball, ballBase } = h;
    if (!count(samples) || !count(hits) || hits > samples || (!row.batches && samples) ||
        ![first,base].every(v => score(samples,v,2)) ||
        ![velocity,velocityBase].every(v => score(hits,v)) ||
        ![ball,ballBase].every(v => score(samples,v)) ||
        !Array.isArray(h.behaviors) || h.behaviors.length !== 5) return;
    const behaviors = [];
    for (const b of h.behaviors) {
      if (!count(b?.samples) || !count(b.positive) || b.positive > b.samples || (!row.batches && b.samples) ||
          ![b.brier,b.base].every(v => score(b.samples,v,1))) return;
      behaviors.push({ samples:b.samples, positive:b.positive, brier:b.brier, base:b.base });
    }
    horizons.push({ ms, samples, first, base, velocity, velocityBase, hits, ball, ballBase, behaviors });
    if (score(samples,h.ballRaw)) horizons.at(-1).ballRaw = h.ballRaw;
  }
  if (!horizons.length && (row.batches || row.horizons.length)) return;
  const result = { version:1, updates:row.updates, samples:row.samples, batches:row.batches, horizons };
  if (Array.isArray(row.trust) && row.trust.length === 3 && row.trust.every(n => points(n) && n <= 1))
    result.trust = row.trust;
  return result;
}

function calibrationScores(rows) {
  const scores = [];
  for (const h of forecastRows(rows)) {
    if (!count(h?.samples) || !count(h.others)) return [];
    const result = { ms:h.ms, samples:h.samples, others:h.others };
    for (const name of ["ball","car","other"]) {
      const error = name+"Error";
      const n = name === "other" ? h.others : h.samples;
      const paired = n && points(h[name]) && points(h[error]);
      result[name] = paired ? h[name] : null;
      result[error] = paired ? h[error] : null;
    }
    result.otherBase = h.others && points(h.otherBase) ? h.otherBase : null;
    scores.push(result);
  }
  return scores;
}

function contactScores(rows) {
  const scores = [];
  for (const h of forecastRows(rows)) {
    const { ms, samples, hits } = h;
    if (!count(samples) || !count(hits) || hits > samples) return [];
    const result = { ms, samples, hits };
    for (const name of ["touch","timing","velocity","path"]) {
      // The contact Brier score includes misses. Timing and trajectory
      // errors use only verified impacts in the corresponding horizon.
      const n = name === "touch" ? samples : hits;
      const limit = name === "touch" ? 2 : name === "timing" ? ms : Infinity;
      const base = name+"Base";
      const paired = n && [h[name],h[base]].every(v => points(v) && v <= limit);
      result[name] = paired ? h[name] : null;
      result[base] = paired ? h[base] : null;
    }
    scores.push(result);
  }
  return scores;
}

function responseScores(rows) {
  const scores = [];
  for (const { ms, pairs, correct, error, base } of forecastRows(rows)) {
    // Equal predicted endpoints earn half credit.
    if (!count(pairs) || !points(correct) || correct > pairs || !count(2*correct)) return [];
    const paired = pairs && points(error) && points(base) && base > 0;
    scores.push({ ms, pairs, correct, error:paired ? error : null, base:paired ? base : null });
  }
  return scores;
}

function sequenceLessons(row) {
  const keys = ["groups","attack","defense","ticks","updates","uses","trainedTicks","horizonMs","maxMs","hz"];
  if (!record(row) || !keys.every(k => count(row[k]))) return;
  const {groups, attack, defense, ticks, updates, uses, trainedTicks, horizonMs, maxMs, hz} = row;
  const selected = attack+defense, limit = maxMs*hz/1000;
  if (!hz || maxMs < 1000 || maxMs > horizonMs || selected > groups ||
      ticks < selected*hz || ticks > selected*limit || trainedTicks < uses*hz || trainedTicks > uses*limit ||
      uses < updates || (uses && (!updates || !selected))) return;
  return Object.fromEntries(keys.map(k => [k,row[k]]));
}

function adaptivePractice(row) {
  if (row?.version !== 1 || !count(row.batches) || !count(row.updates) ||
      !record(row.skills) || !record(row.defense)) return;
  const skills = {}, defense = {};
  let starts = 0, attempts = 0, outcomes = 0;
  for (const key of ["defense","recovery","boost","powerslide","aerial","attack"]) {
    const skill = row.skills[key];
    if (!record(skill)) return;
    const { slots, trials, hits, rate, trend, stalled } = skill;
    if (![slots,trials,hits].every(count) || hits > trials || trials % 4 ||
        !(rate === null || (trials && points(rate) && rate <= 1)) ||
        !(trend === null || (rate !== null && Number.isFinite(trend) && Math.abs(trend) <= 1)) ||
        typeof stalled !== "boolean") return;
    skills[key] = { slots, trials, hits, rate, trend, stalled };
    starts += slots;
    attempts += trials;
  }
  for (const key of ["controlled","emergency","rebound","miss"]) {
    if (!count(row.defense[key])) return;
    defense[key] = row.defense[key];
    outcomes += defense[key];
  }
  if (starts !== 16 || !count(attempts) || attempts !== 64*row.batches ||
      outcomes !== skills.defense.trials || defense.controlled !== skills.defense.hits) return;
  return { version:1, batches:row.batches, updates:row.updates, skills, defense };
}

function tacticalForecasts(row) {
  const counts = ["updates", "replaySamples", "simulationSamples", "goals", "transfers"];
  if (row?.version !== 1 || !counts.every(key => count(row[key]))) return;
  const result = {version:1, ...Object.fromEntries(counts.map(key => [key, row[key]]))};
  for (const source of ["validation", "simulation"]) {
    const data = row[source];
    if (!count(data?.batches) || data.batches > 64 || !Array.isArray(data.horizons) ||
        (data.horizons.length !== 4 && (data.batches || data.horizons.length))) return;
    const horizons = [];
    for (const [i, h] of data.horizons.entries()) {
      if (h?.ms !== (i+1)*1000 || !count(h.samples) || !count(h.goals)) return;
      const values = {ms:h.ms, samples:h.samples, goals:h.goals};
      for (const key of ["ball", "car", "ballBase", "carBase", "first", "second", "possession", "opponent", "goal"]) {
        if (h[key] !== null && !points(h[key])) return;
        values[key] = h[key];
      }
      horizons.push(values);
    }
    result[source] = {batches:data.batches, horizons};
  }
  return result;
}

function worldModel(row) {
  const keys = ["updates","replaySamples","simulationSamples","trainingGroups","transfers"];
  if (row?.version !== 1 || !keys.every(k => count(row[k])) || row.transfers > row.updates) return;
  const result = { version:1, ...Object.fromEntries(keys.map(k => [k,row[k]])),
    replay:worldValidation(row.replay,false), alternatives:worldValidation(row.alternatives,true) };
  const ball = ballForecast(row.ballForecast);
  const e = row.exposure, fields = ["regulationSamples","competitiveSamples","replayToDriver",
    "regulationToDriver","competitiveToDriver","alternativeToDriver","mixedTransfers"];
  if (e?.version === 1 && fields.every(k => count(e[k])) && e.competitiveSamples <= e.regulationSamples &&
      e.competitiveToDriver <= e.regulationToDriver && e.mixedTransfers <= row.transfers)
    result.exposure = Object.fromEntries(fields.map(k => [k,e[k]]));
  if (ball) result.ballForecast = ball;
  const interactions = interactionForecast(row.interactions);
  if (interactions) result.interactions = interactions;
  const tactics = tacticalForecasts(row.tactics);
  if (tactics) result.tactics = tactics;
  if (record(row.impact))
    result.impact = { replay:contactScores(row.impact.replay), matched:contactScores(row.impact.matched) };
  const lessons = ["attack","defense","generated","updates","uses"];
  if (record(row.lessons) && lessons.every(k => count(row.lessons[k])) &&
      row.lessons.uses >= 4*row.lessons.updates && row.lessons.uses <= 24*row.lessons.updates)
    result.lessons = Object.fromEntries(lessons.map(k => [k,row.lessons[k]]));
  const sequences = sequenceLessons(row.sequences);
  if (sequences) result.sequences = sequences;
  const adaptive = adaptivePractice(row.adaptive);
  if (adaptive) result.adaptive = adaptive;
  const p = row.planner, progress = rankingProgress(p);
  if (p?.version === 1 && progress && count(p.forecastUpdates)) {
    result.planner = { version:1, ...progress, forecastUpdates:p.forecastUpdates, calibration:calibrationScores(p.calibration) };
    if (p.responses !== undefined) result.planner.responses = responseScores(p.responses);
    for (const kind of ["shadow", "previousShadow"]) {
      const audit = shadowAudit(row[kind]);
      if (audit) result[kind] = audit;
    }
    const review = shadowReview(row.review);
    if (review) result.review = review;
    if (count(row.reviewSince)) result.reviewSince = row.reviewSince;
  }
  return result;
}

function designValidation(row) {
  if (!record(row) || !count(row.airSamples)) return null;
  const output = { airSamples:row.airSamples };
  const planning = planningValidation(row.planning);
  if (planning) output.planning = planning;
  for (const k of ["pitch", "yaw", "roll", "steer", "throttle", "buttons", "pitchExtreme", "expectedExtreme"]) {
    const usable = row.airSamples || !["pitch", "pitchExtreme", "expectedExtreme"].includes(k);
    const limit = ["buttons", "pitchExtreme", "expectedExtreme"].includes(k) ? 1 : 2;
    output[k] = usable && points(row[k]) && row[k] <= limit ? row[k] : null;
  }
  const c = row.changes;
  if (record(c) && count(c.games) && c.games > 0 && c.games <= 32 && count(c.axes)) {
    const rate = (value, n, limit = 1) => n && points(value) && value <= limit ? value : null;
    const buttons = {};
    for (const key of ["jump", "boost", "handbrake"]) {
      const b = c.buttons?.[key];
      if (!count(b?.presses) || !count(b?.releases)) return output;
      buttons[key] = { presses:b.presses, pressRecall:rate(b.pressRecall,b.presses),
        releases:b.releases, releaseRecall:rate(b.releaseRecall,b.releases) };
    }
    output.changes = { games:c.games, axes:c.axes, mae:rate(c.mae,c.axes,2),
      repeatMae:rate(c.repeatMae,c.axes,2), buttons };
  }
  return output;
}

// The dashboard receives aggregate scores only. Never publish game pins, paths,
// worker messages, or arbitrary additional properties from checkpoint history.
function learningProgress(state, trained) {
  if (state?.version !== 1 || state.interval !== 100 || state.games !== 9 ||
      !Array.isArray(state.rows) || state.rows.length > 160 || !record(state.best)) return;
  const limits = { approaches:120, defense:24, recovery:18, positioning:24, quickApproach:120, quickRecovery:18 };
  const errors = ["steer","throttle","pitch","yaw","roll","changes"];
  const rates = ["buttons","secondTiming","dodge","doubleJump","preserve","backError",
    ...["jump","boost","handbrake"].flatMap(k => [k,k+"Recall",k+"Precision"]),
    ...[100,250,500,1000,3000].map(ms => "forecast"+ms)];
  const keys = [...Object.keys(limits), ...errors, ...rates];
  const valid = (key, value) => limits[key] ? count(value) && value <= limits[key] :
    points(value) && value <= (errors.includes(key) ? 2 : 1);
  const rows = [], best = {};
  for (const row of state.rows) {
    if (!count(row?.trained) || row.trained > trained || row.trained <= (rows.at(-1)?.trained ?? -1) ||
        !record(row.values)) return;
    const values = {};
    for (const key of keys) if (valid(key, row.values[key])) values[key] = row.values[key];
    if (Object.keys(values).length) rows.push({trained:row.trained, values});
  }
  for (const key of keys) {
    const entry = state.best[key];
    if (count(entry?.trained) && entry.trained <= trained && valid(key, entry.value))
      best[key] = {trained:entry.trained, value:entry.value};
  }
  const result = { version:1, interval:100, games:9, rows, best };
  const j = state.secondJump;
  const fields = ["trained","known","matched","wrong","missed","presses","waits","falseBack","falsePress",
    "directional","neutral","matchedDirectional","matchedNeutral","wrongBack"];
  if (j?.games === 9 && fields.every(key => count(j[key])) && j.trained <= trained &&
      j.known === j.directional+j.neutral && j.known <= j.presses &&
      j.matched+j.wrong+j.missed === j.known && j.wrongBack <= j.wrong &&
      j.matchedDirectional+j.matchedNeutral === j.matched && j.matchedDirectional <= j.directional &&
      j.matchedNeutral <= j.neutral && j.falseBack <= j.falsePress && j.falsePress <= j.waits)
    result.secondJump = Object.fromEntries(fields.map(key => [key, j[key]]));
  if (count(state.pending) && state.pending <= trained) result.pending = state.pending;
  if (count(state.next) && state.next >= trained && state.next <= trained+100) result.next = state.next;
  for (const key of ["drillIssue","replayIssue"]) if (state[key] === true) result[key] = true;
  return result;
}

function replayLearning(data, trained, learner) {
  if (data?.version !== 1 || !points(data.rate) || data.rate > .001 ||
      !count(data.next) || data.next > trained+100 || !count(data.mentored)) return;
  const {stability:s, retention:r, contenders:c} = data;
  const scale = n => Number.isFinite(n) && n >= .60 && n <= 1.15;
  const score = n => points(n) && n <= 1;
  if (s?.version !== 1 || !scale(data.scale) || !count(s.checks) || !count(s.stable) ||
      s.stable > s.checks || (s.checks && (!score(s.score) || !score(s.smoothed))) ||
      !["warming","improving","unstable","regressing","plateau","steady","mastered"].includes(s.reason) ||
      r?.version !== 1 || !count(r.stored) || r.stored > 6048 || !count(r.reviewed) ||
      !count(r.rehearsals) || data.mentored > r.rehearsals || !record(r.modes) ||
      !modes.every(k => count(r.modes[k])) || modes.reduce((n,k) => n+r.modes[k],0) !== r.stored ||
      c?.version !== 1 || !count(c.count) || c.count > 6 || !record(c.best) ||
      (c.count && (!count(c.latest) || c.latest > learner))) return;
  const best = {};
  for (const mode of modes) {
    const n = c.best[mode];
    if (c.count && count(n) && n <= c.latest) best[mode] = n;
  }
  return {scale:data.scale, rate:data.rate, next:data.next, unavailable:data.unavailable===true,
    ...(Array.isArray(data.retryCounts) && data.retryCounts.length === 3 && data.retryCounts.every(count)
       ? {retryCounts:data.retryCounts.slice()} : {}),
    reason:s.reason, checks:s.checks, stable:s.stable, smoothed:s.checks ? s.smoothed : null,
    stored:r.stored, reviewed:r.reviewed, rehearsals:r.rehearsals, mentored:data.mentored,
    modes:modes.map(k => r.modes[k]), count:c.count, latest:c.count ? c.latest : null, best};
}

// A team check has one outcome at most per skill and field. Never send the
// scenarios, driver packets or the text of a trainer exception to the viewer.
function teamworkSnapshot(data, learner) {
  if (data?.version !== 1 || !count(learner) || !Array.isArray(data.history) ||
      data.history.length > 12 || !record(data.practice)) return;
  const styles = ["aggressive","passive","erratic"];
  const skills = ["rotation","cover","spacing","passing","receiving","transition","discipline","aerial"];
  const readCounts = (result, legacy = false) => {
    if (!count(result?.fields) || !record(result.counts)) return;
    const counts = {};
    for (const skill of skills) {
      const pair = result.counts[skill];
      if (legacy && skill === "aerial" && pair === undefined) {
        counts[skill] = [0,0];
        continue;
      }
      if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(count) ||
          pair[0] > pair[1] || pair[1] > result.fields) return;
      counts[skill] = pair.slice();
    }
    return counts;
  };
  const {batches,fields,optimized,byMode,byPartner} = data.practice;
  const breakdown = (source, keys) => {
    if (!record(source) || !keys.every(k => count(source[k] ?? 0)) ||
        keys.reduce((sum,k) => sum + (source[k] ?? 0),0) !== fields) return;
    return Object.fromEntries(keys.map(k => [k, source[k] ?? 0]));
  };
  const practice = {batches,fields,optimized,byMode:breakdown(byMode, ["2","3"]),
    byPartner:breakdown(byPartner, [...styles,"nexto","champion"])};
  if (![batches,fields,optimized].every(count) || !practice.byMode || !practice.byPartner) return;
  if (record(data.practice.aerials)) {
    const {launches,high,frames} = data.practice.aerials;
    if ([launches,high,frames].every(count) && high <= launches) practice.aerials = {launches,high,frames};
  }
  if (record(data.practice.passes)) {
    const {passes,frames,rotations,rotationFrames} = data.practice.passes;
    if ([passes,frames].every(count)) {
      practice.passes = {passes,frames};
      if ([rotations,rotationFrames].every(count))
        Object.assign(practice.passes, {rotations,rotationFrames});
    }
  }
  // Scored practice starts cover only the current criteria, not the entire
  // lifetime practice counter or the separately sampled held-out checks.
  const outcomes = data.practice.outcomes;
  if (record(outcomes) && count(outcomes.criteria) && outcomes.criteria > 0 &&
      count(outcomes.batches) && outcomes.batches <= batches && count(outcomes.fields) &&
      outcomes.fields <= fields && outcomes.batches <= outcomes.fields &&
      (outcomes.batches > 0 || outcomes.fields === 0)) {
    const counts = readCounts(outcomes);
    if (counts) practice.outcomes = {criteria:outcomes.criteria, batches:outcomes.batches,
      fields:outcomes.fields, counts};
  }
  const history = [];
  for (const check of data.history) {
    const criteria = check?.criteria === undefined ? 1 : check.criteria;
    if (!count(criteria) || !criteria || !count(check?.update) || check.update > learner ||
        check.update <= (history.at(-1)?.update ?? -1) || !record(check.modes)) return;
    const modes = {2:{},3:{}};
    const names = check.modes[2]?.nexto || check.modes[3]?.nexto ? [...styles,"nexto"] : styles;
    for (const mode of [2,3]) {
      for (const name of names) {
        const result = check.modes[mode]?.[name];
        const counts = readCounts(result, criteria === 1);
        if (!counts || !result.fields) return;
        modes[mode][name] = {fields:result.fields, counts};
      }
    }
    history.push({update:check.update, criteria, modes});
  }
  return {version:1, practice, history, issue:!!data.issue};
}

// The live learner's rolling regulation sample is independent of the legacy
// lifetime counters. Drop incomplete samples rather than displaying false zeros.
function rewardDiagnostics(data, learner) {
  if (data?.version !== 1 || !count(learner)) return;
  const { since, windows, decisions, conflicts, blocked } = data;
  if (!count(since) || since > learner || !count(windows) || !windows || windows > 192 ||
      !count(decisions) || !decisions || !count(conflicts) || conflicts > decisions ||
      !count(blocked) || blocked > decisions || !record(data.byMode) ||
      !modes.every(k => count(data.byMode[k])) ||
      modes.reduce((n, k) => n + data.byMode[k], 0) !== decisions) return;
  const totals = rewardTotals(data.totals, [...rewardKeys, ...offenseKeys, "netIdle", "boostWaste"]);
  if (!totals) return;
  for (const [key, row] of Object.entries(totals)) {
    const { positive, negative } = data.totals[key];
    if (!count(positive) || !count(negative) || positive + negative > decisions ||
        (!positive && row.earned) || (!negative && row.cost)) return;
    Object.assign(row, { positive, negative });
  }
  const byMode = Object.fromEntries(modes.map(k => [k, data.byMode[k]]));
  return { version:1, since, windows, decisions, byMode, totals, conflicts, blocked };
}

function architectureSearch(row) {
  const large = row?.large === true;
  const keys = ["cycle", "rung", "rungs", "trained", "validation", "skipped", "index", "total",
    "waves", "target", "champion", "games", "planned"];
  if (row?.version !== 1 || !keys.every(k => count(row[k])) || !row.cycle || !row.rung ||
      row.rung > row.rungs || row.games > row.planned || row.index > row.total ||
      !["practice", "assessment", "confirmation", "complete"].includes(row.stage) ||
      !Array.isArray(row.designs) || row.designs.length > (large ? 1 : architectures.length-1)) return;
  const output = Object.fromEntries(keys.map(k => [k, row[k]]));
  output.stage = row.stage;
  if ((row.stage === "confirmation" || (large && row.stage === "assessment")) &&
      row.parallel === true && row.waves < row.target) output.parallel = true;
  if (large) {
    output.large = true;
    const planning = planningPractice(row.planning);
    if (planning) output.planning = planning;
    const world = worldModel(row.world);
    if (world) output.world = world;
    if (row.independentNexto !== true) output.comparison = designMatch(row.comparison);
    if (count(row.candidate)) output.candidate = row.candidate;
    if (count(row.offset) && count(row.offset + row.trained)) output.learner = row.offset + row.trained;
    if (count(row.lanLearner) && row.lanLearner <= output.learner) output.lanLearner = row.lanLearner;
    if (row.lanExportIssue === true) output.lanExportIssue = true;
    const teamwork = teamworkSnapshot(row.teamwork, output.learner);
    if (teamwork) output.teamwork = teamwork;
    const rewards = rewardDiagnostics(row.rewardDiagnostics, output.learner);
    if (rewards) output.rewardDiagnostics = rewards;
    const progress = learningProgress(row.progress, row.trained);
    if (progress && count(output.learner)) output.progress = progress;
    const learning = replayLearning(row.learning, row.trained, output.learner);
    if (learning && count(output.learner)) output.learning = learning;
    if (count(row.history) && row.history > 0) output.history = row.history;
    if (row.history === 32 && row.matchMemory === true && Array.isArray(row.memoryTimes) &&
        row.memoryTimes.length === 3 && [2, 8, 25].every((v, i) => row.memoryTimes[i] === v)) {
      output.memoryTimes = [2, 8, 25];
      output.matchMemory = true;
    }
    if (count(row.regulationSeats) && row.regulationSeats && row.regulationSeats % 192 === 0 &&
        count(row.pendingRegulation) && row.pendingRegulation < row.regulationSeats / 192) {
      output.regulationSeats = row.regulationSeats;
      output.pendingRegulation = row.pendingRegulation;
    }
    if (record(row.simStats)) {
      const stats = {};
      for (const key of ["decisions", "optimized", "steps", "regulation", "handovers", "finished",
        "goals", "touches", "draws", "duel", "doubles", "standard"])
        if (count(row.simStats[key])) stats[key] = row.simStats[key];
      // Mixed-team totals cover only games played since the comparison began.
      // Older checkpoints have neither these counters nor the rehearsal counts.
      const { competitiveDecisions, competitiveGoals, explorationGoals, competitiveTouches,
        explorationTouches, playClips, playCommands, replayedEdges, matchedEdges } = row.simStats;
      if (count(competitiveDecisions) && competitiveDecisions <= stats.decisions)
        stats.competitiveDecisions = competitiveDecisions;
      if ([competitiveGoals, explorationGoals, competitiveTouches, explorationTouches].every(count) &&
          competitiveGoals + explorationGoals <= stats.goals && competitiveTouches + explorationTouches <= stats.touches)
        Object.assign(stats, { competitiveGoals, explorationGoals, competitiveTouches, explorationTouches });
      if (count(playClips) && count(playCommands) && playClips <= playCommands) {
        Object.assign(stats, { playClips, playCommands });
        if (count(matchedEdges) && count(replayedEdges) && matchedEdges <= replayedEdges && replayedEdges <= 3 * playCommands)
          Object.assign(stats, { replayedEdges, matchedEdges });
      }
      for (const k of ["assistedKickoffHits", "directKickoffHits", "kickoffCommands"]) {
        if (count(row.simStats[k])) stats[k] = row.simStats[k];
      }
      const {reviewAir, reviewGround, learnedAir, learnedGround, reviewDiverged, reviewCommands, reviewSteps} = row.simStats;
      if ([reviewAir, reviewGround, learnedAir, learnedGround, reviewDiverged, reviewCommands, reviewSteps].every(count) &&
          learnedAir <= reviewAir && learnedGround <= reviewGround && reviewSteps <= reviewCommands)
        Object.assign(stats, {reviewAir, reviewGround, learnedAir, learnedGround, reviewDiverged, reviewCommands, reviewSteps});
      output.simStats = stats;
    }
  }
  if (count(row.trainingPerMinute)) output.trainingPerMinute = row.trainingPerMinute;
  output.incumbent = architectures.includes(row.incumbent) ? row.incumbent : null;
  if (label(row.message)) output.message = row.message;
  if (label(row.lastDecision)) output.lastDecision = row.lastDecision;
  if (count(row.epoch) && row.epoch) output.epoch = row.epoch;
  if (points(row.peakVRAMMiB)) output.peakVRAMMiB = row.peakVRAMMiB;
  if (typeof row.inverseEnabled === "boolean") output.inverseEnabled = row.inverseEnabled;
  const inverse = row.inverseValidation;
  if (count(inverse?.validation) && inverse.validation > 0 &&
      [inverse.mae, inverse.p95].every(values => Array.isArray(values) && values.length === 3 && values.every(points)))
    output.inverseValidation = { validation:inverse.validation, maxError:Math.max(...inverse.mae),
      maxP95:Math.max(...inverse.p95) };
  for (const key of ["airLabels", "simulations"]) if (count(row[key])) output[key] = row[key];
  output.designs = [];
  const fields = ["params", "updates", "examples", "simSteps"];
  for (const entry of row.designs) {
    if (!architectures.includes(entry?.name) || (entry.name === "large") !== large ||
        output.designs.some(d => d.name === entry.name) ||
        typeof entry.active !== "boolean" || !fields.every(k => count(entry[k]))) continue;
    const drills = entry.drills;
    output.designs.push({
      name:entry.name, active:entry.active, ...Object.fromEntries(fields.map(k => [k, entry[k]])),
      seconds:points(entry.seconds) ? entry.seconds : null,
      latencyMs:points(entry.latencyMs) ? entry.latencyMs : null,
      validation:designValidation(entry.validation),
      // Legacy assessments carry the previous candidate's champion result.
      match:large && row.independentNexto !== true && row.stage === "assessment" ? null : designMatch(entry.match),
      drills:record(drills) && count(drills.defense) && drills.defense <= 24 &&
        count(drills.recovery) && drills.recovery <= 18 && count(drills.approaches) && drills.approaches <= 120
        ? { defense:drills.defense, recovery:drills.recovery, approaches:drills.approaches,
            ...(count(drills.positioning) && drills.positioning <= 24 ? { positioning:drills.positioning } : {}) } : null
    });
  }
  if (large) {
    if (output.designs.length !== 1) return;
    const history = championDecisions(row.championHistory, output.learner,
      output.stage === "confirmation" ? output.candidate : undefined);
    if (history.length) output.championHistory = history;
    if (row.independentNexto === true) independentMatches(row, output);
    if (count(row.actorParams) && row.actorParams > 0 && row.actorParams <= output.designs[0].params)
      output.actorParams = row.actorParams;
  }
  return output;
}

function leagueSnapshot(row) {
  const metrics = { league:true, phase:row.phase, updatedAt:row.updatedAt };
  // An incomplete first report still needs live stop controls.
  if (count(row.parentGeneration)) metrics.parentGeneration = row.parentGeneration;
  if (label(row.device)) metrics.device = row.device;
  const search = architectureSearch(row.architecture);
  if (search) metrics.architecture = search;
  if (!count(row.updates) || !count(row.championUpdate) || row.championUpdate > row.updates) return metrics;
  for (const key of ["updates", "championUpdate", "historyUpdate", "historyAcademyUpdate", "workers", "nextExam",
    "sessions", "promotions", "fields", "window", "waves", "decisions", "fineDecisions", "moveUpdates", "moveChosen", "moveOffered"])
    if (count(row[key])) metrics[key] = row[key];
  if (typeof row.precision === "boolean") metrics.precision = row.precision;
  if (record(row.hostMemory)) {
    const { privateMiB, limitMiB, freeMiB, commitFreeMiB } = row.hostMemory;
    if (count(privateMiB) && count(limitMiB) && limitMiB > 0 && count(freeMiB) &&
        (commitFreeMiB === null || count(commitFreeMiB)))
      metrics.hostMemory = { privateMiB, limitMiB, freeMiB, commitFreeMiB };
  }
  if (record(row.transfer)) metrics.transfer = controlTransfer(row.transfer);
  if (count(row.duelFocusSince) && row.duelFocusSince <= metrics.waves)
    metrics.duelFocusSince = row.duelFocusSince;
  const { passSince, maxPasses, optimizationPasses, lastPasses } = row;
  const study = replayStudy(row.replayStudy, row.updates);
  if (study) metrics.replayStudy = study;
  const replayWaves = row.replayWaves ?? 0, accepted = row.updates - passSince - replayWaves;
  if (count(passSince) && count(replayWaves) && count(accepted) && [1, 2].includes(maxPasses) &&
      count(optimizationPasses) && accepted <= optimizationPasses && optimizationPasses <= 2 * accepted) {
    Object.assign(metrics, { passSince, maxPasses, optimizationPasses });
    if (count(lastPasses) && lastPasses <= maxPasses &&
        (lastPasses !== 2 || optimizationPasses > accepted) &&
        (lastPasses !== 1 || optimizationPasses < 2 * accepted)) metrics.lastPasses = lastPasses;
  }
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
  const exam = evaluation(row.exam, row.updates, true), last = evaluation(row.lastExam, row.updates, true);
  metrics.exam = exam?.promote === null ? exam : null;
  metrics.lastExam = last && last.promote !== null ? last : null;
  metrics.examHistory = Array.isArray(row.examHistory) ? row.examHistory.slice(-12)
    .map(e => evaluation(e, row.updates)).filter(e => e && e.promote !== null) : [];
  if (Array.isArray(row.strengthHistory)) metrics.strengthHistory = strengthHistory(row.strengthHistory, row.updates);
  const pool = sparring(row.sparring, row.updates, row.championUpdate);
  if (pool) metrics.sparring = pool;
  if (record(row.skillRecords)) metrics.skillRecords = skillRecords(row.skillRecords, row.updates);
  if (record(row.practiceProfiles))
    metrics.practiceProfiles = practiceProfiles(row.practiceProfiles, row.updates, row.championUpdate);
  const plays = playMemory(row.playMemory, row.updates);
  if (plays) metrics.playMemory = plays;
  if (Array.isArray(row.fundamentals)) metrics.fundamentals = fundamentals(row.fundamentals, row.updates);
  if (count(row.rewardsSince) && row.rewardsSince <= row.updates) {
    metrics.rewardsSince = row.rewardsSince;
    const totals = rewardTotals(row.rewardTotals, rewardKeys);
    if (totals) metrics.rewardTotals = totals;
    if (count(row.boostSince) && row.boostSince >= row.rewardsSince && row.boostSince <= row.updates) {
      metrics.boostSince = row.boostSince;
      metrics.boostUsage = fuelUsage(row.boostUsage);
      const fuel = rewardTotals(row.rewardTotals, ["boostWaste"]);
      if (totals && fuel) Object.assign(totals, fuel);
    }
    // Each new group starts at its own update. Missing rows must not erase older totals.
    if (count(row.offenseSince) && row.offenseSince >= row.rewardsSince && row.offenseSince <= row.updates) {
      metrics.offenseSince = row.offenseSince;
      const offense = rewardTotals(row.rewardTotals, offenseKeys);
      if (totals && offense) Object.assign(totals, offense);
      if (count(row.netIdleSince) && row.netIdleSince >= row.offenseSince && row.netIdleSince <= row.updates) {
        metrics.netIdleSince = row.netIdleSince;
        const idle = rewardTotals(row.rewardTotals, ["netIdle"]);
        if (totals && idle) Object.assign(totals, idle);
        if (record(row.netIdleWindow)) {
          const { waves, ticks, decisions, hz } = row.netIdleWindow;
          if (count(waves) && waves > 0 && waves <= 64 && hz === 15 &&
              count(ticks) && count(decisions) && ticks <= decisions && decisions > 0)
            metrics.netIdleWindow = { waves, ticks, decisions, hz };
        }
      }
    }
  }
  if (count(row.outcomeSince) && row.outcomeSince <= row.updates) {
    metrics.outcomeSince = row.outcomeSince;
    for (const key of ["impactCredits", "entryCredits", "speedCredits"])
      if (count(row[key])) metrics[key] = row[key];
    if (Number.isFinite(row.learningRate) && row.learningRate >= .0000075 && row.learningRate <= .000015)
      metrics.learningRate = row.learningRate;
  }
  if (count(row.drivingSince) && row.drivingSince <= row.updates) metrics.drivingSince = row.drivingSince;
  if (count(row.driveTrials)) metrics.driveTrials = row.driveTrials;
  if (count(row.steeringSince) && row.steeringSince <= row.updates) {
    metrics.steeringSince = row.steeringSince;
    if (count(row.turnExamples)) metrics.turnExamples = row.turnExamples;
    if (count(row.routeTests) && count(row.routeExamples) && row.routeExamples <= row.routeTests) {
      metrics.routeTests = row.routeTests;
      metrics.routeExamples = row.routeExamples;
    }
  }
  if (label(row.benchmarkError)) metrics.benchmarkError = row.benchmarkError;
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
