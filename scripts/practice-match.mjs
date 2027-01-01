// A bounded projection of the match trainer's telemetry. Keep identities,
// replay contents, internal errors and filesystem paths off the local page.
import { watchSkills } from "./practice-skills.mjs";
import { drivingLevels } from "./practice-academy.mjs";
import { projectTrends } from "./practice-trends.mjs";

const skillIds = new Set(["driving", ...watchSkills]);
const count = n => Number.isSafeInteger(n) && n >= 0;
const bounded = v => Number.isFinite(v) && Math.abs(v) < 1e9;
const mode = n => [1, 2, 3].includes(n);
const text = (v, size = 80) => typeof v === "string" && v.length <= size &&
  /^[\p{L}\p{N}][\p{L}\p{N}(),. %°'’+·×<>=≤≥:/&!?–—-]*$/u.test(v) && !v.replace(/(?<=\d)\/(?=\d)/g, "").includes("/") ? v : undefined;

export function completedAcademy(lesson) {
  const stage = lesson?.curriculum;
  return lesson?.phase === "mastered" && lesson.suite?.finished === true &&
    stage?.levels >= drivingLevels && stage.level === stage.levels;
}

function counts(row, keys) {
  return Object.fromEntries(keys.filter(k => count(row?.[k])).map(k => [k, row[k]]));
}

function record(row, size) {
  const fields = ["games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "touches",
    "shots", "saves", "boostPickups", "decisions", "openTouches", "chains", "teamPlays", "longDecisions",
    "kickoffShots", "retained", "giveaways", "completedPasses", "contestedTouches"];
  const stats = counts(row, fields);
  if (!stats.games || stats.wins + stats.losses + stats.draws !== stats.games) return null;
  if (count(row.pressureWins) && row.pressureWins <= stats.openTouches) stats.pressureWins = row.pressureWins;
  if (count(row.createdShots) && row.createdShots <= stats.shots) stats.createdShots = row.createdShots;
  if (bounded(row.decisionMs) && row.decisionMs >= 0) stats.decisionMs = row.decisionMs;
  // Older reports used doubleCommits for proximity alone. A shared team
  // sample count identifies the new open-play measurement.
  const { rotationSamples, crowdedTicks, doubleCommits, extraChallengers, yields, supportDecisions } = row;
  if (mode(size) && size > 1 && count(rotationSamples) && rotationSamples > 0 &&
      count(crowdedTicks) && crowdedTicks <= rotationSamples &&
      count(doubleCommits) && doubleCommits <= crowdedTicks &&
      count(extraChallengers) && extraChallengers >= doubleCommits &&
      extraChallengers <= (size - 1) * doubleCommits) {
    Object.assign(stats, { rotationSamples, crowdedTicks, doubleCommits, extraChallengers });
    if (count(supportDecisions) && supportDecisions <= stats.decisions && count(yields) && yields <= supportDecisions) {
      Object.assign(stats, { supportDecisions, yields });
    }
  }
  return stats;
}

function pairedResults(m, row) {
  // Mixed-mode comparisons are one inseparable set. Do not turn a partial
  // set into a single-mode result through the old pairedReference alias.
  const refs = row.pairedReferences ?? [row.pairedReference];
  if (!Array.isArray(refs) || ![1, 3].includes(refs.length)) return;
  const { testedAt, generation } = refs[0] ?? {};
  if (!count(testedAt) || !count(generation) || generation > testedAt) return;
  const tests = m.benchmarks.filter(t => t.opponent === "Nexto" && t.generation === testedAt);
  if (tests.length !== refs.length) return;
  const split = refs.length === 3;
  const complete = r => r.games === 8 && count(r.goalsFor) && count(r.goalsAgainst);
  if (split && !tests.every(complete)) return;
  const paired = [];
  for (const ref of refs) {
    const result = record(ref, ref?.mode);
    if (!result || !mode(ref.mode) || ref.testedAt !== testedAt || ref.generation !== generation ||
        paired.some(r => r.mode === ref.mode) || (split ? !complete(result) : result.games === 8) ||
        !tests.some(t => t.mode === ref.mode && t.games === result.games)) return;
    paired.push({ ...result, generation, testedAt, mode: ref.mode });
  }
  if (split) m.pairedReferences = paired;
  else m.pairedReference = paired[0];
}

function ladderMetrics(row) {
  if (!mode(row?.mode)) return;
  const { tier, tiers, delayMs, games, fullGames, windowSize } = row;
  const window = counts(row.window, ["games", "wins", "draws", "losses", "goalsFor", "goalsAgainst"]);
  if (![tier, tiers, delayMs, games, fullGames, windowSize].every(count) || tier < 1 || tier > tiers ||
      tiers !== 7 || delayMs !== Math.round(1000 * (tiers - tier) / 15) || fullGames > games ||
      windowSize !== 24 || Object.keys(window).length !== 6 || window.games > windowSize ||
      window.games > (delayMs ? games - fullGames : fullGames) ||
      window.wins + window.draws + window.losses !== window.games) return;
  // Keep individual scores and inactive modes in the trainer.
  return { mode: row.mode, tier, tiers, delayMs, games, fullGames, windowSize, window };
}

function demonstrations(row, generation) {
  if (!row || !count(generation)) return;
  const { startedAt, games, accepted, used, buffered, capacity, batch } = row;
  const keys = ["pressure", "control", "shot", "pass", "boost", "save"];
  const kinds = counts(row.kinds, keys);
  if (![startedAt, games, accepted, used, buffered, batch].every(count) || startedAt > generation ||
      capacity !== 4096 || buffered > Math.min(accepted, capacity) || batch > used ||
      (!games && accepted) || (!accepted && used) || Object.keys(kinds).length !== keys.length ||
      keys.reduce((sum, key) => sum + kinds[key], 0) !== accepted) return;
  return { startedAt, games, accepted, used, buffered, capacity, batch, kinds };
}

function controlExchange(row, games) {
  const keys = ["variedGames", "replayGames", "lanGames", "retryGames", "standardGames", "NextoGames",
    "standardExamples", "NextoExamples", "lessonUses", "returnedTactics"];
  const e = counts(row, keys);
  if (Object.keys(e).length !== keys.length) return;
  // Tracking may start after training resumed. Sources and opponents
  // describe the same games, and an example can be used repeatedly.
  const starts = e.variedGames + e.replayGames + e.lanGames + e.retryGames;
  if (starts > games || e.standardGames + e.NextoGames > starts ||
      (!e.standardGames && e.standardExamples) || (!e.NextoGames && e.NextoExamples) ||
      (e.lessonUses && !e.standardExamples && !e.NextoExamples) || (!starts && e.returnedTactics)) return;
  return e;
}

function regulationPair(r, generation) {
  if (!count(r?.games) || !r.games || !mode(r.mode) || !count(r.generation) || r.generation > generation ||
      r.seconds !== 300 || ![0, 1].includes(r.side) || !["protected", "standard"].includes(r.rival) ||
      !count(r.interval) || !r.interval) return;
  const pair = { generation: r.generation, games: r.games, mode: r.mode, side: r.side, rival: r.rival,
    interval: r.interval, seconds: r.seconds };
  for (const k of ["assisted", "autonomous"]) {
    const game = r[k];
    const keys = ["goalsFor", "goalsAgainst", "touches", "decisions", "kickoffs", "overtimeTicks"];
    const stats = counts(game, keys);
    if (Object.keys(stats).length !== keys.length || !stats.kickoffs || typeof game.capped !== "boolean" ||
        stats.decisions % r.mode || stats.overtimeTicks > 4500 ||
        stats.decisions < r.mode * (4500 + stats.overtimeTicks)) return;
    pair[k] = { ...stats, capped: game.capped };
  }
  return pair;
}

const rivals = ["protected", "standard", "Nexto", "self"];

function matchRecord(row) {
  const r = counts(row, ["games", "wins", "draws", "losses", "goalsFor", "goalsAgainst"]);
  if (Object.keys(r).length !== 6 || r.wins + r.draws + r.losses !== r.games ||
      r.wins > r.goalsFor || r.losses > r.goalsAgainst ||
      (!r.games && (r.goalsFor || r.goalsAgainst))) return;
  return r;
}

function fullGame(row, live) {
  if (!mode(row?.mode) || ![0, 1].includes(row.side) || !rivals.includes(row.rival) ||
      !count(row.goalsFor) || !count(row.goalsAgainst)) return;
  const game = { mode: row.mode, side: row.side, rival: row.rival, goalsFor: row.goalsFor,
    goalsAgainst: row.goalsAgainst };
  if (live) {
    if (!bounded(row.remaining) || row.remaining < 0 || row.remaining > 300 ||
        typeof row.overtime !== "boolean" || (row.overtime && row.remaining > 0)) return;
    return { ...game, remaining: row.remaining, overtime: row.overtime };
  }
  const stats = counts(row, ["decisions", "touches", "overtimeTicks", "kickoffs"]);
  if (Object.keys(stats).length !== 4 || !stats.kickoffs || typeof row.capped !== "boolean" ||
      stats.overtimeTicks > 4500 || stats.decisions % row.mode ||
      stats.decisions < row.mode * (4500 + stats.overtimeTicks)) return;
  return { ...game, ...stats, capped: row.capped };
}

function matchPractice(p, generation) {
  if (p?.version !== 1 || !count(p.started) || p.started > generation || p.target !== 85) return;
  const result = { version: 1, started: p.started, target: p.target };
  for (const key of ["assisted", "autonomous"]) {
    const row = p[key], games = matchRecord(row), opponents = counts(row?.opponents, rivals);
    // An update may cover just part of a match. Its decisions count toward
    // the training mix immediately. Its result waits for the final whistle.
    if (!games || !count(row.decisions) || !count(row.fullDecisions) ||
        row.fullDecisions > row.decisions || row.fullDecisions < games.games * 4500 ||
        rivals.reduce((total, name) => total + opponents[name], 0) !== games.games) return;
    const record = { ...games, decisions: row.decisions, fullDecisions: row.fullDecisions, opponents };
    const last = fullGame(row.last, false), nexto = matchRecord(row.nexto);
    if (Array.isArray(row.liveGames) && row.liveGames.length <= 2)
      record.liveGames = row.liveGames.map(game => fullGame(game, true)).filter(Boolean);
    if (last && opponents[last.rival] && last.decisions <= row.fullDecisions) record.last = last;
    if (nexto && nexto.games === Math.min(20, opponents.Nexto)) record.nexto = nexto;
    const trends = projectTrends(row, p.started, generation);
    if (trends) record.trends = trends;
    result[key] = record;
  }
  const review = counts(p.review, ["pending", "found", "tried", "improved"]);
  if (Object.keys(review).length === 4 && review.pending <= review.found && review.improved <= review.tried) {
    const attacks = counts(p.review, ["attacksFound", "attacksTried", "attacksImproved"]);
    if (attacks.attacksFound <= review.found && attacks.attacksTried <= review.tried &&
        attacks.attacksImproved <= Math.min(attacks.attacksTried, review.improved))
      Object.assign(review, attacks);
    if (["kickoff", "conceded", "giveaway", "ownGoal", "unfamiliar", "attack"].includes(p.review.lastKind))
      review.lastKind = p.review.lastKind;
    // Only failed learner retries can receive a separate instructor run.
    const { paired, corrected, replayStarts, lanStarts, stalled } = p.review;
    if (count(paired) && paired <= review.tried - review.improved && count(corrected) && corrected <= paired)
      Object.assign(review, { paired, corrected });
    const driver = result.autonomous;
    if (count(stalled) && stalled <= driver.fullDecisions) review.stalled = stalled;
    if (count(replayStarts) && count(lanStarts) && replayStarts + lanStarts <= driver.decisions - driver.fullDecisions)
      Object.assign(review, { replayStarts, lanStarts });
    result.review = review;
  }
  // These events can start later than match training and include unfinished games.
  if (p.priorities?.version === 1) {
    const events = ["goalsFor", "goalsAgainst", "saves", "assists",
      "ourPossessions", "theirPossessions", "denials", "shots"];
    const r = counts(p.priorities, ["started", "decisions", ...events]);
    if (r.started >= p.started && r.started <= generation && r.decisions <= result.autonomous.fullDecisions &&
        r.assists <= r.goalsFor && r.denials <= r.ourPossessions && events.every(k => r[k] <= r.decisions))
      result.priorities = { version: 1, ...r };
  }
  return result;
}

function kickoffTests(test, foundation, generation, autonomous) {
  const tested = test?.generation;
  if (!count(tested) || tested < foundation || tested > generation) return;
  const result = { generation: tested };
  const keys = ["games", "wins", "neutral", "losses", "first", "unanswered"];
  for (const key of ["reference", "candidate", "direct"]) {
    if (key === "direct" && (!autonomous?.updates || tested <= autonomous.started)) continue;
    const r = counts(test[key], keys);
    // Each mode has one start per color. A first touch and an unanswered
    // opponent touch are mutually exclusive, independent of the outcome.
    if (Object.keys(r).length !== keys.length || r.games !== 6 ||
        r.wins + r.neutral + r.losses !== r.games || r.first + r.unanswered > r.games) {
      if (key === "direct") continue;
      return;
    }
    result[key] = r;
  }
  return result;
}

export function retainedMemory(row, generation) {
  if (!row) return;
  const { sequences, capacity, labels, accepted, strength, streak, assessedAt } = row;
  if (!count(sequences) || ![64, 128].includes(capacity) || sequences > capacity || labels !== 8 * sequences ||
      !count(accepted) || accepted < sequences || !count(streak) || streak > 4 || strength !== 1 - streak / 4 ||
      !count(assessedAt) || assessedAt > generation) return;
  const result = { sequences, capacity, labels, accepted, strength, streak, assessedAt };
  // The checkpoint contains observations and control sequences. Expose only
  // counts for known categories, including sparse groups in a new bank.
  for (const [key, names] of [["byKind", ["shot", "save", "pass", "control", "pressure", "aerial", "challenge", "recovery"]],
    ["bySource", ["autonomous", "assisted", "teacher"]]]) {
    const groups = counts(row[key], names);
    if (Object.values(groups).reduce((n, value) => n + value, 0) !== sequences) return;
    result[key] = groups;
  }
  return result;
}

function retainedControls(row, generation, decisions) {
  const result = retainedMemory(row, generation);
  if (!result) return;
  const keys = ["launches", "offered", "chosen", "runUps", "openPlay", "decisions", "interrupted"];
  const usage = counts(row, keys);
  const academy = row.academy ?? 0;
  if (Object.keys(usage).length === keys.length && usage.launches === 5 && usage.decisions <= decisions &&
      usage.chosen <= usage.offered && usage.offered <= usage.decisions &&
      count(academy) && usage.runUps + usage.openPlay + academy === usage.chosen &&
      usage.interrupted <= usage.offered - usage.chosen)
    Object.assign(result, usage, row.academy == null ? {} : { academy });
  const timing = counts(row, ["savedOffered", "savedStarted", "savedCompleted", "savedInterrupted",
    "academyContinued", "directContinued"]);
  if (timing.savedOffered <= result.offered && timing.savedStarted <= timing.savedOffered &&
      timing.savedCompleted <= timing.savedStarted && timing.savedInterrupted <= decisions &&
      timing.academyContinued <= academy && timing.directContinued <= decisions)
    Object.assign(result, timing);
  return result;
}

function examRecord(row) {
  const score = matchRecord(row);
  if (!score || !Object.values(score).every(bounded)) return;
  const extra = counts(row, ["openTouches", "shots", "saves"]);
  if (Object.keys(extra).length === 3 && Object.values(extra).every(bounded)) Object.assign(score, extra);
  return score;
}

function examResults(rows, item) {
  if (!Array.isArray(rows) || rows.length !== item.completed) return;
  const results = [];
  for (const [i, row] of rows.entries()) {
    // Mirror the frozen schedule. A missing or duplicate seat would skew a paired comparison.
    const mode = 1 + Math.floor(i / (item.nexto ? 8 : 4)), side = Math.floor(i / 2) % 2;
    const driver = i % 2 ? "challenger" : "incumbent";
    const rival = item.nexto && i % 8 >= 4 ? "Nexto" : "protected";
    const stats = examRecord(row?.stats);
    if (row?.driver !== driver || row.mode !== mode || row.side !== side || row.rival !== rival ||
        stats?.games !== 1 || stats.openTouches === undefined ||
        Math.sign(stats.goalsFor - stats.goalsAgainst) !== stats.wins - stats.losses) return;
    results.push({ driver, mode, side, rival, stats });
  }
  if (item.completed === item.total) {
    for (const driver of ["incumbent", "challenger"]) {
      const games = results.filter(r => r.driver === driver);
      for (const [key, value] of Object.entries(item[driver]))
        if (games.reduce((sum, r) => sum + r.stats[key], 0) !== value) return;
    }
  }
  return results;
}

function examSummary(t, generation, champion) {
  if (!t || !count(t.generation) || t.generation > generation ||
      typeof t.autonomous !== "boolean" || typeof t.nexto !== "boolean" ||
      t.total !== (t.nexto ? 24 : 12) || !count(t.completed) || t.completed > t.total) return;
  const item = { generation: t.generation, autonomous: t.autonomous, nexto: t.nexto,
    completed: t.completed, total: t.total };
  if (champion !== undefined) {
    const c = t.current;
    if (t.completed >= t.total || t.generation <= champion) return;
    if (mode(c?.mode) && ["Nexto", "protected"].includes(c.rival) &&
        ["incumbent", "challenger"].includes(c.driver) && bounded(c.remaining) &&
        c.remaining >= 0 && c.remaining <= 300)
      item.current = { mode: c.mode, rival: c.rival, driver: c.driver, remaining: c.remaining };
  } else {
    const old = examRecord(t.incumbent), challenger = examRecord(t.challenger);
    if (t.completed !== t.total || !count(t.previous) || t.previous >= t.generation ||
        typeof t.promoted !== "boolean" || old?.games !== t.total/2 || challenger?.games !== old.games) return;
    Object.assign(item, { previous: t.previous, promoted: t.promoted, incumbent: old, challenger });
    if (count(t.finished) && t.finished >= t.generation && t.finished <= generation) item.finished = t.finished;
  }
  return item;
}

function lanComparison(p, generation) {
  if (p?.version !== 1 || !count(p.generation) || p.generation > generation ||
      !count(p.rounds) || !count(p.promotions) || p.promotions > p.rounds) return;
  const result = counts(p, ["generation", "rounds", "promotions"]);
  for (const key of ["trial", "last"]) {
    const item = examSummary(p[key], generation, key === "trial" ? p.generation : undefined);
    if (!item) continue;
    const results = examResults(p[key].results, item);
    result[key] = results ? { ...item, results } : item;
  }
  if (Array.isArray(p.history) && p.history.length <= Math.min(32, p.rounds)) {
    const history = [];
    for (const row of p.history) {
      const item = examSummary(row, generation), prev = history.at(-1);
      if (!item?.finished || (prev && (item.generation <= prev.finished ||
          item.previous !== (prev.promoted ? prev.generation : prev.previous)))) return result;
      history.push(item);
    }
    const last = history.at(-1);
    if (last) {
      // Both are projections with a fixed field order. Reject a stale or
      // conflicting verdict rather than showing it beside the latest one.
      const latest = examSummary(p.last, generation);
      if (JSON.stringify(last) !== JSON.stringify(latest) ||
          (last.promoted ? last.generation : last.previous) !== p.generation) return result;
    }
    result.history = history;
  }
  return result;
}

function autonomousTraining(a, generation, continuous) {
  if (a?.version !== 1 || !count(a.started) || !count(a.updates) || a.started + a.updates > generation ||
      !count(a.initialTarget) || !a.initialTarget || !count(a.initialExamples) || a.initialExamples > a.initialTarget ||
      a.ready !== (a.initialTarget === a.initialExamples) || typeof a.selected !== "boolean" ||
      (!a.ready && a.updates) || (a.selected && !a.updates) || !count(a.coachingUpdates)) return;
  const keys = ["games", "decisions", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "touches",
    "shots", "saves", "ownGoalTouches", "jumps", "boosts", "handbrakes"];
  const totals = counts(a.totals, keys);
  if (Object.keys(totals).length !== keys.length || totals.games !== totals.wins + totals.draws + totals.losses ||
      ["jumps", "boosts", "handbrakes"].some(k => totals[k] > totals.decisions) ||
      !!(continuous ? totals.decisions : totals.games) !== !!a.updates) return;
  const result = { started: a.started, updates: a.updates, ready: a.ready, selected: a.selected,
    initialTarget: a.initialTarget, initialExamples: a.initialExamples, coachingUpdates: a.coachingUpdates, totals };
  const retention = a.ready && retainedControls(a.retention, generation, totals.decisions);
  if (retention) result.retention = retention;
  const promotion = lanComparison(a.promotion, generation);
  if (promotion) result.promotion = promotion;
  if (count(a.buttons?.generation) && a.buttons.generation <= generation) {
    const buttons = { generation: a.buttons.generation };
    for (const k of ["jump", "boost", "slide"]) {
      const b = counts(a.buttons[k], ["presses", "matched", "extra", "releases", "released"]);
      if (b.matched <= b.presses && b.released <= b.releases && b.presses + b.extra + b.releases <= 512)
        buttons[k] = b;
    }
    if (buttons.jump && buttons.boost && buttons.slide) result.buttons = buttons;
  }
  for (const [key, names] of [["sources", ["varied", "replay", "retry", "lan", ...(a.sources?.regulation === undefined ? [] : ["regulation"])]],
    ["rivals", rivals]]) {
    const values = counts(a[key], names);
    if (names.reduce((n, k) => n + values[k], 0) === totals.games) result[key] = values;
  }
  const s = a.selection;
  if (count(s?.generation) && s.generation > a.started && s.generation <= generation &&
      [6, 8].includes(s.starts) && [-1, 0, 1].includes(s.screen)) {
    result.selection = { generation: s.generation, starts: s.starts, screen: s.screen };
    if ([-1, 0, 1].includes(s.confirmation)) result.selection.confirmation = s.confirmation;
    if (s.kickoffRegression === true) result.selection.kickoffRegression = true;
  }
  return result;
}

function independentControls(row, generation) {
  if (row?.version !== 1 || !count(generation)) return;
  const { foundationGeneration, updates, benchmark } = row;
  if (!count(foundationGeneration) || !count(updates) || updates > generation - foundationGeneration) return;
  const fields = ["games", "goalsFor", "goalsAgainst", "shots", "saves", "touches", "ownGoalTouches"];
  const commands = ["changed", "jumps", "boosts", "handbrakes"];
  function outcomes(source, extra) {
    const keys = [...fields, ...extra];
    const stats = counts(source, keys);
    if (Object.keys(stats).length !== keys.length || stats.shots > stats.touches ||
        stats.saves > stats.touches || stats.ownGoalTouches > Math.min(stats.touches, stats.goalsAgainst)) return;
    return stats;
  }
  const totals = outcomes(row.totals, ["decisions", ...commands]);
  const practice = matchPractice(row.matchPlay, generation);
  if (!totals || commands.some(k => totals[k] > totals.decisions) ||
      (!totals.games && !practice && Object.values(totals).some(Boolean))) return;
  const result = { version: 1, foundationGeneration, updates, totals, benchmark: null };
  const exchange = controlExchange(row.exchange, totals.games);
  if (exchange) result.exchange = exchange;
  const autonomous = autonomousTraining(row.autonomous, generation, practice);
  const kickoffs = kickoffTests(row.kickoffs, foundationGeneration, generation, autonomous);
  if (kickoffs) result.kickoffs = kickoffs;
  if (autonomous) {
    result.autonomous = autonomous;
    const regulation = regulationPair(row.regulation, generation);
    if (practice) result.matchPlay = practice;
    else if (!row.matchPlay && regulation && regulation.games === autonomous.sources?.regulation && regulation.games <= totals.games)
      result.regulation = regulation;
  }

  function matched(test, minimum) {
    const { generation: tested, seconds } = test ?? {};
    if (!count(tested) || tested < foundationGeneration || tested > generation || !count(seconds) || !seconds) return;
    const scores = ["wins", "draws", "losses"];
    const reference = outcomes(test.reference, scores);
    const candidate = outcomes(test.candidate, scores);
    for (const stats of [reference, candidate]) {
      if (!stats || stats.games < minimum || stats.games % 2 ||
          stats.wins + stats.draws + stats.losses !== stats.games ||
          stats.wins > stats.goalsFor || stats.losses > stats.goalsAgainst) return;
    }
    if (reference.games !== candidate.games) return;
    const comparison = { generation: tested, seconds, reference, candidate };
    if (test.direct && autonomous?.updates && tested > autonomous.started) {
      const direct = outcomes(test.direct, scores);
      if (direct?.games === reference.games && direct.wins + direct.draws + direct.losses === direct.games &&
          direct.wins <= direct.goalsFor && direct.losses <= direct.goalsAgainst) comparison.direct = direct;
    }
    return comparison;
  }
  if (benchmark !== null) {
    result.benchmark = matched(benchmark, 6);
    if (!result.benchmark) return;
    const fields = ["decisions", "jumpChanges", "boostChanges", "handbrakeChanges"];
    const buttons = counts(benchmark.buttons, fields);
    if (buttons.decisions > 0 && fields.slice(1).every(k => buttons[k] <= buttons.decisions))
      result.benchmark.buttons = buttons;
  }
  const modes = row.nexto?.modes;
  if (row.nexto?.seconds === 8 && Array.isArray(modes) && modes.length && modes.length <= 3 &&
      modes.every(mode) && new Set(modes).size === modes.length) {
    const nexto = matched(row.nexto, 2 * modes.length);
    if (nexto) result.nexto = { ...nexto, modes: [...modes] };
  }
  return result;
}

function nextoTrend(m) {
  if (m.stage !== 7 || !count(m.stageUpdates) || !count(m.generation) || m.stageUpdates > m.generation) return;
  // Only Stage 7 has 45-second screens. A finalist's shorter paired tests
  // replace the screen and cannot be combined with it, even if incomplete.
  const entry = m.generation - m.stageUpdates;
  const rows = m.benchmarks.filter(t => t.opponent === "Nexto" && t.generation > entry);
  const fields = ["games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "shots"];
  const screens = rows.filter(t => t.games === 4 && count(t.kickoffShots) &&
    fields.every(key => count(t[key]) && bounded(t[key])) &&
    t.wins <= t.goalsFor && t.losses <= t.goalsAgainst &&
    rows.filter(other => other.generation === t.generation).length === 1)
    .sort((a, b) => a.generation - b.generation).slice(-12);
  if (!screens.length) return;
  function window(tests) {
    if (!tests.length) return;
    const modes = [];
    for (const mode of [1, 2, 3]) {
      const games = tests.filter(t => t.mode === mode);
      if (games.length) modes.push({ mode, ...Object.fromEntries(fields.map(key =>
        [key, games.reduce((total, t) => total + t[key], 0)])) });
    }
    return { first: tests[0].generation, last: tests.at(-1).generation, modes };
  }
  const baseline = Math.max(m.demonstrations?.startedAt ?? entry, m.motionBaseline ?? 0,
    m.touchBaseline ?? 0, m.pressureBaseline ?? 0, m.creationBaseline ?? 0);
  return { current: window(screens.filter(t => t.generation > baseline)),
    previous: window(screens.filter(t => t.generation <= baseline)) };
}

export function matchSnapshot(row) {
  if (row?.version !== 1 || !count(row.pid) || !row.pid || !Number.isFinite(Date.parse(row.updatedAt)) ||
      !["starting", "learning", "evaluating", "paused", "error"].includes(row.phase)) return null;
  const m = { ...counts(row, ["generation", "workers", "stageUpdates", "evaluations", "streak"]), phase: row.phase,
    updatedAt: new Date(row.updatedAt).toISOString(), device: text(row.device),
    stageName: text(row.stageName), stageGoal: text(row.stageGoal, 300),
    lastEvaluation: text(row.lastEvaluation, 250), history: [], benchmarks: [],
    totals: counts(row.totals, ["games", "decisions", "fullGames", "contactExamples"]) };
  if (mode(row.regulationMode) && row.phase === "learning") m.regulationMode = row.regulationMode;
  if (count(row.memoryWorkerLimit) && row.memoryWorkerLimit > 0 && row.memoryWorkerLimit <= m.workers)
    m.memoryWorkerLimit = row.memoryWorkerLimit;
  if (count(row.simulationWorkerLimit) && row.simulationWorkerLimit > 0 && row.simulationWorkerLimit <= m.workers)
    m.simulationWorkerLimit = row.simulationWorkerLimit;
  if (count(row.approvedGeneration) && row.approvedGeneration <= m.generation)
    m.approvedGeneration = row.approvedGeneration;
  if (count(row.executionBaseline) && row.executionBaseline <= m.generation)
    m.executionBaseline = row.executionBaseline;
  if (count(row.rotationBaseline) && row.rotationBaseline <= m.generation)
    m.rotationBaseline = row.rotationBaseline;
  if (count(row.attackBaseline) && row.attackBaseline <= m.generation)
    m.attackBaseline = row.attackBaseline;
  if (count(row.touchBaseline) && row.touchBaseline <= m.generation)
    m.touchBaseline = row.touchBaseline;
  if (count(row.creationBaseline) && row.creationBaseline <= m.generation)
    m.creationBaseline = row.creationBaseline;
  if (count(row.pressureBaseline) && row.pressureBaseline <= m.generation) {
    m.pressureBaseline = row.pressureBaseline;
    const keys = ["pairs", "attackTouches", "attackShots", "attackGoals", "defenseTouches", "defenseSaves", "conceded"];
    const practice = counts(row.pressurePractice, keys);
    if (keys.every(key => practice[key] <= practice.pairs)) m.pressurePractice = practice;
  }
  if (count(row.motionBaseline) && row.motionBaseline <= m.generation) {
    m.motionBaseline = row.motionBaseline;
    const keys = ["attempts", "touches", "pressureWins", "shots", "retained", "saves"];
    const a = counts(row.rehearsal, keys);
    if (Object.keys(a).length === keys.length && a.touches <= a.attempts &&
        keys.slice(2).every(key => a[key] <= a.touches)) m.rehearsal = a;
  }
  if (count(row.stage) && row.stage >= 1 && row.stage <= 7) m.stage = row.stage;
  if (mode(row.mode)) m.mode = row.mode;
  if (typeof row.nexto === "boolean") m.nexto = row.nexto;
  if (bounded(row.stageProgress) && row.stageProgress >= 0 && row.stageProgress <= 1)
    m.stageProgress = row.stageProgress;
  const ladder = ladderMetrics(row.ladder);
  if (ladder) m.ladder = ladder;
  const lessons = demonstrations(row.demonstrations, m.generation);
  if (lessons) m.demonstrations = lessons;
  const freedom = independentControls(row.freedom, m.generation);
  if (freedom) m.freedom = freedom;
  const { executionSamples, examples, executionRms, clippedFraction } = row.optimizer ?? {};
  if (count(examples) && examples > 0 && count(executionSamples) && executionSamples <= examples &&
      [executionRms, clippedFraction].every(n => bounded(n) && n >= 0 && n <= 1)) {
    m.optimizer = { executionSamples, examples, executionRms, clippedFraction };
    const { pressureDecisions, pressureShare, pressureNative } = row.optimizer;
    if (count(pressureDecisions) && pressureDecisions <= examples && bounded(pressureShare) &&
        pressureShare >= 0 && pressureShare <= 1 && (pressureDecisions || !pressureShare) &&
        typeof pressureNative === "boolean") {
      Object.assign(m.optimizer, { pressureDecisions, pressureShare, pressureNative });
    }
  }
  const metrics = record(row.training, m.mode);
  if (metrics) {
    m.training = { ...metrics, skills: counts(row.training.skills, [...skillIds]) };
    const { plansConsidered, plannedDecisions, executionDecisions } = row.training;
    if (metrics.decisions > 0 && [plannedDecisions, executionDecisions].every(n => count(n) && n <= metrics.decisions) &&
        count(plansConsidered) && plansConsidered >= plannedDecisions && !!plansConsidered === !!plannedDecisions) {
      Object.assign(m.training, { plansConsidered, plannedDecisions, executionDecisions });
    }
    const { touchTrials, touchPlans, touchPredictions, touchShots, touchKeeps, followUps, delayedGiveaways } = row.training;
    if ([touchTrials, touchPlans, touchPredictions, touchShots, touchKeeps].every(n => count(n) && bounded(n)) &&
        touchShots + touchKeeps <= touchPredictions && touchPredictions <= touchPlans && touchPlans <= touchTrials) {
      Object.assign(m.training, { touchTrials, touchPlans, touchPredictions, touchShots, touchKeeps });
    }
    // These outcomes cover open play, including touches without a forecast.
    if (count(followUps) && followUps <= (metrics.openTouches ?? metrics.touches)) m.training.followUps = followUps;
    if (count(delayedGiveaways) && delayedGiveaways <= metrics.giveaways) m.training.delayedGiveaways = delayedGiveaways;
    const { ownGoalTouches, ownGoalInterventions, largeBoostPickups, actions } = row.training;
    if (count(ownGoalTouches) && ownGoalTouches <= Math.min(metrics.touches, metrics.goalsAgainst))
      m.training.ownGoalTouches = ownGoalTouches;
    if (count(ownGoalInterventions) && count(actions) && ownGoalInterventions <= actions)
      m.training.ownGoalInterventions = ownGoalInterventions;
    if (count(largeBoostPickups) && largeBoostPickups <= metrics.boostPickups)
      m.training.largeBoostPickups = largeBoostPickups;
    // A possession can earn one of these two outcomes. A shot following
    // two setup touches need not also have a direct shot assist.
    const attacks = counts(row.training, ["sustainedAttacks", "defendersBeaten"]);
    if ((attacks.sustainedAttacks ?? 0) + (attacks.defendersBeaten ?? 0) <= metrics.openTouches)
      Object.assign(m.training, attacks);
    const { buildupShots, creationStarts } = row.training;
    if (count(buildupShots) && buildupShots <= metrics.shots) m.training.buildupShots = buildupShots;
    const { finishingStarts, finishingShots, finishingGoals, finishingTouches } = row.training;
    if (count(finishingStarts) && finishingStarts <= metrics.games && count(finishingShots) && finishingShots <= metrics.shots) {
      if (count(finishingTouches) && finishingShots <= finishingTouches && finishingTouches <= finishingStarts &&
          finishingTouches <= metrics.openTouches && count(finishingGoals) && finishingGoals <= finishingShots &&
          finishingGoals <= metrics.goalsFor) {
        Object.assign(m.training, { finishingStarts, finishingShots, finishingGoals, finishingTouches });
      } else if (row.attackBaseline === undefined && finishingTouches === undefined && finishingGoals === undefined) {
        // Legacy reports counted every shot over a scrimmage, even after a goal.
        Object.assign(m.training, { finishingStarts, finishingShots });
      }
    }
    if (count(creationStarts) && creationStarts <= metrics.games - (m.training.finishingStarts ?? 0))
      m.training.creationStarts = creationStarts;
    if (bounded(row.training.reward)) m.training.reward = row.training.reward;
    const { controlHz, motorHz, controlTicks, brakeRequests, brakeTicks } = row.training;
    if ([controlHz, motorHz, controlTicks, brakeRequests, brakeTicks].every(count) &&
        motorHz > 0 && motorHz <= controlHz && controlHz <= 120 && controlTicks > 0 &&
        brakeTicks <= brakeRequests && brakeRequests <= controlTicks) {
      Object.assign(m.training, { controlHz, motorHz, controlTicks, brakeRequests, brakeTicks });
    }
    const { inputs, decisions, allPads, playerHistory, projected, longestHistorySeconds } =
      row.training.observations ?? {};
    if (count(inputs) && inputs > 0 && count(decisions) && decisions > 0 && decisions <= metrics.decisions &&
        [allPads, playerHistory, projected].every(n => count(n) && n <= decisions) &&
        bounded(longestHistorySeconds) && longestHistorySeconds >= 0 && longestHistorySeconds <= 15) {
      m.training.observations = { inputs, decisions, allPads, playerHistory, projected, longestHistorySeconds };
    }
  }
  if (row.replays) m.replays = { ...counts(row.replays, ["available", "used", "scanned", "accepted",
    "held", "archiveUsed", "passes", "pro", "ssl", "elite"]), source: text(row.replays.source) };
  const r = row.retention;
  if (skillIds.has(r?.skill) && count(r.checked) && r.checked && count(r.passed) && r.passed <= r.checked)
    m.retention = { skill: r.skill, passed: r.passed, checked: r.checked };
  if (Array.isArray(row.benchmarks)) for (const item of row.benchmarks.slice(-48)) {
    const stats = record(item, item?.mode);
    if (stats && mode(item.mode) && count(item.generation) && item.generation <= m.generation &&
        text(item.opponent)) m.benchmarks.push({ ...stats, generation: item.generation,
          opponent: item.opponent, mode: item.mode });
  }
  // A resumed trainer can still carry its last verdict under the old rule.
  const verdict = /^G(\d+) stage 6\./.exec(m.lastEvaluation);
  if (verdict && !m.benchmarks.some(b => b.generation === Number(verdict[1]) && b.mode === 3 && b.rotationSamples)) {
    m.lastEvaluation = m.lastEvaluation.replace(/ Double commits \d+(?:\.\d+)?%\./, "");
  }
  pairedResults(m, row);
  const trend = nextoTrend(m);
  if (trend) m.nextoTrend = trend;
  if (Array.isArray(row.history)) for (const item of row.history.slice(-100)) {
    if (count(item?.generation) && item.generation <= m.generation && mode(item.mode) &&
        count(item.stage) && item.stage >= 1 && item.stage <= 7 && count(item.goalsFor) &&
        count(item.goalsAgainst) && count(item.games) && item.games > 0 && bounded(item.reward))
      m.history.push({ ...counts(item, ["generation", "stage", "mode", "games", "goalsFor", "goalsAgainst"]),
        reward: item.reward });
  }
  return { pid: row.pid, metrics: m };
}

export function matchPlaySnapshot(row) {
  if (row?.version !== 1 || !count(row.pid) || !row.pid || !count(row.generation) ||
      !["waiting", "connected", "playing", "stopped"].includes(row.phase) ||
      typeof row.updatedAt !== "string" || !Number.isFinite(Date.parse(row.updatedAt))) return null;
  const state = { pid: row.pid, updated: Date.parse(row.updatedAt), phase: row.phase, generation: row.generation };
  const { controlMode, controlUpdates, foundationGeneration } = row;
  if (row.phase === "playing" && row.generation > 0) {
    if (controlMode === "standard") state.controlMode = controlMode;
    if (["learner", "protected"].includes(controlMode) && count(controlUpdates) &&
        count(foundationGeneration) && controlUpdates <= row.generation - foundationGeneration)
      Object.assign(state, { controlMode, controlUpdates, foundationGeneration });
    if (state.controlMode === "learner" && row.autonomous === true && controlUpdates > 0) state.autonomous = true;
    if (["champion", "league"].includes(controlMode) && row.autonomous === true && count(controlUpdates) &&
        count(foundationGeneration) && foundationGeneration + controlUpdates === row.generation)
      Object.assign(state, { controlMode, controlUpdates, foundationGeneration, autonomous:true });
  }
  return state;
}

export function matchTraining(archive, snapshot, paused, alive, play = null) {
  const m = snapshot?.metrics ?? { phase: "idle", benchmarks: [], history: [], totals: {} };
  const age = Date.now() - Date.parse(m.updatedAt);
  const watching = ["starting", "learning", "evaluating"].includes(m.phase) &&
    age >= -1_000 && age < 120_000 && alive(snapshot.pid);
  // The LAN watcher sends a heartbeat every three seconds, even if the trainer
  // is paused. Recheck its age and owner on every read of the cached snapshot.
  const match = { ...m, active: watching };
  if (play && play.phase !== "stopped" && alive(play.pid)) {
    const elapsed = Date.now() - play.updated;
    if (elapsed >= -1_000 && elapsed < 15_000) {
      match.play = { phase: play.phase, generation: play.generation };
      if (play.controlMode) Object.assign(match.play, { controlMode: play.controlMode },
        counts(play, ["controlUpdates", "foundationGeneration"]));
      if (play.autonomous) match.play.autonomous = true;
    }
  }
  return { ...archive, match, watching, continuous: watching,
    stopping: watching && paused, paused: paused || m.phase === "paused" };
}
