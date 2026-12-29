import assert from "node:assert/strict";
import test from "node:test";
import { matchSnapshot } from "../../scripts/practice-match.mjs";

function project(promotion) {
  const totals = { games: 1, wins: 0, draws: 1, losses: 0, goalsFor: 0, goalsAgainst: 0, decisions: 100,
    jumps: 0, boosts: 0, handbrakes: 0, shots: 0, saves: 0, touches: 0, ownGoalTouches: 0, changed: 0 };
  const autonomous = { version: 1, started: 120, updates: 350, ready: true, selected: true,
    coachingUpdates: 256, initialExamples: 6144, initialTarget: 6144, totals, promotion };
  const freedom = { version: 1, foundationGeneration: 110, updates: 390, benchmark: null, totals, autonomous };
  const snapshot = matchSnapshot({ version: 1, phase: "learning", pid: 72, generation: 500,
    updatedAt: "2026-12-01T00:00:00Z", freedom });
  return snapshot.metrics.freedom.autonomous.promotion;
}

function comparison(nexto) {
  const results = [];
  for (const mode of [1, 2, 3]) for (const rival of nexto ? ["protected", "Nexto"] : ["protected"])
    for (const side of [0, 1]) for (const driver of ["incumbent", "challenger"]) {
      const won = Number(driver === "challenger");
      results.push({ mode, rival, side, driver, stats: { games: 1, wins: won, losses: 1-won, draws: 0,
        goalsFor: 2*won, goalsAgainst: 1-won, openTouches: 17, shots: 3, saves: 1 } });
    }
  const record = driver => {
    const rows = results.filter(row => row.driver === driver);
    return Object.fromEntries(Object.keys(rows[0].stats).map(k =>
      [k, rows.reduce((sum, row) => sum+row.stats[k], 0)]));
  };
  const summary = { generation: 210, previous: 180, promoted: true, finished: 325, autonomous: true,
    nexto, total: results.length, completed: results.length, incumbent: record("incumbent"), challenger: record("challenger") };
  return { version: 1, generation: 210, rounds: 1, promotions: 1, history: [summary], last: { ...summary, results },
    trial: { generation: 357, autonomous: false, nexto, total: results.length, completed: 5, results: results.slice(0, 5) } };
}

test("finished comparison history and individual frozen games project only known fields", () => {
  for (const nexto of [false, true]) {
    const p = comparison(nexto);
    const expected = structuredClone(p);
    p.trial.results[2].stats.extra = "private";
    p.trial.results[0].seed = "private";
    p.last.incumbent.controls = "private";
    p.history[0].results = p.last.results;
    const actual = project(p);
    assert.deepEqual(actual.history, expected.history);
    assert.deepEqual(actual.last, expected.last);
    assert.deepEqual(actual.trial, expected.trial);
    assert.deepEqual(project({ ...p, trial: { ...p.trial, results: [], completed: 0 } }).trial.results, []);
  }
});

test("invalid optional telemetry never alters the winner or invents missing games", () => {
  const p = comparison(true);
  const [first, ...rest] = p.trial.results;
  const broken = [null, [], rest, p.trial.results.concat(null), [null, ...rest]];
  for (const patch of [{ driver: "challenger" }, { rival: "Nexto" }, { side: 1 }, { mode: 2 }])
    broken.push([{ ...first, ...patch }, ...rest]);
  for (const stats of [{ openTouches: -1 }, { saves: 1.1 }, { shots: undefined }, { goalsAgainst: 0 }, { goalsFor: 2 }])
    broken.push([{ ...first, stats: { ...first.stats, ...stats } }, ...rest]);
  for (const bad of broken) {
    const projected = project({ ...p, trial: { ...p.trial, results: bad } });
    assert.equal(projected.trial.results, undefined);
    assert.equal(projected.trial.completed, 5);
    assert.equal(projected.generation, 210);
  }
  for (const history of [[null], Array(33).fill(p.history[0]), [{ ...p.history[0], finished: 501 }],
    [{ ...p.history[0], previous: 161 }]]) {
    const projected = project({ ...p, history });
    assert.equal(projected.history, undefined);
    assert.equal(projected.last.promoted, true);
  }
  p.last.results[2].stats.shots++;
  assert.equal(project(p).last.results, undefined);
  delete p.last.results;
  delete p.history;
  assert.equal(project(p).last.results, undefined);
  assert.equal(project(p).last.challenger.wins, 12);
});

test("history follows challenger generations and the retained or promoted champion", () => {
  const p = comparison(true);
  const prior = { ...p.history[0], previous: 110, generation: 180, finished: 199 };
  const middle = { ...p.history[0], generation: 200, finished: 208, promoted: false };
  p.history.unshift(prior, middle);
  p.rounds = 3;
  p.promotions = 2;
  assert.deepEqual(project(p).history, p.history);
  for (const change of [{ finished: 210 }, { previous: 170 }, { promoted: true }]) {
    const history = [prior, { ...middle, ...change }, p.history[2]];
    assert.equal(project({ ...p, history }).history, undefined);
  }
});
