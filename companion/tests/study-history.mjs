import assert from "node:assert/strict";
import { test } from "node:test";
import { historyId, loadHistory } from "../../scripts/study-history.mjs";

const since = "2026-01-20T00:00:00-05:00";
const player = "Steam|76561111111111111|0";
const env = { NORM_STATS_DATABASE_URL: "postgresql://localhost/NormPlayerStats" };
const options = { since, player, env };
const game = {
  capture: "5d4699cc-54fa-4bca-8316-9010fe6299aa",
  game_key: "73b60d9e-2871-4121-9551-afcee422e55a",
  first_at: new Date("2026-01-20T08:00:00Z"),
  ended: new Date("2026-01-20T08:06:10Z"),
  finished: true,
  clock: 300,
  largest: 3,
  balanced: 3,
  seconds: 300,
  boost: 775,
  boosts: 25,
  speed: 420,
  speeds: 10,
  low_boost: 5,
  high_hits: 3,
  heights: 10,
  hits: 12,
  scoreboard: { TeamNum: 1, Goals: 1, Assists: 0, Shots: 2, Touches: 12, Name: "never shown", id: player },
  marks: [
    { kind: "start", at: 1 },
    { kind: "RoundStarted", at: 2 },
    { kind: "GoalScored", at: 5, team: 1 },
    { kind: "GoalScored", at: 6, team: 0 },
    { kind: "RoundStarted", at: 8 },
    { kind: "end", at: 11 },
  ],
};

function fakeClient(rows, calls = []) {
  return class {
    constructor(settings) {
      calls.push(settings.options);
    }
    async connect() {}
    async query(sql, params) {
      calls.push([sql.trim(), params]);
      if (params && rows instanceof Error) throw rows;
      return { rows };
    }
    async end() {
      calls.push("closed");
    }
  };
}

test("history only reads the selected linked player and returns anonymous, non-spatial observations", async () => {
  const calls = [];
  const result = await loadHistory({ ...options, player: " " + player + "\n" }, fakeClient([game], calls));
  assert.equal(calls[0], "-c default_transaction_read_only=on");
  assert.equal(calls[1][0], "BEGIN READ ONLY");
  const [query, params] = calls[2];
  assert.match(query, /^SELECT/);
  assert.match(query, /m.link IS NOT NULL/);
  assert.match(query, /m.player_id=\$1/);
  assert.match(query, /c.first_at >= \$2/);
  assert.doesNotMatch(query, /INSERT|UPDATE|DELETE|CREATE|replay_summaries|telemetry_batches/i);
  assert.deepEqual(params, [player, new Date(since), false, false]);
  assert.equal(calls[3][0], "ROLLBACK");
  assert.equal(calls[4], "closed");
  const id = historyId(game.game_key.toUpperCase(), "different-session");
  assert.match(id, /^[a-f0-9]{64}$/);
  assert.deepEqual(result, [
    {
      id,
      source: "history",
      finished: true,
      partial: false,
      start: game.first_at.toISOString(),
      end: game.ended.toISOString(),
      size: 3,
      team: 1,
      goals: 1,
      assists: 0,
      shots: 2,
      saves: null,
      touches: 12,
      score: null,
      blueScore: 0,
      orangeScore: 1,
      scoreSource: "goal-events",
      seconds: 300,
      meanBoost: 31,
      boostSamples: 25,
      meanSpeed: 42,
      speedSamples: 10,
      lowBoostPct: 20,
      ballHits: 12,
      highBallHits: 3,
      ballHitHeights: 10,
    },
  ]);
});

test("reconnects never add scoreboards, unfinished uploads are skipped, and incomplete evidence stays unknown", async () => {
  const rows = [
    { ...game, game_key: null, finished: false, balanced: 2, boosts: 0, scoreboard: { Shots: -1 } },
    { ...game, capture: "separate session", scoreboard: { Goals: 4 } },
    { ...game, capture: "later session", clock: 278 },
    { ...game, game_key: "in-progress", marks: game.marks.slice(0, -1) },
  ];
  const result = await loadHistory({ ...options, includePartial: true }, fakeClient(rows));
  assert.equal(result.length, 2);
  const [partial, finished] = result;
  assert.equal(partial.id, historyId(null, game.capture));
  assert.equal(partial.finished, false);
  for (const field of ["team", "meanBoost", "shots", "scoreSource", "blueScore", "size"])
    assert.equal(partial[field], null);
  assert.equal(finished.goals, 1);
  assert.equal(finished.orangeScore, null);
});

test("history rejects missing scope and never forwards a database error containing sensitive data", async () => {
  const calls = [];
  const Client = fakeClient(Error("sensitive connection information"), calls);
  await assert.rejects(loadHistory({ ...options, player: "" }, Client), /player selection/);
  await assert.rejects(loadHistory({ ...options, since: "yesterday" }, Client), /ISO/);
  await assert.rejects(loadHistory({ ...options, env: {} }, Client), /Could not read/);
  assert.equal(calls.length, 0);
  await assert.rejects(loadHistory(options, Client), {
    message: "Could not read linked match history from NormPlayerStats.",
  });
  assert.equal(calls.at(-1), "closed");
});
