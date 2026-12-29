import assert from "node:assert/strict";
import test from "node:test";
import { historicWindows, projectTrends } from "../../scripts/practice-trends.mjs";

function row() {
  return {
    games: 23, opponents: { Nexto: 21, protected: 1, self: 1, standard: 0 },
    trends: {
      version: 1, started: 100,
      windows: [[100, 20, Array.from({ length: 20 }, () => [1, 2])]],
      games: [
        [102, 1, "Nexto", 2, 1, 12, 4, 0, 3, 0, 12, 9, 1, 4, 1, 3],
        [102, 2, "self", 0, 0, 0, 0, 0, 0, 0, null, null, 0, 0, 0, 0],
        [105, 3, "protected", 0, 2, ...Array(11).fill(null)],
      ],
    },
  };
}

test("projection keeps same-generation finishes and distinguishes unknown metrics from measured zeros", () => {
  const record = row();
  record.trends.debug = "never exported";
  const { started, games, windows } = record.trends;
  assert.deepEqual(projectTrends(record, 40, 105), { started, games, windows });
  assert.equal(projectTrends({ ...record, trends: undefined }, 40, 105), undefined);
});

test("invalid, out-of-order or unattributable games invalidate the optional series", () => {
  for (const mutate of [
    r => { r.trends.version = 0; },
    r => { r.trends.started = 39; },
    r => { r.games = 2; },
    r => { r.opponents.self = 0; },
    r => { r.trends.games[0].push("extra"); },
    r => { r.trends.games[0][0] = 100; },
    r => { r.trends.games[0][0] = 103; },
    r => { r.trends.games[2][0] = 106; },
    r => { r.trends.games[0][1] = 4; },
    r => { r.trends.games[0][2] = "unknown"; },
    r => { r.trends.games[0][3] = -1; },
    r => { r.trends.games[0][5] = "12"; },
    r => { r.trends.games[0][6] = 1.5; },
    r => { r.trends.games[0][9] = 2; },
    r => { r.trends.games[0][10] = null; },
    r => { r.trends.games[0][12] = 5; },
    r => { r.trends.games[0][13] = null; },
    r => { r.trends.games[0][14] = 3; },
    r => { r.trends.games[0][15] = 0; },
    r => { r.trends.games[0][15] = null; },
    r => {
      r.games = r.opponents.Nexto = 1201;
      r.trends.games = Array(1201).fill(r.trends.games[0]);
    },
  ]) {
    const record = row();
    mutate(record);
    assert.equal(projectTrends(record, 40, 105), undefined, String(mutate));
  }
});

test("only valid historical observations from the same run reach each learner", () => {
  const play = { started: 40, assisted: row(), autonomous: row() };
  const first = [49, 1, [[0, 2]]], next = [80, 2, [[0, 2], [1, 1]]];
  const saved = {
    version: 1, started: 40,
    autonomous: [
      [39, 1, [[1, 2]]], first, [50, 1, [[0, 2]]], [48, 2, [[0, 2], [1, 0]]],
      [70, 2, [[1, 2]]], [70, 2, [[0, 2], ["1", 1]]], next,
      [101, 3, [[0, 2], [1, 1], [2, 2]]], [98, 22, Array(20).fill([0, 2])],
    ],
    assisted: [next],
  };
  assert.deepEqual(historicWindows(saved, play), { autonomous: [first, next], assisted: [next] });
  assert.equal(historicWindows({ ...saved, started: 39 }, play), undefined);
  assert.equal(historicWindows(saved, { ...play, assisted: {} }), undefined);
  const record = row();
  record.trends.windows = Array(65).fill(first);
  const projected = projectTrends(record, 40, 105);
  assert.deepEqual(projected.windows, []);
  assert.equal(projected.games.length, 3);
});
