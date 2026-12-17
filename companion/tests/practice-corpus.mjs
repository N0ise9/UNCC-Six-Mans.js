import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { addGame, emptyCorpus, stateKey, syncLibrary } from "../../scripts/practice-corpus.mjs";
import { fitChoices, fitReplays } from "../../scripts/practice-replays.mjs";

const o = {
  t: 1200, scenario: "onBall", role: "solo", choice: "keepClose", outcome: "positive",
  state: [0.2, 0, 0.2, 1, 0, 0, 0, 0, 0, 0, 1],
};
const key = "solo/onBall/0/0/0/1/0/0";
const game = "1".padEnd(64, "0"), held = "0".repeat(64);
const motion = { version: 1, size: 1, rows: [[245, 2, 3, 4, 25]] };

test("context matches the driver and rejects unsupported, incomplete and wrong-role examples", () => {
  assert.equal(stateKey(o, 1, 4000), key);
  assert.equal(stateKey(o, 2, 4000), undefined);
  assert.equal(stateKey(o, 1, 1200), undefined);
  assert.equal(stateKey({ ...o, state: [0] }, 1, 4000), undefined);
  assert.equal(stateKey({ ...o, choice: "cover" }, 1, 4000), undefined);
});

test("one game casts one vote per choice, retaining later consequences separately from missing ones", () => {
  const c = emptyCorpus();
  addGame(c, game, 1, 4000, [o, { ...o, followUp: { outcome: "negative", seconds: 4 } }], motion);
  const row = c[1].train.actions[key + "/keepClose"];
  assert.equal(row[0], 1);
  assert.ok(Math.abs(row[1] - 0.7) < 1e-9);
  assert.equal(c[1].train.followups, 1);
  assert.equal(c[1].train.movements, 2);
  addGame(c, held, 1, 4000, [o], motion);
  assert.equal(c[1].check.games, 1);
  assert.equal(c[1].check.decisions, 1);
  assert.equal(c[1].check.movements, 2);
  assert.equal(addGame(c, held, 1, 4000, [], { ...motion, rows: [[245, 500, 0, 0, 0]] }), false);
});

test("require both options and agreement in unseen games before publishing a bounded preference", () => {
  const a = key + "/keepClose", b = key + "/release";
  const train = { [a]: [30, 25, 25], [b]: [30, 1, 1] };
  assert.deepEqual(fitChoices(train, {}).values, {});
  assert.deepEqual(fitChoices(train, { [a]: [9, 0, 0], [b]: [9, 8, 8] }).values, {});
  const valid = fitChoices(train, { [a]: [9, 8, 8], [b]: [9, 1, 1] });
  assert.deepEqual(valid.values[key], ["control", "strike", 0.14]);
});

test("study rollovers and overlapping archives cannot accumulate duplicate matches", () => {
  const snapshot = { scanned: 0, base: 0, skipped: 0, corpus: emptyCorpus() };
  const example = { at: 100, end: 5000, size: 1, observations: [o], motion };
  const first = fitReplays(snapshot, [example, example]);
  assert.equal(first.local, 1);
  assert.equal(first.models[1].metrics.decisions, 1);
  assert.deepEqual(fitReplays(snapshot, [example]), first);
  assert.equal(fitReplays(snapshot, [example], new Set(["1/100"])).local, 0);
  assert.equal(fitReplays(snapshot, []).models[1].metrics.decisions, 0);
  assert.throws(() => fitReplays({ ...snapshot, through: "unfinished" }));
});

test("checkpoint advances only when there are new games and never needs a database write", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "practice-source-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, "totals.json");
  let count = 1, reads = 0;
  const db = { query(query, args) {
    const sql = typeof query === "string" ? query : query.text;
    assert.match(sql.trim(), /^SELECT/);
    if (sql.includes("pg_class")) return { rows: [{ oid: 1 }] };
    if (sql.includes("max(imported_at)")) return {
      rows: [{ previous: args[0] === "-infinity" ? 0 : +args[0], total: count, newest: String(count), latest: 1 }],
    };
    reads++;
    return { rows: [[reads === 1 ? game : held, 1, 4000, [o], motion]] };
  }};
  const sync = stopped => syncLibrary(db, file, () => {}, stopped);
  assert.equal((await sync()).scanned, 1);
  assert.equal((await sync()).scanned, 1);
  assert.equal(reads, 1);
  count++;
  const state = await sync();
  assert.equal(reads, 2);
  assert.equal(state.corpus[1].check.games, 1);
  assert.equal(state.corpus[1].train.games, 1);
  assert.equal(JSON.stringify(state).includes("observations"), false);
  count += 2;
  assert.equal(await sync(() => reads === 3), undefined);
  const partial = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.equal(partial.scanned, 3);
  assert.throws(() => fitReplays(partial));
  assert.equal((await sync()).scanned, 4);
  assert.equal(reads, 4);
});
