import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { modes, reader, save, trainingGame } from "../../scripts/practice-corpus.mjs";

test("replay starts from the same game share one split in all three modes", () => {
  assert.deepEqual(modes, [1, 2, 3]);
  for (const i of [0, 1, 2, 3, 4, 5]) {
    const prefix = i.toString(16).padStart(8, "0");
    assert.equal(trainingGame(prefix.padEnd(64, "a")), i % 5 !== 0);
    assert.equal(trainingGame(prefix.padEnd(64, "b")), i % 5 !== 0);
  }
  for (const invalid of ["", "0".repeat(63), "1".repeat(65), "z".repeat(64)])
    assert.equal(trainingGame(invalid), false);
});

test("a saved snapshot replaces its predecessor without leaving temporary files", t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "practice-source-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, "stats", "snapshot.json");
  save(file, { games: 1 });
  save(file, { games: 2 });
  assert.deepEqual(JSON.parse(fs.readFileSync(file, "utf8")), { games: 2 });
  assert.deepEqual(fs.readdirSync(path.dirname(file)), ["snapshot.json"]);
});

test("the replay reader requests read-only access without connecting", t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "practice-reader-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(path.join(dir, ".env"),
    "NORM_STATS_DATABASE_URL=postgresql://localhost/NormPlayerStats\nNORM_STATS_CA_FILE=\n");
  const client = reader(dir);
  assert.equal(client.connectionParameters.database, "NormPlayerStats");
  assert.equal(client.connectionParameters.options, "-c default_transaction_read_only=on");
});
