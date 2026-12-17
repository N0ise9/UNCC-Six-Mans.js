import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { practiceReader } from "../../scripts/practice-summary.mjs";
import { observer } from "../../scripts/study-watch.mjs";

function setup(t) {
  const tmp = fs.mkdtempDisposableSync(path.join(os.tmpdir(), "norm-practice-summary-"));
  t.after(() => tmp.remove());
  const root = path.join(tmp.path, "study");
  const folder = path.join(tmp.path, "Norm Practice");
  fs.mkdirSync(folder);
  function write(name, data) {
    const file = path.join(folder, name);
    fs.writeFileSync(file, typeof data === "string" ? data : JSON.stringify(data));
    return fs.statSync(file).mtime.toISOString();
  }
  function read() {
    const text = fs.readFileSync(path.join(root, "study-data.js"), "utf8");
    assert.doesNotMatch(text, /private|secret|weights|replay-totals/);
    return JSON.parse(text.trim().slice("window.STUDY=".length, -1)).practice;
  }
  return { root, folder, write, read };
}

const trials = { drills: 128, scored: 12, conceded: 3, with_touch: 94 };
const summary = { version: 1, values: { private_state: [0.5, 6] }, counts: { updates: 6, weights: "secret" } };

test("publish practice metrics without identifiers, weights or replay contents", (t) => {
  const { root, write, read } = setup(t);
  const forecast = { examples: 100, contexts: 5, validatedContexts: 3, rmse: 230, velocityRmse: 321 };
  const metrics = { trained: 70, held: 20, decisions: 600, followups: 310, movements: 980, compared: 8, validated: 3 };
  const updated = write("replays.json", {
    version: 1,
    library: 80,
    local: 10,
    skipped: 10,
    models: {
      2: {
        metrics: { ...metrics, forecast: { ...forecast, weights: "secret" } },
        tactics: {
          private_state_1: ["strike", "control", 0.1],
          private_state_2: ["strike", "control", 0.08],
          private_state_3: ["cover", "support", 0.12],
          invalid: ["private", "control", 0.1],
        },
        motion: { private: [32, 42] },
      },
    },
  });
  write("replay-totals.json", { private: "secret" });
  const trainedAt = write("training.json", summary);
  write("validated.json", { ...summary, counts: { drills: 9, updates: 6, adjustments: 2 } });
  write("matches.json", { ...summary, counts: { scored: 3, projected: 4, comparisons: 5, adjustments: 2 } });
  const testedAt = write("evaluation.json", {
    version: 1,
    accepted: false,
    before: { ...trials, private: "secret" },
    after: trials,
    weights: "secret",
  });
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  const practice = read();
  assert.equal(practice.library, 80);
  assert.equal(practice.local, 10);
  assert.equal(practice.updated, updated);
  assert.deepEqual(practice.modes, [
    {
      size: 2,
      ...metrics,
      forecast,
      actions: { strike: 2, control: 0, shadow: 0, challenge: 0, cover: 1, support: 0 },
    },
  ]);
  assert.deepEqual(practice.training, {
    updated: trainedAt,
    updates: 6,
    situations: 1,
    drills: 0,
    scored: 0,
    conceded: 0,
    adjustments: 0,
    comparisons: 0,
    projected: 0,
  });
  assert.equal(practice.validated.drills, 9);
  assert.equal(practice.matches.projected, 4);
  assert.deepEqual(practice.evaluation, { updated: testedAt, accepted: false, before: trials, after: trials });
});

test("updates without a new match and leaves unchanged study files alone", (t) => {
  const { root, folder, write, read } = setup(t);
  let fits = 0;
  const watcher = observer({ root, companion: root, owner: "local", fit: () => void fits++ });
  watcher.publish(true);
  assert.equal(read().training, null);
  assert.equal(read().watching, false);
  assert.equal(watcher.publish(true), undefined);
  write("replays.pid", String(process.pid));
  assert.ok(watcher.publish(true));
  assert.equal(read().watching, true);
  write("training.json", summary);
  assert.ok(watcher.publish(true));
  assert.equal(read().training.updates, 6);
  assert.equal(watcher.publish(true), undefined);
  fs.unlinkSync(path.join(folder, "training.json"));
  write("replays.pid", "-1");
  assert.ok(watcher.publish(true));
  assert.equal(read().watching, false);
  assert.equal(read().training, null);
  assert.equal(fits, 3);
});

test("liveness is checked on each scan even when the PID file stays unchanged", (t) => {
  const { root, write } = setup(t);
  write("replays.pid", "123");
  let active = true;
  const get = practiceReader(root, (pid) => pid === 123 && active);
  assert.equal(get().watching, true);
  active = false;
  assert.equal(get().watching, false);
});

test("malformed practice files do not block other panels or publish arbitrary data", (t) => {
  const { root, write, read } = setup(t);
  write("replays.json", "{");
  write("training.json", { ...summary, version: 2 });
  write("validated.json", { ...summary, values: "secret" });
  write("matches.json", { ...summary, counts: { drills: -1, updates: "secret", scored: 1 } });
  write("evaluation.json", { version: 1, accepted: true, before: trials, after: { ...trials, scored: "secret" } });
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  const practice = read();
  assert.deepEqual(practice.modes, []);
  assert.equal(practice.training, null);
  assert.equal(practice.validated, null);
  assert.equal(practice.evaluation, null);
  assert.equal(practice.matches.updates, 0);
  assert.equal(practice.matches.drills, 0);
  assert.equal(practice.matches.scored, 1);
});
