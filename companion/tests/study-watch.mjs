import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { createRequire } from "node:module";
import { analyze, observer, keepModel, mergeLive, readinessReport } from "../../scripts/study-watch.mjs";

test("only a validated same-role pair in one outcome window reaches 100 percent", () => {
  const choice = {
    role: "first",
    scenario: "onBall",
    choice: "keepClose",
    ready: true,
    observed: 40,
    tests: 12,
    train: 1,
    test: 1,
  };
  const other = { ...choice, choice: "release" };
  const model = (...rows) => ({ readiness: () => ({ enough: true, passed: true, rows }) });
  const separate = readinessReport({
    short: model(choice, { ...other, role: "last" }, { ...other, scenario: "support" }),
    long: model(other),
  });
  assert.equal(separate.short.rows[0].percent, 90);
  assert.equal(separate.long.rows[0].percent, 90);
  const paired = readinessReport({ short: model(choice, other) });
  assert.deepEqual(
    paired.short.rows.map((r) => r.percent),
    [100, 100]
  );
  const waiting = readinessReport({ short: model(choice, { ...other, ready: false }) });
  assert.deepEqual(
    waiting.short.rows.map((r) => r.percent),
    [90, 80]
  );
});

test("scores track the least complete data requirement without promoting a failed prediction", () => {
  const motion = {
    readiness: () => ({
      rows: [
        { observed: 0, train: 0, test: 0, tests: 0 },
        { observed: 9, train: 0.4, test: 0, tests: 0 },
        { observed: 42, train: 1, test: 0.5, tests: 8 },
        { observed: 600, train: 1, test: 1, tests: 280, ready: false },
        { observed: 100, train: 1, test: 1, tests: 60, ready: true },
      ],
    }),
  };
  assert.deepEqual(
    readinessReport({ motion }).motion.rows.map((r) => r.percent),
    [0, 19, 60, 80, 100]
  );
  assert.deepEqual(readinessReport(undefined).short.rows, []);
});

const require = createRequire(import.meta.url);
const { fitStudy } = require("../../src/runtime/walkthroughStudy.ts");
const start = Date.now() - 3600000;
const since = new Date(start - 60000).toISOString();
function match(at = start) {
  const players = [
    { id: "b0", linked: true, team: 0 },
    { id: "o0", linked: false, team: 1 },
  ];
  const frames = Array.from({ length: 26 }, (_, i) => {
    const t = i * 125;
    return {
      t,
      clock: 300 - Math.floor(t / 1000),
      ball: [0, 500 + t * 0.5, 93],
      ballVelocity: [0, 500, 0],
      cars: [
        { id: "b0", p: [0, t * 0.6, 17], v: [0, 600, 0], facing: [0, 1], boost: 55 },
        { id: "o0", p: [900, 4100, 17], v: [0, 0, 0], facing: [0, -1], boost: 40 },
      ],
    };
  });
  return {
    players,
    frames,
    size: 1,
    startedAt: at,
    durationMs: 3500,
    sampleMs: 125,
    events: [],
    study: { frames: 70 },
  };
}
function setup(t, decode) {
  const temp = fs.mkdtempDisposableSync(path.join(os.tmpdir(), "norm-study-watch-"));
  t.after(() => temp.remove());
  const root = path.join(temp.path, "study");
  const folders = [path.join(temp.path, "DemosEpic")];
  fs.mkdirSync(folders[0]);
  const startWatch = (owner = "private_player_id") =>
    observer({ root, folders, companion: temp.path, owner, since, fit: fitStudy, decode });
  const addFile = (name, ms) => {
    const file = path.join(folders[0], name + ".replay");
    fs.writeFileSync(file, "synthetic");
    fs.utimesSync(file, new Date(ms), new Date(ms));
  };
  const state = () => JSON.parse(fs.readFileSync(path.join(root, "state.json"), "utf8"));
  return { startWatch, addFile, state, root };
}

test("the driving page omits old study history without decoding, fitting or rewriting the archive", async t => {
  const { startWatch, addFile, root } = setup(t, () => match());
  const study = startWatch();
  addFile("existing", start + 4000);
  await study.scanReplays();
  study.publish(true, true);
  addFile("later", start + 9000);
  const archive = () => ["state.json", "model.json"].map(name => fs.statSync(path.join(root, name)).ino);
  const before = archive();
  const readOnly = observer({ root, companion: root, owner: "private_player_id", since,
    practiceOnly: true, fit: assert.fail, decode: assert.fail });
  await readOnly.scanLive();
  await readOnly.scanReplays();
  const result = readOnly.publish(true, true);
  assert.equal(result.replays, 0);
  assert.equal(result.models.length, 0);
  assert.deepEqual(archive(), before);
  assert.match(fs.readFileSync(path.join(root, "study-data.js"), "utf8"), /"enabled":false/);
  const changed = observer({ root, companion: root, owner: "another_player", since,
    practiceOnly: true, fit: assert.fail, decode: assert.fail });
  assert.equal(changed.publish(false, true).replays, 0);
  assert.deepEqual(archive(), before);
});

test("a finished live summary supersedes provisional observations without adding another game", () => {
  const s = { since, live: {} };
  const a = { id: "key", start: since, end: since, source: "live", finished: false };
  assert.equal(mergeLive(s, a), true);
  assert.equal(mergeLive(s, { ...a, source: "history", finished: true, size: 3 }), true);
  assert.equal(mergeLive(s, { ...a, end: new Date(start).toISOString() }), false);
  assert.equal(mergeLive(s, { ...a, finished: true }), true);
  assert.equal(Object.values(s.live).length, 1);
  assert.equal(s.live.key.size, 3);
  assert.equal(s.live.key.source, "live");
});

test("only the selected player's same-day replays enter the study, with 4v4 kept out of training", () => {
  const run = (data) => analyze(data, start + 5000, start - 5000);
  assert.equal(run(match(start - 60000)), undefined);
  const missing = match();
  missing.players[0].linked = false;
  assert.equal(run(missing), undefined);
  assert.equal(run({ ...match(), startedAt: null }), undefined);
  const four = run({ ...match(), size: 4 });
  assert.equal(four.row.study.frames, 70);
  assert.equal(four.model, undefined);
  assert.equal(four.detail, undefined);
  const standard = run(match());
  assert.equal(standard.detail.studyAt, undefined);
  assert.equal(standard.row.size, 1);
  assert.ok(standard.model.motion.rows.length);
});

test("skip incomplete writes, duplicate perspectives and earlier files across restarts", async (t) => {
  let reads = 0;
  const { startWatch, addFile, root, state } = setup(t, () => {
    reads++;
    return match();
  });
  addFile("prior", start - 86400000);
  addFile("private_path", start + 10000);
  const watcher = startWatch();
  await watcher.scanReplays(start + 11000);
  assert.equal(reads, 0);
  await watcher.scanReplays(start + 16000);
  watcher.publish(false, true);
  assert.equal(reads, 1);
  const second = startWatch();
  await second.scanReplays();
  assert.equal(reads, 1);
  addFile("copy", start + 50000);
  await second.scanReplays();
  const result = second.publish(true, true);
  assert.equal(result.replays, 1);
  assert.equal(result.models[0].games, 1);
  assert.ok(result.models[0].movement > 0);
  assert.equal(state().slot, 1);
  for (const name of ["model.json", "state.json", "study-data.js"]) {
    const text = fs.readFileSync(path.join(root, name), "utf8");
    assert.doesNotMatch(text, /private_path|private_player_id|"cars"|"controls":\[/);
  }
  assert.throws(() => startWatch("other"), /different selection/);
});

test("stopping during decode leaves the recording available when study collection resumes", async (t) => {
  let paused = false, reads = 0;
  const { startWatch, addFile } = setup(t, async () => {
    if (++reads === 1) paused = true;
    return match();
  });
  addFile("example", start + 10000);
  const watcher = startWatch();
  await watcher.scanReplays(start + 16000, () => paused);
  assert.equal(watcher.publish(true, true).replays, 0);
  paused = false;
  await watcher.scanReplays(start + 17000, () => paused);
  assert.equal(reads, 2);
  assert.equal(watcher.publish(true, true).replays, 1);
});

test("six rolling maps remain matched by date, broken replays do not block later games", async (t) => {
  const { startWatch, addFile, root, state } = setup(t, (file) => {
    const i = Number.parseInt(path.basename(file), 10);
    if (i === 0) throw Error("no decode");
    return match(start + i * 20000);
  });
  for (let i = 0; i <= 7; i++) addFile(String(i), start + i * 20000 + 6000);
  const watcher = startWatch();
  await watcher.scanReplays();
  const report = watcher.publish(true);
  assert.equal(report.issues, 1);
  assert.equal(report.replays, 7);
  const rows = Object.values(state().replays);
  assert.equal(rows.filter((r) => r.detail).length, 6);
  assert.equal(rows.find((r) => r.at === start + 20000).detail, undefined);
  for (const row of rows.filter((r) => r.detail)) {
    const data = fs.readFileSync(path.join(root, path.dirname(row.detail), "comparison-data.js"), "utf8");
    assert.equal(JSON.parse(data.slice("window.COMPARISON=".length, -2)).studyAt, row.at);
  }
});

test("retain up to 240 distinct model entries independently per mode", () => {
  const games = Array.from({ length: 300 }, (_, at) => ({ at, size: 1 }));
  const list = keepModel([...games, games[299], { at: 310, size: 4 }, { at: 309, size: 3 }]);
  assert.equal(list.length, 241);
  assert.equal(list[0].at, 299);
  assert.equal(list[239].at, 60);
  assert.equal(list[240].size, 3);
});
