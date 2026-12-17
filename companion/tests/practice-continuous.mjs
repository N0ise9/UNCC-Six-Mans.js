import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { neuralTrainer, runLearner } from "../../scripts/practice-replays.mjs";
import { replayScenes, trainingFiles, updateScenes } from "../../scripts/practice-scenes.mjs";
import { listenForTraining, trainingCommands } from "../../scripts/study-controls.mjs";

function folder(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-practice-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}

test("generations run serially while a replay scan is blocked or the library is unchanged", async () => {
  let active = 0, scans = 0, samples = 0, drills = 0;
  const done = Promise.withResolvers();
  await runLearner({
    watch: true, train: true, stopped: () => drills === 3, wait: assert.fail,
    async scan() { scans++; await done.promise; return false; },
    async collect() { samples++; await done.promise; },
    async simulate() {
      assert.equal(++active, 1);
      await Promise.resolve();
      active--;
      if (++drills === 3) done.resolve();
    },
  });
  assert.equal(scans, 1);
  assert.equal(samples, 1);
  assert.equal(drills, 3);
});

test("scan failures do not stop simulations and worker failures back off", async () => {
  let runs = 0, warnings = 0, waits = 0;
  await runLearner({
    watch: true, train: true, stopped: () => runs === 2, warn() { warnings++; },
    scan() { throw Error("offline"); },
    async wait(ms) { assert.equal(ms, 1000); waits++; },
    async simulate() { if (++runs === 1) throw Error("busy"); },
  });
  assert.equal(warnings, 2);
  assert.ok(waits >= 30);
});

test("one-off and scan-only commands never accidentally start continuous training", async () => {
  const calls = [];
  const jobs = {
    scan: () => calls.push("scan"), simulate: () => calls.push("train"), neural: () => calls.push("neural"),
    stopped: () => false,
  };
  await runLearner({ ...jobs, train: true });
  await runLearner(jobs);
  await runLearner({ ...jobs, watch: true, stopped: () => calls.length === 4 });
  assert.deepEqual(calls, ["scan", "train", "scan", "scan"]);
});

test("only the installed neural environment and trainer launch, hidden and beside the other trainer", async t => {
  const dir = folder(t), child = new EventEmitter(), calls = [];
  const python = path.join(dir, ".local", "neural311", "Scripts", "python.exe");
  const script = path.join(dir, "neural_train.py");
  const worker = () => neuralTrainer(dir, (...args) => { calls.push(args); return child; });
  assert.equal(worker(), null);
  fs.mkdirSync(path.dirname(python), { recursive: true });
  fs.writeFileSync(python, "");
  assert.equal(worker(), null);
  fs.writeFileSync(script, "");
  fs.unlinkSync(python);
  assert.equal(worker(), null);
  fs.writeFileSync(python, "");
  const train = worker();
  assert.equal(calls.length, 0);
  const run = train();
  assert.deepEqual(calls, [[python, ["-u", "neural_train.py", "--watch"],
    { cwd: dir, windowsHide: true, stdio: ["ignore", "inherit", "inherit"] }]]);
  child.emit("exit", 0);
  await run;
  const failed = train();
  child.emit("exit", 1);
  await assert.rejects(failed);
  const unavailable = train();
  child.emit("error", Error("missing interpreter"));
  await assert.rejects(unavailable, /missing interpreter/);
});

test("the neural worker spans generations and keeps the watcher alive while both trainers save", async () => {
  const stop = Promise.withResolvers(), simSaved = Promise.withResolvers(), neuralSaved = Promise.withResolvers();
  let ended = false, stopping = false, generations = 0, neuralRuns = 0;
  const run = runLearner({
    watch: true, train: true, stopped: () => stopping, wait: assert.fail, warn: assert.fail,
    scan: () => stop.promise, collect: () => stop.promise,
    async simulate() {
      if (++generations !== 3) return;
      stopping = true;
      stop.resolve();
      await simSaved.promise;
    },
    async neural() { neuralRuns++; await neuralSaved.promise; },
  }).then(() => { ended = true; });
  await stop.promise;
  assert.equal(neuralRuns, 1);
  simSaved.resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ended, false);
  neuralSaved.resolve();
  await run;
  assert.equal(generations, 3);
  assert.equal(neuralRuns, 1);
});

test("early neural exits and launch errors back off independently without blocking simulation", async () => {
  let runs = 0, ticks = 0, generations = 0;
  const ended = Promise.withResolvers(), retries = [], warnings = [];
  await runLearner({
    watch: true, train: true, stopped: () => runs === 3,
    scan: () => ended.promise,
    async simulate() { if (++generations === 5) await ended.promise; },
    neural() {
      retries.push(ticks);
      if (++runs === 1) throw Error("interrupted");
      if (runs === 3) ended.resolve();
    },
    async wait(ms) { assert.equal(ms, 1000); ticks++; },
    warn(message) { warnings.push(message); },
  });
  assert.deepEqual(retries, [0, 30, 60]);
  assert.equal(generations, 5);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /Neural training/);
});

test("only exact imported files in the training split go to the reviewer", async () => {
  const bytes = Buffer.from("training");
  const db = { query(text, [hashes]) {
    assert.match(text.trim(), /^SELECT/);
    assert.equal(hashes.length, 3);
    const row = { team_size: 2, training_source: "pro", game_key: "1".padStart(8, "0").padEnd(64, "0") };
    return { rows: [
      { ...row, file_sha256: hashes[0] },
      { ...row, file_sha256: hashes[1], game_key: "0".repeat(64) },
      { ...row, file_sha256: hashes[2], training_source: "unverified" },
      { ...row, file_sha256: "not-a-file" },
    ] };
  }};
  const files = await trainingFiles(db, [bytes, bytes, Buffer.from("held"), Buffer.from("unknown")]);
  assert.deepEqual(files, [{ bytes, size: 2, source: "pro" }]);
});

test("sampled starts alternate teams, exclude broken plays and keep only physical state", () => {
  const players = [0,0,1,1].map((team, i) => ({ team, id: "seat" + i }));
  const cars = players.map(({ id }, i) => ({
    id, p: [500 * (i + 1), 0, 17], q: [0,0,0,1], omega: [0,0,0], v: [1,0,0], boost: 10, controls: {},
  })).reverse();
  const frames = Array.from({ length: 300 }, (_, i) => ({
    t: i * 125, cars, ball: [0,i,98], ballVelocity: [200,0,0], ballSpin: [0,0,0], blueScore: 0,
  }));
  const game = { size: 2, sampleMs: 125, players, frames };
  const sample = () => replayScenes(game, 2, "pro", () => 0);
  const starts = sample();
  assert.equal(starts.length, 10);
  assert.deepEqual(starts[0].cars.map(c => c.p[0]), [500,1500,1000,2000]);
  assert.doesNotMatch(JSON.stringify(starts), /seat|controls|Score|player|clock/);
  assert.deepEqual(replayScenes(game, 1, "pro"), []);
  game.frames = frames.map(f => ({ ...f, cut: true }));
  assert.deepEqual(sample(), []);
  game.frames = frames.map(f => ({ ...f, cars: cars.slice(1) }));
  assert.deepEqual(sample(), []);
  game.frames = frames.map(f => ({ ...f, ballVelocity: [0,0,0] }));
  assert.deepEqual(sample(), []);
});

test("the local scene file rotates without duplicates or an unbounded history", t => {
  const file = path.join(folder(t), "replay-scenes.json");
  const additions = { 1: [], 2: [], 3: Array.from({ length: 640 }, (_, i) =>
    ({ source: "pro", cars: Array(6).fill({}), ball: [i, 10, 99] })) };
  assert.deepEqual(updateScenes(file, additions), [0, 0, 512]);
  assert.deepEqual(updateScenes(file, { ...additions, 3: additions[3].slice(-50) }), [0, 0, 512]);
  assert.equal(JSON.parse(fs.readFileSync(file)).modes[3][0].ball[0], 128);
});

test("dashboard stop pauses local collection, then start waits for the old trainer to exit", async t => {
  const root = folder(t);
  const ai = { watching: true, continuous: true };
  let launched = 0;
  const command = trainingCommands(root, () => ai, () => { ai.continuous = ai.watching = true; launched++; });
  const paused = () => fs.existsSync(path.join(root, "training.paused"));
  assert.equal(await command("stop"), "stopping");
  assert.ok(paused() && fs.existsSync(path.join(root, "replays.stop")));
  ai.stopping = true;
  await assert.rejects(command("start"));
  assert.equal(launched, 0);
  ai.stopping = ai.watching = ai.continuous = false;
  assert.equal(await command("stop"), "stopped");
  assert.equal(await command("start"), "running");
  assert.equal(await command("start"), "running");
  assert.equal(launched, 1);
  assert.ok(!paused());
});

test("loopback accepts only authenticated file-dashboard commands and rejects concurrent clicks", async t => {
  const called = [], busy = Promise.withResolvers(), started = Promise.withResolvers();
  const controls = await listenForTraining(async action => {
    called.push(action);
    started.resolve();
    await busy.promise;
    return "running";
  });
  t.after(() => controls.close());
  const { port, token } = controls.config;
  const send = (route, headers = {}, method = "POST") => fetch("http://127.0.0.1:" + port + route,
    { method, headers: { origin: "null", "x-norm-token": token, ...headers } });
  assert.equal((await send("/start", { origin: "https://invalid.test" })).status, 403);
  assert.equal((await send("/stop", { "x-norm-token": "stale" })).status, 403);
  assert.equal((await send("/start", {}, "GET")).status, 403);
  assert.equal((await send("/play")).status, 403);
  assert.equal((await send("/start", { "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "x-norm-token" }, "OPTIONS")).status, 204);
  assert.deepEqual(called, []);
  const run = send("/start");
  await started.promise;
  assert.equal((await send("/start")).status, 409);
  busy.resolve();
  assert.deepEqual(await (await run).json(), { state: "running" });
  assert.deepEqual(called, ["start"]);
});
