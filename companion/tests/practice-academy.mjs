import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { drivingLevels } from "../../scripts/practice-academy.mjs";
import { practiceReader } from "../../scripts/practice-summary.mjs";
import { trainingCommands } from "../../scripts/study-controls.mjs";

function course(level) {
  return {
    level, levels: drivingLevels, name: "Precision turns", description: "Recover from a start near 2,300 unit/s.",
    radius: 125, accuracy: 75, timeLimit: 1.1, allowance: level === 1 ? null : 1.25,
    practiceRadius: 150, practiceAllowance: level === 1 ? null : 2, successes: 1, needed: level === 1 ? 0 : 3,
    cleared: level === 1 ? [] : [{ level: 1, name: "Ground driving", generation: 3, passed: 583, total: 600 }],
    retention: level === 1 ? [] : [{ level: 1, name: "Ground driving", passed: 140, total: 150, qualified: false }],
  };
}

function setup(t) {
  const local = fs.mkdtempDisposableSync(path.join(os.tmpdir(), "norm-academy-"));
  t.after(() => local.remove());
  const folder = path.join(local.path, "Norm Practice");
  const academy = path.join(folder, "academy");
  fs.mkdirSync(academy, { recursive: true });
  fs.writeFileSync(path.join(academy, "enabled"), "");
  const score = { passed: 5, total: 6, groups: { straight: [2, 2], turn: [2, 2], reverse: [1, 2] },
    seconds: 2.81, miss: 73.25 };
  const trace = { target: [600, -2100], frames: [[1, -2, 0.1, 1, -0.5, 1340]], passed: true };
  const save = (changes = {}) => fs.writeFileSync(path.join(academy, "status.json"), JSON.stringify({
    version: 1, pid: 51, phase: "learning", updatedAt: new Date().toISOString(), skill: "Ground driving",
    generation: 3, attempts: 90, steps: 54, examples: 80200, gpu: "NVIDIA GeForce RTX 5070 Ti",
    bestGeneration: 2, batchSize: 8192, examplesPerSecond: 45006, current: score, exams: [score],
    trace, history: [{ generation: 1, passed: 1, total: 6 }], ...changes,
  }));
  const live = new Set([51]);
  const read = practiceReader(path.join(local.path, "study"), pid => live.has(pid));
  return { local, folder, academy, score, trace, save, live, read };
}

test("perfect qualification and random graduation are separate, without exposing seeds", t => {
  const { save, read, score } = setup(t);
  const row = { ...score, qualified: false, p95: 1.91, worst: 2, miss: 1.3 };
  save({ current: row, curriculum: { ...course(drivingLevels), overall: 1, direction: 1,
    graduation: [{ ...row, seed: "private" }] } });
  const { academy } = read();
  assert.equal(academy.current.worst, 2);
  assert.equal(academy.curriculum.direction, 1);
  assert.deepEqual(academy.curriculum.graduation, [row]);
});

test("the academy dashboard follows only a current trainer, independent of legacy status and PIDs", t => {
  const { folder, save, read, score, live } = setup(t);
  fs.writeFileSync(path.join(folder, "training.paused"), "");
  fs.writeFileSync(path.join(folder, "replays.pid"), "91");
  live.add(91);
  assert.equal(read().academy.active, false);
  assert.equal(read().paused, false);
  save();
  const first = read();
  assert.equal(first.academy.active, true);
  assert.equal(first.continuous, true);
  assert.equal(first.neural, null);
  assert.deepEqual(first.academy.current, score);
  assert.equal(first.academy.examplesPerSecond, 45006);
  assert.equal(first.academy.gpu, "NVIDIA GeForce RTX 5070 Ti");
  live.delete(51);
  assert.equal(read().watching, false);
  live.add(51);
  save({ updatedAt: new Date(Date.now() - 180000).toISOString() });
  assert.equal(read().watching, false);
  save({ phase: "paused" });
  assert.equal(read().paused, true);
  assert.equal(read().watching, false);
});

test("the lesson projection drops private fields and inconsistent measurements", t => {
  const { save, read, score, trace } = setup(t);
  const secret = "do-not-publish";
  save({ weights: secret, pid: 11, error: secret, startedAt: secret, gpu: "<" + secret + ">",
    trace: { ...trace, path: secret }, current: { ...score, passed: 8 }, best: { ...score, path: secret },
    exams: [{ ...score, groups: { ...score.groups, turn: [0, 2] } }],
    history: [{ generation: 2, passed: 1, total: 4, detail: secret }, { generation: 1, passed: 2, total: 3 }] });
  const { academy } = read();
  assert.ok(!JSON.stringify(academy).includes(secret));
  assert.ok(!Object.hasOwn(academy, "pid"));
  assert.deepEqual(academy.trace, trace);
  assert.equal(academy.current, null);
  assert.deepEqual(academy.best, score);
  assert.deepEqual(academy.history, [{ generation: 2, passed: 1, total: 4 }]);
  assert.deepEqual(academy.exams, []);
  save({ phase: "error", error: secret, trace: { ...trace, frames: [[1, 2, 3, 4, 5, 6]] } });
  assert.equal(read().academy.trace, null);
  assert.match(read().academy.error, /academy\.log/);
  assert.ok(!JSON.stringify(read()).includes(secret));
});

test("a redirected drive includes the original target and the exact frame where it moved", t => {
  const { save, read, trace } = setup(t);
  const moved = { ...trace, frames: [...trace.frames, ...trace.frames], initialTarget: [100, 200], retargetFrame: 1 };
  save({ trace: moved });
  assert.deepEqual(read().academy.trace, moved);
  for (const change of [{ initialTarget: undefined }, { retargetFrame: 0 }, { retargetFrame: 2 },
    { retargetFrame: undefined }, { initialTarget: [100, 9000] }]) {
    save({ trace: { ...moved, ...change } });
    assert.equal(read().academy.trace, null);
  }
});

test("a multi-target drive uses ordered, bounded markers from the opening frame", t => {
  const { save, read, trace } = setup(t);
  const frame = trace.frames[0];
  const moved = { ...trace, frames: [frame, frame, frame, frame],
    targets: [[0, 900, 1500], [2, 200, 2100], [3, ...trace.target]] };
  save({ trace: moved });
  assert.deepEqual(read().academy.trace, moved);
  for (const targets of [[], [[1, 2, 3]], [[0, 1, 2], [0, 2, 3]], [[0, 1, 2], [4, 5, 6]],
    [[0, 1, 2], [3, 2, 1], [2, 3, 4]], [[0, 0, 9999]], [[0, 0, 1, "hidden"]]]) {
    save({ trace: { ...moved, targets } });
    assert.equal(read().academy.trace, null);
  }
});

test("the dashboard shows current targets, cleared levels and retention without exposing arbitrary fields", t => {
  const { save, read } = setup(t);
  save();
  assert.equal(read().academy.curriculum, undefined);
  save({ curriculum: course(1) });
  assert.deepEqual(read().academy.curriculum, course(1));
  const curriculum = course(2);
  save({ curriculum: { ...curriculum, weights: "private",
    cleared: [{ ...curriculum.cleared[0], seed: 123 }],
    retention: [{ ...curriculum.retention[0], exercises: "private" }] } });
  assert.deepEqual(read().academy.curriculum, curriculum);
  save({ curriculum: { ...curriculum, description: "<script>", name: "C:\\private",
    cleared: [...curriculum.cleared, ...curriculum.cleared],
    retention: [{ ...curriculum.retention[0], qualified: "yes" }] } });
  assert.deepEqual(read().academy.curriculum, { ...curriculum, name: "Level 2", description: "",
    cleared: [], retention: [] });
  for (const change of [{ level: drivingLevels + 1 }, { levels: 13 }, { radius: -1 }, { practiceAllowance: null }, { needed: 0 }]) {
    save({ curriculum: { ...curriculum, ...change } });
    assert.equal(read().academy.curriculum, undefined);
  }
});

test("precision levels expose speed, percentile, accuracy and exam time limits", t => {
  const { save, read, score } = setup(t);
  const stage = course(5);
  const curriculum = { ...stage, maxSpeed: 10, practiceSpeed: 15, tail: 19, practiceTail: 23,
    practiceAccuracy: 15, overall: .98, direction: .95,
    cleared: [{ ...stage.cleared[0], p95: 70, miss: 45, radius: 170, maxSpeed: 20 }] };
  const exam = { ...score, p95: 12.3, timeBudget: 4.3, qualified: false };
  save({ curriculum, exams: [exam] });
  assert.deepEqual(read().academy.curriculum, curriculum);
  assert.deepEqual(read().academy.exams, [exam]);
  save({ curriculum: { ...curriculum, tail: null, practiceTail: null, overall: 130, direction: "private" },
    current: { ...score, p95: -2, timeBudget: "private", qualified: "private" } });
  const next = read().academy;
  assert.equal(next.curriculum.tail, null);
  assert.equal(next.curriculum.practiceTail, null);
  assert.equal(next.curriculum.overall, undefined);
  assert.equal(next.curriculum.direction, undefined);
  assert.deepEqual(next.current, score);
  save({ curriculum: { ...curriculum, level: 12, levels: 12 } });
  assert.equal(read().academy.curriculum.level, 12);
});

test("a legacy pass or an intermediate pass can continue to the next level", async t => {
  const { folder, read, save } = setup(t);
  let launches = 0;
  const command = trainingCommands(folder, read, () => {
    launches++;
    save({ phase: "starting" });
  });
  for (const curriculum of [undefined, course(1), course(3), { ...course(4), levels: 4 }]) {
    save({ phase: "mastered", curriculum });
    if (curriculum) assert.equal(read().academy.curriculum.levels, drivingLevels);
    assert.equal(await command("start"), "running");
  }
  assert.equal(launches, 4);
});

test("resume waits for a safe stop, keeps old workers paused and never restarts a mastered lesson", async t => {
  const { folder, academy, read, save } = setup(t);
  const marker = path.join(academy, "paused");
  let launches = 0;
  const command = trainingCommands(folder, read, () => {
    launches++;
    fs.rmSync(marker);
    save();
  });
  save({ phase: "exam" });
  assert.equal(await command("stop"), "stopping");
  assert.ok(fs.existsSync(marker));
  await assert.rejects(command("start"));
  save({ phase: "paused" });
  assert.equal(await command("start"), "running");
  assert.equal(await command("start"), "running");
  assert.ok(!fs.existsSync(marker));
  for (const file of ["training.paused", "replays.stop"])
    assert.ok(fs.existsSync(path.join(folder, file)));
  save({ phase: "mastered", curriculum: course(drivingLevels) });
  assert.equal(await command("start"), "stopped");
  assert.equal(launches, 1);
});

test("legacy replay command cannot clear the pause while Academy owns training", t => {
  const { local, folder } = setup(t);
  const pause = path.join(folder, "training.paused");
  fs.writeFileSync(pause, "");
  const script = fileURLToPath(new URL("../../scripts/practice-replays.mjs", import.meta.url));
  const result = spawnSync(process.execPath, [script, "--watch", "--train"], {
    env: { ...process.env, LOCALAPPDATA: local.path }, encoding: "utf8", windowsHide: true, timeout: 5000,
  });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /paused.*Academy/);
  assert.ok(fs.existsSync(pause));
  assert.ok(!fs.existsSync(path.join(folder, "replays.pid")));
});
