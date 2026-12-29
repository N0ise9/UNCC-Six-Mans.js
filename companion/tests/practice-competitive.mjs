import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { drivingLevels } from "../../scripts/practice-academy.mjs";
import { competitiveSnapshot, competitiveTraining } from "../../scripts/practice-competitive.mjs";
import { competitiveCommands, listenForTraining, trainingCommands } from "../../scripts/study-controls.mjs";

function report() {
  const recent = { passed: 1, total: 2, modes: { "2": { passed: 1, total: 2, private: 14 } },
    checks: { "Gain an advantage 1.2 s after contact or score earlier": 1 } };
  return { version: 1, pid: 71, updatedAt: new Date().toISOString(), phase: "placement", device: "RTX 5070 Ti",
    workers: 12, parentGeneration: 16257, updates: 21, attempts: 252, active: "kickoff", assessing: "kickoff",
    certificates: 84, error: "private log", academy: "private directory",
    mechanical: { total: 84, checked: 0, failed: ["driving"], lastSkill: "driving",
      lastPassed: 580, lastTotal: 600, lastTest: 1, lastQualified: false },
    skills: ["kickoff", "defense", "challenge", "boost", "dribble", "shooting", "aerial", "passing"].map(area => ({
      area, name: area, tier: 1, delayMs: 400, qualified: false, attempts: 120, passed: 70, recent,
      requiredRate: .55, windowSize: 120, placement: { ...recent, qualified: null, needed: 120,
        update: 15, requiredRate: .55, tier: 1, seed: "private" }, exam: null, retention: null,
    })) };
}

test("competitive progress distinguishes active tests, stale reports, rechecks and invalid detail", () => {
  const row = report(), snapshot = competitiveSnapshot(row);
  const current = competitiveTraining(snapshot, false, true, pid => pid === 71);
  assert.equal(current.running, true);
  assert.equal(current.skills[0].placement.qualified, null);
  assert.equal(current.mechanical.lastQualified, false);
  assert.equal(JSON.stringify(current).includes("private"), false);
  assert.equal(competitiveTraining(snapshot, false, true, () => false).running, false);
  assert.equal(competitiveTraining(snapshot, true, true, () => true).stopping, true);
  assert.equal(competitiveTraining(snapshot, false, true, () => true, Date.now()+121000).running, false);
  assert.equal(competitiveSnapshot({ ...row, phase: "other" }), null);
  const invalid = report();
  invalid.skills[0].recent.modes["2"].passed = 99;
  const limited = competitiveTraining(competitiveSnapshot(invalid), false, true, () => true);
  assert.equal(limited.skills, undefined);
  assert.equal(limited.running, true);
  row.phase = "review";
  row.active = null;
  for (const skill of row.skills) skill.qualified = true;
  const done = competitiveTraining(competitiveSnapshot(row), false, true, () => true);
  assert.equal(done.running, false);
  assert.equal(done.skills.length, 8);
});

test("continuous practice distinguishes the live learner and the frozen exam", () => {
  const row = report();
  row.gpuPractice = { enabled:true, continuous:true, fields:256, starts:6144, decisions:99999,
    updates:24, seconds:16, mode:2, duringTests:7, moveUpdates:18, startsPerSecond:310.5, private:"private" };
  row.testingUpdate = 15;
  row.skills[0].gpuStarts = 6144;
  row.skills[0].lastPlacement = { ...row.skills[0].placement, qualified:false };
  const { metrics } = competitiveSnapshot(row);
  assert.equal(metrics.testingUpdate, 15);
  assert.equal(metrics.updates, 21);
  assert.equal(metrics.gpuPractice.startsPerSecond, 310.5);
  assert.equal(metrics.gpuPractice.duringTests, 7);
  assert.equal(metrics.skills[0].gpuStarts, 6144);
  assert.equal(metrics.skills[0].lastPlacement.qualified, false);
  assert.equal(JSON.stringify(metrics).includes("private"), false);
  row.testingUpdate = 99;
  assert.equal(competitiveSnapshot(row).metrics.testingUpdate, undefined);
});

test("GPU practice and weakest-mode focus stay separate from official results and hide private reasons", () => {
  const row = report();
  row.gpuPractice = { enabled:true, fields:128, starts:5400, decisions:148200, updates:15, seconds:5.75, mode:3,
    reason:"private path", artifacts:["private checkpoint"] };
  row.skills[0].focusMode = 3;
  row.skills.at(-1).focusMode = 1; // Passing cannot be a solo drill.
  const { metrics } = competitiveSnapshot(row);
  assert.deepEqual(metrics.gpuPractice, { enabled:true, fields:128, starts:5400, decisions:148200, updates:15,
    seconds:5.75, mode:3 });
  assert.equal(metrics.skills[0].focusMode, 3);
  assert.equal(metrics.skills.at(-1).focusMode, null);
  assert.equal(metrics.attempts, 252);
  assert.equal(metrics.skills[0].placement.total, 2);
  assert.equal(JSON.stringify(metrics).includes("private"), false);
  row.gpuPractice.enabled = false;
  assert.equal(competitiveSnapshot(row).metrics.gpuPractice.enabled, false);
  row.gpuPractice.decisions = -100;
  assert.equal(competitiveSnapshot(row).metrics.gpuPractice, undefined);
});

test("competitive and match sessions use explicit mutually exclusive launches and separate pause markers", async t => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "norm-competitive-"));
  t.after(() => fs.rmSync(folder, { recursive: true, force: true }));
  for (const name of ["academy", "match", "competitive"]) {
    fs.mkdirSync(path.join(folder, name));
    fs.writeFileSync(path.join(folder, name, "enabled"), "");
  }
  const pause = name => path.join(folder, name, "paused");
  const ai = { academy: { phase: "mastered", suite: { finished: true },
    curriculum: { levels: drivingLevels, level: drivingLevels } },
    competitive: { running: false, enabled: true }, match: { stage: 6 } };
  const calls = [];
  const launch = async flag => {
    calls.push(flag);
    if (flag === "--competitive-only") ai.competitive.running = true;
    if (flag === "--match-only") ai.continuous = ai.watching = true;
  };
  const run = competitiveCommands(folder, () => ai, launch);
  const standard = trainingCommands(folder, () => ai, launch);
  await assert.rejects(run("start"));
  ai.match.stage = 7;
  assert.deepEqual(await run("start"), { state: "running" });
  await run("start");
  await assert.rejects(standard("start"));
  assert.deepEqual(await run("stop"), { state: "stopping" });
  assert.ok(fs.existsSync(pause("competitive")));
  assert.equal(fs.existsSync(pause("match")), false);
  fs.unlinkSync(pause("competitive"));
  assert.equal(await standard("stop"), "stopping");
  assert.ok(fs.existsSync(pause("competitive")));
  assert.ok(fs.existsSync(pause("match")));
  assert.equal(fs.existsSync(pause("academy")), false);
  ai.competitive.running = false;
  assert.equal(await standard("start"), "running");
  await assert.rejects(run("start"));
  assert.deepEqual(calls, ["--competitive-only", "--match-only"]);
});

test("competitive commands require the local capability and serialize with classic controls", async t => {
  let release;
  const calls = [];
  const pending = new Promise(resolve => { release = resolve; });
  const server = await listenForTraining(assert.fail, null, null, null, null, async action => {
    calls.push(action);
    await pending;
    return { state: "running" };
  });
  t.after(() => { release(); server.close(); });
  const { port, token } = server.config;
  const post = (action, options) => fetch("http://127.0.0.1:" + port + "/" + action, {
    method: "POST", headers: { Origin: "null", "X-Norm-Token": token }, ...options });
  for (const bad of ["competitive/start/extra", "competitive/restart", "competitive/start?file=a"])
    assert.equal((await post(bad)).status, 403);
  assert.equal((await post("competitive/start", { headers: { Origin: "null" } })).status, 403);
  assert.equal((await post("competitive/stop", { body: "x" })).status, 403);
  const first = post("competitive/start");
  for (let i=0; i<50 && !calls.length; i++) await new Promise(resolve=>setTimeout(resolve, 5));
  assert.deepEqual(calls, ["start"]);
  assert.equal((await post("stop")).status, 409);
  release();
  assert.deepEqual(await (await first).json(), { state: "running" });
});
