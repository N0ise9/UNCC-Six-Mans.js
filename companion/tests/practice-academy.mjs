import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { drivingLevels } from "../../scripts/practice-academy.mjs";
import { matchSnapshot } from "../../scripts/practice-match.mjs";
import { practiceReader, watchSkills } from "../../scripts/practice-summary.mjs";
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

function roadmap(index, finished = false) {
  const lessons = ["driving", ...watchSkills].map((id, i) => ({
    id, name: i ? id.replaceAll("_", " ") : "Ground driving", category: "Driving and recovery",
    metric: "Heading error to ball before impact", units: "degrees",
  }));
  return { active: lessons[index].id, lessons, finished,
    completed: lessons.slice(0, index + Number(finished)).map(row => row.id) };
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
  const save = (changes = {}) => {
    // Like the trainer, replace the snapshot atomically. Equal-size writes
    // within one clock tick otherwise reuse the reader's cached file stamp.
    const next = path.join(academy, "next.json");
    fs.writeFileSync(next, JSON.stringify({
      version: 1, pid: 51, phase: "learning", updatedAt: new Date().toISOString(), skill: "Ground driving",
      generation: 3, attempts: 90, steps: 54, examples: 80200, gpu: "NVIDIA GeForce RTX 5070 Ti",
      bestGeneration: 2, batchSize: 8192, examplesPerSecond: 45006, current: score, exams: [score],
      trace, history: [{ generation: 1, passed: 1, total: 6 }], ...changes,
    }));
    fs.renameSync(next, path.join(academy, "status.json"));
  };
  const live = new Set([51]);
  const read = practiceReader(path.join(local.path, "study"), pid => live.has(pid));
  return { local, folder, academy, score, trace, save, live, read };
}

test("mechanic assessments stay on the measured generation while practice advances", t => {
  const { save, read, score } = setup(t);
  const suite = roadmap(1);
  const current = { ...score, groups: { standard: [2, 2], varied: [2, 2], pressure: [1, 2] } };
  const history = [1, 9].map(generation => ({ generation, passed: 5, total: 6 }));
  const row = { suite, skill: suite.lessons[1].name, curriculum: course(2), generation: 12, current,
    assessmentInterval: 8, developmentGeneration: 9, history: [...history, { generation: 12, passed: 6, total: 6 }] };
  save(row);
  const { academy } = read();
  assert.equal(academy.generation, 12);
  assert.equal(academy.developmentGeneration, 9);
  assert.equal(academy.assessmentInterval, 8);
  assert.deepEqual(academy.current, current);
  assert.deepEqual(academy.history, history);
  save({ ...row, phase: "paused", assessmentInterval: "private" });
  assert.equal(read().academy.developmentGeneration, 9);
  assert.equal(read().academy.assessmentInterval, undefined);
  for (const developmentGeneration of [13, -1, 2.5, "private", undefined]) {
    save({ ...row, developmentGeneration });
    assert.equal(read().academy.current, null);
    assert.equal(read().academy.developmentGeneration, undefined);
  }
  save({ ...row, developmentGeneration: undefined, assessmentInterval: undefined });
  assert.deepEqual(read().academy.current, current);
  save({ assessmentInterval: 8, developmentGeneration: 2 });
  assert.equal(read().academy.developmentGeneration, undefined);
  assert.equal(read().academy.assessmentInterval, undefined);
  assert.deepEqual(read().academy.current, score);
});

test("wave dash reports separate, balanced ground and airborne pass counts for the same starts", t => {
  const { save, read, score } = setup(t);
  const suite = roadmap(1 + watchSkills.indexOf("wave_dash"));
  const skill = suite.lessons[suite.completed.length].name;
  const entry = { ...score, groups: { standard: [2, 2], varied: [2, 2], pressure: [1, 2] }, qualified: false };
  const starts = { ground: [2, 3], airborne: [3, 3] };
  const mark = { ...entry, starts: { ...starts, seed: "private" } };
  save({ suite, skill, current: mark, exams: [mark], curriculum: { ...course(7),
    graduation: [mark], retention: [{ ...mark, level: 2, name: "Variation" }] } });
  const { academy } = read();
  for (const item of [academy.current, academy.exams[0], academy.curriculum.graduation[0], academy.curriculum.retention[0]])
    assert.deepEqual(item.starts, starts);
  for (const invalid of [undefined, null, {}, { ...starts, ground: [3, 3] }, { ...starts, ground: [2, 4] },
    { ground: [1, 2], airborne: [4, 4] }, { ...starts, airborne: [3, 3, "private"] }]) {
    save({ suite, skill, current: { ...entry, starts: invalid } });
    assert.deepEqual(read().academy.current, entry);
  }
  const other = roadmap(1 + watchSkills.indexOf("speed_flip"));
  save({ suite: other, skill: other.lessons[other.completed.length].name, current: mark });
  assert.deepEqual(read().academy.current, entry);
});

test("execution steps report independent misses only for the measured mechanic", t => {
  const { save, read, score } = setup(t);
  const suite = roadmap(1);
  const execution = {
    minimum: .5, difficulty: [.69, 1],
    checks: [
      { target: "Steer through at least 0.08 rad of ground turn by contact", passed: 300, unreached: 0, misses: [] },
      { target: "Make contact by 2.12 s + 0.52 s × difficulty", passed: 297, unreached: 2,
        misses: [{ reason: "Arrived after the intercept deadline", count: 1 }] },
      { target: "Jump above 420 uu with opposing yaw and roll (product <−0.9) and |pitch input| <0.1",
        passed: 296, unreached: 1, misses: [
          { reason: "The squeeze missed the surface, contact offset (>34 uu) or exit limit (≤65 uu/s toward the surface)", count: 2 },
          { reason: "Send the ball toward the open side at > 32% and < 100% of upfield speed", count: 1 },
        ] },
      { target: "Turn 45° · finish in 1.2–2 s at ≥ 350 uu/s", passed: 0, unreached: 300, misses: [] },
    ],
    averages: { precision: 2.3, speed: 6.2, efficiency: .44, stability: 0 },
  };
  const current = { passed: 290, total: 300, groups: { standard: [97, 100], varied: [96, 100], pressure: [97, 100] },
    timeBudget: 6, seconds: 1.6, miss: .4, proficiency: {
      completion: 296, precision: 291, speed: 295, efficiency: 295, stability: 295,
    } };
  const annotated = { ...current, execution: { ...execution, raw: "private",
    averages: { ...execution.averages, unknown: "private" },
    checks: execution.checks.map(c => ({ ...c, seed: "private",
      misses: c.misses.map(m => ({ ...m, trajectory: "private" })) })) } };
  const row = { suite, skill: suite.lessons[1].name, curriculum: { ...course(7), radius: 2 },
    current: annotated, developmentGeneration: 2, exams: [annotated], best: annotated, blind: annotated };
  save(row);
  const { academy } = read();
  assert.deepEqual(academy.current.execution, execution);
  assert.equal(academy.developmentGeneration, 2);
  assert.equal(academy.exams[0].execution, undefined);
  assert.equal(academy.best.execution, undefined);
  assert.equal(academy.blind.execution, undefined);
  assert.ok(!JSON.stringify(academy).includes("private"));
  save({ ...row, developmentGeneration: undefined });
  assert.deepEqual(read().academy.current, current);
  save({ current: { ...score, execution } });
  assert.deepEqual(read().academy.current, score);

  const step = execution.checks[1];
  const invalid = [
    { minimum: .51 }, { minimum: .249 }, { difficulty: [1, 0] }, { difficulty: [0, 1.1] }, { difficulty: [0] },
    { checks: [] }, { checks: [step, step] }, { checks: Array.from({ length: 15 }, (_, i) => ({ ...step, target: "Step " + i })) },
    { averages: null }, { averages: {} },
    ...[{ speed: 1 }, { stability: -.1 }, { precision: 1.9 }, { efficiency: .52 }].map(changes =>
      ({ averages: { ...execution.averages, ...changes } })),
    ...[{ passed: 297.5 }, { passed: -1 }, { passed: 301 }, { unreached: -1 }, { unreached: 4 }, { misses: [] },
      { target: "Step <script>1</script>" }, { target: "X".repeat(161) }, { misses: [null] },
      { misses: [{ reason: "Wrong count", count: 2 }] }, { misses: [{ reason: "Too late", count: 0 }] },
      { misses: [{ reason: "Inspect <img>", count: 1 }] }, { misses: [{ reason: "X".repeat(181), count: 1 }] },
      { unreached: 1, misses: [...step.misses, ...step.misses] }].map(changes => ({ checks: [{ ...step, ...changes }] })),
  ];
  for (const changes of invalid) {
    save({ ...row, current: { ...current, execution: { ...execution, ...changes } } });
    assert.deepEqual(read().academy.current, current, JSON.stringify(changes));
  }
});

test("skill checks report only earlier qualified lessons and keep their credit separate", t => {
  const { save, read } = setup(t);
  const suite = roadmap(3);
  const row = { suite, skill: suite.lessons[3].name, curriculum: course(2) };
  const recall = { skill: suite.lessons[2].id, generation: 3, certified: 2, passed: 8, total: 9 };
  save({ ...row, recall: { ...recall, seed: "private" } });
  assert.deepEqual(read().academy.recall, recall);
  for (const change of [{ skill: suite.active }, { skill: "driving" }, { certified: 4 }, { generation: 4 },
    { passed: 10 }, { total: 10 }]) {
    save({ ...row, recall: { ...recall, ...change } });
    assert.equal(read().academy.recall, undefined);
  }
});

test("mechanics guidance shows only valid current practice totals", t => {
  const { save, read } = setup(t);
  const suite = roadmap(1);
  const row = { suite, skill: suite.lessons[1].name, curriculum: course(2) };
  const guidance = { generation: 3, level: 2, window: 2, starts: 48, passed: 27, completed: 39,
    alternatives: 31, rescued: 8, verified: 33, stalled: false };
  save({ ...row, guidance: { ...guidance, inputs: "private" } });
  assert.deepEqual(read().academy.guidance, guidance);
  const review = { ...guidance, reviewLevel: 1, reviewStarts: 9, reviewPassed: 8 };
  save({ ...row, guidance: review });
  assert.deepEqual(read().academy.guidance, review);
  for (const change of [{ reviewLevel: 0 }, { reviewLevel: 2 }, { reviewStarts: 8 }, { reviewPassed: 10 }]) {
    save({ ...row, guidance: { ...review, ...change } });
    assert.deepEqual(read().academy.guidance, guidance);
  }
  const targeted = { ...guidance, stalled: true, weakGroup: "pressure", repairCount: 3 };
  save({ ...row, guidance: targeted });
  assert.deepEqual(read().academy.guidance, targeted);
  for (const change of [{ stalled: false }, { weakGroup: "unknown" }, { repairCount: 9 }]) {
    save({ ...row, guidance: { ...targeted, ...change } });
    assert.equal(read().academy.guidance.weakGroup, undefined);
  }
  save({ ...row, guidance: { ...guidance, alternatives: 288 } });
  assert.equal(read().academy.guidance.alternatives, 288);
  for (const change of [{ verified: 26 }, { completed: 24 }, { rescued: 30 }, { alternatives: 0 },
    { alternatives: 289 }, { stalled: 5 }, { window: 0 }, { level: 1 }, { generation: 2 }]) {
    save({ ...row, guidance: { ...guidance, ...change } });
    assert.equal(read().academy.guidance, undefined);
  }
  for (const change of [{ phase: "exam" }, { phase: "paused" }, { updatedAt: new Date(0).toISOString() }]) {
    save({ ...row, guidance, ...change });
    assert.equal(read().academy.guidance, undefined);
  }
});

test("98% qualification, retention and random graduation keep separate measurements without exposing seeds", t => {
  const { save, read, score } = setup(t);
  const proficiency = { completion: 6, precision: 6, speed: 5, efficiency: 6, stability: 6 };
  const row = { ...score, qualified: false, p95: 1.91, worst: 2, miss: 1.3, proficiency };
  const entry = { ...row, proficiency: { ...proficiency, weights: "private" }, seed: "private" };
  const retest = { level: 1, name: "Controlled stops" };
  save({ current: entry, exams: [entry], curriculum: { ...course(drivingLevels), overall: .98, direction: .98,
    retention: [{ ...retest, ...entry }], graduation: [entry] } });
  const { academy } = read();
  assert.deepEqual(academy.current, row);
  assert.deepEqual(academy.exams, [row]);
  assert.equal(academy.curriculum.overall, .98);
  assert.equal(academy.curriculum.direction, .98);
  assert.deepEqual(academy.curriculum.retention, [{ ...retest, ...row }]);
  assert.deepEqual(academy.curriculum.graduation, [row]);
  for (const speed of [4, 5.5, 7, null, "private", undefined]) {
    save({ current: { ...row, proficiency: { ...proficiency, speed } } });
    assert.equal(read().academy.current, null);
  }
  save({ current: { ...row, proficiency: { ...proficiency, completion: 5 } } });
  assert.equal(read().academy.current, null);
  save({ current: { ...row, insideLate: 1 } });
  assert.equal(read().academy.current.insideLate, undefined);
});

test("correction preserves the failed retest and separate fresh readiness results for every course type", t => {
  const { save, read } = setup(t);
  for (const driving of [false, true]) {
    const index = driving ? 0 : watchSkills.indexOf("speed") + 1;
    const suite = roadmap(index), skill = suite.lessons[index].name;
    const curriculum = { ...course(7), radius: 2, accuracy: 1.6, tail: 1.95, overall: .98, direction: .98,
      retention: [], graduation: [] };
    const assessment = (n, qualified) => ({
      passed: 3 * n, total: 300, qualified, seconds: 1.4, timeBudget: 6, miss: 1, p95: 1.85, worst: 2,
      proficiency: { completion: 300, precision: 3 * n, speed: 300, efficiency: 300, stability: 300 },
      groups: driving ? { straight: [n, 100], turn: [n, 100], reverse: [n, 100] } :
        { standard: [n, 100], varied: [n, 100], pressure: [n, 100] },
    });
    const trigger = { ...assessment(90, false), level: 1, name: "Foundation" };
    const target = driving ? 192 : 96;
    const start = { active: true, level: 1, name: trigger.name, misses: 2, startedGeneration: 10,
      practice: 0, focused: 0, target, checks: 0, checking: false, trigger };
    const checking = { ...start, checking: true, focused: target, practice: 2 * target };
    const miss = { ...start, checks: 1, checkedGeneration: 18, result: assessment(96, false) };
    const ready = { ...miss, active: false, practice: 2 * target, focused: target, checks: 2,
      checkedGeneration: 26, result: assessment(98, true) };
    for (const status of [start, { ...start, practice: target, focused: target }, checking, miss,
      { ...miss, practice: 2 * target, focused: target, checking: true }, ready]) {
      const correction = { ...status, privateState: "private", trigger: { ...status.trigger, seed: "private" },
        ...(status.result && { result: { ...status.result, weights: "private" } }) };
      save({ suite, skill, generation: 26, exams: [], current: assessment(100, true),
        curriculum: { ...curriculum, correction } });
      const { academy } = read();
      assert.deepEqual(academy.curriculum.correction, status);
      assert.deepEqual(academy.curriculum.retention, []);
      assert.deepEqual(academy.exams, []);
      assert.equal(academy.current.passed, 300);
      assert.ok(!JSON.stringify(academy).includes("private"));
    }
    const unbalanced = assessment(98, true);
    const [a, b] = Object.values(unbalanced.groups);
    a[0]--;
    b[0]++;
    for (const change of [{ level: 7 }, { level: 2 }, { active: true }, { checking: true }, { misses: 1 },
      { startedGeneration: 27 }, { checkedGeneration: 25 }, { focused: -1 }, { practice: 0 }, { target: 0 },
      { practice: target }, { focused: target - 1 }, { ...checking, practice: target }, { checks: 17 },
      { checks: 0 }, { trigger: { ...trigger, qualified: true } }, { trigger: { ...trigger, total: 600 } },
      { result: null }, { result: unbalanced }, { result: { ...ready.result, worst: 2.1 } },
      { result: { ...ready.result, proficiency: undefined } }]) {
      save({ suite, skill, generation: 26, curriculum: { ...curriculum, correction: { ...ready, ...change } } });
      assert.equal(read().academy.curriculum.correction, undefined, JSON.stringify(change));
    }
    save({ suite, skill, generation: 26, curriculum: { ...course(6), correction: start } });
    assert.equal(read().academy.curriculum.correction, undefined);
  }
});

test("only consistent practice reward measurements for this level and update reach the dashboard", t => {
  const { save, read, score } = setup(t);
  const reward = { generation: 3, level: 2, passed: 9, attempts: 10, mean: .65, slope: 1.2,
    completion: .36, precision: .08, speed: .1, efficiency: .08, stability: .03, comparisons: 8, improved: 3 };
  const curriculum = course(2);
  save({ curriculum, reward: { ...reward, states: "private", seed: 7001 } });
  assert.deepEqual(read().academy.reward, reward);
  for (const change of [{ generation: 2 }, { level: 1 }, { attempts: 0 }, { passed: 8 }, { mean: .91 },
    { slope: .99 }, { slope: 3 }, { precision: null }, { speed: -.05 }, { efficiency: "private" },
    { stability: .05, mean: .67 }, { comparisons: 11 }, { improved: 9 }, { improved: .5 }]) {
    save({ curriculum, reward: { ...reward, ...change } });
    const { academy } = read();
    assert.equal(academy.reward, undefined);
    assert.deepEqual(academy.current, score);
  }
  save({ reward });
  assert.equal(read().academy.reward, undefined);
  save({ curriculum, reward: { ...reward, improved: 0, comparisons: 0 } });
  assert.equal(read().academy.reward.comparisons, 0);
  const misses = { ...reward, passed: 0, completion: 0, precision: .075, efficiency: .025,
    speed: 0, stability: 0, mean: .1 };
  save({ curriculum, reward: misses });
  assert.deepEqual(read().academy.reward, misses);
  save({ curriculum, reward: { ...misses, precision: .1, mean: .125 } });
  assert.equal(read().academy.reward, undefined);
});

test("controlled stop rewards are exclusive to the final driving level and retain the legacy scale", t => {
  const { save, read } = setup(t);
  const curriculum = course(drivingLevels);
  const reward = { profile: "controlled-stop", generation: 3, level: drivingLevels, passed: 9, attempts: 10,
    mean: .83, slope: 2, completion: .54, precision: .03, speed: .1, efficiency: .08, stability: .08,
    comparisons: 10, improved: 4 };
  save({ curriculum, reward: { ...reward, weights: "private" } });
  assert.deepEqual(read().academy.reward, reward);
  for (const change of [{ profile: "unknown" }, { profile: undefined }, { stability: .091, mean: .841 },
    { completion: .53, mean: .82 }, { precision: .047, mean: .847 }]) {
    save({ curriculum, reward: { ...reward, ...change } });
    assert.equal(read().academy.reward, undefined);
  }
  const missed = { ...reward, passed: 0, mean: .0375, completion: 0, precision: .0125,
    speed: 0, efficiency: .025, stability: 0 };
  save({ curriculum, reward: missed });
  assert.deepEqual(read().academy.reward, missed);
  save({ curriculum, reward: { ...missed, precision: .013, mean: .038 } });
  assert.equal(read().academy.reward, undefined);
  save({ curriculum: course(6), reward: { ...reward, level: 6 } });
  assert.equal(read().academy.reward, undefined);
  save({ curriculum: { ...curriculum, levels: 8 }, reward });
  assert.equal(read().academy.reward, undefined);
  const suite = roadmap(1);
  save({ suite, skill: suite.lessons[1].name, curriculum, reward });
  assert.equal(read().academy.reward, undefined);
  const legacy = { ...reward, completion: .36, precision: .14, stability: .04, mean: .72 };
  delete legacy.profile;
  save({ curriculum, reward: legacy });
  assert.deepEqual(read().academy.reward, legacy);
});

test("training emphasis projects only valid priorities without changing the practice score", t => {
  const { save, read } = setup(t);
  const suite = roadmap(1);
  const lesson = { suite, skill: suite.lessons[1].name, curriculum: course(2) };
  const reward = { generation: 3, level: 2, passed: 9, attempts: 10, mean: .65, slope: 1.2,
    completion: .36, precision: .08, speed: .1, efficiency: .08, stability: .03, comparisons: 8, improved: 3 };
  const focus = { completion: .1, precision: .6, speed: .1, efficiency: .1, stability: .1 };
  for (const phase of ["learning", "paused"]) {
    save({ ...lesson, phase, reward: { ...reward, focus: { ...focus, diagnostics: { path: "private" } } } });
    assert.deepEqual(read().academy.reward, { ...reward, focus });
  }
  for (const invalid of [undefined, null, "private", [], { ...focus, stability: undefined },
    { ...focus, speed: { weight: .1 } }, { ...focus, efficiency: ".1" }, { ...focus, precision: .5 },
    { ...focus, speed: .09, efficiency: .11 }, { ...focus, precision: .61, speed: .09 }]) {
    save({ ...lesson, reward: { ...reward, focus: invalid } });
    assert.deepEqual(read().academy.reward, reward);
  }
  save({ ...lesson, reward: { ...reward, mean: .75, focus } });
  assert.equal(read().academy.reward, undefined);
  save({ ...lesson, reward: { ...reward, generation: 2, focus } });
  assert.equal(read().academy.reward, undefined);
});

test("the dashboard counts interrupted and incomplete driving holds only within their measured populations", t => {
  const { save, read, score } = setup(t);
  for (const holdRestarts of [0, 3, 6]) {
    const current = { ...score, insideLate: 1, shortHolds: 1, holdRestarts };
    save({ current });
    assert.deepEqual(read().academy.current, current);
  }
  for (const invalid of [-1, .5, "private", null, 7]) {
    save({ current: { ...score, insideLate: 1, holdRestarts: invalid, shortHolds: invalid } });
    assert.deepEqual(read().academy.current, { ...score, insideLate: 1 });
  }
  save({ current: { ...score, insideLate: 1, shortHolds: 2 } });
  assert.deepEqual(read().academy.current, { ...score, insideLate: 1 });
  save({ current: { ...score, insideLate: 2, shortHolds: 1 } });
  assert.deepEqual(read().academy.current, score);
  const suite = roadmap(1);
  const mechanic = { ...score, groups: { standard: [2, 2], varied: [2, 2], pressure: [1, 2] }, insideLate: 1 };
  save({ suite, skill: suite.lessons[1].name, current: { ...mechanic, holdRestarts: 2, shortHolds: 1 } });
  assert.deepEqual(read().academy.current, mechanic);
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

test("end-to-end speed describes only recent live generations, including rejected updates", t => {
  const { academy, save, read, live } = setup(t);
  const throughput = { generationsPerMinute: 40, secondsPerGeneration: 1.5, updateSeconds: .08,
    workers: 6, accepted: 0, window: 3 };
  save({ throughput: { ...throughput, tuning: "private" } });
  assert.deepEqual(read().academy.throughput, throughput);
  live.clear();
  assert.equal(read().academy.throughput, undefined);
  live.add(51);
  assert.deepEqual(read().academy.throughput, throughput);
  const pause = path.join(academy, "paused");
  fs.writeFileSync(pause, "");
  assert.equal(read().academy.throughput, undefined);
  fs.rmSync(pause);
  for (const phase of ["starting", "paused", "exam", "mastered", "error"]) {
    save({ phase, throughput });
    assert.equal(read().academy.throughput, undefined);
  }
  save({ updatedAt: new Date(Date.now() - 180000).toISOString(), throughput });
  assert.equal(read().academy.throughput, undefined);
  for (const change of [{ workers: -1 }, { workers: 0 }, { window: 0 }, { window: 4 }, { accepted: 4 },
    { accepted: .5 }, { updateSeconds: 2 }, { updateSeconds: 0 }, { secondsPerGeneration: null },
    { generationsPerMinute: 0 }, { generationsPerMinute: "private" }]) {
    save({ throughput: { ...throughput, ...change } });
    assert.equal(read().academy.throughput, undefined);
  }
  const suite = roadmap(1);
  save({ suite, skill: suite.lessons[1].name, throughput });
  assert.equal(read().academy.throughput, undefined);
  const mechanics = { ...throughput, kind: "mechanics" };
  save({ suite, skill: suite.lessons[1].name, throughput: { ...mechanics, pid: 51 } });
  assert.deepEqual(read().academy.throughput, mechanics);
  for (const practicePerMinute of [960, 201.25, 0, -5, "private", null]) {
    save({ suite, skill: suite.lessons[1].name, throughput: { ...mechanics, practicePerMinute } });
    assert.equal(read().academy.throughput.practicePerMinute, practicePerMinute > 0 ? practicePerMinute : undefined);
  }
  save({ throughput: { ...throughput, practicePerMinute: 120 } });
  assert.deepEqual(read().academy.throughput, throughput);
  save({ throughput: mechanics });
  assert.equal(read().academy.throughput, undefined);
});

test("live worker reports distinguish participation from pool size in practice and exams", t => {
  const { academy, save, read, live } = setup(t);
  const resources = { workers: 8, practiceWorkers: 8, evaluationWorkers: 6,
    workerMiB: 688, largestWorkerMiB: 90, trainerMiB: 1711, restarts: 2 };
  save({ resources: { ...resources, pids: [14, 23, 36] }, pauseReason: "memory" });
  assert.deepEqual(read().academy.resources, resources);
  assert.equal(read().academy.pauseReason, undefined);
  const suite = roadmap(1);
  save({ suite, skill: suite.lessons[1].name, phase: "exam", resources });
  assert.deepEqual(read().academy.resources, resources);
  live.clear();
  assert.equal(read().academy.resources, undefined);
  live.add(51);
  const waiting = { ...resources, practiceWorkers: 0, evaluationWorkers: 0 };
  save({ resources: waiting, phase: "starting" });
  assert.deepEqual(read().academy.resources, waiting);
  for (const change of [{ workers: 0 }, { workers: 17 }, { practiceWorkers: 9 }, { evaluationWorkers: 9 },
    { workerMiB: -1 }, { largestWorkerMiB: 700 }, { trainerMiB: "private" }, { restarts: 1.25 }]) {
    save({ resources: { ...resources, ...change } });
    assert.equal(read().academy.resources, undefined);
  }
  save({ resources, updatedAt: new Date(Date.now() - 180000).toISOString() });
  assert.equal(read().academy.resources, undefined);
  save({ resources });
  fs.writeFileSync(path.join(academy, "paused"), "");
  assert.equal(read().academy.resources, undefined);
  save({ resources, phase: "paused", pauseReason: "memory" });
  assert.equal(read().academy.pauseReason, "memory");
  assert.equal(read().academy.resources, undefined);
  save({ phase: "paused", pauseReason: "private reason" });
  assert.equal(read().academy.pauseReason, undefined);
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

function replayFixture(size = 1, length = 2) {
  const suite = roadmap(watchSkills.indexOf("car_control") + 1);
  const curriculum = { ...course(7), radius: 2, practiceRadius: 2 };
  const report = { suite, skill: "car control", curriculum, generation: 12, developmentGeneration: 8 };
  const frames = Array.from({ length }, (_, i) => [
    [2.25 * i, -500.125, 93.15],
    ...Array.from({ length: 2 * size }, (_, id) => [
      125.125 * id, id % 2 ? 4300 : -2900, 17.01, 1.57, -.02, .3, 1320.5, 55, Number(!id && i === length - 1), 0,
    ]),
    i ? [1, -1, 0, 0, 0, 0, 1, 0] : Array(8).fill(0),
  ]);
  const pass = { skill: suite.active, level: 7, generation: 11, group: "standard", size,
    passed: true, success: true, error: 1.9, radius: 2, failed: [], frames };
  const miss = { ...pass, passed: false, generation: 7, group: "pressure",
    error: 3.05, radius: 2.8, failed: ["precision"] };
  return { report, pass, miss };
}

test("the latest exam keeps its original course and limits until another exam starts", t => {
  const { save, read, score } = setup(t);
  const { report } = replayFixture();
  const mark = { ...score, qualified: true, p95: 1.7, miss: 1.2 };
  const retest = { ...mark, level: 1, name: "Controlled stops" };
  const final = { ...mark, qualified: false, p95: 1.98 };
  const lastExam = { skill: "driving", level: 7, generation: 10, overall: .98, direction: .98,
    accuracy: 1.6, tail: 1.95, radius: 2, exams: [mark, mark, mark], retention: [retest], graduation: [final] };
  const next = { ...report, curriculum: course(1), exams: [] };
  const privateFields = { seed: "private", path: "private" };
  save({ ...next, lastExam: { ...lastExam, ...privateFields, exams: lastExam.exams.map(row => ({ ...row, ...privateFields })),
    retention: [{ ...retest, ...privateFields }], graduation: [{ ...final, ...privateFields }] } });
  const { academy } = read();
  assert.deepEqual(academy.lastExam, lastExam);
  assert.deepEqual(academy.exams, []);
  assert.deepEqual(academy.curriculum.retention, []);
  assert.ok(!JSON.stringify(academy).includes("private"));
  const mechanic = { ...mark, groups: { standard: [2, 2], varied: [2, 2], pressure: [1, 2] } };
  for (const change of [{ phase: "exam" }, { exams: [mechanic] }, { phase: "paused", exams: [mechanic] }]) {
    save({ ...next, lastExam, ...change });
    assert.equal(read().academy.lastExam, undefined);
    assert.deepEqual(read().academy.exams, change.exams ?? []);
  }
  const earlier = { ...lastExam, skill: report.suite.active, level: 1, exams: [mechanic],
    retention: [], graduation: [], tail: 29.25, accuracy: 24, radius: 30 };
  for (const level of [1, 2]) {
    save({ ...next, curriculum: course(level), lastExam: earlier, phase: "paused" });
    assert.deepEqual(read().academy.lastExam, earlier);
  }
});

test("invalid historical exam metadata or scores never become current evidence", t => {
  const { save, read, score } = setup(t);
  const suite = roadmap(0);
  const mark = { ...score, qualified: false };
  const old = { skill: "driving", level: 2, generation: 3, overall: .95, direction: .9,
    accuracy: 85, tail: 100, radius: 115, exams: [mark], retention: [], graduation: [] };
  const row = { suite, curriculum: course(2), exams: [] };
  save({ ...row, lastExam: old });
  assert.deepEqual(read().academy.lastExam, old);
  const invalid = { ...mark, total: 10 };
  for (const change of [{ generation: 4 }, { generation: -1 }, { skill: "unknown" }, { skill: "ground" },
    { level: 0 }, { level: 3 }, { overall: 1.1 }, { direction: 0 }, { radius: null }, { accuracy: 0 },
    { tail: 115 }, { exams: [] }, { exams: Array(4).fill(mark) }, { exams: [invalid] }, { exams: [score] },
    { retention: [{ ...mark, level: 2 }] }, { retention: [{ ...invalid, level: 1 }] },
    { graduation: [null] }, { graduation: Array(4).fill(mark) }]) {
    save({ ...row, lastExam: { ...old, ...change } });
    const { academy } = read();
    assert.equal(academy.lastExam, undefined, JSON.stringify(change));
    assert.deepEqual(academy.exams, []);
    assert.deepEqual(academy.current, score);
  }
});

test("Academy keeps two bounded mechanics replays with their actual actor generations and tolerances", t => {
  const { academy, save, read, trace } = setup(t);
  const { report, pass, miss } = replayFixture(3, 136);
  pass.frames[1][2][9] = 1;
  pass.frames[2][2][1] = -4100; // Respawn.
  save({ ...report, replays: [{ ...pass, seed: "private" }, { ...miss, path: "private" }] });
  assert.ok(fs.statSync(path.join(academy, "status.json")).size < 2_000_000);
  assert.deepEqual(read().academy.replays, [pass, miss]);
  assert.equal(read().academy.trace, null);
  const stopped = { ...miss, success: false, failed: ["completion"] };
  save({ ...report, phase: "paused", replays: [stopped] });
  assert.deepEqual(read().academy.replays, [stopped]);
  save({ ...report, replays: [{ ...pass, generation: 3 }, pass] });
  assert.deepEqual(read().academy.replays, [pass]);
  save({ ...report, curriculum: undefined, replays: [pass] });
  assert.equal(read().academy.replays, undefined);
  save({ curriculum: report.curriculum, replays: [{ ...pass, skill: "driving" }] });
  assert.equal(read().academy.replays, undefined);
  assert.deepEqual(read().academy.trace, trace);
});

test("pinch telemetry stays aligned to measured frames and can end on a partial decision", t => {
  const { save, read } = setup(t);
  const { report, pass } = replayFixture(1, 3);
  const samples = { speeds: [100, 123.4, 4000], seconds: 14/120 };
  save({ ...report, replays: [{ ...pass, pinch: samples }] });
  assert.deepEqual(read().academy.replays, [pass]);
  for (const skill of ["ground_pinch", "ceiling_pinch", "wall_pinch", "kuxir"]) {
    const suite = roadmap(1 + watchSkills.indexOf(skill));
    const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
    const run = { ...pass, skill };
    const pinch = skill === "kuxir" ? { ...samples, horizontal: true, scored: false } : samples;
    if (skill === "kuxir") {
      save({ ...base, replays: [{ ...run, pinch: samples }] });
      assert.deepEqual(read().academy.replays, [run]);
      save({ ...base, replays: [{ ...run, pinch: { ...pinch, scored: true } }] });
      assert.deepEqual(read().academy.replays, [{ ...run, pinch }]);
      const goal = structuredClone(run);
      goal.frames.at(-1)[0][1] = 5235;
      goal.pinch = { ...pinch, scored: true };
      save({ ...base, replays: [goal] });
      assert.deepEqual(read().academy.replays, [goal]);
    }
    save({ ...base, replays: [{ ...run, pinch: { ...pinch, seed: 42 } }] });
    assert.deepEqual(read().academy.replays, [{ ...run, pinch }]);
    for (const speeds of [null, [100, 123.4], [0, -10, 20], [0, 9000, 20], ["100", 123.4, 4000]]) {
      save({ ...base, replays: [{ ...run, pinch: { ...pinch, speeds } }] });
      assert.deepEqual(read().academy.replays, [run]);
    }
    save({ ...base, replays: [{ ...run, pinch: { ...pinch, seconds: .3 } }] });
    const { seconds, ...withoutClock } = pinch;
    assert.deepEqual(read().academy.replays, [{ ...run, pinch: withoutClock }]);
  }
});

test("air bump clips validate carrier contacts, keeper identity and live elapsed time", t => {
  const { save, read } = setup(t);
  const { report, pass } = replayFixture(2, 8);
  const suite = roadmap(1 + watchSkills.indexOf("air_bump"));
  const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
  const run = { ...pass, skill: suite.active };
  run.frames.forEach((row, i) => { row[1][8] = Number(i === 1 || i === 4); });
  const events = { keeperSlot: 3, touches: [1, 4], release: 5, bump: 6, seconds: 52/120, scored: true };
  save({ ...base, replays: [{ ...run, airBump: { ...events, seed: 123, failure: "Ignore" } }] });
  assert.deepEqual(read().academy.replays, [{ ...run, airBump: events }]);
  for (const invalid of [{ keeperSlot: 2 }, { keeperSlot: 5 }, { touches: [1, 2] },
    { touches: [4, 1] }, { touches: [1, 1] }, { touches: [1] }, { bump: 4 }, { bump: 8 },
    { bump: undefined }, { scored: false }]) {
    save({ ...base, replays: [{ ...run, airBump: { ...events, ...invalid } }] });
    assert.deepEqual(read().academy.replays, [run]);
  }
  const miss = { ...run, success: false, passed: false, failed: ["completion"] };
  const partial = { keeperSlot: 1, touches: [1], scored: false };
  for (const failure of ["The ball got away", "<html>", "a".repeat(181)]) {
    save({ ...base, replays: [{ ...miss, airBump: { ...partial, seconds: .03, failure } }] });
    const airBump = failure === "The ball got away" ? { ...partial, failure } : partial;
    assert.deepEqual(read().academy.replays, [{ ...miss, airBump }]);
  }
});

test("only failed pass attempts expose their short simulator reason", t => {
  const { save, read } = setup(t);
  const { report, pass, miss } = replayFixture(2);
  const suite = roadmap(1 + watchSkills.indexOf("pass_play"));
  const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
  const good = { ...pass, skill: suite.active };
  const bad = { ...miss, skill: suite.active, success: false, failed: ["completion"] };
  const passFailure = "Another car took the ball before the receiver had control.";
  save({ ...base, replays: [{ ...good, passFailure }, { ...bad, passFailure }] });
  assert.deepEqual(read().academy.replays, [good, { ...bad, passFailure }]);
  for (const reason of ["<html>", "a".repeat(181), "car\ncontrols"]) {
    save({ ...base, replays: [{ ...bad, passFailure: reason }] });
    assert.deepEqual(read().academy.replays, [bad]);
  }
});

test("coordinated clips identify the assigned teammate, never a rival or another arena", t => {
  const { save, read } = setup(t);
  const suite = roadmap(1 + watchSkills.indexOf("joint_pass"));
  for (const size of [2, 3]) {
    const { report, miss } = replayFixture(size);
    const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
    const failure = { ...miss, skill: suite.active, success: false, failed: ["completion"],
      passFailure: "An opponent broke up the play after reception." };
    for (const receiverSlot of [0, 1, 2, 3, 4, 5, 6, "2"]) {
      const run = { ...failure, receiverSlot };
      save({ ...base, replays: [run] });
      assert.deepEqual(read().academy.replays, [receiverSlot === 2 || (size === 3 && receiverSlot === 4) ? run : failure]);
    }
  }
});

test("a stale or inconsistent practice replay cannot suppress its valid sibling", t => {
  const { save, read } = setup(t);
  const { report, pass, miss } = replayFixture(2);
  for (const change of [{ level: 6 }, { skill: "speed" }, { generation: 12 }, { generation: 13 },
    { generation: -1 }, { generation: .5 }, { group: "private" }, { size: 1 }, { size: 4 },
    { success: false }, { success: 1 }, { passed: true }, { error: -1 }, { error: 2.8 }, { radius: 0 },
    { failed: [] }, { failed: ["completion"] }, { failed: ["precision", "precision"] },
    { failed: ["precision", "private"] }, { failed: "precision" }, { frames: null }]) {
    save({ ...report, replays: [{ ...miss, ...change }, pass] });
    assert.deepEqual(read().academy.replays, [pass], JSON.stringify(change));
  }
  const wasteful = { ...miss, group: "varied", error: 1, failed: ["speed", "efficiency", "stability"] };
  save({ ...report, replays: [null, wasteful] });
  assert.deepEqual(read().academy.replays, [wasteful]);
});

test("only an uncontested ground shot carries a bounded ball-only flight after the last input", t => {
  const { save, read } = setup(t);
  const { report, pass } = replayFixture(2);
  const suite = roadmap(1 + watchSkills.indexOf("ground"));
  const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
  const run = { ...pass, skill: suite.active };
  const shot = { points: [[0, 3800, 98.9], [210, 5230, 152]], scored: true, seconds: 14/120 };
  save({ ...base, replays: [{ ...run, shot: { ...shot, seed: "private", reason: "The shot was wide" } }] });
  assert.deepEqual(read().academy.replays, [{ ...run, shot }]);
  const miss = { ...run, success: false, passed: false, failed: ["completion"],
    shot: { scored: false, points: Array(90).fill([210, 2900, 90]), seconds: 6, reason: "The shot was wide or hit a post" } };
  save({ ...base, replays: [miss] });
  assert.deepEqual(read().academy.replays, [miss]);
  const jumped = { ...miss, shot: { ...shot, reason: "Norm jumped before finishing the ground shot" } };
  save({ ...base, replays: [jumped] });
  assert.deepEqual(read().academy.replays, [jumped]);
  for (const seconds of ["6", 0, 5, 7]) {
    save({ ...base, replays: [{ ...miss, shot: { ...miss.shot, seconds, reason: "private" } }] });
    assert.deepEqual(read().academy.replays[0].shot, { scored: false, points: miss.shot.points });
  }
  for (const bad of [null, {}, { ...shot, scored: false }, { ...shot, scored: "yes" },
    ...[[], [[0, 1]], [[0, 1, 2, "private"]], [[0, null, 2]], [[0, 6900, 90]], Array(91).fill([1, 2, 3])]
      .map(points => ({ ...shot, points }))]) {
    save({ ...base, replays: [{ ...run, shot: bad }] });
    assert.deepEqual(read().academy.replays, [run]);
  }
  for (const [car, flag] of [[1, 0], [2, 1], [3, 1]]) {
    const clip = structuredClone(run);
    clip.frames.at(-1)[car][8] = flag;
    save({ ...base, replays: [{ ...clip, shot }] });
    assert.deepEqual(read().academy.replays, [clip]);
  }
  save({ ...report, replays: [{ ...pass, shot }] });
  assert.deepEqual(read().academy.replays, [pass]);
});

test("a replay can verify lane travel and clearances without inventing a goal", t => {
  const { save, read } = setup(t);
  const { report, pass } = replayFixture();
  for (const [skill, kind] of [["direction", "lane"], ["aerial", "lane"], ["defense", "clear"],
    ["trajectory", "clear"], ["redirect", "goal"], ["double_touch", "goal"], ["chain_reset", "lane"],
    ["flick_45", "lane"], ["musty_ceiling", "lane"], ["ground_pinch", "lane"], ["air_dribble", "lane"]]) {
    const suite = roadmap(1 + watchSkills.indexOf(skill));
    const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
    const run = { ...pass, skill };
    const shot = { points: [[500, 850, 94]], kind, met: true, scored: kind === "goal", seconds: 1/15 };
    save({ ...base, replays: [{ ...run, shot: { ...shot, reason: "private", seed: "private" } }] });
    assert.deepEqual(read().academy.replays, [{ ...run, shot }]);
    const wrongKind = kind === "lane" ? "clear" : "lane";
    for (const bad of [{ kind: wrongKind }, { kind: null }, { met: false }, { met: "yes" },
      { scored: null }, { points: [[NaN, 0, 0]] }, ...(kind === "goal" ? [{ scored: false }] : [{ met: undefined }])]) {
      save({ ...base, replays: [{ ...run, shot: { ...shot, ...bad } }] });
      assert.deepEqual(read().academy.replays, [run]);
    }
    if (kind !== "goal") {
      const reason = kind === "clear" ? "The ball came back toward the defense" : "The ball left the open lane";
      const miss = { ...run, success: false, passed: false, failed: ["completion"],
        shot: { ...shot, met: false, reason } };
      save({ ...base, replays: [miss] });
      assert.deepEqual(read().academy.replays, [miss]);
    }
  }
});

test("a 50/50 requires both contesting cars in the final 0.2 seconds", t => {
  const { save, read } = setup(t);
  const { report, pass } = replayFixture(2, 6);
  const suite = roadmap(1 + watchSkills.indexOf("challenge"));
  const base = { ...report, suite, skill: suite.lessons[suite.completed.length].name };
  const shot = { kind: "clear", points: [[0, 100, 94]], met: true, scored: false };
  for (const [norm, rival, third, valid] of [[5,5,null,true], [2,5,null,true], [5,2,null,true],
    [5,1,null,false], [5,5,4,false], [4,4,null,false]]) {
    const run = { ...structuredClone(pass), skill: suite.active };
    run.frames.at(-1)[1][8] = 0;
    run.frames[norm][1][8] = run.frames[rival][2][8] = 1;
    if (third !== null) run.frames[third][3][8] = 1;
    save({ ...base, replays: [{ ...run, shot }] });
    assert.deepEqual(read().academy.replays, [valid ? { ...run, shot } : run]);
  }
});

test("mechanics replays expose only finite poses, flags and controls in fixed-size rows", t => {
  const { save, read } = setup(t);
  const { report, pass, miss } = replayFixture();
  const [frame] = pass.frames;
  const [ball, car, other, inputs] = frame;
  for (const bad of [null, frame.slice(1), [...frame, "private"], frame.with(0, [...ball, "private"]),
    frame.with(0, ball.with(0, 9999)), frame.with(0, ball.with(1, null)), frame.with(0, ball.with(2, -900)),
    frame.with(1, [...car, "private"]), frame.with(1, car.with(3, 45)), frame.with(1, car.with(6, -1)),
    frame.with(2, other.with(7, 101)), frame.with(2, other.with(8, 2)), frame.with(2, other.with(9, true)),
    frame.with(3, inputs.with(0, -2)), frame.with(3, inputs.with(5, .5)), frame.with(3, [...inputs, "private"])]) {
    save({ ...report, replays: [miss, { ...pass, frames: [frame, bad] }] });
    assert.deepEqual(read().academy.replays, [miss]);
  }
  for (const frames of [[], [frame], Array(137).fill(frame)]) {
    save({ ...report, replays: [{ ...pass, frames }] });
    assert.equal(read().academy.replays, undefined);
  }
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

test("the dashboard projects the full skill queue and switches to the current mechanic's measurements", t => {
  const { save, read, score, trace } = setup(t);
  const suite = roadmap(2), skill = suite.lessons[2].name;
  const result = { ...score, groups: { standard: [2,2], varied: [2,2], pressure: [1,2] }, qualified: false,
    timeBudget: 5, worst: 1.8, miss: 1, p95: 1.6 };
  const curriculum = { ...course(3), allowance: null, practiceAllowance: null, graduation: [result] };
  save({ suite: { ...suite, seed: "private", lessons: suite.lessons.map(item => ({ ...item, weights: "secret" })) },
    skill, curriculum, current: result, baseline: result, best: result, exams: [result], teacher: result, trace });
  const { academy } = read();
  assert.deepEqual(academy.suite, suite);
  assert.equal(academy.suite.lessons.length, 84);
  assert.equal(academy.skill, skill);
  assert.deepEqual(academy.curriculum, curriculum);
  assert.deepEqual(academy.exams, [result]);
  assert.deepEqual(academy.current, result);
  assert.equal(academy.teacher, null);
  assert.equal(academy.trace, null);
  for (const change of [{ finished: true }, { completed: ["driving"] }, { completed: suite.completed.toReversed() },
    { lessons: suite.lessons.slice(1) }, { lessons: suite.lessons.with(5, suite.lessons[1]) },
    { lessons: suite.lessons.with(5, { ...suite.lessons[5], metric: "C:\\private" }) }]) {
    save({ suite: { ...suite, ...change }, skill, curriculum });
    assert.equal(read().academy.suite, undefined);
  }
  save({ suite: roadmap(0), curriculum: course(1) });
  assert.deepEqual(read().academy.suite, roadmap(0));
  assert.deepEqual(read().academy.trace, trace);
});

test("a legacy pass or an intermediate pass can continue to the next level or skill", async t => {
  const { folder, read, save } = setup(t);
  let launches = 0;
  const command = trainingCommands(folder, read, () => {
    launches++;
    save({ phase: "starting" });
  });
  for (const curriculum of [undefined, course(1), course(3), { ...course(4), levels: 4 }, course(drivingLevels)]) {
    save({ phase: "mastered", curriculum });
    if (curriculum) assert.equal(read().academy.curriculum.levels, drivingLevels);
    assert.equal(await command("start"), "running");
  }
  save({ phase: "mastered", curriculum: course(drivingLevels), suite: roadmap(0) });
  assert.equal(await command("start"), "running");
  assert.equal(launches, 6);
});

test("resume waits for a safe stop, keeps old workers paused and never restarts a finished suite", async t => {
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
  const suite = roadmap(watchSkills.length, true);
  save({ phase: "mastered", curriculum: course(drivingLevels), suite, skill: suite.lessons.at(-1).name });
  assert.deepEqual(read().academy.suite, suite);
  assert.equal(await command("start"), "stopped");
  assert.equal(launches, 1);
});

test("match dashboard accepts a live simulation cap only within the configured pool", () => {
  const read = simulationWorkerLimit => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), workers: 12, simulationWorkerLimit }).metrics;
  assert.equal(read(9).workers, 12);
  assert.equal(read(9).simulationWorkerLimit, 9);
  const reserve = memoryWorkerLimit => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), workers: 12, memoryWorkerLimit }).metrics;
  assert.equal(reserve(11).memoryWorkerLimit, 11);
  assert.equal(reserve(13).memoryWorkerLimit, undefined);
  for (const invalid of [0, 13, -1, 2.5, "9", undefined])
    assert.equal(read(invalid).simulationWorkerLimit, undefined);
});

test("match control rates and partial braking require a complete, consistent sample", () => {
  const sample = { controlHz: 120, motorHz: 15, controlTicks: 1200, brakeRequests: 120, brakeTicks: 30 };
  const read = controls => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    training: { games: 1, wins: 1, draws: 0, losses: 0, ...controls } }).metrics.training;
  for (const [key, value] of Object.entries(sample)) assert.equal(read(sample)[key], value);
  assert.equal(read({ ...sample, brakeRequests: 0, brakeTicks: 0 }).brakeRequests, 0);
  for (const invalid of [{ controlHz: 121 }, { motorHz: 0 }, { motorHz: 61, controlHz: 60 },
    { controlTicks: 0 }, { brakeRequests: 1201 }, { brakeTicks: 121 }, { brakeTicks: -1 },
    { brakeRequests: 30.5 }, { brakeTicks: undefined }]) {
    const metrics = read({ ...sample, ...invalid });
    assert.equal(metrics.games, 1);
    assert.equal(metrics.controlHz, undefined);
    assert.equal(metrics.brakeTicks, undefined);
  }
});

test("match observation coverage reports only measured, bounded decisions", () => {
  const sample = { inputs: 805, decisions: 50, allPads: 50, playerHistory: 23, projected: 42, longestHistorySeconds: 14.5 };
  const read = observations => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    training: { games: 1, wins: 1, draws: 0, losses: 0, decisions: 60, observations } }).metrics.training;
  assert.deepEqual(read({ ...sample, privateData: "never included" }).observations, sample);
  assert.equal(read({ ...sample, playerHistory: 0, longestHistorySeconds: 0 }).observations.playerHistory, 0);
  for (const invalid of [{ decisions: 61 }, { decisions: 0 }, { allPads: 51 }, { projected: -1 },
    { playerHistory: 1.5 }, { longestHistorySeconds: 15.1 }, { inputs: 0 }, { longestHistorySeconds: undefined }]) {
    const metrics = read({ ...sample, ...invalid });
    assert.equal(metrics.decisions, 60);
    assert.equal(metrics.observations, undefined);
  }
  assert.equal(read(null).observations, undefined);
});

test("match telemetry keeps Nexto practice separate and drops private or inconsistent details", () => {
  const window = { games: 3, wins: 2, draws: 1, losses: 0, goalsFor: 3, goalsAgainst: 1 };
  const ladder = { mode: 1, tier: 2, tiers: 7, delayMs: 333, games: 20, fullGames: 4, windowSize: 24, window };
  const optimizer = { executionSamples: 12, examples: 18, clippedFraction: .11, executionRms: .14 };
  const training = { ...window, decisions: 100, plannedDecisions: 80, plansConsidered: 450, executionDecisions: 60,
    shots: 4, kickoffShots: 0, finishingStarts: 2, finishingShots: 1, retained: 8, giveaways: 1, completedPasses: 0, contestedTouches: 5 };
  const read = overrides => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    mode: 1, generation: 33, executionBaseline: 21, training, optimizer, ladder, ...overrides }).metrics;
  const snapshot = read({ ladder: { ...ladder, modes: { private: "private" }, window: { ...window, private: true } },
    optimizer: { ...optimizer, private: "private" },
    benchmarks: [{ ...training, mode: 1, generation: 28, opponent: "Nexto" },
      { ...window, mode: 1, generation: 20, opponent: "Nexto", shots: 6 }] });
  assert.deepEqual(snapshot.ladder, ladder);
  assert.deepEqual(snapshot.optimizer, optimizer);
  assert.deepEqual(snapshot.training, { ...training, skills: {} });
  assert.equal(snapshot.executionBaseline, 21);
  assert.equal(snapshot.benchmarks[0].kickoffShots, 0);
  assert.equal(snapshot.benchmarks[0].finishingStarts, undefined);
  assert.equal(read({ training: { ...training, finishingShots: 6 } }).training.finishingShots, undefined);
  assert.equal(snapshot.benchmarks[1].kickoffShots, undefined);
  assert.equal(read({ executionBaseline: 34 }).executionBaseline, undefined);
  for (const invalid of [{ fullGames: 21 }, { tier: 0 }, { delayMs: 0 }, { window: { ...window, draws: 5 } },
    { window: { ...window, games: 25, wins: 24 } }, { games: 6 }, { window: null }])
    assert.equal(read({ ladder: { ...ladder, ...invalid } }).ladder, undefined);
  for (const invalid of [{ executionSamples: 19 }, { clippedFraction: 1.01 }, { executionRms: -1 }, { examples: NaN }])
    assert.equal(read({ optimizer: { ...optimizer, ...invalid } }).optimizer, undefined);
  for (const invalid of [{ plansConsidered: 10 }, { plannedDecisions: 101 }, { executionDecisions: 101 }])
    assert.equal(read({ training: { ...training, ...invalid } }).training.plannedDecisions, undefined);
  const zero = { ...window, decisions: 10, plansConsidered: 0, plannedDecisions: 0, executionDecisions: 0 };
  assert.equal(read({ training: zero }).training.plannedDecisions, 0);
});

test("Nexto learning reports separate new examples and training use without exposing gameplay", () => {
  const kinds = { pressure: 4, control: 1, shot: 2, pass: 3, boost: 1, save: 0 };
  const lessons = { startedAt: 67, games: 5, accepted: 11, used: 25, buffered: 11,
    capacity: 4096, batch: 6, kinds };
  const rehearsal = { attempts: 8, touches: 4, pressureWins: 1, shots: 2, retained: 2, saves: 0 };
  const motion = row => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 92, motionBaseline: 88, rehearsal: row }).metrics;
  assert.deepEqual(motion({ ...rehearsal, raw: "private" }).rehearsal, rehearsal);
  assert.equal(motion({ ...rehearsal, shots: 5 }).rehearsal, undefined);
  assert.equal(motion({ ...rehearsal, touches: 9 }).rehearsal, undefined);
  const read = demonstrations => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 92, demonstrations }).metrics.demonstrations;
  assert.deepEqual(read({ ...lessons, kinds: { ...kinds, path: "secret" }, data: "private" }), lessons);
  const empty = { ...lessons, games: 0, accepted: 0, used: 0, buffered: 0, batch: 0,
    kinds: Object.fromEntries(Object.keys(kinds).map(k => [k, 0])) };
  assert.deepEqual(read(empty), empty);
  assert.equal(read(undefined), undefined);
  for (const change of [{ startedAt: 93 }, { accepted: 10 }, { used: 5 }, { games: 0 },
    { games: -1 }, { capacity: 4097 }, { buffered: 12 }, { batch: 1.5 }, { kinds: null },
    { kinds: { ...kinds, save: undefined } }, { kinds: { ...kinds, shot: 3, save: -1 } }])
    assert.equal(read({ ...lessons, ...change }), undefined);
  assert.equal(read({ ...empty, used: 1 }), undefined);
});

test("independent control trials require a protected generation and complete matched results", () => {
  const totals = { games: 10, decisions: 2800, changed: 678, jumps: 115, boosts: 480, handbrakes: 26,
    goalsFor: 6, goalsAgainst: 9, shots: 12, saves: 3, touches: 37, ownGoalTouches: 2 };
  const reference = { games: 6, wins: 1, draws: 3, losses: 2, goalsFor: 1, goalsAgainst: 2,
    shots: 2, saves: 1, touches: 16, ownGoalTouches: 1 };
  const candidate = { ...reference, wins: 2, losses: 1, goalsFor: 3, goalsAgainst: 1, ownGoalTouches: 0 };
  const benchmark = { generation: 164, seconds: 12, reference, candidate };
  const freedom = { version: 1, foundationGeneration: 130, updates: 5, totals, benchmark };
  const read = changes => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 166, freedom: { ...freedom, ...changes } }).metrics.freedom;
  const zero = { ...freedom, updates: 0, totals: Object.fromEntries(Object.keys(totals).map(k => [k, 0])),
    benchmark: null };
  assert.deepEqual(read(zero), zero);
  assert.deepEqual(read({ raw: "secret", optimizer: { path: "secret" }, totals: { ...totals, rows: ["secret"] },
    benchmark: { ...benchmark, reference: { ...reference, extra: "secret" }, candidate: { ...candidate, raw: "secret" } } }),
    freedom);
  for (const change of [{ version: 0 }, { foundationGeneration: 167 }, { updates: -1 }, { updates: .5 }, { updates: 37 },
    { totals: null }, { benchmark: undefined }, { benchmark: "private" }])
    assert.equal(read(change), undefined);
  for (const change of [{ games: 0 }, { decisions: 677 }, { changed: 2801 }, { jumps: 2801 },
    { boosts: 2801 }, { handbrakes: 2801 }, { goalsAgainst: 1 }, { touches: 0 }, { saves: undefined }])
    assert.equal(read({ totals: { ...totals, ...change } }), undefined);
  for (const change of [{ generation: 129 }, { generation: 167 }, { seconds: 0 }, { reference: null },
    { candidate: { ...candidate, games: 7, draws: 4 } }, { candidate: { ...candidate, wins: 3 } },
    { reference: { ...reference, goalsAgainst: 1 } }, { reference: { ...reference, ownGoalTouches: 3 } },
    { candidate: { ...candidate, shots: -1 } }, { candidate: { ...candidate, touches: 1 } }])
    assert.equal(read({ benchmark: { ...benchmark, ...change } }), undefined);
});

test("full-game practice keeps current scores separate from completed matches and rejects private details", () => {
  const game = { mode: 3, side: 0, rival: "Nexto", goalsFor: 2, goalsAgainst: 1 };
  const live = { ...game, remaining: 98.5, overtime: false };
  const last = { ...game, touches: 33, decisions: 13950, kickoffs: 4, overtimeTicks: 15, capped: false };
  const nexto = { games: 1, wins: 1, draws: 0, losses: 0, goalsFor: 2, goalsAgainst: 1 };
  const driver = { ...nexto, decisions: 18000, fullDecisions: 15300, last, liveGames: [live], nexto,
    opponents: { Nexto: 1, self: 0, protected: 0, standard: 0 } };
  const review = { pending: 1, found: 3, tried: 5, improved: 2, lastKind: "kickoff" };
  const matchPlay = { version: 1, started: 195, target: 85, review, assisted: driver, autonomous: driver };
  const totals = { ...nexto, decisions: 18000, changed: 17000, jumps: 2, boosts: 300, handbrakes: 0,
    shots: 3, saves: 1, touches: 20, ownGoalTouches: 0 };
  const autonomous = { version: 1, started: 193, updates: 3, ready: true, selected: false, coachingUpdates: 256,
    initialExamples: 6144, initialTarget: 6144, totals };
  const read = (patch, changes) => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 196, freedom: { version: 1, foundationGeneration: 140,
      updates: 56, benchmark: null, totals, autonomous, matchPlay: { ...matchPlay, ...patch }, ...changes } }).metrics.freedom;
  const projected = read({ secret: true, assisted: { ...driver, queue: ["private"],
    nexto: { ...nexto, raw: "private" }, liveGames: [{ ...live, replay: "private" }] },
    review: { ...review, key: "private" } });
  assert.deepEqual(projected.matchPlay, matchPlay);
  const press = { presses: 2, matched: 1, releases: 2, released: 1, extra: 1 };
  const buttons = { generation: 195, jump: press, boost: press, slide: press };
  const promotion = { version: 1, generation: 194, rounds: 1, promotions: 0,
    trial: { generation: 196, autonomous: true, nexto: true, completed: 6, total: 24,
      current: { mode: 2, rival: "Nexto", driver: "challenger", remaining: 200 } } };
  const details = (patch = {}) => read({}, { autonomous: { ...autonomous, promotion, buttons, ...patch } }).autonomous;
  assert.deepEqual(details().buttons, buttons);
  assert.deepEqual(details().promotion.trial, promotion.trial);
  assert.equal(details({ buttons: { ...buttons, jump: { ...press, matched: 3 } } }).buttons, undefined);
  assert.equal(details({ promotion: { ...promotion, generation: 203 } }).promotion, undefined);
  const candidate = { ...promotion.trial, current: { ...promotion.trial.current, rival: "secret" } };
  assert.equal(details({ promotion: { ...promotion, trial: candidate } }).promotion.trial.current, undefined);
  const attacks = { ...review, attacksFound: 2, attacksTried: 2, attacksImproved: 1, lastKind: "attack" };
  assert.deepEqual(read({ review: attacks }).matchPlay.review, attacks);
  const altered = patch => read({ autonomous: { ...driver, ...patch } }).matchPlay?.autonomous;
  for (const bad of [{ fullDecisions: 19000 }, { wins: 2 }, { opponents: { ...driver.opponents, self: 1 } }])
    assert.equal(altered(bad), undefined);
  for (const bad of [{ side: 2 }, { mode: 0 }, { rival: "private" }, { remaining: 301 }, { overtime: true }])
    assert.deepEqual(altered({ liveGames: [live, { ...live, ...bad }] }).liveGames, [live]);
  assert.equal(altered({ last: { ...last, decisions: 120 } }).last, undefined);
  assert.equal(altered({ liveGames: [live,live,live] }).liveGames, undefined);
  assert.equal(altered({ nexto: { ...nexto, games: 2, draws: 1 } }).nexto, undefined);
  assert.equal(read({ review: { ...review, lastKind: "private" } }).matchPlay.review.lastKind, undefined);
  assert.equal(read({ review: { ...review, improved: 6 } }).matchPlay.review, undefined);
  const coaching = { ...review, paired: 3, corrected: 1, replayStarts: 4, lanStarts: 2, stalled: 6 };
  assert.deepEqual(read({ review: { ...coaching, scene: "private" } }).matchPlay.review, coaching);
  for (const change of [{ paired: 4 }, { corrected: 4 }, { corrected: -1 }])
    assert.equal(read({ review: { ...coaching, ...change } }).matchPlay.review.paired, undefined);
  assert.equal(read({ review: { ...coaching, replayStarts: 2800 } }).matchPlay.review.lanStarts, undefined);
  assert.equal(read({ review: { ...coaching, stalled: -1 } }).matchPlay.review.stalled, undefined);

  const retention = { sequences: 3, capacity: 64, labels: 24, accepted: 4, streak: 1, assessedAt: 195, strength: .75,
    byKind: { save: 2, pass: 1 }, bySource: { autonomous: 1, teacher: 2 }, launches: 5,
    offered: 160, chosen: 107, decisions: 18000, runUps: 100, openPlay: 7, interrupted: 2 };
  const retained = patch => read({}, { autonomous: { ...autonomous, retention: { ...retention, ...patch } } })
    .autonomous.retention;
  assert.deepEqual(retained({ states: ["private"], commands: [1], byKind: { ...retention.byKind, secret: 1 },
    bySource: { ...retention.bySource, path: "private" } }), retention);
  for (const bad of [{ accepted: 2 }, { labels: 32 }, { capacity: 65 }, { assessedAt: 197 }, { strength: 1 },
    { byKind: { shot: 4 } }, { bySource: { autonomous: 2, secret: 1 } }]) assert.equal(retained(bad), undefined);
  assert.equal(retained({ openPlay: 2, academy: 5 }).academy, 5);
  for (const bad of [{ offered: 106 }, { launches: 6 }, { openPlay: 8 }, { academy: 2 },
    { academy: -1, openPlay: 8 }, { interrupted: 54 }, { decisions: 18001 }])
    assert.equal(retained(bad).chosen, undefined);
  const priorities = { version: 1, started: 195, decisions: 8000, goalsFor: 4, goalsAgainst: 2,
    saves: 7, assists: 2, ourPossessions: 31, theirPossessions: 19, denials: 10, shots: 5 };
  assert.deepEqual(read({ priorities: { ...priorities, frames: ["private"] } }).matchPlay.priorities, priorities);
  for (const bad of [{ version: 2 }, { started: 194 }, { started: 197 }, { decisions: 15301 }, { assists: 5 },
    { denials: 32 }, { saves: -1 }, { ourPossessions: .5 }, { theirPossessions: 8001 }, { shots: undefined }])
    assert.deepEqual(read({ priorities: { ...priorities, ...bad } }).matchPlay, matchPlay);
  for (const bad of [{ version: 2 }, { started: 197 }, { target: 101 }]) assert.equal(read(bad).matchPlay, undefined);

  // The first optimizer step can complete before the first game does.
  const zero = { games: 0, wins: 0, draws: 0, losses: 0, goalsFor: 0, goalsAgainst: 0 };
  const partial = { ...zero, decisions: 400, fullDecisions: 400, opponents: { ...driver.opponents, Nexto: 0 }, liveGames: [live] };
  const ongoing = { ...totals, ...zero, decisions: 400, changed: 385 };
  assert.deepEqual(read({ autonomous: partial, assisted: partial },
    { totals: ongoing, autonomous: { ...autonomous, totals: ongoing } }).matchPlay.autonomous, partial);
});

test("control exchanges, deterministic button choices and paired Nexto tests stay distinct", () => {
  const totals = { games: 23, decisions: 9600, changed: 9600, jumps: 17, boosts: 129, handbrakes: 22,
    goalsFor: 4, goalsAgainst: 3, shots: 4, saves: 2, touches: 32, ownGoalTouches: 1 };
  const exchange = { variedGames: 8, replayGames: 2, lanGames: 2, retryGames: 1, standardGames: 4,
    NextoGames: 3, standardExamples: 7, NextoExamples: 4, lessonUses: 24, returnedTactics: 3 };
  const buttons = { decisions: 2160, jumpChanges: 0, boostChanges: 29, handbrakeChanges: 1 };
  const record = { games: 6, wins: 1, draws: 3, losses: 2, goalsFor: 2, goalsAgainst: 2, shots: 3,
    saves: 1, touches: 14, ownGoalTouches: 0 };
  const benchmark = { generation: 192, seconds: 12, candidate: record, reference: record, buttons };
  const short = { ...record, games: 2, wins: 0, draws: 1, losses: 1, goalsFor: 0, goalsAgainst: 1 };
  const nexto = { generation: 191, seconds: 8, modes: [2], reference: short, candidate: short };
  const data = { version: 1, foundationGeneration: 140, updates: 52, totals, benchmark, nexto, exchange };
  const read = patch => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 196, freedom: { ...data, ...patch } }).metrics.freedom;
  assert.deepEqual(read({ exchange: { ...exchange, source: "private" },
    benchmark: { ...benchmark, buttons: { ...buttons, raw: "private" } },
    nexto: { ...nexto, extra: "private", reference: { ...short, raw: "private" } } }), data);
  assert.deepEqual(read({ benchmark: null }).nexto, nexto);
  const autonomous = { started: 180, updates: 7, initialExamples: 6144, initialTarget: 6144, ready: true,
    selected: true, coachingUpdates: 256, totals: { ...record, decisions: 2160, jumps: 61, boosts: 300, handbrakes: 12 },
    rivals: { standard: 1, self: 2, protected: 2, Nexto: 1 }, sources: { varied: 3, retry: 1, lan: 1, replay: 1 },
    selection: { generation: 192, screen: 1, starts: 8, confirmation: 1 } };
  const trial = a => read({ autonomous: { version: 1, ...autonomous, ...a },
    nexto: { ...nexto, direct: { ...short, extra: "private" } },
    benchmark: { ...benchmark, direct: { ...record, extra: "private" } } });
  const active = trial({ private: "hidden", optimizer: { error: "private" } });
  assert.deepEqual(active.autonomous, autonomous);
  assert.deepEqual(active.benchmark.direct, record);
  assert.deepEqual(active.nexto.direct, short);
  const kickoff = { games: 6, wins: 3, neutral: 1, losses: 2, first: 2, unanswered: 3 };
  const kickoffs = { generation: 192, reference: kickoff, candidate: kickoff };
  const openings = patch => read({ autonomous: { version: 1, ...autonomous },
    kickoffs: { ...kickoffs, direct: { ...kickoff, raw: "private" }, ...patch } }).kickoffs;
  assert.deepEqual(openings({ private: true, candidate: { ...kickoff, raw: 5 } }), { ...kickoffs, direct: kickoff });
  assert.deepEqual(read({ kickoffs }).kickoffs, kickoffs);
  assert.deepEqual(openings({ direct: { ...kickoff, first: -1 } }), kickoffs);
  assert.deepEqual(openings({ generation: 180 }), { ...kickoffs, generation: 180 });
  for (const invalid of [{ generation: 197 }, { generation: 139 }, { reference: null },
    { reference: { ...kickoff, games: 5, losses: 1 } }, { candidate: { ...kickoff, wins: 4 } },
    { candidate: { ...kickoff, unanswered: 5 } }, { candidate: { ...kickoff, first: .5 } }])
    assert.equal(openings(invalid), undefined);
  const score = { goalsFor: 2, goalsAgainst: 1, kickoffs: 4, decisions: 13950, capped: false,
    touches: 37, overtimeTicks: 45 };
  const regulation = { games: 1, generation: 194, mode: 3, side: 1, rival: "standard", seconds: 300,
    interval: 16, autonomous: score, assisted: { ...score, overtimeTicks: 0 } };
  const withFull = changes => read({ autonomous: { version: 1, ...autonomous,
    sources: { ...autonomous.sources, varied: 2, regulation: 1 } }, regulation: { ...regulation, ...changes } });
  assert.deepEqual(withFull({ autonomous: { ...score, inputs: "private" } }).regulation, regulation);
  for (const invalid of [{ mode: 4 }, { seconds: 12 }, { games: 2 }, { side: 3 }, { generation: 197 },
    { assisted: { ...score, decisions: 300 } }, { autonomous: { ...score, decisions: 13500 } }]) {
    assert.equal(withFull(invalid).regulation, undefined);
  }
  for (const bad of [{ ready: false }, { started: 197 }, { updates: 0 }, { updates: 20 },
    { totals: { ...autonomous.totals, wins: 5 } }, { selected: 2 }]) {
    assert.equal(trial(bad).autonomous, undefined);
    assert.equal(trial(bad).benchmark.direct, undefined);
  }
  assert.equal(read({ autonomous: { ...autonomous, version: 1 }, benchmark: { ...benchmark, direct: short } })
    .benchmark.direct, undefined);
  const full = { ...nexto, candidate: record, reference: record, modes: [3, 1, 2] };
  assert.deepEqual(read({ nexto: full }).nexto, full);
  for (const bad of [undefined, null, { ...exchange, lanGames: -1 }, { ...exchange, retryGames: 1.5 },
    { ...exchange, variedGames: 24 }, { ...exchange, standardGames: 11 }, { ...exchange, NextoGames: 0 },
    { ...exchange, standardExamples: 0, NextoExamples: 0 }, { ...exchange, returnedTactics: undefined }]) {
    const f = read({ exchange: bad });
    assert.equal(f.exchange, undefined);
    assert.deepEqual(f.benchmark, benchmark);
  }
  for (const bad of [undefined, null, { ...buttons, decisions: 0 }, { ...buttons, handbrakeChanges: 2161 },
    { ...buttons, jumpChanges: undefined }, { ...buttons, boostChanges: -1 }]) {
    const f = read({ benchmark: { ...benchmark, buttons: bad } });
    assert.equal(f.benchmark.buttons, undefined);
    assert.deepEqual(f.benchmark.candidate, record);
    assert.deepEqual(f.nexto, nexto);
  }
  for (const bad of [{ seconds: 12 }, { modes: [] }, { modes: [0] }, { modes: [2, 2] }, { modes: [1, 2] },
    { generation: 197 }, { reference: record }, { candidate: { ...short, draws: 2 } },
    { reference: { ...short, games: 3, draws: 2 }, candidate: { ...short, games: 3, draws: 2 } }]) {
    const f = read({ nexto: { ...nexto, ...bad } });
    assert.equal(f.nexto, undefined);
    assert.deepEqual(f.benchmark.buttons, buttons);
  }
});

test("own goals, simulated interventions and large pad counts have independent bounds", () => {
  const training = { games: 2, wins: 0, losses: 1, draws: 1, goalsFor: 0, goalsAgainst: 2,
    touches: 3, ownGoalTouches: 1, actions: 153, ownGoalInterventions: 5, boostPickups: 4, largeBoostPickups: 2 };
  const read = changes => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    generation: 12, training: { ...training, ...changes } }).metrics.training;
  const row = read();
  assert.equal(row.ownGoalTouches, 1);
  assert.equal(row.ownGoalInterventions, 5);
  assert.equal(row.largeBoostPickups, 2);
  assert.equal(row.saves, undefined);
  assert.equal(read({ ownGoalTouches: 3 }).ownGoalTouches, undefined);
  assert.equal(read({ actions: 4 }).ownGoalInterventions, undefined);
  assert.equal(read({ largeBoostPickups: 5 }).largeBoostPickups, undefined);
  for (const k of ["ownGoalTouches", "ownGoalInterventions", "largeBoostPickups"]) {
    assert.equal(read({ [k]: 0 })[k], 0);
    assert.equal(read({ [k]: undefined })[k], undefined);
    assert.equal(read({ [k]: 1.5 })[k], undefined);
  }
});

test("Stage 7 Nexto screens use distinct four-game rounds and separate demonstration history", () => {
  const row = { opponent: "Nexto", games: 4, wins: 0, draws: 1, losses: 3, goalsFor: 0,
    goalsAgainst: 7, shots: 1, kickoffShots: 12, mode: 2, generation: 416 };
  const rounds = Array.from({ length: 13 }, (_, i) => ({ ...row, generation: 32*(i+1), mode: i%3+1 }));
  const read = (benchmarks, overrides) => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 449, stage: 7, stageUpdates: 449, benchmarks,
    ...overrides }).metrics.nextoTrend;
  const all = read([...rounds].reverse());
  assert.equal(all.previous, undefined);
  assert.deepEqual(all.current, { first: 64, last: 416,
    modes: [1, 2, 3].map(mode => ({ mode, games: 16, wins: 0, draws: 4, losses: 12,
      goalsFor: 0, goalsAgainst: 28, shots: 4 })) });
  const demonstrations = { startedAt: 352, games: 1, accepted: 0, used: 0, buffered: 0, capacity: 4096,
    batch: 0, kinds: { pressure: 0, control: 0, shot: 0, pass: 0, boost: 0, save: 0 } };
  const split = read(rounds, { stageUpdates: 129, demonstrations });
  assert.deepEqual(split.current.modes.map(r => r.mode), [1, 3]);
  assert.equal(split.previous.first, 352);
  assert.equal(split.previous.last, 352);
  const updated = read(rounds, { stageUpdates: 129, demonstrations, motionBaseline: 368, touchBaseline: 384 });
  assert.equal(updated.previous.last, 384);
  assert.equal(updated.current.first, 416);
  assert.equal(read(rounds, { motionBaseline: 416, touchBaseline: 384 }).current, undefined);
  const pressure = read(rounds, { demonstrations, motionBaseline: 360, touchBaseline: 368, pressureBaseline: 384 });
  assert.equal(pressure.previous.last, 384);
  assert.equal(pressure.current.first, 416);
  assert.equal(read(rounds, { pressureBaseline: 416 }).current, undefined);
  const attacking = read(rounds, { pressureBaseline: 384, creationBaseline: 416 });
  assert.equal(attacking.current, undefined);
  assert.equal(attacking.previous.last, 416);
  assert.deepEqual(read(rounds, { creationBaseline: 999 }), read(rounds));
  assert.equal(read([row], { demonstrations: { ...demonstrations, startedAt: 416 } }).current, undefined);
  for (const change of [{ stage: 6 }, { stageUpdates: 33 }, { stageUpdates: 450 }, { stageUpdates: undefined }])
    assert.equal(read([row], change), undefined);
  for (const change of [{ generation: 450 }, { opponent: "Nexto delay 1" }, { opponent: "Frozen G64" },
    { shots: undefined }, { kickoffShots: undefined }, { goalsAgainst: 2 }, { goalsFor: -1 },
    { games: 8, losses: 7 }, { games: 24, draws: 21 }]) assert.equal(read([{ ...row, ...change }]), undefined);
  assert.equal(read([row, { ...row, mode: 1 }]), undefined);
});

test("pressure practice validates paired windows separately from the latest policy update", () => {
  const pressurePractice = { pairs: 10, attackTouches: 8, attackShots: 3, attackGoals: 1,
    defenseTouches: 4, defenseSaves: 2, conceded: 3 };
  const base = { executionSamples: 12, examples: 18, clippedFraction: .11, executionRms: .14 };
  const optimizer = { ...base, pressureDecisions: 5, pressureShare: .45, pressureNative: true };
  const read = overrides => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 92, pressureBaseline: 91, pressurePractice,
    optimizer, ...overrides }).metrics;
  const current = read({ pressurePractice: { ...pressurePractice, raw: "private" }, optimizer: { ...optimizer, path: "private" } });
  assert.equal(current.pressureBaseline, 91);
  assert.deepEqual(current.pressurePractice, pressurePractice);
  assert.deepEqual(current.optimizer, optimizer);
  assert.equal(read({ pressureBaseline: 93 }).pressureBaseline, undefined);
  assert.equal(read({ pressurePractice: undefined }).pressurePractice, undefined);
  for (const key of Object.keys(pressurePractice)) {
    for (const value of [undefined, -1, 2.5, key === "pairs" ? 7 : 11])
      assert.equal(read({ pressurePractice: { ...pressurePractice, [key]: value } }).pressurePractice, undefined);
  }
  for (const change of [{ pressureDecisions: 19 }, { pressureDecisions: 0 }, { pressureDecisions: 1.5 },
    { pressureShare: -1 }, { pressureShare: 1.01 }, { pressureShare: NaN }, { pressureNative: 1 }])
    assert.deepEqual(read({ optimizer: { ...optimizer, ...change } }).optimizer, base);
  const none = { ...base, pressureDecisions: 0, pressureShare: 0, pressureNative: false };
  assert.deepEqual(read({ optimizer: none }).optimizer, none);
  const empty = Object.fromEntries(Object.keys(pressurePractice).map(k => [k, 0]));
  assert.deepEqual(read({ pressurePractice: empty }).pressurePractice, empty);
});

test("first touches separate simulated trials, evaluated contacts and all open-play outcomes", () => {
  const training = { games: 2, wins: 1, draws: 0, losses: 1, openTouches: 17, giveaways: 3,
    touchTrials: 120, touchPlans: 16, touchPredictions: 5, touchShots: 2, touchKeeps: 3,
    followUps: 6, delayedGiveaways: 1 };
  const read = (change, overrides) => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 92, motionBaseline: 70, touchBaseline: 86,
    totals: { contactExamples: 123, raw: "private" }, training: { ...training, ...change }, ...overrides }).metrics;
  const valid = read();
  assert.deepEqual(valid.training, { ...training, skills: {} });
  assert.deepEqual(valid.totals, { contactExamples: 123 });
  assert.equal(valid.touchBaseline, 86);
  assert.equal(valid.motionBaseline, 70);
  assert.equal(read({}, { touchBaseline: 93 }).touchBaseline, undefined);
  assert.deepEqual(read({}, { totals: { contactExamples: -1 } }).totals, {});
  for (const invalid of [{ touchPlans: 121 }, { touchPredictions: 17 }, { touchKeeps: 4 }, { touchShots: -1 },
    { touchPlans: 5.5 }, { touchPredictions: undefined }, { touchTrials: 1e9 }])
    assert.equal(read(invalid).training.touchTrials, undefined);
  assert.equal(read({ delayedGiveaways: 4 }).training.delayedGiveaways, undefined);
  assert.equal(read({ followUps: 18 }).training.followUps, undefined);
  assert.equal(read({ touchShots: 0, touchKeeps: 0, touchPredictions: 0 }).training.touchPredictions, 0);
});

test("attack outcomes stay within open play and creation starts are separate from finishing chances", () => {
  const training = { games: 12, wins: 5, draws: 2, losses: 5, openTouches: 10, shots: 4, goalsFor: 3,
    createdShots: 1, finishingStarts: 4, finishingTouches: 4, finishingShots: 2, finishingGoals: 1 };
  const read = changes => matchSnapshot({ version: 1, phase: "learning", pid: 72,
    updatedAt: new Date().toISOString(), generation: 92, training: { ...training, ...changes } }).metrics.training;
  assert.deepEqual(read(), { ...training, skills: {} });
  const attack = { sustainedAttacks: 6, defendersBeaten: 4, buildupShots: 2, creationStarts: 8 };
  assert.deepEqual(read(attack), { ...training, ...attack, skills: {} });
  const zero = Object.fromEntries(Object.keys(attack).map(k => [k, 0]));
  assert.deepEqual(read(zero), { ...training, ...zero, skills: {} });
  for (const invalid of [{ sustainedAttacks: 6, defendersBeaten: 5 }, { defendersBeaten: 11 },
    { sustainedAttacks: -1 }, { buildupShots: 5 }, { buildupShots: 1.3 }, { creationStarts: 9 },
    { creationStarts: "2" }]) assert.deepEqual(read(invalid), { ...training, skills: {} });
  assert.equal(read({ finishingStarts: undefined, creationStarts: 12 }).creationStarts, training.games);
});

test("finishing chances require consistent first-touch, shot and goal counts", () => {
  const training = { games: 24, wins: 11, draws: 7, losses: 6, goalsFor: 12, openTouches: 71, shots: 7,
    createdShots: 4, finishingStarts: 6, finishingTouches: 5, finishingShots: 3, finishingGoals: 1 };
  const read = overrides => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    mode: 3, generation: 97, attackBaseline: 64, training, benchmarks: [
      { ...training, mode: 3, generation: 96, opponent: "Nexto" }], ...overrides }).metrics;
  const current = read({});
  assert.deepEqual(current.training, { ...training, skills: {} });
  assert.equal(current.attackBaseline, 64);
  assert.equal(current.benchmarks[0].createdShots, 4);
  assert.equal(current.benchmarks[0].finishingShots, undefined);
  assert.equal(read({ attackBaseline: 98 }).attackBaseline, undefined);
  for (const invalid of [{ finishingStarts: 25 }, { finishingGoals: 1.5 }, { finishingGoals: -1 },
    { finishingGoals: 4 }, { goalsFor: 0 }, { openTouches: 4 }, { finishingShots: 6 }, { finishingTouches: 7 },
    { finishingTouches: undefined, finishingGoals: undefined }, { finishingShots: undefined }]) {
    assert.equal(read({ training: { ...training, ...invalid } }).training.finishingStarts, undefined);
  }
  assert.equal(read({ training: { ...training, createdShots: 8 } }).training.createdShots, undefined);
  const zero = { ...training, finishingGoals: 0, finishingShots: 0, finishingTouches: 0, createdShots: 0 };
  assert.deepEqual(read({ training: zero, attackBaseline: undefined }).training, { ...zero, skills: {} });
});

test("matched Nexto comparisons require all three modes at the same generation", () => {
  const games = { games: 8, wins: 2, draws: 2, losses: 4, goalsFor: 4, goalsAgainst: 7 };
  const refs = [3, 1, 2].map(mode => ({ ...games, generation: 64, testedAt: 96, mode }));
  const tests = [1, 2, 3].map(mode => ({ ...games, generation: 96, opponent: "Nexto", mode }));
  const read = overrides => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    stage: 7, mode: 3, generation: 97, benchmarks: tests, pairedReference: refs[0], pairedReferences: refs, ...overrides }).metrics;
  const valid = read({ pairedReferences: refs.map(ref => ({ ...ref, path: "private" })) });
  assert.deepEqual(valid.pairedReferences, refs);
  assert.equal(valid.pairedReference, undefined);
  for (const override of [{ pairedReferences: refs.slice(1) }, { pairedReferences: [refs[0]] },
    { pairedReferences: [refs[1], refs[0], refs[0]] }, { pairedReferences: [refs[0], null, refs[2]] },
    { pairedReferences: [{ ...refs[0], generation: 65 }, ...refs.slice(1)] },
    { pairedReferences: [{ ...refs[0], goalsFor: -1 }, ...refs.slice(1)] },
    { benchmarks: [{ ...tests[0], goalsAgainst: NaN }, ...tests.slice(1)] },
    { benchmarks: [{ ...tests[0], generation: 97 }, ...tests.slice(1)] },
    { benchmarks: [{ ...tests[0], opponent: "Patient" }, ...tests.slice(1)] },
    { benchmarks: tests.slice(1) }, { benchmarks: [...tests, tests[0]] }]) {
    const invalid = read(override);
    assert.equal(invalid.pairedReferences, undefined);
    assert.equal(invalid.pairedReference, undefined);
  }
});

test("team rotation telemetry keeps proximity and active challenges distinct across rule changes", () => {
  const games = { games: 12, wins: 5, draws: 5, losses: 2, decisions: 3700 };
  const training = { ...games, rotationSamples: 5000, crowdedTicks: 400, doubleCommits: 35,
    extraChallengers: 42, yields: 0, supportDecisions: 2350 };
  const verdict = "G64 stage 6. Continuing practice. Double commits 0.70%. Against frozen Norm, 5 W, 5 D, 2 L.";
  const read = overrides => matchSnapshot({ version: 1, phase: "learning", pid: 72, updatedAt: new Date().toISOString(),
    mode: 3, stage: 6, generation: 65, rotationBaseline: 32, training, lastEvaluation: verdict,
    benchmarks: [{ ...training, mode: 3, generation: 64, opponent: "Frozen G0" },
      { ...games, doubleCommits: 380, mode: 3, generation: 32, opponent: "Balanced" }], ...overrides }).metrics;
  const current = read({ training: { ...training, carIds: ["private"] } });
  assert.deepEqual(current.training, { ...training, skills: {} });
  assert.equal(current.benchmarks[0].doubleCommits, 35);
  assert.equal(current.benchmarks[0].crowdedTicks, 400);
  assert.equal(current.benchmarks[1].doubleCommits, undefined);
  assert.equal(current.rotationBaseline, 32);
  assert.equal(current.lastEvaluation, verdict);
  const old = read({ training: { ...games, doubleCommits: 380 }, benchmarks: [], rotationBaseline: 67 });
  assert.equal(old.rotationBaseline, undefined);
  assert.equal(old.training.doubleCommits, undefined);
  assert.equal(old.lastEvaluation, verdict.replace(" Double commits 0.70%.", ""));
  assert.equal(read({ mode: 1 }).training.rotationSamples, undefined);
  const doubles = { ...training, extraChallengers: 35 };
  assert.equal(read({ mode: 2, training: doubles }).training.doubleCommits, 35);
  for (const invalid of [{ rotationSamples: 0 }, { rotationSamples: 4.2 }, { crowdedTicks: 5001 },
    { doubleCommits: 401 }, { doubleCommits: -1 }, { extraChallengers: 34 }, { extraChallengers: 71 }]) {
    assert.equal(read({ training: { ...training, ...invalid } }).training.doubleCommits, undefined);
  }
  assert.equal(read({ training: { ...training, yields: 2351 } }).training.yields, undefined);
});

test("completed Academy unlocks match control without changing the Academy or resuming the old trainer", async t => {
  const { folder, academy, read, save, live } = setup(t);
  const match = path.join(folder, "match");
  fs.mkdirSync(match);
  fs.writeFileSync(path.join(match, "enabled"), "");
  const paused = path.join(match, "paused");
  fs.writeFileSync(paused, "");
  save();
  assert.equal(read().match, undefined);
  const suite = roadmap(watchSkills.length, true);
  save({ phase: "mastered", curriculum: course(drivingLevels), suite, skill: suite.lessons.at(-1).name });
  assert.equal(read().match.phase, "idle");
  assert.equal(read().match.generation, undefined);
  const initial = read().academy;
  const games = { games: 5, wins: 2, draws: 1, losses: 2, goalsFor: 3, goalsAgainst: 4, decisionMs: 1.25 };
  const publish = (phase, now = Date.now()) => {
    const row = { version: 1, pid: 72, updatedAt: new Date(now).toISOString(), phase, generation: 7, approvedGeneration: 0,
      stage: 1, stageName: "Breakaways", stageGoal: "Win 3/5 starts", mode: 1, device: "cuda:0", error: "private",
      training: { ...games, skills: { driving: 4, private: 3, save: -3 } }, retention: { skill: "driving", passed: 2, checked: 3 },
      benchmarks: [{ ...games, generation: 6, opponent: "Frozen G0", mode: 1 }, { ...games, wins: 5, opponent: "Nexto", mode: 1, generation: 4 },
        { ...games, generation: 6, opponent: "Nexto", mode: 1 }],
      pairedReference: { ...games, generation: 0, testedAt: 6, mode: 1, private: "private" }, nexto: true, streak: 1,
      history: [{ ...games, stage: 1, generation: 6, mode: 1, reward: -0.3 }, null],
      replays: { source: "C:\\private", available: 25, used: 6, accepted: 2, archiveUsed: 4, pro: 2, elite: 2, ssl: 0 } };
    fs.writeFileSync(path.join(match, "next.json"), JSON.stringify(row));
    fs.renameSync(path.join(match, "next.json"), path.join(match, "status.json"));
  };
  let launches = 0;
  const command = trainingCommands(folder, read, () => {
    launches++;
    assert.ok(fs.existsSync(paused));
    fs.rmSync(paused);
    live.add(72);
    publish("learning");
  });
  assert.equal(await command("start"), "running");
  assert.equal(await command("start"), "running");
  assert.equal(launches, 1);
  const m = read().match;
  assert.equal(m.active, true);
  assert.equal(m.stageGoal, "Win 3/5 starts");
  assert.equal(m.approvedGeneration, 0);
  assert.deepEqual(m.training.skills, { driving: 4 });
  assert.equal(m.history.length, 1);
  assert.equal(m.benchmarks.length, 2);
  assert.equal(m.benchmarks[0].opponent, "Frozen G0");
  assert.equal(m.pairedReference.generation, 0);
  assert.equal(m.pairedReference.testedAt, 6);
  assert.equal(m.streak, 1);
  assert.equal(m.nexto, true);
  assert.equal(m.replays.archiveUsed, 4);
  assert.equal(m.retention.checked, 3);
  assert.ok(!JSON.stringify(m).includes("private"));
  live.delete(72);
  assert.equal(read().watching, false);
  live.add(72);
  publish("learning", Date.now() - 180_000);
  assert.equal(read().watching, false);
  publish("evaluating");
  assert.equal(await command("stop"), "stopping");
  assert.ok(fs.existsSync(paused));
  assert.ok(!fs.existsSync(path.join(academy, "paused")));
  assert.ok(read().stopping);
  await assert.rejects(command("start"));
  publish("paused");
  assert.equal(await command("stop"), "stopped");
  assert.deepEqual(read().academy, initial);
  for (const file of ["training.paused", "replays.stop"]) assert.ok(fs.existsSync(path.join(folder, file)));
});

test("the file reader tracks live league reports independently of the paused match trainer", t => {
  const { folder, read, save, live } = setup(t);
  const suite = roadmap(watchSkills.length, true);
  save({ phase:"mastered", curriculum:course(drivingLevels), suite, skill:suite.lessons.at(-1).name });
  for (const name of ["match", "competitive"]) {
    fs.mkdirSync(path.join(folder, name));
    fs.writeFileSync(path.join(folder, name, "enabled"), "");
  }
  fs.writeFileSync(path.join(folder, "match", "paused"), "");
  const file = path.join(folder, "competitive", "status.json");
  // Mirror the trainer's atomic replacement even when two reports are the
  // same size and Windows gives them the same modification timestamp.
  const publish = row => {
    fs.writeFileSync(file + ".tmp", JSON.stringify(row));
    fs.renameSync(file + ".tmp", file);
  };
  const report = { version:2, league:true, pid:99, phase:"learning", updatedAt:new Date().toISOString(),
    updates:102, championUpdate:0, private:"secret" };
  live.add(99);
  publish(report);
  const ai = read();
  assert.equal(ai.paused, true);
  assert.equal(ai.competitive.running, true);
  assert.equal(ai.competitive.championUpdate, 0);
  assert.equal(ai.competitive.updates, 102);
  assert.equal(ai.competitive.private, undefined);
  publish({...report, updates:1234});
  assert.equal(read().competitive.updates, 1234);
  publish({...report, league:false});
  assert.equal(read().competitive.running, false);
});

test("Phase 2 reports only fresh LAN watcher status and keeps paused training separate", t => {
  const { folder, read, save, live } = setup(t);
  const match = path.join(folder, "match");
  fs.mkdirSync(match);
  for (const name of ["enabled", "paused"]) fs.writeFileSync(path.join(match, name), "");
  const write = (changes = {}) => {
    const next = path.join(match, "next.json");
    fs.writeFileSync(next, JSON.stringify({ version: 1, pid: 99, phase: "waiting", generation: 42,
      updatedAt: new Date().toISOString(), private: "secret", ...changes }));
    fs.renameSync(next, path.join(match, "play-status.json"));
  };
  live.add(99);
  write();
  save();
  assert.equal(read().match, undefined);
  const suite = roadmap(watchSkills.length, true);
  save({ phase: "mastered", curriculum: course(drivingLevels), suite, skill: suite.lessons.at(-1).name });
  for (const phase of ["waiting", "connected", "playing"]) {
    write({ phase });
    const ai = read();
    assert.deepEqual(ai.match.play, { phase, generation: 42 });
    assert.equal(ai.watching, false);
    assert.equal(ai.paused, true);
  }
  const controls = { controlMode: "learner", controlUpdates: 7, foundationGeneration: 30 };
  fs.writeFileSync(path.join(match, "playing.json"), JSON.stringify({ version: 1, pid: 199,
    updatedAt: new Date().toISOString(), generation: 42, ...controls }));
  live.add(199);
  assert.deepEqual(read().match.play, { phase: "playing", generation: 42, ...controls });
  write({ phase: "playing", ...controls, autonomous: true });
  assert.equal(read().match.play.autonomous, true);
  write({ phase: "playing", ...controls, controlMode: "protected", autonomous: true });
  assert.equal(read().match.play.autonomous, undefined);
  fs.writeFileSync(path.join(match, "playing.json"), JSON.stringify({ version: 1, pid: 199,
    updatedAt: new Date().toISOString(), generation: 42, ...controls, autonomous: true }));
  write({ phase: "playing", ...controls });
  assert.equal(read().match.play.autonomous, true);
  write({ phase: "playing" });
  assert.equal(read().match.play.autonomous, true);
  write({ phase: "playing", generation: 43 });
  assert.deepEqual(read().match.play, { phase: "playing", generation: 43 });
  live.delete(199);
  write({ phase: "playing" });
  assert.deepEqual(read().match.play, { phase: "playing", generation: 42 });
  for (const controlMode of ["learner", "protected"]) {
    write({ phase: "playing", ...controls, controlMode });
    assert.deepEqual(read().match.play, { phase: "playing", generation: 42, ...controls, controlMode });
  }
  write({ phase: "playing", controlMode: "standard" });
  assert.deepEqual(read().match.play, { phase: "playing", generation: 42, controlMode: "standard" });
  for (const controlMode of ["champion", "league"]) for (const controlUpdates of [0, 12]) {
    const driver = { controlMode, controlUpdates, foundationGeneration:42-controlUpdates, autonomous:true };
    write({ phase:"playing", ...driver });
    assert.deepEqual(read().match.play, { phase:"playing", generation:42, ...driver });
    write({ phase:"playing", ...driver, foundationGeneration:29 });
    assert.deepEqual(read().match.play, { phase:"playing", generation:42 });
  }
  for (const changes of [{ phase: "connected" }, { generation: 0 }, { controlMode: "secret" },
    { controlUpdates: 1.2 }, { controlUpdates: -1 }, { controlUpdates: 13 }, { foundationGeneration: 43 },
    { foundationGeneration: undefined }]) {
    write({ phase: "playing", ...controls, ...changes });
    assert.deepEqual(read().match.play, { phase: changes.phase ?? "playing", generation: changes.generation ?? 42 });
  }
  live.delete(99);
  assert.equal(read().match.play, undefined);
  const time = path.join(match, "lan-playtime.json");
  assert.equal(read().match.lanPlayMs, undefined);
  for (const activeMs of [0, 92765000, -1, 1.2, "5200", 2**53]) {
    fs.writeFileSync(time, JSON.stringify({ version:1, activeMs }));
    assert.equal(read().match.lanPlayMs, [0, 92765000].includes(activeMs) ? activeMs : undefined);
  }
  live.add(99);
  assert.equal(read().match.play.phase, "playing");
  for (const invalid of [{ phase: "stopped" }, { phase: "secret" }, { pid: -1 }, { generation: 1.2 },
    { generation: -1 }, { version: 2 }, { updatedAt: "bad" }, { updatedAt: new Date(Date.now() - 18_000).toISOString() },
    { updatedAt: new Date(Date.now() + 18_000).toISOString() }]) {
    write(invalid);
    assert.equal(read().match.play, undefined);
  }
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
