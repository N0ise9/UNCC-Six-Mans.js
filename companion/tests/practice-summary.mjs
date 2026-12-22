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
    assert.doesNotMatch(text, /private|secret|weights|replay-totals|"(pid|revision)"/);
    return JSON.parse(text.trim().slice("window.STUDY=".length, -1)).practice;
  }
  return { root, folder, write, read };
}

const trials = { drills: 128, scored: 12, conceded: 3, with_touch: 94 };
const summary = { version: 1, values: { private_state: [0.5, 6] }, counts: { updates: 6, weights: "secret" } };

const baseline = { drills: 96, scored: 12, conceded: 10, with_touch: 63 };
function generation(id) {
  const by_mode = {};
  for (const size of [1, 2, 3]) {
    by_mode[size] = {
      current: { ...baseline }, next: { ...baseline, scored: 12 + size }, accepted: size === 1, timing: size === 2,
      better: size + 2, worse: 2,
    };
  }
  return { generation: id, at: Date.UTC(2026, 11, 17) + id * 1000, by_mode };
}

test("benchmark progress and complete generation comparisons reach the dashboard without model details", (t) => {
  const { root, write, read } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  assert.deepEqual(read().generations, []);
  const progress = { phase: "benchmarking", size: 2, completed: 220, total: 576, workers: 6, activeSizes: [1, 2, 3] };
  const updated = write("batch.json", { version: 1, pid: process.pid, ...progress });
  const row = generation(8);
  row.by_mode[1].current.weights = "secret";
  row.by_mode[2].next.values = summary.values;
  row.by_mode[3].private = "secret";
  row.by_mode[4] = summary;
  write("generations.json", { version: 1, benchmark: 1, rows: [{ ...row, revision: "secret" }], private: summary });
  assert.equal(watcher.publishPractice(), true);
  assert.equal(watcher.publishPractice(), false);
  watcher.publish(true);
  const ai = read();
  assert.deepEqual(ai.batch, { updated, ...progress });
  assert.deepEqual(ai.generations, [{
    generation: 8, updated: new Date(row.at).toISOString(),
    byMode: [1, 2, 3].map((size) => ({ size, ...generation(8).by_mode[size] })),
  }]);
});

const neuralReport = {
  updated: Date.UTC(2026, 11, 17), phase: "learning", device: "cuda", rate: 1270.5,
  generation: 11, steps: 88000, episodes: 129, updates: 2100, imitation: 3582, teacher: 2538,
  clips: 481, heldClips: 50, validation: 0.64, champion: 10,
  skills: [{ name: "aerial", attempts: 5, successes: 3 }, { name: "wall", attempts: 0, successes: 0 }],
  assessment: {
    generation: 10, passed: true,
    modes: [1, 2, 3].map((size) => ({ size, wins: 3, losses: 2, draws: 1, goalsFor: 6, goalsAgainst: 4 })),
  },
};

test("neural reports project only counters and track the trainer independently of the driver and replay watcher", (t) => {
  const { root, folder, write, read } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  fs.mkdirSync(path.join(folder, "neural"));
  let running = true;
  const load = practiceReader(root, (pid) => running && pid === process.pid);
  assert.equal(load().neural, null);
  write("neural/status.json", {
    version: 1, pid: process.pid, ...neuralReport, weights: "secret",
    skills: [...neuralReport.skills.map((row) => ({ ...row, private: true })),
      { name: "private", attempts: 1, successes: 0 }, { name: "ground", attempts: 4, successes: 5 }],
    assessment: {
      ...neuralReport.assessment, private: "secret",
      modes: neuralReport.assessment.modes.map((row) => ({ ...row, weights: "secret" })),
    },
  });
  watcher.publish(true);
  const metrics = { ...neuralReport, active: true };
  assert.deepEqual(read().neural, metrics);
  assert.deepEqual(load().neural, metrics);
  assert.equal(load().watching, false);
  assert.equal(load().driver, null);
  running = false;
  assert.deepEqual(load().neural, { ...metrics, active: false });
  fs.unlinkSync(path.join(folder, "neural", "status.json"));
  assert.equal(load().neural, null);
});

test("competitive gameplay publishes only matched totals from the running trainer", (t) => {
  const { root, folder, write, read } = setup(t);
  const name = "neural/gameplay.json";
  fs.mkdirSync(path.dirname(path.join(folder, name)), { recursive: true });
  const result = { iteration: 4, games: 4, wins: 0, draws: 1, losses: 3, goalsFor: 1, goalsAgainst: 7,
    shots: 3, touches: 38, speed: 1202.5, emptyRate: 0.32, small: 10, large: 2 };
  const report = { phase: "learning", updated: Date.now(), baseGeneration: 4, decisions: 900, updates: 7,
    refuel: { attempts: 13, verified: 5, big: 2, used: 64 }, levels: [1, 5, 2],
    baseline: result, candidate: { ...result, iteration: 6, wins: 1, losses: 2, emptyRate: 0.21 } };
  let running = true;
  const load = practiceReader(root, pid => running && pid === process.pid);
  const save = change => write(name, { version: 1, pid: process.pid, ...report, ...change });
  save({ private: "secret", refuel: { ...report.refuel, private: true },
    baseline: { ...result, weights: "secret" }, candidate: { ...report.candidate, path: "secret" } });
  assert.equal(load().neural, null);
  write("neural/status.json", { version: 1, pid: process.pid, ...neuralReport, neuralOnly: true });
  const trainer = { ...neuralReport, neuralOnly: true, active: true };
  assert.deepEqual(load().neural, { ...trainer, gameplay: { ...report, active: true } });
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  assert.deepEqual(read().neural.gameplay, { ...report, active: true });
  const fresh = { baseline: result, candidate: report.candidate };
  save({ fresh: { ...fresh, seed: 127, baseline: { ...result, private: true } } });
  assert.deepEqual(load().neural.gameplay.fresh, fresh);
  for (const change of [{ baseline: null }, { baseline: report.candidate },
    { candidate: { ...report.candidate, iteration: 3 } }, { baseline: { ...result, games: 6, draws: 3 } }]) {
    save({ fresh: { ...fresh, ...change } });
    assert.deepEqual(load().neural.gameplay, { ...report, active: true });
  }
  save({});
  running = false;
  assert.deepEqual(load().neural, { ...trainer, active: false, gameplay: { ...report, active: false } });
  running = true;
  const now = t.mock.method(Date, "now", () => report.updated + 90_000);
  assert.equal(load().neural.gameplay.active, true);
  now.mock.mockImplementation(() => report.updated + 120_000);
  assert.equal(load().neural.gameplay.active, false);
  now.mock.restore();
  for (const phase of ["warming", "testing", "paused", "error"]) {
    const change = { phase, baseline: phase === "warming" ? null : result, candidate: null };
    save(change);
    assert.deepEqual(load().neural.gameplay, { ...report, ...change, active: true });
  }
  for (const change of [
    { version: 2 }, { pid: 0 }, { updated: -1 }, { phase: "unknown" }, { updates: -1 }, { decisions: 0.5 },
    { pid: process.pid + 1 }, { updates: neuralReport.generation + 1 }, { candidate: result },
    { levels: [1, 3] }, { levels: [1, 0, 3] }, { levels: [1, 3, 6] }, { levels: ["1", 2, 3] },
    { refuel: { ...report.refuel, big: 6 } }, { refuel: { ...report.refuel, verified: 14 } },
    { baseline: null }, { baseline: { ...result, iteration: 1 } }, { candidate: undefined },
    { baseline: { ...result, games: 3, draws: 0 }, candidate: null },
    ...[{ iteration: 8 }, { speed: -1 }, { speed: 2301 }, { wins: 3 }, { goalsAgainst: 1 }, { emptyRate: 1.1 },
      { emptyRate: "0.5" }, { small: -1 }, { games: 6, draws: 3 }].map(patch => ({ candidate: { ...report.candidate, ...patch } })),
  ]) {
    save(change);
    assert.deepEqual(practiceReader(root, () => true)().neural, trainer, JSON.stringify(change));
  }
  fs.unlinkSync(path.join(folder, name));
  assert.deepEqual(load().neural, trainer);
});

test("gameplay reports separate field training, opponent levels and competitive test evidence", t => {
  const { root, folder, write } = setup(t);
  const pathName = "neural/gameplay.json";
  fs.mkdirSync(path.dirname(path.join(folder, pathName)), { recursive: true });
  write("neural/status.json", { version: 1, pid: 23, ...neuralReport, neuralOnly: true });
  const baseline = { iteration: 0, games: 8, wins: 1, losses: 6, draws: 1, goalsFor: 3, goalsAgainst: 14,
    shots: 4, touches: 45, speed: 1150, emptyRate: .3, small: 34, large: 2 };
  const candidate = { ...baseline, iteration: 6 };
  const team = { touches: 45, shots: 4, small: 34, large: 2, highTouches: 5, highWindows: 8, wonHighWindows: 3,
    usefulHighWindows: 2, closestDecisions: 1218,
    landings: 15, movingLandings: 11, closestShare: .32, emptyRate: .3, meanBoost: 25.4, speed: 1150 };
  const contest = { iteration: 6, games: 8, norm: team, nexto: { ...team, closestShare: .68 } };
  const ladder = [1, 2, 3].flatMap(size => [1, 2, 3, 4, 5].map(level =>
    ({ size, level, starts: 12, earned: 2, conceded: 3 })));
  const field = { start: 0, decisions: 640, traceSeconds: 2.42, labels: 441, sequences: [1, 2, 3].map(size =>
    ({ size, approaches: 20, controlled: 10, advanced: 5, shots: 6, goals: 2, recoveries: 4 })) };
  const history = [1, 2, 3, 4, 5, 6].map(iteration => ({ ...baseline, iteration }));
  const fresh = { baseline, candidate };
  function projected(change) {
    write(pathName, { version: 1, pid: 23, phase: "learning", updated: Date.now(), baseGeneration: 0,
      updates: 8, decisions: 1280, levels: [2, 3, 4], refuel: { attempts: 4, verified: 1, big: 0, used: 2 },
      baseline, candidate, ...change });
    return practiceReader(root, () => true)().neural.gameplay;
  }
  const report = projected({ field: { ...field, extra: 1 }, history, fresh, ladder: { enabled: true, rows: ladder },
    contest: { ...contest, norm: { ...team, path: "private" } } });
  assert.deepEqual(report.field, field);
  assert.deepEqual(report.fresh, fresh);
  assert.deepEqual(report.ladder, ladder);
  assert.deepEqual(report.contest, contest);
  assert.deepEqual(report.history, history.slice(-5));
  assert.equal(projected({ testingGeneration: 8 }).testingGeneration, 8);
  for (const testingGeneration of [5, 6, 9, 7.5]) assert.equal(projected({ testingGeneration }).testingGeneration, undefined);
  for (const change of [{ games: 4 }, { iteration: 5 }, { norm: null }, { norm: { ...team, speed: 702 } },
    { nexto: { ...team, meanBoost: 103 } },
    ...[{ closestShare: 2 }, { highTouches: 56 }, { movingLandings: 16 }, { wonHighWindows: 9 },
      { shots: "3" }].map(extra => ({ norm: { ...team, ...extra } }))]) {
    assert.equal(projected({ contest: { ...contest, ...change } }).contest, undefined);
  }
  const invalid = projected({ field: { ...field, decisions: 2000 }, fresh: { baseline, candidate: baseline },
    history: [candidate, candidate],
    ladder: { enabled: true, rows: [ladder[0], ladder[0]] } });
  for (const name of ["field", "fresh", "history", "ladder"]) assert.equal(invalid[name], undefined);
  assert.deepEqual(invalid.candidate, candidate);
  assert.equal(projected({ ladder: { enabled: false, rows: ladder } }).ladder, null);
  assert.equal(projected({ field: { ...field, labels: field.decisions + 1 } }).field.labels, undefined);
  assert.equal(projected({ field: { ...field, sequences: field.sequences.map(r => ({ ...r, goals: 10 })) } })
    .field.sequences, undefined);
  assert.equal(projected({ ladder: { enabled: true, rows: [{ ...ladder[0], earned: 11 }] } }).ladder, undefined);
});

test("neural replay passes keep only aggregate training and evaluation counters", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(library) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, library });
    const neural = practiceReader(root, pid => pid === 37)().neural;
    assert.deepEqual(neural.assessment, neuralReport.assessment);
    return neural.library;
  }
  const data = { phase: "learning", pass: 2, scanned: 123, trained: 45, held: 10, duplicates: 2,
    unmatched: 1, invalid: 1, rows: 1234, pro: 1, ssl: 25, elite: 19, heldRows: 12, heldCorrect: 10,
    heldControls: 23, eligible: 266709 };
  for (const phase of ["starting", "learning", "retrying", "complete", "paused"]) {
    assert.deepEqual(sample({ ...data, phase, cursor: "private", path: "secret" }), { ...data, phase });
  }
  for (const bad of [{ pass: 0 }, { phase: "invalid" }, { pro: -1 }, { heldCorrect: 24 }, { scanned: 54 },
    { ssl: 26 }, { unmatched: 1.5 }, { eligible: "private" }, { rows: 2 ** 53 }, { heldRows: undefined }]) {
    assert.equal(sample({ ...data, ...bad }), undefined);
  }
  assert.equal(sample(undefined), undefined);
});

test("movement forecasts expose only valid held-out counts for each sampled side", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(intent) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, intent });
    const neural = practiceReader(root, pid => pid === 37)().neural;
    assert.deepEqual(neural.assessment, neuralReport.assessment);
    return neural.intent;
  }
  const teammates = { samples: 320, correct: 241, baseline: 223 };
  const opponents = { samples: 21, correct: 0, baseline: 21 };
  assert.deepEqual(sample({ teammates: { ...teammates, name: "secret" }, opponents, private: "hidden" }),
    { teammates, opponents });
  for (const invalid of [null, {}, { samples: 0, correct: 0, baseline: 0 }, { ...teammates, correct: -1 },
    { ...teammates, baseline: "12" }, { ...teammates, correct: 321 }, { ...teammates, baseline: 321 },
    { ...teammates, samples: 330.05 }, { ...teammates, samples: 2 ** 53 }]) {
    assert.deepEqual(sample({ teammates: invalid, opponents }), { opponents });
    assert.equal(sample({ opponents: invalid }), undefined);
  }
  assert.equal(sample(undefined), undefined);
});

test("advanced practice publishes only consistent drill counts and shared difficulty, independently of approval", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function load(drills) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, drills });
    const result = practiceReader(root, (pid) => pid === 37)().neural;
    assert.deepEqual(result.assessment, neuralReport.assessment);
    assert.deepEqual(result.skills, neuralReport.skills);
    return result.drills;
  }
  const byMode = [1, 2, 3].map(size => ({ size, attempts: 2 * size, successes: size }));
  const drill = { name: "flip_reset", attempts: 12, successes: 6, level: 0.4, byMode };
  const empty = { name: "avoid_demo", attempts: 0, successes: 0, level: 0,
    byMode: byMode.map(({ size }) => ({ size, attempts: 0, successes: 0 })) };
  const mechanics = ["car_control", "air_control", "flick", "wave_dash", "speed_flip", "powerslide", "half_flip"]
    .map(name => ({ ...drill, name, level: 1 }));
  assert.deepEqual(load(mechanics), mechanics);
  const shuffle = { ...drill, name: "shuffle", byMode: byMode.map(mode => ({ ...mode,
    level: mode.size / 4, stage: 2, stagedAttempts: 2, milestones: [
      { name: "balance on one side", reached: 2 }, { name: "transfer wheel contact", reached: 1 },
    ] })) };
  assert.deepEqual(load([shuffle]), [shuffle]);
  const invalid = structuredClone(shuffle);
  invalid.byMode[0].milestones[0].name = "secret";
  invalid.byMode[1].milestones[1].reached = 3;
  invalid.byMode[2].stage = -1;
  assert.deepEqual(load([invalid])[0].byMode, byMode.map(mode => ({ ...mode, level: mode.size / 4 })));
  assert.deepEqual(load([empty, { ...drill, weights: "secret",
    byMode: byMode.map(mode => ({ ...mode, private: true })).reverse() },
    { ...drill, name: "secret" }, { ...drill, name: "ground" }]), [drill, empty]);
  assert.equal(load({}), undefined);
  assert.equal(load([drill, drill]), undefined);
  for (const change of [
    { level: -1 }, { level: 1.1 }, { level: "0.4" }, { attempts: 13 }, { successes: 7 },
    { byMode: null }, { byMode: byMode.slice(1) }, { byMode: byMode.map(row => ({ ...row, size: 2 })) },
    { byMode: byMode.map(row => ({ ...row, successes: row.size === 1 ? 6 : 0 })) },
  ]) assert.deepEqual(load([{ ...drill, ...change }, empty]), [empty]);
});

test("quality snapshots keep only consistent counters, unique mode slices and complete fixed panels", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const outcomes = { scored: 1, conceded: 0, received: 1, saved: 0, retained: 1,
    danger: 0, turnover: 0, recovered: 0, neutral: 1, interrupted: 1 };
  const panel = generation => ({ generation, rows: [1, 2, 3].flatMap(size =>
    ["ground", "wall", "aerial", "defense", "kickoff"].map(skill => ({ size, skill, missed: 1, ...outcomes }))) });
  const button = { size: 2, button: "jump", observed: 20, active: 9, predicted: 8, matched: 6,
    starts: 4, predictedStarts: 4, timed: 3 };
  const quality = {
    outcomes, panel: { ...panel(10), previous: panel(8) },
    buttons: { generation: 11, rows: [button] },
    replay: { rows: 20, downweighted: 6, pairs: 8, confirmed: 2, corrected: 1 },
    demonstrations: { paths: 8, skills: 4, prerequisites: 3 },
    joint: [{ size: 2, attempts: 32, received: 12 }],
    league: [{ size: 3, style: "champion", wins: 7, losses: 6, draws: 2 }],
  };
  function project(data) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, neuralOnly: true, quality: data });
    const neural = practiceReader(root, () => true)().neural;
    assert.equal(neural.neuralOnly, true);
    assert.deepEqual(neural.assessment, neuralReport.assessment);
    return neural.quality;
  }
  const data = structuredClone(quality);
  data.panel.version = 1;
  data.panel.rows[0].private = "secret";
  data.buttons.rows.push({ ...button, size: 3, predictedStarts: 6 }, { ...button, button: "secret" });
  data.joint.push({ size: 1, attempts: 1, received: 1 });
  data.league.push({ ...quality.league[0], style: "secret" });
  data.replay.private = "secret";
  assert.deepEqual(project(data), quality);
  data.panel.previous.generation = data.panel.generation;
  assert.equal(project(data).panel.previous, null);
  data.panel.rows.pop();
  data.buttons.rows.push(button);
  data.replay.confirmed = 8;
  data.demonstrations.paths = 0;
  assert.deepEqual(project(data), { outcomes, joint: quality.joint, league: quality.league });
  assert.equal(project({ outcomes: { ...outcomes, neutral: -1 }, buttons: { generation: 12, rows: [button] } }), undefined);
});

test("independent play and paired checks validate separately and only compare matching fixtures", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const transfer = [{ size: 2, guided: 15, guidedWon: 7, independent: 22, independentWon: 12,
    retryRows: 9, compared: 23, selected: 9, declined: 7, situations: 55, beneficial: 30,
    airStarts: 17, airTouches: 10, wallStarts: 4, wallTouches: 1 }];
  const checks = generation => ({ generation, rows: [2, 3].flatMap(size =>
    ["joint_pass", "powerslide", "ground_dribble", "air_dribble", "wall", "aerial"].map(skill =>
      ({ size, skill, pairs: 10, cued: 6, uncued: 5, both: 4, cueOnly: 2, uncuedOnly: 1, neither: 3 }))) });
  const quality = { transfer, practiceCheck: { ...checks(10), previous: checks(8) } };
  function project(change) {
    const data = structuredClone(quality);
    data.practiceCheck.version = 1;
    change(data);
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, quality: data });
    return practiceReader(root, () => true)().neural.quality;
  }
  assert.deepEqual(project(q => {
    q.transfer[0].inputs = "secret";
    q.practiceCheck.rows[0].seed = "secret";
    q.practiceCheck.previous.rows[2].path = "secret";
  }), quality);
  for (const bad of [{ guidedWon: 16 }, { independentWon: 23 }, { retryRows: -.1 },
    { selected: 17 }, { declined: 15 }, { compared: 3 }, { beneficial: 56 },
    { airTouches: 18 }, { wallTouches: 5 }, { airStarts: undefined }]) {
    assert.deepEqual(project(q => Object.assign(q.transfer[0], bad)), { practiceCheck: quality.practiceCheck });
  }
  assert.equal(project(q => q.transfer.push(...q.transfer)).transfer, undefined);
  for (const bad of [{ cued: 7 }, { uncued: 6 }, { neither: 2 }, { cueOnly: -1 }, { uncuedOnly: 2.5 },
    { pairs: 9 }, { pairs: 0 }, { size: 1 }, { skill: "secret" }]) {
    assert.deepEqual(project(q => Object.assign(q.practiceCheck.rows[0], bad)), { transfer });
  }
  for (const change of [p => p.version++, p => p.generation = 12, p => p.rows.pop(), p => p.rows[0] = p.rows[1]]) {
    assert.deepEqual(project(q => change(q.practiceCheck)), { transfer });
  }
  for (const change of [p => p.generation = 10, p => Object.assign(p.rows[0], { pairs: 9, neither: 2 })]) {
    assert.deepEqual(project(q => change(q.practiceCheck.previous)), { transfer,
      practiceCheck: { ...checks(10), previous: null } });
  }
});

test("attacking drills expose distinct starts and consistent counts per mode", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const joint = [{ size: 2, attempts: 7, received: 1 }];
  const row = { size: 2, starts: 12, controlled: 6, advanced: 8, assisted: 4, shots: 5, goals: 2, level: .43 };
  const solo = { ...row, size: 1, assisted: 0, advanced: 6 };
  function project(plays) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, quality: { joint, plays } });
    const quality = practiceReader(root, () => true)().neural.quality;
    assert.deepEqual(quality.joint, joint);
    return quality.plays;
  }
  assert.deepEqual(project([solo, { ...row, private: "secret" }]), [solo, row]);
  assert.equal(project([row, row]), undefined);
  assert.equal(project(undefined), undefined);
  for (const fields of [{ starts: -1 }, { shots: 3.5 }, { level: 1.1 }, { level: null }, { controlled: 13 },
    { size: 1 }, { assisted: 9 }, { advanced: 13 }, { shots: 9 }, { goals: 6 }]) {
    assert.deepEqual(project([solo, { ...row, ...fields }]), [solo]);
  }
  const team = { teamStarts: 8, possession: 5, available: 4, supported: 3, attempted: 6, received: 3,
    short: 1, long: 0, back: 1, wall: 1 };
  const doubles = { ...row, ...team };
  const triples = { ...doubles, size: 3, covered: 6 };
  assert.deepEqual(project([{ ...solo, ...team }, { ...doubles, covered: 0, private: "secret" }, triples]),
    [solo, doubles, triples]);
  const oneTimers = { ...doubles, possession: 0, available: 0, supported: 0 };
  assert.deepEqual(project([oneTimers]), [oneTimers]);
  for (const invalid of [{ teamStarts: 13 }, { possession: 9 }, { available: 6 }, { supported: 5 },
    { attempted: 9 }, { attempted: 2 }, { received: 5, long: 2 }, { covered: 9 }, { covered: undefined },
    { wall: -1, back: 3 }, { short: 2 }, { long: undefined }, { supported: .5 }]) {
    assert.deepEqual(project([row, { ...triples, ...invalid }]), [row, { ...row, size: 3 }]);
  }
});

test("v7 timing, pass follow-up and practice plans validate independently and expose no private setups", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const jump = { size: 3, button: "jump", observed: 22, active: 8, predicted: 7, matched: 7,
    starts: 5, predictedStarts: 4, timed: 2, near: 3, falseStarts: 1 };
  const pass = { size: 2, attempts: 100, received: 23, level: .4, tracked: 20, released: 12,
    intercepted: 2, completed: 7, followed: 5, retained: 2, pressured: 11, lowBoost: 6 };
  const mode = { size: 2, anchors: 9, retries: 22, changed: 11, resolved: 8, reviews: 10, retained: 6, unmatched: 2,
    setbacks: 17, paired: 5, corrected: 1,
    focus: [{ name: "ground", weight: 5, reason: "review", attempts: 400, recent: .45 },
      { name: "speed_flip", weight: 1.5, reason: "practice", attempts: 80, recent: .3 }] };
  const report = { joint: [pass], buttons: { generation: 9, rows: [jump] }, curriculum: [mode],
    league: [{ size: 3, style: "mixed", wins: 7, losses: 9, draws: 1 }] };
  function project(change) {
    const quality = structuredClone(report);
    change(quality);
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, quality });
    return practiceReader(root, () => true)().neural.quality;
  }
  assert.deepEqual(project(q => {
    q.curriculum[0].focus[0].seed = "secret";
    q.curriculum[0].action = "private";
    q.joint[0].extra = q.buttons.rows[0].extra = "hidden";
  }), report);
  for (const fields of [{ timed: 4 }, { near: 6 }, { falseStarts: 0 }, { predictedStarts: 9 }])
    assert.equal(project(q => Object.assign(q.buttons.rows[0], fields)).buttons, undefined);
  for (const fields of [{ level: 2 }, { followed: 8 }, { retained: 6 }, { intercepted: 8 }, { tracked: 10 }])
    assert.equal(project(q => Object.assign(q.joint[0], fields)).joint, undefined);
  const next = { continued: 4, cushioned: 1, carried: 2, shot: 2, onward: 1, converted: 1 };
  assert.deepEqual(project(q => Object.assign(q.joint[0], next, { hidden: 123 })).joint, [{ ...pass, ...next }]);
  for (const fields of [{ continued: 8 }, { carried: 5 }, { converted: 3 }, { shot: 1.5 }, { onward: null }])
    assert.deepEqual(project(q => Object.assign(q.joint[0], next, fields)).joint, [pass]);
  for (const fields of [{ resolved: 12 }, { retained: 11 }, { paired: 18 }, { corrected: 6 }, { focus: [mode.focus[0], mode.focus[0]] },
    { focus: [{ ...mode.focus[0], name: "secret" }] }, { focus: [{ ...mode.focus[0], recent: 1.1 }] }])
    assert.equal(project(q => Object.assign(q.curriculum[0], fields)).curriculum, undefined);
});

test("neural generation timing accepts fractional milliseconds and omits invalid samples without losing the report", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(timing) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, timing });
    const result = practiceReader(root, (pid) => pid === 37)().neural;
    assert.equal(result.generation, neuralReport.generation);
    return result.timing;
  }
  const timing = { rolloutMs: 1845.6, updateMs: 234.8, totalMs: 2170.3, workers: 12 };
  assert.deepEqual(sample({ ...timing, private: "secret" }), timing);
  const rounded = { rolloutMs: 845, updateMs: 94, totalMs: 938, workers: 1 };
  assert.deepEqual(sample(rounded), rounded);
  for (const fields of [{ workers: 0 }, { workers: 13 }, { workers: 1.5 }, { totalMs: 0 }, { totalMs: 900 },
    { rolloutMs: -1 }, { updateMs: 0 }, { rolloutMs: "1000" }, { updateMs: undefined }])
    assert.equal(sample({ ...timing, ...fields }), undefined);
  assert.equal(sample(null), undefined);
});

test("supplemental GPU drills publish only recorded counts without changing full simulation steps", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(gpuPractice) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, gpuPractice });
    const result = practiceReader(root, (pid) => pid === 37)().neural;
    assert.equal(result.steps, neuralReport.steps);
    assert.deepEqual(result.assessment, neuralReport.assessment);
    return result.gpuPractice;
  }
  const totals = { active: true, branches: 12582912, used: 4712, batches: 48, batchSize: 262144,
    elapsedMs: 261.7, horizonMs: 1450 };
  assert.deepEqual(sample({ ...totals, private: "secret", weights: [1, 2] }), totals);
  const empty = { active: true, branches: 0, used: 0, batches: 0, elapsedMs: 0 };
  assert.deepEqual(sample(empty), empty);
  assert.deepEqual(sample({ active: false, used: 4 }), { active: false, used: 4 });
  assert.deepEqual(sample({ active: true, branches: -1, used: "77", batches: 2.2, batchSize: -4,
    horizonMs: null, elapsedMs: -1 }), { active: true });
  assert.equal(sample({ active: "false" }), undefined);
  assert.equal(sample(null), undefined);
});

test("coordinated decisions are a subset of RocketSim steps and GPU plays stay separate", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const gpuPractice = { active: true, branches: 112, used: 4 };
  function sample(teamSteps, gpuTeam) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, teamSteps, gpuTeam, gpuPractice });
    const result = practiceReader(root, (pid) => pid === 37)().neural;
    assert.deepEqual(result.assessment, neuralReport.assessment);
    assert.equal(result.steps, neuralReport.steps);
    assert.deepEqual(result.gpuPractice, gpuPractice);
    return result;
  }
  const full = { active: true, worlds: 65536, steps: 983040, lessons: 247, batchSize: 4096,
    horizonMs: 1250.5, elapsedMs: 24.3 };
  const result = sample(22000, { ...full, branches: 1, private: "secret", weights: [1, 2] });
  assert.equal(result.teamSteps, 22000);
  assert.deepEqual(result.gpuTeam, full);
  const inactive = sample(0, { active: false, worlds: 0, steps: 0 });
  assert.equal(inactive.teamSteps, 0);
  assert.deepEqual(inactive.gpuTeam, { active: false, worlds: 0, steps: 0 });
  for (const invalid of [null, -1, "57", 2.7, neuralReport.steps + 1]) {
    const metrics = sample(invalid, { active: true, worlds: -1, steps: 1.2, lessons: "3", batchSize: false,
      horizonMs: -0.5, elapsedMs: "14" });
    assert.equal(metrics.teamSteps, undefined);
    assert.deepEqual(metrics.gpuTeam, { active: true });
  }
  assert.equal(sample(1, { active: 1 }).gpuTeam, undefined);
  assert.equal(sample(1, null).gpuTeam, undefined);
});

test("a neural generation is driving only with a fresh receipt from the live driver process", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  let now = Date.UTC(2026, 11, 17);
  t.mock.method(Date, "now", () => now);
  const running = new Set([37, 38]);
  const read = practiceReader(root, (pid) => running.has(pid));
  const receipt = { version: 1, pid: 37, updated: now, generation: 8, weights: "secret" };
  const live = { updated: now, generation: 8 };
  write("neural/status.json", { version: 1, pid: 40, ...neuralReport });
  assert.equal(read().neuralLive, null, "approval does not prove live use");
  write("neural/live.json", receipt);
  assert.deepEqual(read().neuralLive, live);
  assert.equal(read().neural.champion, 10);
  assert.equal(read().neural.active, false, "the neural trainer is a separate process");
  now += 4999;
  assert.deepEqual(read().neuralLive, live);
  now++;
  assert.equal(read().neuralLive, null, "cached receipt expired");
  now = receipt.updated;
  running.delete(37);
  assert.equal(read().neuralLive, null, "driver exited before next write");
  running.add(37);
  write("runtime.json", { version: 1, pid: 38, started: now - 1000 });
  assert.equal(read().neuralLive, null, "wrong driver");
  write("runtime.json", { version: 1, pid: 37, started: now + 1 });
  assert.equal(read().neuralLive, null, "receipt predates this driver");
  fs.unlinkSync(path.join(folder, "runtime.json"));
  write("driver.json", { version: 1, pid: 38, updates: 10, drills: 1 });
  assert.equal(read().neuralLive, null, "mismatched legacy driver");
  write("runtime.json", { version: 1, pid: 37, started: now - 500 });
  assert.deepEqual(read().neuralLive, live);
  write("neural/live.json", { ...receipt, size: 2 });
  assert.deepEqual(read().neuralLive, { ...live, size: 2 });
  for (const size of ["2", 0, 4, 2.5]) {
    write("neural/live.json", { ...receipt, size });
    assert.deepEqual(read().neuralLive, live);
  }
  write("neural/live.json", { ...receipt, generation: null, size: 1 });
  assert.deepEqual(read().neuralLive, { updated: now, generation: null });
  for (const field of [{ updated: now + 501 }, { generation: 0 }, { generation: "9" }, { updated: null }, { pid: -1 }]) {
    write("neural/live.json", { ...receipt, ...field });
    assert.equal(practiceReader(root, () => true)().neuralLive, null);
  }
});

test("live exhibition assignments require balanced distinct Norms and expire with the driver receipt", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const now = Date.now();
  const cars = Array.from({ length: 6 }, (_, index) =>
    ({ number: index + 1, team: index % 2, neural: index < 3 }));
  const exhibition = { generation: 20, cars };
  function sample(roster, generation = null, updated = now) {
    write("neural/live.json", { version: 1, pid: 37, updated, generation, exhibition: roster });
    return practiceReader(root, pid => pid === 37)().neuralLive;
  }
  assert.deepEqual(sample({ ...exhibition, private: "hidden",
    cars: [...cars].reverse().map(car => ({ ...car, name: "private", id: 44 })) }),
    { updated: now, generation: null, exhibition });
  assert.deepEqual(sample(exhibition, 20), { updated: now, generation: 20, exhibition });
  for (const assigned of [[21, 25], [null, 14], [15, null], [8], [-2, 3], [1, "other"]]) {
    write("neural/live.json", { version: 1, pid: 37, updated: now, generation: null, assigned });
    const ok = assigned.length === 2 && assigned.every(g => g === null || Number.isSafeInteger(g) && g > 0);
    assert.deepEqual(practiceReader(root, () => true)().neuralLive,
      { updated: now, generation: null, ...(ok && { assigned }) });
  }
  for (const n of [2, 4]) {
    const small = { generation: 20, cars: cars.slice(0, n).map(car => ({ ...car, neural: true })) };
    assert.deepEqual(sample(small, 20), { updated: now, generation: 20, exhibition: small });
    small.cars[0].neural = false;
    assert.equal(sample(small, 20), null);
  }
  write("neural/live.json", { version: 1, pid: 37, updated: now, generation: 20, size: 3, preview: true });
  assert.deepEqual(practiceReader(root, () => true)().neuralLive, { updated: now, generation: 20, size: 3, preview: true });
  for (let count = 0; count <= 6; count++) {
    const roster = { generation: 20, cars: cars.map((car, i) => ({ ...car, neural: i < count })) };
    const generation = count ? 20 : null;
    assert.deepEqual(sample(roster, generation), { updated: now, generation, exhibition: roster });
  }
  assert.equal(sample(exhibition, 20, now - 5001), null);
  for (const generation of [0, "20", -1, 1.5]) assert.equal(sample({ generation, cars }), null);
  for (const field of [{ number: 2 }, { number: 0 }, { number: 7 }, { number: 1.5 },
    { team: 1 }, { team: "0" }, { neural: null }, { neural: 1 }]) {
    assert.equal(sample({ ...exhibition, cars: [{ ...cars[0], ...field }, ...cars.slice(1)] }), null);
  }
  for (const roster of [cars.slice(1), [...cars, cars[0]], [null, ...cars.slice(1)], null]) {
    assert.equal(sample({ ...exhibition, cars: roster }), null);
  }
});

test("invalid neural snapshots and incomplete tests cannot claim a passing challenger", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  write("replays.pid", "81");
  function sample(fields) {
    write("neural/status.json", { version: 1, pid: 78, ...neuralReport, ...fields });
    const ai = practiceReader(root, (pid) => pid === 81)();
    assert.equal(ai.watching, true);
    return ai.neural;
  }
  const { assessment } = neuralReport;
  const network = { generation: 10, decisions: 96, workerMatches: 96, driverMatches: 94, units: 128, varying: 121,
    updates: 21, changed: { trunk: true, context: true, actor: true, value: true, future: true } };
  assert.deepEqual(sample({ network: { ...network, changed: { ...network.changed, weights: "private" } } }).network, network);
  for (const change of [{ generation: 12 }, { varying: 129 }, { driverMatches: 97 }, { changed: {} }])
    assert.equal(sample({ network: { ...network, ...change } }).network, undefined);
  const [a, b, c] = assessment.modes;
  for (const modes of [[a, b], [a, a, c], [a, b, { ...c, wins: -1 }], [{ ...a, size: 4 }, b, c]]) {
    assert.equal(sample({ assessment: { ...assessment, modes } }).assessment, null);
  }
  const failed = { ...assessment, passed: false, modes: [a, b] };
  assert.deepEqual(sample({ assessment: failed }).assessment, failed);
  const partial = { ...assessment, completed: 6, total: 18, modes: [a] };
  const execution = { device: "cuda", fields: 12, seconds: 83, fallback: false, gpuRows: 380, gpuCalls: 34, rechecks: 12 };
  assert.deepEqual(sample({ assessment: { ...partial, execution: { ...execution, path: "private" } } }).assessment.execution, execution);
  for (const change of [{ fields: 20 }, { device: "test" }, { seconds: -1 }, { rechecks: 381 }]) {
    assert.equal(sample({ assessment: { ...partial, execution: { ...execution, ...change } } }).assessment.execution, undefined);
  }
  assert.deepEqual(sample({ assessment: partial }).assessment, { ...partial, passed: null });
  const started = { ...partial, completed: 0, modes: [], passed: null };
  assert.deepEqual(sample({ assessment: started }).assessment, started);
  const done = { ...assessment, completed: 18, total: 18 };
  assert.deepEqual(sample({ assessment: done }).assessment, done);
  const trials = { ...done, skillTrials: 8, skillTotal: 48 };
  assert.deepEqual(sample({ assessment: trials }).assessment, { ...trials, passed: null });
  const final = { ...trials, skillTrials: 48 };
  assert.deepEqual(sample({ assessment: final }).assessment, final);
  const single = { ...final, direct: final.modes, passed: false, approvedModes: [2] };
  const perMode = sample({ assessment: single, champions: { 1: 4, 2: 9, 3: 120, extra: "private" } });
  assert.deepEqual(perMode.champions, { 1: 4, 2: 9 });
  assert.deepEqual(perMode.assessment.approvedModes, [2]);
  assert.deepEqual(perMode.assessment.direct, final.modes);
  assert.equal(sample({ assessment: { ...single, approvedModes: [2, 2] } }).assessment.approvedModes, undefined);
  assert.equal(sample({ assessment: { ...single, completed: 2 } }).assessment.approvedModes, undefined);
  assert.equal(sample({ assessment: { ...single, skillTrials: 47 } }).assessment.approvedModes, undefined);
  assert.equal(sample({ assessment: { ...single, passed: true } }).assessment, null);
  const all = { ...single, passed: true, approvedModes: [1, 2, 3] };
  assert.deepEqual(sample({ assessment: all }).assessment, all);
  for (const direct of [[a, b], [a, b, b], [a, b, { ...c, goalsFor: "private" }]]) {
    const invalid = sample({ assessment: { ...single, direct } }).assessment;
    assert.equal(invalid.direct, undefined);
    assert.equal(invalid.approvedModes, undefined);
    assert.deepEqual(invalid.modes, final.modes);
  }
  const pendingDirect = final.modes.map(row => row.size === 1 ? { ...row, private: "secret" }
    : { size: row.size, wins: 0, losses: 0, draws: 0, goalsFor: 0, goalsAgainst: 0 });
  const pending = sample({ assessment: { ...single, completed: 12, skillTrials: 0, direct: pendingDirect } }).assessment;
  assert.equal(pending.passed, null);
  assert.deepEqual(pending.direct, [a, pendingDirect[1], pendingDirect[2]]);
  write("neural/last-result.json", { ...single, generation: 8 });
  assert.deepEqual(sample({ assessment: trials }).previous, {
    generation: 8, passed: false, approvedModes: [2], direct: final.modes,
  });
  const baseline = [a, b, c].map((row) => ({ ...row, wins: 2, losses: 3 }));
  assert.deepEqual(sample({ assessment: { ...final, baseline: baseline.map((row) => ({ ...row, private: "secret" })) } }).assessment,
    { ...final, baseline });
  assert.deepEqual(sample({ assessment: { ...final, baseline: [a, b, b] } }).assessment, final);
  assert.deepEqual(sample({ assessment: { ...final, baseline: [a, { ...b, wins: -2 }, c] } }).assessment, final);
  write("neural/last-result.json", { ...final, generation: 8, checks: ["private"] });
  assert.deepEqual(sample({ assessment: trials }).previous, { generation: 8, passed: true });
  assert.equal(sample({ assessment: final }).previous, undefined);
  write("neural/last-result.json", { ...final, version: 1, generation: 9, passed: false });
  assert.deepEqual(sample({ assessment: trials }).previous, { generation: 9, passed: false });
  for (const fields of [{ skillTrials: 1 }, { generation: 10 }, { version: 2 }, { modes: [a] }]) {
    write("neural/last-result.json", { ...final, generation: 9, ...fields });
    assert.equal(sample({ assessment: trials }).previous, undefined);
  }
  for (const fields of [{ skillTotal: 0 }, { skillTrials: 49 }, { skillTrials: -1 }, { skillTrials: 1.7 }])
    assert.equal(sample({ assessment: { ...trials, ...fields } }).assessment, null);
  for (const fields of [{ completed: 19 }, { total: 0 }, { completed: 0.5 }, { completed: -1 }])
    assert.equal(sample({ assessment: { ...partial, ...fields } }).assessment, null);
  assert.equal(sample({ validation: 1.01 }).validation, null);
  assert.equal(sample({ validation: 0 }).validation, 0);
  assert.equal(sample({ champion: 12 }).champion, null);
  for (const phase of ["warming", "waiting", "learning", "testing", "paused", "error"]) {
    const status = sample({ phase, device: "cpu", validation: null, assessment: null, champion: null });
    assert.equal(status.phase, phase);
    assert.equal(status.active, false);
  }
  for (const invalid of [{ version: 0 }, { pid: -1 }, { rate: -1 }, { episodes: 2.5 }, { phase: "secret" },
    { device: "secret" }, { updated: Number.MAX_SAFE_INTEGER }, { steps: "5000" }, { skills: null }])
    assert.equal(sample(invalid), null);
});

test("confirmation counters and mode verdicts stay separate, including while another generation is tested", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(assessment) {
    write("neural/status.json", { version: 1, pid: 82, ...neuralReport, assessment });
    return practiceReader(root, () => true)().neural;
  }
  const base = { ...neuralReport.assessment, completed: 480, total: 480, skillTrials: 1152, skillTotal: 1152,
    direct: neuralReport.assessment.modes, passed: false, approvedModes: [2] };
  const checks = [1, 2, 3].map(size => ({
    size, accepted: size === 2, better: 9, worse: 2, tied: 5, p: 0.03271484375,
    reasons: size === 2 ? [] : ["Regression in ground", "Insufficient evidence of improvement", "secret"],
    opponents: "secret", skills: { ground: { trials: 32, before: 15, after: 14 } },
  }));
  const legacy = sample({ ...base, checks }).assessment;
  assert.equal(legacy.approvalVersion, undefined);
  assert.equal(legacy.checks[1].accepted, true);
  assert.equal(legacy.checks[1].retested, undefined);
  assert.equal(JSON.stringify(legacy).includes("secret"), false);
  const confirmation = { modes: [1, 2], completed: 160, total: 160, skillTrials: 64, skillTotal: 64 };
  const done = { ...base, approvalVersion: 4, confirmation: { ...confirmation, private: "secret" },
    checks: checks.map(check => ({ ...check, extraMatches: check.size === 2 ? 160 : 0,
      ...(check.size === 2 && { better: 20, worse: 4, tied: 8, p: 0.001,
        opponents: { aggressive: { pairs: 32, pointsBefore: 52.5, pointsAfter: 56 },
          defensive: { pairs: 32, pointsBefore: 41, pointsAfter: 45 },
          direct: { pairs: 32, pointsBefore: 28, pointsAfter: 36 }, private: "secret" } }),
      retested: check.size === 1 ? ["ground", "secret"] : [],
      tolerated: check.size === 2 ? ["ground", "secret"] : [],
      ...(check.size === 1 && { skills: { ground: { trials: 64, before: 31, after: 24 } } }),
    })) };
  const result = sample(done).assessment;
  assert.deepEqual(result.confirmation, confirmation);
  assert.deepEqual(result.checks[0].retested, ["ground"]);
  assert.deepEqual(result.checks[1].tolerated, ["ground"]);
  assert.equal(result.checks[1].extraMatches, 160);
  assert.equal(result.checks[1].better, 20);
  assert.equal(result.checks[1].pointsBefore, 121.5);
  assert.equal(result.checks[1].pointsAfter, 137);
  assert.equal(result.checks[0].pointsBefore, undefined);
  assert.ok(result.checks[0].reasons.includes("Regression in ground"));
  assert.equal(JSON.stringify(result).includes("secret"), false);
  assert.equal(sample({ ...done, confirmation: undefined }).assessment, null);
  assert.equal(sample({ ...done, confirmation: undefined,
    checks: done.checks.map(row => ({ ...row, extraMatches: 0, retested: [] })) }).assessment.checks.length, 3);
  write("neural/last-result.json", { ...done, generation: 8 });
  assert.deepEqual(sample(null).previous.checks, result.checks);
  for (const counters of [{ completed: 94, skillTrials: 0 }, { completed: 0, total: 0, skillTrials: 24 },
    { completed: 78, skillTrials: 0, skillTotal: 0 }]) {
    const ongoing = sample({ ...done, confirmation: { ...confirmation, ...counters } });
    assert.equal(ongoing.assessment.passed, null);
    assert.equal(ongoing.assessment.approvedModes, undefined);
    assert.equal(ongoing.assessment.checks, undefined);
    assert.deepEqual(ongoing.assessment.confirmation, { ...confirmation, ...counters });
    assert.equal(ongoing.previous.generation, 8);
    assert.equal(ongoing.previous.approvalVersion, 4);
    assert.deepEqual(ongoing.previous.checks, result.checks);
    assert.equal(ongoing.lastSkills.skills[0].trials, 128);
  }
  for (const invalid of [{ completed: 161 }, { skillTrials: -1 }, { modes: [1, 1] }, { modes: ["secret"] },
    { modes: [2] }, { completed: 320, total: 320 }])
    assert.equal(sample({ ...done, confirmation: { ...confirmation, ...invalid } }).assessment, null);
  for (const invalid of [{ accepted: true }, { p: 2 }, { extraMatches: -1 }, { size: 2 }, { retested: null }])
    assert.equal(sample({ ...done, checks: [{ ...done.checks[0], ...invalid }, ...done.checks.slice(1)] }).assessment, null);
});

test("training focus publishes only field counts and replay start totals, with no inferred pauses", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(focus) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, focus });
    return practiceReader(root, () => true)().neural.focus;
  }
  const gameplay = { gameplay: true, matches: 6, situations: 6, drills: 0, replayStarts: 241, fallbackStarts: 13 };
  assert.deepEqual(sample({ ...gameplay, replays: ["private"], paths: ["hidden"] }), gameplay);
  const mixed = { ...gameplay, gameplay: false, matches: 4, situations: 4, drills: 4 };
  assert.deepEqual(sample(mixed), mixed);
  for (const bad of [undefined, null, [mixed]]) assert.equal(sample(bad), undefined);
  for (const bad of [{ gameplay: 1 }, { matches: -1 }, { situations: 1.3 }, { drills: 2 },
    { replayStarts: "private" }, { fallbackStarts: undefined }])
    assert.equal(sample({ ...gameplay, ...bad }), undefined);
});

test("gameplay mix keeps team decisions separate from uncued attempts and approved corrections", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const gameplay = { gameplay: true, matches: 6, situations: 6, drills: 0, replayStarts: 13, fallbackStarts: 1 };
  function sample(retention, focus = gameplay) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, focus, retention });
    const result = practiceReader(root, () => true)().neural;
    assert.deepEqual(result.focus, focus);
    return result.retention;
  }
  const skills = [
    { name: "recovery", decisions: 75, attempts: 11, successes: 7 },
    { name: "aerial", decisions: 50, attempts: 8, successes: 2 },
    { name: "wall", decisions: 25, attempts: 0, successes: 0 },
  ];
  const stats = { gameplay: 810, mechanics: 150, retries: 40, held: 3, attempts: 5, skills,
    compared: 12, verified: 4, used: 95 };
  assert.deepEqual(sample({ ...stats, private: "secret", skills: skills.map(s => ({ ...s, replay: "secret" })).reverse() }), stats);
  const idle = { gameplay: 0, mechanics: 0, retries: 0, held: 0, attempts: 0, compared: 0, verified: 0, used: 0,
    skills: skills.map(({ name }) => ({ name, attempts: 0, successes: 0, decisions: 0 })) };
  assert.deepEqual(sample(idle), idle);
  assert.equal(sample(stats, { ...gameplay, gameplay: false }), undefined);
  for (const bad of [undefined, null, [stats]]) assert.equal(sample(bad), undefined);
  for (const bad of [{ gameplay: -1 }, { gameplay: Number.MAX_SAFE_INTEGER }, { mechanics: 151 }, { retries: 1.5 }, { retries: 4 },
    { held: 6 }, { verified: 13 }, { compared: "private" }, { used: undefined }, { skills: null }, { skills: skills.slice(1) }])
    assert.equal(sample({ ...stats, ...bad }), undefined);
  for (const bad of [{ name: "private" }, { name: "wall" }, { decisions: -1 }, { attempts: 0.5 }, { attempts: 76 }, { successes: 12 }])
    assert.equal(sample({ ...stats, skills: [{ ...skills[0], ...bad }, ...skills.slice(1)] }), undefined);
});

test("focused attacks report completed plays separately from examples collected across gameplay", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(attackPlay) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, attackPlay });
    const result = practiceReader(root, () => true)().neural;
    assert.deepEqual(result.assessment, neuralReport.assessment);
    return result.attackPlay;
  }
  const rows = [1, 2, 3].map(size => ({ size, plays: 10, replays: 6, generated: 4, controlled: 2,
    advanced: 3, received: size === 1 ? 0 : 4, shots: 5, goals: 2 }));
  const stats = { rows, verified: 41, used: 197 };
  assert.deepEqual(sample({ ...stats, paths: ["private"], rows: rows.map(r => ({ ...r, seed: 1 })).reverse() }), stats);
  const empty = { rows: rows.map(({ size }) => ({ size, plays: 0, replays: 0, generated: 0,
    controlled: 0, advanced: 0, received: 0, shots: 0, goals: 0 })), verified: 1, used: 0 };
  assert.deepEqual(sample(empty), empty);
  for (const bad of [undefined, null, [stats]]) assert.equal(sample(bad), undefined);
  for (const bad of [{ rows: null }, { rows: rows.slice(1) }, { rows: [...rows, rows[1]] },
    { verified: -1 }, { used: 1.5 }, { used: undefined }]) assert.equal(sample({ ...stats, ...bad }), undefined);
  for (const bad of [{ size: 4 }, { size: 2 }, { plays: -1 }, { replays: 5 }, { generated: 5 },
    { received: 1 }, { controlled: 11 }, { advanced: 11 }, { advanced: "3" }, { shots: 11 }, { goals: 6 },
    { plays: Number.MAX_SAFE_INTEGER, replays: Number.MAX_SAFE_INTEGER, generated: 0 }])
    assert.equal(sample({ ...stats, rows: [{ ...rows[0], ...bad }, ...rows.slice(1)] }), undefined);
  assert.equal(sample({ ...stats, rows: [rows[0], { ...rows[1], received: 11 }, rows[2]] }), undefined);
});

test("team positioning separates challenge guidance from verified defensive retries", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(positioning) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, positioning });
    return practiceReader(root, () => true)().neural.positioning;
  }
  const stats = { reads: 130, redirects: 9, conceded: 21, retried: 12, rescued: 5, early: 3, frames: 69, used: 123 };
  assert.deepEqual(sample({ ...stats, snapshot: "private", weights: [1] }), stats);
  const idle = { ...stats, rescued: 0, early: 0, frames: 0, used: 0 };
  assert.deepEqual(sample(idle), idle);
  for (const bad of [undefined, null, [stats], { ...idle, used: 1 }, { ...idle, frames: 1 }])
    assert.equal(sample(bad), undefined);
  for (const bad of [{ reads: 8 }, { redirects: "private" }, { conceded: 11 }, { retried: 4 },
    { rescued: 2 }, { early: -1 }, { frames: 4 }, { used: 0.5 }, { used: undefined }])
    assert.equal(sample({ ...stats, ...bad }), undefined);
});

test("ground race and boost training publish only consistent lifetime counts", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(pace) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, pace });
    return practiceReader(root, () => true)().neural.pace;
  }
  const pursuit = { cases: 24, attempts: 9, verified: 5, powered: 3, frames: 72, used: 153 };
  const refuel = { attempts: 15, student: 6, verified: 4, big: 2, frames: 60, used: 0 };
  assert.deepEqual(sample({ pursuit: { ...pursuit, replay: "private" }, refuel: { ...refuel, path: "private" },
    weights: "private" }), { pursuit, refuel });
  const empty = { pursuit: { cases: 0, attempts: 0, verified: 0, powered: 0, frames: 0, used: 0 },
    refuel: { attempts: 0, student: 0, verified: 0, big: 0, frames: 0, used: 0 } };
  assert.deepEqual(sample(empty), empty);
  for (const bad of [undefined, null, { pursuit }, { refuel }, { ...empty, refuel: { ...empty.refuel, used: 1 } }])
    assert.equal(sample(bad), undefined);
  for (const bad of [{ cases: 7 }, { attempts: 4 }, { powered: 6 }, { frames: 4 }, { used: -1 }])
    assert.equal(sample({ pursuit: { ...pursuit, ...bad }, refuel }), undefined);
  for (const bad of [{ attempts: 9 }, { student: 0.5 }, { big: 5 }, { frames: "private" }, { verified: 0, big: 0 }])
    assert.equal(sample({ pursuit, refuel: { ...refuel, ...bad } }), undefined);
});

test("Nexto training reports only validated match, situation and high save counts", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  function sample(sparring) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport, sparring });
    return practiceReader(root, () => true)().neural.sparring;
  }
  const saves = { attempts: 21, student: 6, verified: 10, frames: 73, used: 106 };
  const rows = [1, 2, 3].map(size => ({ size, games: size + 3, wins: 2, draws: 1, losses: size,
    goalsFor: 6, goalsAgainst: 9, starts: 25, forwards: 9, scored: 4, conceded: 5, retries: 12, held: 8 }));
  const stats = { enabled: true, failures: 0, rows };
  assert.deepEqual(sample({ ...stats, saves: { ...saves, path: "secret" }, weights: "secret",
    rows: rows.map(r => ({ ...r, seed: 17 })).reverse() }), { ...stats, saves });
  const disabled = { enabled: false, failures: 1, rows: [] };
  assert.deepEqual(sample(disabled), disabled);
  for (const field of [undefined, null, { ...stats, enabled: 1 }, { ...stats, failures: -1 },
    { ...stats, rows: null }, { ...stats, rows: [rows[0], rows[0]] }]) assert.equal(sample(field), undefined);
  for (const bad of [{ size: 4 }, { draws: 4 }, { goalsFor: 1 }, { goalsAgainst: -1 }, { starts: 4 },
    { forwards: 3 }, { scored: 1.5 }, { held: 13 }, { retries: 27 }, { held: 6 }, { conceded: 25 }])
    assert.equal(sample({ ...stats, rows: [rows[0], { ...rows[1], ...bad }] }), undefined);
  for (const bad of [{ attempts: 15 }, { student: -1 }, { frames: 3 }, { used: "private" }])
    assert.deepEqual(sample({ ...stats, saves: { ...saves, ...bad } }), stats);
});

test("high aerial lessons publish only complete height bands and preserve older correction totals", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const base = { branch: { cases: 30, attempts: 21, verified: 17, used: 60 },
    air: { attempts: 12, verified: 7, momentum: 3, used: 21 }, ground: { tries: 12, wide: 8, fixed: 2, used: 6 } };
  function sample(loft, subset = {}) {
    write("neural/status.json", { version: 1, pid: 37, ...neuralReport,
      matchLessons: { ...base, branch: { ...base.branch, ...subset }, loft } });
    return practiceReader(root, () => true)().neural.matchLessons;
  }
  const bands = [800, 1000, 1300, 1600].map((height, i) => ({ height, verified: 6 - i, student: 3 - i }));
  const loft = { attempts: 55, verified: 18, frames: 405, used: 815, bands };
  const subset = { high: 11, upper: 4 };
  assert.deepEqual(sample({ ...loft, private: "secret", bands: bands.map(r => ({ ...r, key: "hidden" })).reverse() },
    subset), { ...base, loft, branch: { ...base.branch, ...subset } });
  for (const bad of [{ high: 4, upper: 5 }, { high: 18, upper: 4 }, { high: -1, upper: 0 }, { high: 1 }])
    assert.deepEqual(sample(undefined, bad), base);
  for (const bad of [{ used: -1 }, { frames: 0 }, { attempts: 17 }, { verified: 17 }, { bands: null },
    { bands: bands.slice(0, 3) }])
    assert.deepEqual(sample({ ...loft, ...bad }), base);
  for (const bad of [{ height: 1300 }, { student: 4 }, { verified: 3.5 }, { student: -1 }])
    assert.deepEqual(sample({ ...loft, bands: [...bands.slice(0, 3), { ...bands[3], ...bad }] }), base);
});

test("the last completed skill assessment retains paired counts across modes and training revisions", (t) => {
  const { root, folder, write } = setup(t);
  fs.mkdirSync(path.join(folder, "neural"));
  const scores = [1, 2, 3].map(size => ({ size, before: size, after: 5 - size, trials: 5 + size }));
  const checks = scores.map(({ size, ...score }) => ({
    size, skills: { aerial: { ...score, private: "secret" }, ground: { ...score, trials: 1 }, secret: score },
  })).reverse();
  const archive = { ...neuralReport.assessment, generation: 8, checks, passed: false };
  const sample = (assessment, fields = {}) => {
    write("neural/status.json", { version: 1, ...neuralReport, pid: 83, trainingRevision: 2, revisionStart: 9, demonstrated: 27,
      assessment, ...fields });
    return practiceReader(root, () => true)().neural;
  };
  write("neural/last-result.json", archive);
  const expected = { generation: 8, skills: [{ name: "aerial", before: 6, after: 9, trials: 21, byMode: scores }] };
  const done = sample(archive);
  assert.equal(done.trainingRevision, 2);
  assert.equal(done.demonstrated, 27);
  assert.equal(done.revisionStart, 9);
  const repairs = { compared: 16, student: 5, verified: 8, frames: 65, used: 128 };
  assert.deepEqual(sample(archive, { stability: { averaged: 7, repairs: { ...repairs, raw: "hidden" } } }).stability,
    { averaged: 7, repairs });
  assert.equal(sample(archive, { stability: { averaged: 7, repairs: { ...repairs, student: 9 } } }).stability, undefined);
  assert.equal(done.stability, undefined);
  const matchLessons = { branch: { cases: 12, attempts: 9, verified: 3, used: 220 },
    ground: { tries: 44, wide: 12, fixed: 7, used: 21 }, air: { attempts: 30, verified: 8, momentum: 3, used: 6 } };
  assert.deepEqual(sample(archive, { matchLessons: { ...matchLessons, location: "hidden" } }).matchLessons, matchLessons);
  for (const key of ["branch", "ground", "air"]) {
    const bad = { ...matchLessons, [key]: { ...matchLessons[key], used: -1 } };
    assert.equal(sample(archive, { matchLessons: bad }).matchLessons, undefined);
  }
  assert.equal(sample(archive, { matchLessons: { ...matchLessons,
    air: { ...matchLessons.air, momentum: 9 } } }).matchLessons, undefined);
  assert.deepEqual(done.lastSkills, expected);
  assert.equal(done.previous, undefined);
  const ongoing = { ...archive, generation: 10, completed: 8, total: 27 };
  assert.deepEqual(sample(ongoing).lastSkills, expected);
  assert.deepEqual(sample(ongoing).previous, { generation: 8, passed: false });
  assert.deepEqual(sample(null).lastSkills, expected);
  const invalid = sample(archive, { trainingRevision: 1.5, revisionStart: 17 });
  assert.equal(invalid.trainingRevision, undefined);
  assert.equal(invalid.revisionStart, undefined);
  for (const change of [{ checks: [checks[0], checks[0], checks[1]] }, { checks: checks.slice(1) },
    { skillTotal: 24, skillTrials: 16 }, { generation: 15 }, { checks: null }]) {
    write("neural/last-result.json", { ...archive, ...change });
    assert.equal(sample(ongoing).lastSkills, undefined);
  }
});

test("continuous training requires both receipts to identify the same active learner", (t) => {
  const { root, folder, write } = setup(t);
  let running = true;
  const read = practiceReader(root, (pid) => running && pid === 71);
  write("replays.pid", "71");
  assert.equal(read().watching, true);
  assert.equal(read().continuous, false);
  for (const pid of ["71x", "72", "-71"]) {
    write("continuous.pid", pid);
    assert.equal(read().continuous, false);
  }
  write("continuous.pid", "71\n");
  assert.equal(read().continuous, true);
  running = false;
  assert.equal(read().continuous, false);
  running = true;
  fs.unlinkSync(path.join(folder, "replays.pid"));
  assert.equal(read().continuous, false);
});

test("parallel progress exposes only valid worker limits and unique unfinished modes", (t) => {
  const { root, write } = setup(t);
  const base = { phase: "training", size: 1, completed: 300, total: 1000 };
  function report(fields) {
    write("batch.json", { version: 1, pid: 91, ...base, ...fields });
    const { updated, ...metrics } = practiceReader(root, (pid) => pid === 91)().batch;
    return metrics;
  }
  assert.deepEqual(report({ workers: 3, activeSizes: [3, 2] }), { ...base, workers: 3, activeSizes: [2, 3] });
  const done = { ...base, phase: "evaluating", completed: 1000, workers: 1, activeSizes: [] };
  assert.deepEqual(report(done), done);
  for (const workers of [0, 7, 2.5, "3", null]) {
    assert.deepEqual(report({ workers, activeSizes: [2] }), { ...base, activeSizes: [2] });
  }
  for (const activeSizes of [[1, 1], [4], [1, "2"], [1, 2, 3, 4], "secret", null]) {
    assert.deepEqual(report({ workers: 2, activeSizes }), { ...base, workers: 2 });
  }
});

test("publish actual replay drills, the pro subset and cached positions independently of the test phase", (t) => {
  const { root, write, read } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  const pid = process.pid;
  write("replays.pid", String(pid));
  write("continuous.pid", String(pid));
  function batch(fields) {
    const updated = write("batch.json", { ...fields, version: 1, pid, private: "secret" });
    watcher.publish(true);
    const ai = read();
    assert.equal(ai.continuous, true);
    const { updated: stamp, ...metrics } = ai.batch;
    assert.equal(stamp, updated);
    return metrics;
  }
  const training = { phase: "training", size: 2, completed: 60, total: 1000 };
  const fresh = { ...training, replayDrills: 16, proDrills: 3, replayScenes: 1536 };
  assert.deepEqual(batch(fresh), fresh);
  const empty = { ...training, replayDrills: 0, proDrills: 0, replayScenes: 0 };
  assert.deepEqual(batch(empty), empty);
  assert.deepEqual(batch({ ...training, replayDrills: 61, proDrills: 5, replayScenes: 1537 }), training);
  assert.deepEqual(batch({ ...training, replayDrills: 8, proDrills: 9, replayScenes: -1 }),
    { ...training, replayDrills: 8 });
  for (const phase of ["evaluating", "benchmarking"]) {
    const checking = { ...fresh, phase, completed: 12, total: 576, replayDrills: 700, proDrills: 82 };
    assert.deepEqual(batch(checking), checking);
  }
});

test("incomplete, malformed and non-increasing generations cannot distort the comparison", (t) => {
  const { root, write } = setup(t);
  const read = practiceReader(root, () => false);
  const rows = Array.from({ length: 10 }, (_, i) => generation(i + 1));
  delete rows[1].by_mode[1];
  rows[2].by_mode[2].next.with_touch = 97;
  rows[3].by_mode[3].current.scored = 88;
  rows[4].by_mode[2].timing = 1;
  rows[5].by_mode[1].accepted = "secret";
  rows[6].by_mode[2].current.drills = rows[6].by_mode[2].next.drills = 128;
  rows[7].at = Number.MAX_SAFE_INTEGER;
  rows[8].by_mode[1].next.drills = 95;
  rows.push(generation(10), generation(9), null, generation(12));
  write("generations.json", { version: 1, benchmark: 1, rows });
  assert.deepEqual(read().generations.map((g) => g.generation), [1, 10, 12]);
  for (const broken of ["{", { version: 1, benchmark: 2, rows }, { version: 1, benchmark: 1, rows: [] }]) {
    write("generations.json", broken);
    assert.deepEqual(read().generations, []);
  }
});

test("neural-only refreshes omit archived trainers and preserve the original files", (t) => {
  const { root, folder, write } = setup(t);
  const read = practiceReader(root, () => false);
  fs.mkdirSync(path.join(folder, "neural"));
  write("generations.json", { version: 1, benchmark: 1, rows: [generation(37)] });
  write("training.json", summary);
  const old = read();
  assert.equal(old.generations.length, 1);
  assert.ok(old.training);
  write("neural/status.json", { version: 1, pid: 37, ...neuralReport, neuralOnly: true });
  const current = read();
  assert.equal(current.neural.neuralOnly, true);
  assert.deepEqual(current.generations, []);
  assert.equal(current.training, null);
  fs.unlinkSync(path.join(folder, "neural/status.json"));
  assert.deepEqual(read().generations, old.generations);
  assert.deepEqual(read().training, old.training);
});

test("generation history caches only the latest thousand comparisons in ascending order", (t) => {
  const { root, folder, write } = setup(t);
  const read = practiceReader(root, () => false);
  const rows = Array.from({ length: 1003 }, (_, i) => generation(i + 1));
  rows.at(-1).elapsedMs = 78102;
  rows.at(-2).elapsedMs = -1;
  write("generations.json", { version: 1, benchmark: 1, rows });
  const history = read().generations;
  assert.equal(history.length, 1000);
  assert.equal(history[0].generation, 4);
  assert.equal(history.at(-1).generation, 1003);
  assert.equal(history.at(-1).elapsedMs, 78102);
  assert.equal(history.at(-2).elapsedMs, undefined);
  assert.equal(read().generations, history);
  write("generations.json", { version: 1, benchmark: 1, rows: [generation(1004)] });
  assert.equal(read().generations[0].generation, 1004);
  fs.unlinkSync(path.join(folder, "generations.json"));
  assert.deepEqual(read().generations, []);
});

test("practice-only updates reach the small feed without publishing match history", (t) => {
  const { root, write } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  const full = () => fs.readFileSync(path.join(root, "study-data.js"), "utf8");
  const before = full();
  const fast = () => {
    const source = fs.readFileSync(path.join(root, "practice-data.js"), "utf8");
    assert.doesNotMatch(source, /secret|private|weights|"(pid|values|revision|counts)"|"replays":\[/);
    const data = JSON.parse(source.trim().slice("window.PRACTICE=".length, -1));
    assert.ok(Date.parse(data.updated));
    return data.practice;
  };
  assert.equal(watcher.publishPractice(), false);
  write("live.json", {
    version: 1, pid: process.pid, situations: 25, counts: { updates: 31, sim_comparisons: 16, sim_changes: 3 },
    samples: { touch: 8, read: 77, private: 4 }, weights: "secret",
  });
  assert.equal(watcher.publishPractice(), true);
  assert.equal(watcher.publishPractice(), false);
  assert.equal(fast().matches.live, true);
  assert.equal(fast().matches.simChanges, 3);
  assert.equal(fast().matches.situations, 25);
  assert.equal(fast().skills.touch.live, 8);
  assert.equal(fast().skills.read.live, 77);
  watcher.publish(true, false, true);
  assert.equal(full(), before);
  watcher.publish(true);
  assert.deepEqual(JSON.parse(full().trim().slice("window.STUDY=".length, -1)).practice, fast());
});

test("a late, mismatched or exited car cannot override newer saved experience", (t) => {
  const { root, folder, write } = setup(t);
  let active = true;
  const read = practiceReader(root, (pid) => active && pid === 33);
  write("matches.json", { ...summary, counts: { updates: 12, scored: 4 } });
  const file = path.join(folder, "matches.json");
  fs.utimesSync(file, new Date(0), new Date(0));
  const pulse = { version: 1, pid: 33, situations: 5, samples: { touch: 4, read: 4 },
    counts: { updates: 16, scored: 3 } };
  write("live.json", pulse);
  assert.equal(read().matches.updates, 12);
  pulse.counts.scored = 4;
  write("live.json", pulse);
  fs.utimesSync(path.join(folder, "live.json"), new Date(60000), new Date(60000));
  assert.equal(read().matches.updates, 16);
  assert.equal(read().matches.live, false);
  active = false;
  assert.equal(read().matches.updates, 12);
  active = true;
  write("driver.json", { version: 1, pid: 72, updates: 12, drills: 6 });
  assert.equal(read().matches.updates, 12);
  write("live.json", "{");
  assert.equal(read().matches.scored, 4);
});

test("the fast feed expires active teams after five seconds without losing self-play or ordinary scores", (t) => {
  const { root, write } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  const fast = () => {
    const source = fs.readFileSync(path.join(root, "practice-data.js"), "utf8");
    assert.doesNotMatch(source, /private|secret|"(pid|counts|self_play_goals)"/);
    return JSON.parse(source.trim().slice("window.PRACTICE=".length, -1)).practice.matches;
  };
  const counts = { updates: 80, self_play_goals: 12, scored: 7, conceded: 5 };
  const pulse = { version: 1, pid: process.pid, situations: 5, samples: { touch: 3, read: 4 }, counts };
  write("driver.json", { version: 1, pid: process.pid, updates: 80, drills: 20 });
  const start = Date.parse(write("live.json", { ...pulse, copies: { blue: 2, orange: 2, private: "secret" } }));
  let now = start + 4999;
  t.mock.method(Date, "now", () => now);
  assert.equal(watcher.publishPractice(), true);
  const { copies, ...fresh } = fast();
  assert.deepEqual(copies, { blue: 2, orange: 2 });
  assert.equal(fresh.live, true);
  assert.equal(fresh.selfGoals, 12);
  assert.equal(fresh.scored, 7);
  assert.equal(fresh.conceded, 5);
  now++;
  assert.equal(watcher.publishPractice(), true, "expire a cached heartbeat without another file write");
  assert.deepEqual(fast(), { ...fresh, live: false });
  assert.equal(watcher.publishPractice(), false);
  now = Date.parse(write("live.json", { ...pulse, counts: { ...counts, self_play_goals: 13 } }));
  assert.equal(watcher.publishPractice(), true);
  const ordinary = fast();
  assert.equal(ordinary.live, true);
  assert.equal(ordinary.copies, undefined);
  assert.equal(ordinary.selfGoals, 13);
});

test("fresh team counts never roll back a saved goal or carry over from another driver", (t) => {
  const { root, folder, write } = setup(t);
  let active = true;
  const read = practiceReader(root, (pid) => pid === 37 || (active && pid === 36));
  const counts = { updates: 250, scored: 6, conceded: 2, self_play_goals: 8 };
  write("driver.json", { version: 1, pid: 36, updates: 250, drills: 6 });
  write("matches.json", { ...summary, counts });
  fs.utimesSync(path.join(folder, "matches.json"), new Date(0), new Date(0));
  const copies = { blue: 3, orange: 3 };
  const pulse = { version: 1, pid: 36, situations: 8, samples: { touch: 7, read: 9 }, copies,
    counts: { ...counts, updates: 251, self_play_goals: 7 } };
  const now = Date.parse(write("live.json", pulse));
  t.mock.method(Date, "now", () => now);
  const saved = read().matches;
  assert.equal(saved.selfGoals, 8);
  assert.equal(saved.updates, 250);
  assert.deepEqual(saved.copies, copies);
  active = false;
  assert.equal(read().matches.copies, undefined);
  active = true;
  write("runtime.json", { version: 1, pid: 37, started: now });
  assert.equal(read().matches.copies, undefined);
  assert.equal(read().matches.selfGoals, 8);
});

test("only bounded team sizes on a recent report can identify active self-play copies", (t) => {
  const { root, write } = setup(t);
  const read = practiceReader(root, (pid) => pid === 78);
  const pulse = { version: 1, pid: 78, situations: 5, samples: { touch: 4, read: 7 }, counts: { self_play_goals: 0 } };
  let now;
  t.mock.method(Date, "now", () => now);
  for (const [blue, orange] of [[0, 0], [5, 1], [1, 5], [-1, 1], [1.5, 2], ["1", 1], [1, undefined]]) {
    now = Date.parse(write("live.json", { ...pulse, copies: { blue, orange } }));
    const report = read().matches;
    assert.equal(report.live, true);
    assert.equal(report.selfGoals, 0);
    assert.equal(report.copies, undefined);
  }
  const copies = { blue: 4, orange: 4 };
  now = Date.parse(write("live.json", { ...pulse, copies })) - 500;
  assert.deepEqual(read().matches.copies, copies);
  now--;
  assert.equal(read().matches.copies, undefined);
});

test("publish practice metrics without identifiers, weights or replay contents", (t) => {
  const { root, write, read } = setup(t);
  const forecast = { examples: 100, contexts: 5, validatedContexts: 3, transferredContexts: 2, rmse: 230, velocityRmse: 321 };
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
    byMode: [{ size: 1, drills: 0, updates: 6 }],
  });
  assert.equal(practice.validated.drills, 9);
  assert.equal(practice.matches.projected, 4);
  assert.equal(practice.matches.simComparisons, 0);
  assert.equal(practice.matches.simChanges, 0);
  assert.equal(practice.driver, null);
  assert.equal(practice.batch, null);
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

test("pool transferable skills without exposing situations, biases or counting accepted samples twice", (t) => {
  const { root, write, read } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  const skills = {
    "touch/private1": [9, -1, 3, 4, -2, 2],
    "touch/private2": [4, 1, 3, 2, 0, 0],
    "read/private": [6, 2, 9, 3, -1, 1],
    "touch/broken": [-1, 0, 0, 2, 0, 0],
    "read/broken": [1, "secret", 0, 0, 0, 0],
    "read/short": [5],
    unrelated: [10, 0, 0, 0, 0, 0],
  };
  const tuning = {
    1: { "read/private": -36, "touch/private": 14, "touch/other": 28 },
    2: { "read/private": 76, "touch/private": "secret", "read/invalid": 86 },
    3: { "touch/private": -25 },
    4: { "touch/private": -50 },
  };
  write("training.json", { ...summary, skills });
  write("validated.json", { ...summary, skills, tuning });
  write("matches.json", {
    ...summary,
    skills: { "touch/private": [4, 0, 0, 2, 0, 0], "read/private": [2, 0, 0, 1, 0, 0] },
    counts: { touch_uses: 12, read_uses: 9 },
  });
  watcher.publish(true);
  const byMode = (...values) => values.map((count, i) => ({ size: i + 1, count }));
  assert.deepEqual(read().skills, {
    touch: { simulated: 19, live: 6, samples: 25, uses: 12, accepted: byMode(2, 0, 1) },
    read: { simulated: 9, live: 3, samples: 12, uses: 9, accepted: byMode(1, 1, 0) },
  });
  write("training.json", { ...summary, skills: { "touch/private": [Number.MAX_SAFE_INTEGER, 0, 0, 0, 0, 0] } });
  assert.ok(watcher.publish(true));
  assert.equal(read().skills.touch.samples, null);
  assert.equal(read().skills.read.samples, 3);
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

test("publish simulation progress, per-mode results and actual live use independently of new matches", (t) => {
  const { root, write, read } = setup(t);
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  const pid = process.pid;
  const revision = "a".repeat(32);
  const by_mode = {
    1: { drills: 200, updates: 5000 },
    2: { drills: 100, updates: 2500, weights: "secret" },
    3: { drills: 50, updates: 1200 },
  };
  const byMode = [
    { size: 1, drills: 200, updates: 5000 },
    { size: 2, drills: 100, updates: 2500 },
    { size: 3, drills: 50, updates: 1200 },
  ];
  const totals = { drills: 350, updates: 8700 };
  const progress = { phase: "training", size: 3, completed: 50, total: 1000 };
  const batchAt = write("batch.json", { version: 1, pid, ...progress, private: "secret" });
  const model = { ...summary, counts: totals, by_mode, revision };
  write("training.json", model);
  watcher.publish(true);
  assert.deepEqual(read().training.byMode, byMode);
  assert.deepEqual(read().batch, { updated: batchAt, ...progress });
  assert.equal(read().validated, null);
  assert.equal(read().driver, null);
  const check = { accepted: true, before: trials, after: { ...trials, scored: 15 } };
  const timing = { accepted: false, before: trials, after: { ...trials, scored: 10 } };
  const time = write("evaluation.json", {
    version: 1,
    by_mode: {
      1: { ...check, weights: "secret", skills: { ...timing, private: "secret" } },
      2: { accepted: false, before: trials, after: trials, skills: { ...check, before: { ...trials, drills: 1 } } },
      3: { ...check, before: { ...trials, scored: "secret" } },
      4: check,
    },
  });
  write("validated.json", model);
  assert.ok(watcher.publish(true));
  assert.deepEqual(read().evaluation, {
    updated: time,
    byMode: [
      { size: 1, ...check, skills: timing },
      { size: 2, accepted: false, before: trials, after: trials },
    ],
  });
  assert.deepEqual(read().validated.byMode, byMode);
  assert.equal(read().driver, null);
  const updated = write("driver.json", { version: 1, pid, revision, by_mode, ...totals });
  write("matches.json", { ...summary, counts: { sim_comparisons: 73, sim_changes: 9 } });
  assert.ok(watcher.publish(true));
  assert.deepEqual(read().driver, { updated, active: true, current: true, ...totals, byMode });
  assert.equal(read().matches.simComparisons, 73);
  assert.equal(read().matches.simChanges, 9);
  assert.equal(watcher.publish(true), undefined);
  const promoted = "b".repeat(32);
  write("validated.json", { ...model, revision: promoted, private: "secret" });
  assert.ok(watcher.publish(true));
  assert.equal(read().driver.current, false);
  assert.equal(read().driver.active, true);
  write("driver.json", { version: 1, pid, revision: promoted, by_mode, ...totals, private: "secret" });
  assert.ok(watcher.publish(true));
  assert.equal(read().driver.current, true);
  write("batch.json", { version: 1, pid, ...progress, completed: 300 });
  assert.ok(watcher.publish(true));
  assert.equal(read().batch.completed, 300);
});

test("legacy driver reports, model changes and process exits do not require another driver write", (t) => {
  const { root, write } = setup(t);
  const pid = 45;
  const progress = { phase: "evaluating", size: 2, completed: 256, total: 768 };
  const updated = write("batch.json", { version: 1, pid, ...progress });
  const totals = { updates: 6, drills: 2 };
  write("driver.json", { version: 1, pid, ...totals, revision: "legacy" });
  let active = true;
  const get = practiceReader(root, (id) => id === pid && active);
  assert.equal(get().driver.current, false);
  assert.deepEqual(get().batch, { updated, ...progress });
  write("validated.json", { ...summary, counts: totals });
  assert.equal(get().driver.current, true);
  assert.equal(get().driver.active, true);
  assert.deepEqual(get().driver.byMode, [{ size: 1, ...totals }]);
  write("validated.json", { ...summary, counts: { ...totals, drills: 10 } });
  assert.equal(get().driver.current, false);
  write("validated.json", { ...summary, counts: { ...totals, updates: 100 } });
  assert.equal(get().driver.current, false);
  active = false;
  assert.equal(get().driver.active, false);
  assert.equal(get().batch, null);
});

test("malformed practice files do not block other panels or publish arbitrary data", (t) => {
  const { root, write, read } = setup(t);
  write("replays.json", "{");
  write("training.json", { ...summary, version: 2 });
  write("validated.json", { ...summary, values: "secret" });
  write("matches.json", { ...summary, counts: { drills: -1, updates: "secret", scored: 1 } });
  write("evaluation.json", { version: 1, accepted: true, before: trials, after: { ...trials, scored: "secret" } });
  write("driver.json", { version: 1, pid: process.pid, revision: "secret", drills: 2, updates: 6 });
  write("batch.json", { version: 1, pid: process.pid, phase: "training", size: 1, completed: 5, total: 3 });
  const watcher = observer({ root, companion: root, owner: "local", fit: () => null });
  watcher.publish(true);
  const practice = read();
  assert.deepEqual(practice.modes, []);
  assert.equal(practice.training, null);
  assert.equal(practice.validated, null);
  assert.equal(practice.evaluation, null);
  assert.equal(practice.driver, null);
  assert.equal(practice.batch, null);
  assert.equal(practice.matches.updates, 0);
  assert.equal(practice.matches.drills, 0);
  assert.equal(practice.matches.scored, 1);
});
