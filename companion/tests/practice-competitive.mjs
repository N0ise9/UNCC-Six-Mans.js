import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { drivingLevels } from "../../scripts/practice-academy.mjs";
import { competitiveSnapshot, competitiveTraining } from "../../scripts/practice-competitive.mjs";
import { competitiveCommands, listenForTraining, trainingCommands } from "../../scripts/study-controls.mjs";

function leagueReport() {
  const game = { games:4, draws:1, wins:2, losses:1, goalsFor:8, goalsAgainst:6, secret:"private" };
  const versus = { ...game, touchesFor:21, touchesAgainst:33, overtimes:2 };
  const mode = { self:{games:10,draws:0,goals:35,touches:230,overtimes:3},
    nexto:versus, champion:versus, history:versus };
  const games = { headToHead:game, candidateNexto:game, championNexto:game };
  const exam = { ...games, candidateUpdate:50, championUpdate:0, completed:36, total:72, promote:null,
    reason:"Comparing frozen drivers over complete games.", modes:{"1":games,"2":games,"3":games},
    seed:"private" };
  const lastExam = { ...exam, completed:72, candidateUpdate:20, promote:false,
    reason:"Champion retained. A mode regressed." };
  return { version:2, league:true, phase:"learning", pid:24, updatedAt:new Date().toISOString(),
    parentGeneration:16257, updates:68, championUpdate:0, historyUpdate:null, historyAcademyUpdate:1350,
    decisions:960000, fields:120, window:90, mode:2, waves:68, workers:12, promotions:0, sessions:1,
    moveUpdates:63, fieldSecondsPerSecond:1400.5, modes:{"1":mode,"2":mode,"3":mode},
    exam, lastExam, examHistory:[lastExam], private:"private" };
}

test("autonomous league reports preserve protected and live identities, separate finished results and hide secrets", () => {
  const row = leagueReport(), snapshot = competitiveSnapshot(row);
  const c = competitiveTraining(snapshot, false, true, pid => pid === 24);
  assert.equal(c.running,true);
  assert.equal(c.league,true);
  assert.equal(c.updates,68);
  assert.equal(c.championUpdate,0);
  assert.equal(c.historyAcademyUpdate,1350);
  assert.equal(c.fieldSecondsPerSecond,1400.5);
  assert.equal(c.modes[2].nexto.games,4);
  assert.equal(c.modes[1].self.goals,35);
  assert.equal(c.modes[1].self.wins,undefined);
  assert.equal(c.exam.candidateUpdate,50);
  assert.equal(c.exam.promote,null);
  assert.equal(c.exam.modes[3].headToHead.draws,1);
  assert.equal(c.lastExam.promote,false);
  assert.equal(c.examHistory[0].reason,"Champion retained. A mode regressed.");
  assert.equal(JSON.stringify(c).includes("private"),false);
  row.exam.promote=true;
  row.lastExam.reason="C:/private/log";
  row.modes[1].nexto.wins=12;
  const invalid = competitiveSnapshot(row).metrics;
  assert.equal(invalid.exam,null);
  assert.equal(invalid.modes,null);
  assert.equal(invalid.lastExam.reason,undefined);
  assert.equal(competitiveTraining(competitiveSnapshot(row),true,true,()=>true).stopping,true);
  assert.equal(competitiveSnapshot({ ...row, version:3 }),null);
});

test("earlier trainer snapshots support a safe stop without publishing obsolete drills", () => {
  const row = { version:1, pid:71, phase:"placement", updatedAt:new Date().toISOString(),
    parentGeneration:16257, skills:[{name:"old test"}], gpuPractice:{starts:2300} };
  const snapshot = competitiveSnapshot(row);
  assert.deepEqual(snapshot.metrics,{phase:row.phase,updatedAt:row.updatedAt,parentGeneration:16257});
  assert.equal(competitiveTraining(snapshot,false,true,pid=>pid===71).running,true);
  assert.equal(competitiveTraining(snapshot,false,true,()=>false).running,false);
  assert.equal(competitiveTraining(snapshot,true,true,()=>true).stopping,true);
  assert.equal(competitiveTraining(snapshot,false,true,()=>true,Date.now()+121000).running,false);
  assert.equal(competitiveSnapshot({...row,phase:"other"}),null);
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
