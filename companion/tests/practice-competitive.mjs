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

test("network search exports aggregate design results separately from the saved league", () => {
  const game = { games:4, wins:2, losses:1, draws:1, goalsFor:7, goalsAgainst:4, seed:"private" };
  const match = { games:12, wins:6, draws:3, losses:3, goalsFor:21, goalsAgainst:12,
    byMode:{ 1:game, 2:game, 3:game }, starts:"private" };
  const validation = { pitch:.37, yaw:.25, roll:.26, steer:.12, throttle:.1, buttons:.75, airSamples:145,
    pitchExtreme:.6, expectedExtreme:.14, file:"private" };
  const design = { name:"baseline", active:false, params:95438, updates:19, examples:11025, simSteps:180, seconds:77.45, latencyMs:.04,
    validation, match, drills:{ approaches:84, defense:14, recovery:10, attempts:"private" }, packet:"private" };
  const architecture = { version:1, stage:"assessment", cycle:1, rung:2, rungs:3, trained:28, validation:9,
    index:41, total:315, waves:5, target:12, skipped:4, champion:0, games:15, planned:36, incumbent:"motion",
    designs:[design, { ...design, name:"motion", active:true, validation:null, match:null, drills:null }],
    message:"Running mirrored games", cursor:"private", lastDecision:"Motion cleared confirmation.", epoch:4, peakVRAMMiB:1355,
    airLabels:7714, inverseEnabled:true, simulations:14,
    inverseValidation:{ validation:2035, mae:[.01,.02,.015], p95:[.03,.04,.07], weights:"private" } };
  const row = { ...leagueReport(), architecture };
  const project = () => competitiveSnapshot(row).metrics;
  const report = project();
  assert.equal(report.architecture.designs[0].match.byMode[1].goalsFor, 7);
  assert.equal(report.architecture.designs[0].match.games, 12);
  assert.equal(report.architecture.designs[0].validation.buttons, .75);
  assert.equal(report.architecture.designs[0].validation.pitchExtreme, .6);
  assert.equal(report.architecture.designs[0].validation.expectedExtreme, .14);
  assert.equal(report.architecture.designs[0].seconds, 77.45);
  assert.equal(report.architecture.designs[0].latencyMs, .04);
  assert.equal(report.architecture.designs[1].match, null);
  assert.equal(report.architecture.incumbent, "motion");
  assert.equal(report.architecture.message, "Running mirrored games");
  assert.equal(report.architecture.lastDecision, "Motion cleared confirmation.");
  assert.equal(report.architecture.peakVRAMMiB, 1355);
  assert.equal(report.architecture.epoch, 4);
  assert.equal(report.architecture.airLabels, 7714);
  assert.equal(report.architecture.inverseEnabled, true);
  assert.deepEqual(report.architecture.inverseValidation, { validation:2035, maxError:.02, maxP95:.07 });
  assert.equal(report.architecture.simulations, 14);
  architecture.trainingPerMinute=480;
  architecture.parallel=true;
  assert.equal(project().architecture.parallel, undefined);
  architecture.stage="confirmation";
  assert.equal(project().architecture.parallel, true);
  assert.equal(project().architecture.trainingPerMinute,480);
  architecture.waves=architecture.target;
  assert.equal(project().architecture.parallel, undefined);
  assert.equal(report.exam.completed, 36);
  assert.equal(JSON.stringify(report).includes("private"), false);
  game.wins++;
  design.drills.recovery = 19;
  validation.airSamples=0;
  validation.buttons=72;
  design.latencyMs=-1;
  design.seconds=Infinity;
  architecture.inverseValidation.mae[0]=Infinity;
  architecture.message="D:\\private\\file";
  architecture.designs.push(design, { ...design, name:"unknown" });
  const changed = project().architecture;
  assert.equal(changed.message, undefined);
  assert.equal(changed.inverseValidation, undefined);
  assert.equal(changed.designs.length, 2);
  const first=changed.designs[0];
  assert.equal(first.match, null);
  assert.equal(first.drills, null);
  assert.equal(first.validation.pitch, null);
  assert.equal(first.validation.pitchExtreme, null);
  assert.equal(first.latencyMs, null);
  assert.equal(first.seconds, null);
  assert.equal(first.validation.buttons, null);
  assert.equal(first.validation.steer, .12);
  architecture.rung=4;
  assert.equal(project().architecture, undefined);
  assert.equal(project().exam.completed, 36);
});

test("large network keeps mirrored games apart from confirmation while GPU practice continues", () => {
  const score = { games:2, wins:2, draws:0, losses:0, goalsFor:5, goalsAgainst:2 };
  const comparison = { ...score, byMode:{ 2:score }, seed:"private" };
  const match = { ...score, goalsFor:8, byMode:{ 1:{ ...score, goalsFor:8 } } };
  const design = { name:"large", active:true, params:4734838, updates:30, examples:20332, simSteps:1432, match };
  const simStats = { decisions:1432, optimized:2124, steps:30, regulation:6, handovers:2, finished:2,
    goals:19, touches:123, draws:1, duel:3, doubles:3, standard:2 };
  const architecture = { version:1, large:true, stage:"assessment", cycle:1, rung:1, rungs:1, trained:8,
    validation:1, index:9, total:109, skipped:0, waves:2, target:1024, champion:18, games:2, planned:12,
    parallel:true, comparison, designs:[design], incumbent:"large", simulations:8, candidate:106, offset:100,
    actorParams:4669045, history:32, regulationSeats:576, pendingRegulation:2,
    simStats:{ ...simStats, path:"private" } };
  const project = () => competitiveSnapshot({ ...leagueReport(), architecture }).metrics.architecture;
  const report = project();
  assert.equal(report.large, true);
  assert.equal(report.regulationSeats, 576);
  assert.equal(report.pendingRegulation, 2);
  architecture.pendingRegulation = 3;
  assert.equal(project().pendingRegulation, undefined);
  assert.equal(project().regulationSeats, undefined);
  assert.equal(report.parallel, true);
  assert.equal(report.history, 32);
  assert.equal(report.matchMemory, undefined);
  Object.assign(architecture, { memoryTimes:[2,8,25], matchMemory:true });
  assert.deepEqual(project().memoryTimes, [2,8,25]);
  assert.equal(project().matchMemory, true);
  architecture.memoryTimes = [2,8,25,"private"];
  assert.equal(project().matchMemory, undefined);
  assert.equal(project().memoryTimes, undefined);
  assert.equal(report.candidate, 106);
  assert.equal(report.learner, 108);
  assert.equal(report.actorParams, 4669045);
  assert.equal(report.designs[0].params, 4734838);
  const button = { presses:20, pressRecall:.1, releases:18, releaseRecall:.25 };
  design.validation = { airSamples:5, changes:{ games:2, axes:100, mae:.6, repeatMae:.8,
    buttons:{ jump:button, boost:button, handbrake:button, other:"private" } } };
  const changed = project().designs[0].validation.changes;
  assert.equal(changed.repeatMae,.8);
  assert.deepEqual(changed.buttons.jump,button);
  assert.equal(changed.buttons.other,undefined);
  assert.deepEqual(report.simStats, simStats);
  const transfer = { competitiveDecisions:321, competitiveGoals:8, explorationGoals:5,
    competitiveTouches:54, explorationTouches:36, playClips:3, playCommands:75, replayedEdges:12, matchedEdges:9 };
  architecture.simStats = { ...simStats, ...transfer, clip:"private" };
  assert.deepEqual(project().simStats, { ...simStats, ...transfer });
  for (const change of [{competitiveGoals:-1},{explorationGoals:12},{competitiveTouches:88},
    {explorationTouches:.5},{explorationGoals:undefined}]) {
    architecture.simStats = { ...simStats, ...transfer, ...change };
    assert.equal(project().simStats.competitiveGoals, undefined);
    assert.equal(project().simStats.explorationTouches, undefined);
    assert.equal(project().simStats.matchedEdges, 9);
  }
  for (const change of [{playCommands:2},{playClips:-1},{replayedEdges:226},{matchedEdges:13},{matchedEdges:NaN}]) {
    architecture.simStats = { ...simStats, ...transfer, ...change };
    assert.equal(project().simStats.matchedEdges, undefined);
    assert.equal(project().simStats.replayedEdges, undefined);
    assert.equal(project().simStats.competitiveGoals, 8);
  }
  architecture.simStats = { ...simStats, competitiveDecisions:1433 };
  assert.deepEqual(project().simStats, simStats);
  assert.deepEqual(report.comparison.byMode[2], score);
  assert.equal(report.designs[0].match, null);
  assert.equal(JSON.stringify(report).includes("private"), false);
  architecture.stage = "confirmation";
  assert.equal(project().designs[0].match.goalsFor, 8);
  assert.equal(project().comparison.goalsFor, 5);
  architecture.waves = architecture.target;
  architecture.actorParams = 5000000;
  architecture.simStats.draws = -1;
  architecture.comparison.wins = 4;
  assert.equal(project().parallel, undefined);
  assert.equal(project().actorParams, undefined);
  assert.equal(project().simStats.draws, undefined);
  assert.equal(project().comparison, null);
  architecture.designs.push({ ...design, name:"motion" });
  assert.equal(project(), undefined);
  architecture.designs.shift();
  assert.equal(project(), undefined);
});

test("the current learner exposes only its latest completed champion decisions", () => {
  const row = { candidateUpdate:600, championUpdate:420, promote:false, phase:"screen",
    headToHead:{ games:24, wins:8, losses:15, draws:1, goalsFor:20, goalsAgainst:41 },
    activeSeconds:231, reason:"Champion retained." };
  const promoted = { ...row, candidateUpdate:720, phase:"confirmation", promote:true,
    headToHead:{ games:72, wins:47, draws:0, losses:25, goalsFor:92, goalsAgainst:70 },
    reason:"Promoted." };
  const architecture = { version:1, large:true, independentNexto:true, cycle:1, rung:1, rungs:1,
    trained:120, validation:5, index:125, total:290, skipped:0, waves:5, target:1024, champion:720,
    stage:"confirmation", games:3, planned:24, challengedChampion:720, candidate:900, offset:800,
    designs:[{ name:"large", active:true, params:100, updates:32, examples:25000, simSteps:490 }] };
  const history = championHistory => competitiveSnapshot({ ...leagueReport(),
    architecture:{ ...architecture, championHistory } }).metrics.architecture.championHistory;
  assert.deepEqual(history([{ ...row, private:"private", headToHead:{ ...row.headToHead, seed:81 } },
    { ...promoted, candidateNexto:{ private:"private" } }, row]), [promoted, row]);
  assert.equal(history([null, { ...row, promote:null }, { ...row, candidateUpdate:900 },
    { ...row, candidateUpdate:921 }, { ...promoted, phase:"benchmark" }]), undefined);
  assert.equal(history([{ ...row, phase:"confirmation" },{ ...row, promote:true },
    { ...row, headToHead:{ ...row.headToHead, wins:9 } }]), undefined);
  const [clean] = history([{ ...row, reason:"private/file", activeSeconds:-1 }]);
  assert.equal(clean.reason, undefined);
  assert.equal(clean.activeSeconds, undefined);
  assert.equal(history(Array.from({length:7},(_,i)=>({ ...row, candidateUpdate:600-i }))).length, 5);
});

test("large champion qualification and the independent Nexto benchmark keep separate scores", () => {
  function games(counts, win = true) {
    const game = n => ({ games:n, wins:win ? n : 0, draws:0, losses:win ? 0 : n,
      goalsFor:win ? n : 0, goalsAgainst:win ? 0 : n });
    return { ...game(counts.reduce((a,b) => a+b, 0)), seed:"private",
      byMode:Object.fromEntries(counts.map((count,i) => [i+1, { ...game(count), packet:"private" }])) };
  }
  const design = { name:"large", active:true, params:100, updates:24, examples:129, simSteps:108,
    match:games([3,2,1]) };
  const s = { version:1, large:true, independentNexto:true, cycle:1, rung:1, rungs:1, trained:8,
    validation:1, index:9, total:109, skipped:0, waves:2, target:1024, champion:18, parallel:true,
    stage:"confirmation", games:6, planned:24, challengedChampion:18, candidate:106, offset:100,
    designs:[design], comparison:games([4,4,4]), nexto:games([4,4,4],false) };
  const project = () => competitiveSnapshot({ ...leagueReport(), architecture:s }).metrics.architecture;
  const screen = project();
  assert.equal(screen.independentNexto, true);
  assert.equal(screen.games, 6);
  assert.equal(screen.planned, 24);
  assert.equal(screen.designs[0].match.wins, 6);
  assert.equal(screen.nexto, null);
  assert.equal(screen.comparison, undefined);
  assert.equal(screen.challengedChampion, 18);
  Object.assign(s, { games:36, planned:72 });
  design.match = games([12,12,12]);
  assert.equal(project().designs[0].match.games, 36);

  // Promotion takes effect before Nexto. The result still identifies the old champion.
  Object.assign(s, { stage:"assessment", games:3, planned:12, champion:106, nexto:games([1,2,0],false) });
  design.match = games([24,24,24]);
  const benchmark = project();
  assert.equal(benchmark.champion, 106);
  assert.equal(benchmark.challengedChampion, 18);
  assert.equal(benchmark.designs[0].match.wins, 72);
  assert.equal(benchmark.nexto.losses, 3);
  assert.equal(benchmark.nexto.byMode[2].losses, 2);
  assert.equal(benchmark.comparison, undefined);
  assert.equal(JSON.stringify(benchmark).includes("private"), false);
  Object.assign(s, { stage:"practice", games:0, planned:0 });
  assert.equal(project().nexto, null);
  s.nextoUnavailable = true;
  assert.equal(project().nextoUnavailable, true);
  assert.equal(project().nexto.losses, 3);
  s.nextoUnavailable = false;
  s.nexto = games([4,4,4],false);
  assert.equal(project().nexto.losses, 12);
  assert.equal(project().nextoUnavailable, undefined);

  s.nexto = games([5,4,3],false);
  assert.equal(project().nexto, null);
  s.nexto = games([4,4,4],false);
  s.nexto.byMode[2].losses--;
  assert.equal(project().nexto, null);
  assert.equal(project().designs[0].match.games, 72);
  s.challengedChampion = s.candidate;
  assert.equal(project().challengedChampion, undefined);
  Object.assign(s, { stage:"confirmation", games:3, planned:24, champion:18 });
  assert.equal(project().designs[0].match, null);
  Object.assign(s, { games:40, planned:144 });
  assert.equal(project().planned, 0);
  assert.equal(project().designs[0].match, null);
  assert.equal(project().learner, 108);
});

test("learning history projects only bounded aggregate scores and exact generations", () => {
  const design = {name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320};
  const progress = {version:1, interval:100, games:9, keys:["private"], pending:310, next:410,
    rows:[{trained:210, values:{defense:5, jump:.25, boostPrecision:.7, source:"private", steer:.18,
      handbrakeRecall:.03, recovery:0, forecast100:.2, forecast250:2, positioning:25, roll:-1}},
      {trained:310, values:{buttons:.8, approaches:120, steer:.16, private:45}}],
    best:{defense:{trained:210,value:5, id:"private"}, steer:{trained:310,value:.16},
      recovery:{trained:400,value:13}, jump:{trained:310,value:9}, path:"private"}};
  const architecture = {version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:316,
    validation:20, index:336, total:500, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    offset:300, designs:[design], progress};
  const snapshot = () => competitiveSnapshot({...leagueReport(), architecture}).metrics.architecture;
  const read = snapshot().progress;
  assert.deepEqual(read.rows[0].values, {defense:5, jump:.25, boostPrecision:.7, steer:.18,
    handbrakeRecall:.03, recovery:0, forecast100:.2});
  assert.deepEqual(read.best, {defense:{trained:210,value:5}, steer:{trained:310,value:.16}});
  assert.equal(read.pending, 310);
  assert.equal(read.next, 410);
  assert.equal(JSON.stringify(read).includes("private"), false);
  progress.secondJump = {games:9,trained:310,known:14,matched:10,wrong:1,missed:3,presses:25,
    waits:70,falseBack:2,falsePress:8,directional:9,neutral:5,matchedDirectional:6,matchedNeutral:4,
    wrongBack:1,source:"private"};
  Object.assign(progress.rows[1].values, {dodge:.66,backError:.03,quickApproach:73,quickRecovery:19});
  architecture.simStats = {reviewAir:90,learnedAir:8,reviewGround:40,learnedGround:1,
    reviewCommands:13,reviewSteps:4,reviewDiverged:0};
  const updated = snapshot();
  assert.equal(updated.progress.secondJump.known, 14);
  assert.equal(updated.progress.rows[1].values.dodge, .66);
  assert.equal(updated.progress.rows[1].values.backError, .03);
  assert.equal(updated.progress.rows[1].values.quickApproach, 73);
  assert.equal(updated.progress.rows[1].values.quickRecovery, undefined);
  assert.equal(updated.simStats.learnedAir, 8);
  assert.equal(JSON.stringify(updated.progress).includes("private"), false);
  progress.secondJump.missed++;
  architecture.simStats.learnedGround = 41;
  assert.equal(snapshot().progress.secondJump, undefined);
  assert.equal(snapshot().simStats.learnedAir, undefined);
  for (const bad of [210, 207, 317]) {
    progress.rows[1].trained = bad;
    assert.equal(snapshot().progress, undefined);
    assert.equal(snapshot().learner, 616);
  }
  progress.rows = Array(161).fill(progress.rows[0]);
  assert.equal(snapshot().progress, undefined);
});

test("teamwork keeps training fields separate from held-out partner counts and never exposes raw scenarios", () => {
  const design = {name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320};
  const counts = {rotation:[10,30], cover:[9,10], spacing:[8,10], passing:[0,0], receiving:[2,4],
    transition:[1,1], discipline:[5,5], aerial:[1,4], private:7};
  const run = {fields:64, counts, replay:"private"};
  const partners = {aggressive:run, passive:run, erratic:run, nexto:run, champion:run};
  const practice = {batches:3, fields:192, optimized:14000, byMode:{2:64,3:128},
    byPartner:{champion:64,erratic:64,nexto:64,private:2},aerials:{launches:271,high:80,frames:2411,file:"private"},
    passes:{passes:18,frames:266,file:"private"}};
  const teamwork = {version:1, practice, history:[{update:520,modes:{2:partners,3:partners}}], issue:"D:/private"};
  const architecture = {version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:316,
    validation:20, index:336, total:500, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    offset:300, designs:[design], teamwork};
  const project = () => competitiveSnapshot({...leagueReport(),architecture}).metrics.architecture.teamwork;
  const read = project();
  assert.equal(read.issue,true);
  assert.equal(read.practice.byPartner.champion,64);
  assert.deepEqual(read.practice.aerials,{launches:271,high:80,frames:2411});
  assert.deepEqual(read.practice.passes,{passes:18,frames:266});
  assert.equal(read.history[0].modes[3].champion,undefined);
  assert.deepEqual(read.history[0].modes[2].nexto.counts.aerial,[1,4]);
  assert.deepEqual(read.history[0].modes[3].passive.counts.passing,[0,0]);
  assert.equal(read.history[0].criteria,1);
  assert.equal(read.practice.outcomes,undefined);
  assert.equal(JSON.stringify(read).includes("private"),false);
  teamwork.history.push({...teamwork.history[0],update:600,criteria:2});
  Object.assign(practice.passes,{rotations:11,rotationFrames:36});
  const outcomes = practice.outcomes = {criteria:2,batches:1,fields:64,
    counts:{...counts,rotation:[1,13],passing:[3,5]},state:"private"};
  const revised = project();
  assert.deepEqual(revised.history.map(x=>x.criteria),[1,2]);
  assert.deepEqual(revised.practice.passes,{passes:18,frames:266,rotations:11,rotationFrames:36});
  assert.deepEqual(revised.practice.outcomes.counts.rotation,[1,13]);
  assert.deepEqual(revised.history[1].modes[2].nexto.counts.rotation,[10,30]);
  assert.equal(revised.practice.outcomes.fields,64);
  assert.equal(JSON.stringify(revised).includes("private"),false);
  for (const bad of [{criteria:0},{batches:4},{fields:193},{counts:{...counts,passing:[3,2]}},
                     {counts:{...counts,receiving:[0,65]}},{counts:{...counts,aerial:undefined}}]) {
    practice.outcomes = {...outcomes,...bad};
    assert.equal(project().practice.outcomes,undefined);
    assert.equal(project().history.length,2);
  }
  practice.passes.rotationFrames = -5;
  assert.deepEqual(project().practice.passes,{passes:18,frames:266});
  teamwork.history.pop();
  delete practice.outcomes;
  delete partners.nexto;
  delete counts.aerial;
  practice.aerials.high=272;
  assert.equal(project().practice.aerials,undefined);
  assert.deepEqual(project().history[0].modes[2].passive.counts.aerial,[0,0]);
  const saved = structuredClone(teamwork);
  for (const bad of [[2,1],[0,65],[0,-1],[.2,1],[1,1,1],[0,"private"],null]){
    counts.passing=bad;
    assert.equal(project(),undefined);
  }
  for (const change of [
    {history:[{...saved.history[0],update:617}]}, {history:[saved.history[0],saved.history[0]]},
    {history:[{...saved.history[0],criteria:null}]}, {history:[{...saved.history[0],criteria:1.5}]},
    {history:[{update:516,modes:{2:saved.history[0].modes[2]}}]},
    {practice:{...saved.practice,fields:128}}, {history:Array(13).fill(saved.history[0])}
  ]) {
    architecture.teamwork={...saved,...change};
    assert.equal(project(),undefined);
  }
  architecture.teamwork={...saved,history:[]};
  assert.deepEqual(project().history,[]);
});

test("adaptive learning projects aggregate status without teacher packets or development inputs", () => {
  const learning = {version:1, rate:.00001, scale:1.05, next:400, mentored:9, keys:["private"],
    retention:{version:1, stored:460, reviewed:1800, rehearsals:12, modes:{1:200,2:110,3:150},banks:"private"},
    contenders:{version:1, count:1, latest:550, best:{2:550, driver:"private"}, source:"private"},
    stability:{version:1,checks:5,stable:4,smoothed:.72,score:.73,reason:"plateau",history:["private"]}};
  const architecture = {version:1,large:true,stage:"practice",cycle:1,rung:1,rungs:1,trained:340,offset:360,
    validation:20,index:360,total:500,skipped:0,waves:5,target:512,champion:18,games:0,planned:0,learning,
    designs:[{name:"large",active:true,params:100,updates:22,examples:5401,simSteps:320}]};
  const project = () => competitiveSnapshot({...leagueReport(),architecture}).metrics.architecture.learning;
  assert.deepEqual(project().best, {"2":550});
  assert.deepEqual(project().modes, [200,110,150]);
  assert.equal(project().reason, "plateau");
  assert.equal(JSON.stringify(project()).includes("private"),false);
  learning.scale=1.5;
  assert.equal(project(),undefined);
  learning.scale=.6;
  learning.retention.stored++;
  assert.equal(project(),undefined);
});

test("world forecasts expose only paired held-out comparisons and aggregate learning counts", () => {
  const architecture = {version:1,large:true,stage:"practice",cycle:1,rung:1,rungs:1,trained:340,offset:360,
    validation:20,index:360,total:500,skipped:0,waves:5,target:512,champion:18,games:0,planned:0,
    designs:[{name:"large",active:true,params:100,updates:22,examples:5401,simSteps:320}]};
  const snapshot = () => competitiveSnapshot({...leagueReport(),architecture}).metrics.architecture;
  const project = () => snapshot().world;
  assert.equal(project(),undefined);
  const empty = {version:1,updates:0,replaySamples:0,simulationSamples:0,trainingGroups:0,transfers:0,
    replay:null,alternatives:null};
  architecture.world = {...empty, weights:"private"};
  assert.deepEqual(project(),empty);
  const horizons = [400,1000,2000].map(ms => ({ms,samples:128,ball:237.1,ballBase:267.6,car:81,carBase:106,
    touches:67,touch:0,touchBase:1.1}));
  const replay = {batches:3,pairs:0,correct:0,horizons};
  const alternatives = {...replay,batches:2,pairs:36,correct:28.5};
  const world = architecture.world = {...empty, updates:95,replaySamples:1024,simulationSamples:512,
    trainingGroups:6,transfers:31,replay:{...replay,source:"private",pairs:12,correct:8},
    alternatives:{...alternatives,records:"private",horizons:horizons.map(h=>({...h,path:"private"})).reverse()}};
  assert.deepEqual(project().replay,replay);
  assert.deepEqual(project().alternatives,alternatives);
  assert.equal(JSON.stringify(project()).includes("private"),false);
  const noSamples={samples:0,ball:null,action:null,base:null};
  const metric={samples:18,ball:110.5,action:137.9,base:121.7};
  const ballForecast={version:1,updates:127,batches:4,horizons:[400,1000,2000].map(ms=>({
    ms,flight:{...metric,ball:0},rebound:metric,self:metric,ally:noSamples,rival:metric,unknown:noSamples}))};
  world.ballForecast={...ballForecast,weights:"private",horizons:ballForecast.horizons.map(h=>({
    ...h,path:"private",self:{...metric,controls:"private"}})).reverse()};
  assert.deepEqual(project().ballForecast,ballForecast);
  for(const change of [{version:0},{updates:-1},{batches:65},{batches:0},{horizons:[]},
    {horizons:ballForecast.horizons.map(h=>({...h,ms:400}))},
    ...[{samples:0},{samples:1.25},{action:NaN},{ball:-1},{base:"private"}].map(bad=>({
      horizons:ballForecast.horizons.map(h=>({...h,rival:{...metric,...bad}}))}))]){
    world.ballForecast={...ballForecast,...change};
    assert.equal(project().ballForecast,undefined);
    assert.deepEqual(project().replay,replay);
  }
  world.ballForecast={version:1,updates:0,batches:0,horizons:[]};
  assert.deepEqual(project().ballForecast,world.ballForecast);
  delete world.ballForecast;
  const interactions={version:1,updates:201,samples:17200,batches:2,trust:[0,.3,1],
    horizons:horizons.map(({ms})=>({ms,samples:77,hits:25,first:.34,base:.42,
      velocity:378,velocityBase:666,ball:181,ballBase:220,ballRaw:165,
      behaviors:Array.from({length:5},()=>({samples:323,positive:40,brier:.09,base:.13}))}))};
  world.interactions=structuredClone(interactions);
  world.interactions.keys=world.interactions.horizons[1].behaviors[1].private="private";
  world.interactions.horizons.reverse();
  assert.deepEqual(project().interactions,interactions);
  for(const change of [
    r=>r.version=2,r=>r.samples=-1,r=>r.batches=65,r=>r.horizons[1].ms=400,
    r=>r.horizons[2].first=2.1,r=>r.horizons[0].velocityBase=-1,r=>r.horizons[0].hits=78,
    r=>r.horizons[2].behaviors[0].positive=324,r=>r.horizons[1].behaviors[0].brier=1.1,
    r=>r.horizons[2].behaviors.pop(),r=>r.horizons[0].behaviors[2]=null,
  ]){
    world.interactions=structuredClone(interactions);
    change(world.interactions);
    assert.equal(project().interactions,undefined,String(change));
    assert.equal(project().updates,95);
  }
  world.interactions={...interactions,trust:[1.1,0,0]};
  assert.equal(project().interactions.trust,undefined);
  delete world.interactions;
  const simulated=[1000,2000,3000,4000].map(ms=>({ms,samples:98,ball:190,ballBase:240,car:130,carBase:160,
    first:.2,second:.3,possession:.38,goal:.01,goals:1,opponent:.55}));
  const tactical={version:1,updates:120,replaySamples:2100,simulationSamples:875,goals:3,transfers:32,
    validation:{batches:2,horizons:simulated.map(h=>({...h,goal:null,goals:0}))},
    simulation:{batches:3,horizons:simulated}};
  world.tactics=structuredClone(tactical);
  world.tactics.simulation.horizons[0].replay=world.tactics.file="private";
  assert.deepEqual(project().tactics,tactical);
  for(const change of [v=>v.version=2,v=>v.validation.batches=-1,v=>v.transfers=.2,
    v=>v.simulation.horizons[2].goal=-1,v=>v.validation.horizons[1].ms=0,v=>v.validation.horizons.pop()]){
    world.tactics=structuredClone(tactical);
    change(world.tactics);
    assert.equal(project().tactics,undefined,String(change));
  }
  delete world.tactics;
  const planner={version:1,updates:63,groups:400,ready:true,forecastUpdates:100,minUpdates:32,minGroups:256,
    calibration:[400,1000,2000].map(ms=>({ms,samples:20,ball:114,ballError:105,car:85,carError:75,
      others:32,other:130,otherError:120,otherBase:160}))};
  const audit={version:1,origins:37,changed:33,won:18,tied:5,lost:10};
  world.planner={...planner,weights:"private",calibration:planner.calibration.map(c=>({...c,file:"private"})).reverse()};
  world.shadow=world.previousShadow={...audit,file:"private"};
  world.reviewSince=422;
  assert.equal(project().reviewSince,422);
  delete world.reviewSince;
  assert.deepEqual(project().planner,planner);
  assert.deepEqual(project().shadow,audit);
  assert.deepEqual(project().previousShadow,audit);
  const ground={training:14,origins:2,changed:1,won:1,tied:0,lost:0,rejected:13,better:4,equal:6,worse:3,missed:1,regret:.73};
  const aerial={training:6,origins:1,changed:0,won:0,tied:0,lost:0,rejected:7,better:0,equal:2,worse:5,missed:0,regret:0};
  const defense={training:6,origins:0,changed:0,won:0,tied:0,lost:0,rejected:0,better:0,equal:0,worse:0,missed:0,regret:0};
  const review={version:1,ground,aerial,defense};
  world.review={...review,unverified:"private",ground:{...ground,controller:"private"}};
  assert.deepEqual(project().review,review);
  for(const bad of [
    {version:2},{ground:null},{defense:{...defense,regret:1}}, {aerial:{...aerial,missed:1}},
    ...[{training:-1},{training:1.5},{won:0},{lost:1},{equal:7},{missed:2},{rejected:14,worse:4},
       {regret:0},{regret:-.01},{regret:NaN},{regret:Infinity}].map(invalid=>({ground:{...ground,...invalid}})),
  ]){
    world.review={...review,...bad};
    assert.equal(project().review,undefined);
    assert.deepEqual(project().shadow,audit);
  }
  world.shadow={...audit,won:0};
  assert.equal(project().shadow,undefined);
  world.planner.calibration[1].otherError=-1;
  assert.equal(project().planner.calibration[1].other,null);
  world.planner.calibration[0].ms=400;
  assert.deepEqual(project().planner.calibration,[]);
  world.planner.ready=3;
  assert.equal(project().planner,undefined);
  const scores = world.alternatives;
  scores.horizons[0].samples=0;
  scores.horizons[0].touches=0;
  assert.deepEqual(project().alternatives.horizons[2],{ms:2000,samples:0,ball:null,ballBase:null,car:null,
    carBase:null,touches:0,touch:null,touchBase:null});
  Object.assign(scores.horizons[1],{ball:Infinity,touchBase:2.1,car:-1});
  assert.deepEqual(project().alternatives.horizons[1],{ms:1000,samples:128,ball:null,ballBase:null,car:null,
    carBase:null,touches:67,touch:null,touchBase:null});
  for (const n of [36.5,1.2,-1,NaN]) {
    scores.correct=n;
    assert.equal(project().alternatives.pairs,0);
  }
  scores.batches=65;
  assert.equal(project().alternatives,null);
  scores.batches=2;
  scores.horizons[0].ms=400;
  assert.equal(project().alternatives,null);
  assert.deepEqual(project().replay,replay);
  for (const change of [{version:2},{updates:1.2},{simulationSamples:-1},{transfers:"private"},{transfers:96}]) {
    architecture.world = {...world,...change};
    assert.equal(project(),undefined);
    assert.equal(snapshot().learner,700);
  }
});

test("adaptive practice projects only valid training totals and the next 16 starts", () => {
  const world = { version:1, updates:50, replaySamples:180, simulationSamples:520, trainingGroups:6, transfers:3 };
  const architecture = { version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:20, offset:360,
    validation:4, index:24, total:500, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    designs:[{ name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320 }], world };
  const read = () => competitiveSnapshot({ ...leagueReport(), architecture }).metrics.architecture.world;
  assert.equal(read().adaptive, undefined);
  const skill = { slots:2, trials:16, hits:6, rate:.5, trend:0, stalled:false };
  const skills = { defense:{...skill,slots:4,trials:32,hits:15,trend:-.18,stalled:true},
    recovery:skill,boost:skill,powerslide:{...skill,trials:0,hits:0,rate:null,trend:null},
    aerial:skill,attack:{...skill,slots:4,trials:48,trend:.5} };
  const defense = { controlled:15, emergency:7, rebound:6, miss:4 };
  const data = { version:1, batches:2, updates:5, skills, defense };
  world.adaptive = { ...data, name:"private", defense:{...defense,replay:"private"},
    skills:{...skills,extra:"private",attack:{...skills.attack,inputs:["private"]}} };
  assert.deepEqual(read().adaptive, data);
  for (const change of [{version:2},{batches:1},{updates:-1},{skills:null},{defense:{...defense,rebound:7}},
    {defense:{...defense,controlled:16,emergency:6}},{skills:{...skills,attack:null}},
    ...[{slots:1},{trials:4},{hits:17},{hits:-1},{rate:1.1},{trend:-1.1},{trend:NaN},{stalled:"private"}]
      .map(bad => ({skills:{...skills,boost:{...skill,...bad}}}))]) {
    world.adaptive = {...data,...change};
    assert.equal(read().adaptive, undefined);
    assert.equal(read().updates, 50);
  }
});

test("planner impact keeps real replay threats, generated shots and paired goal counts distinct", () => {
  const blank = { training:0, origins:0, changed:0, won:0, lost:0, tied:0,
    rejected:0, better:0, equal:0, worse:0, missed:0, regret:0 };
  const replayDefense = { ...blank, training:19, origins:7, changed:4, won:3, lost:1,
    rejected:45, better:11, equal:29, worse:5, missed:1, regret:17.3 };
  const zero = { origins:0, changed:0, gain:0, loss:0, goalsFor:0, goalsAgainst:0, driverFor:0, driverAgainst:0,
    created:0, lost:0, prevented:0, conceded:0, avoidable:0 };
  const scores = { origins:5, changed:3, gain:5.7, loss:7, goalsFor:1, goalsAgainst:2, driverFor:0, driverAgainst:3,
    created:1, lost:0, prevented:2, conceded:1, avoidable:2 };
  const impact = { ground:zero, aerial:zero, defense:zero, replayDefense:scores };
  const review = { version:1, ground:blank, aerial:blank, defense:blank, replayDefense, impact };
  const responses = [400,1000,2000].map(ms => ({ ms, pairs:18, correct:12.5, error:111, base:120 }));
  const contact = [400,1000,2000].map(ms => ({ ms, samples:56, hits:4, touch:.2, touchBase:.3,
    timing:73, timingBase:74, velocity:0, velocityBase:270, path:327, pathBase:337 }));
  const withPrivate = rows => rows.map(h => ({ ...h, replay:"private" })).reverse();
  const world = { version:1, updates:50, replaySamples:180, simulationSamples:520, trainingGroups:6, transfers:3,
    planner:{version:1, updates:10, groups:67, ready:false, forecastUpdates:8, responses:withPrivate(responses)},
    impact:{ replay:withPrivate(contact), matched:[], path:"private" },
    review:{ ...review, replayDefense:{ ...replayDefense, file:"private" },
      impact:{ ...impact, replayDefense:{ ...scores, controls:"private" }, another:"private" } } };
  const architecture = { version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:20, offset:360,
    validation:4, index:24, total:500, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    designs:[{ name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320 }], world };
  const read = () => competitiveSnapshot({ ...leagueReport(), architecture }).metrics.architecture.world;
  assert.deepEqual(read().review, review);
  assert.deepEqual(read().impact, { replay:contact, matched:[] });
  assert.deepEqual(read().planner.responses, responses);
  assert.ok(!JSON.stringify(read()).includes("private"));
  const lessons = { attack:12, defense:7, generated:14, updates:3, uses:18 };
  world.lessons = { ...lessons, inputs:"private" };
  Object.assign(world.review, {replayAttack:blank, replayPressure:blank});
  Object.assign(world.review.impact, {replayAttack:zero, replayPressure:zero});
  assert.deepEqual(read().lessons, lessons);
  assert.deepEqual(read().review.replayAttack, blank);
  assert.deepEqual(read().review.impact.replayPressure, zero);
  world.lessons.uses = 9;
  assert.equal(read().lessons, undefined);
  assert.equal(read().sequences, undefined);
  const sequences = {groups:80, attack:13, defense:7, ticks:750, updates:9, uses:27, trainedTicks:960,
    horizonMs:6400, maxMs:4000, hz:15};
  world.sequences = {...sequences, controls:"private", clips:["private"]};
  assert.deepEqual(read().sequences, sequences);
  for (const change of [{groups:19},{attack:1.5},{defense:-1},{hz:0},{ticks:299},{ticks:1201},
    {uses:8},{updates:0},{trainedTicks:404},{trainedTicks:1621},{maxMs:7000},{horizonMs:"private"}]) {
    world.sequences = {...sequences,...change};
    assert.equal(read().sequences, undefined);
    assert.deepEqual(read().review.replayDefense, replayDefense);
  }
  for (const change of [{ gain:-.1 }, { loss:Infinity }, { origins:7 }, { changed:5 }, { changed:0 },
    { goalsFor:2 }, { goalsAgainst:1 }, { driverFor:1 }, { driverAgainst:4 }, { prevented:1.5 },
    { created:2,lost:1 }, { avoidable:0 }, { avoidable:3 }]) {
    world.review.impact.replayDefense = { ...scores, ...change };
    assert.equal(read().review.impact, undefined);
    assert.deepEqual(read().review.replayDefense, replayDefense);
  }
  world.review.replayDefense = { ...replayDefense, changed:8 };
  assert.equal(read().review, undefined);
  world.impact.matched = withPrivate(contact);
  Object.assign(world.impact.matched[0], { hits:0 });
  Object.assign(world.impact.matched[1], { pathBase:-1, timingBase:1001, velocity:Infinity });
  Object.assign(world.impact.matched[2], { touchBase:2.1 });
  const [early, mid, end] = read().impact.matched;
  assert.equal(early.touch, null);
  assert.equal(early.timing, 73);
  assert.deepEqual([mid.path,mid.timing,mid.velocityBase], [null,null,null]);
  assert.deepEqual([end.touch,end.path,end.velocity,end.timing], [.2,null,null,null]);
  world.impact.matched[1].hits = 57;
  assert.deepEqual(read().impact.matched, []);
  assert.deepEqual(read().impact.replay, contact);
  world.impact.replay[1].ms = 400;
  assert.deepEqual(read().impact.replay, []);
  const rows = world.planner.responses;
  Object.assign(rows[0], { pairs:0, correct:0 });
  rows[1].base = -1;
  assert.deepEqual(read().planner.responses, [responses[0], {...responses[1],error:null,base:null},
    {ms:2000,pairs:0,correct:0,error:null,base:null}]);
  for (const correct of [18.5, 1.2, NaN, -1, "private"]) {
    rows[1].correct = correct;
    assert.deepEqual(read().planner.responses, []);
  }
});

test("planning separates held-out starts and forecast errors from simulation outcomes", () => {
  const event = { presses:12, matched:5, predicted:8, late:3 };
  const planning = { version:1, mix:[35,35,20,10], focus:"air", replay:21, regulation:7,
    alternatives:4, targeted:2, unavailable:0, groups:12, observed:9, contrasts:3, diverged:10,
    opportunities:8, attempts:6, completed:4, retained:3, pressureAttempts:3, pressureCompleted:2, better:21 };
  const validation = { games:3, timing:{ jump:event, boost:event, handbrake:event },
    horizons:[100,250,500,1000,3000].map(ms => ({ ms, count:1024, brier:.1, base:.12 })) };
  const design = { name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320,
    validation:{ airSamples:20, planning:{ ...validation, source:"private",
      timing:{ ...validation.timing, jump:{ ...event, file:"private" }, path:"private" },
      horizons:validation.horizons.map(h => ({ ...h, id:"private" })).reverse() } } };
  const architecture = { version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:32,
    validation:20, index:52, total:100, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    designs:[design], planning:{ ...planning, inputs:"private" } };
  const project = () => competitiveSnapshot({ ...leagueReport(), architecture }).metrics.architecture;
  const read = () => project().designs[0].validation;
  assert.deepEqual(project().planning, planning);
  architecture.planning = {...planning, observed:7, replayDefense:2};
  assert.deepEqual(project().planning, architecture.planning);
  Object.assign(architecture.planning, {observed:4, replayAttack:2, replayPressure:1});
  assert.deepEqual(project().planning, architecture.planning);
  for (const replayDefense of [-1, 1, 2.5, null, "private"]) {
    architecture.planning.replayDefense = replayDefense;
    const measured = project().planning;
    for (const k of ["observed","contrasts","replayDefense"]) assert.equal(measured[k], undefined);
  }
  architecture.planning = {...planning, inputs:"private"};
  assert.deepEqual(read().planning, validation);
  assert.equal(JSON.stringify(project()).includes("private"), false);
  const measured = design.validation.planning;
  measured.channelGames = 1;
  measured.channels = Array.from({length:48}, () => ({samples:42, positives:3, brier:.08, base:.1, private:1}));
  assert.equal(read().planning.channels.length,48);
  assert.equal(read().planning.channels[3].private,undefined);
  measured.channels[4].positives=43;
  assert.equal(read().planning.channels,undefined);
  delete measured.channels;
  delete measured.channelGames;
  measured.timing.jump.retry = { trials:6, withPlayer:3, withNorm:1, private:"omit" };
  assert.deepEqual(read().planning.timing.jump.retry,{trials:6,withPlayer:3,withNorm:1});
  measured.window = {jump:{presses:11,exact:4,early:1,after:1,private:"omit"}};
  assert.deepEqual(read().planning.window, {jump:{presses:11,exact:4,early:1,after:1}});
  measured.window.jump.after=2;
  assert.equal(read().planning.window,undefined);
  measured.window.jump.after=1;
  measured.window.jump.early=7;
  assert.equal(read().planning.window,undefined);
  for (const invalid of [{trials:8}, {withPlayer:4}, {withNorm:7}, {trials:0}]) {
    measured.timing.jump.retry = { trials:6, withPlayer:3, withNorm:1, ...invalid };
    assert.equal(read().planning.timing.jump.retry, undefined);
  }
  measured.horizons[0].count = 0;
  assert.deepEqual(read().planning.horizons.at(-1), { ms:3000, count:0, brier:null, base:null });
  measured.horizons[0].ms = 100;
  assert.equal(read().planning, undefined);
  measured.horizons[0].ms = 3000;
  measured.horizons[1].brier = 1.1;
  assert.equal(read().planning, undefined);
  measured.horizons[1].brier = .1;
  measured.timing.jump.predicted = 4;
  assert.equal(read().planning, undefined);
  measured.timing.jump.predicted = 5;
  measured.timing.jump.late = 8;
  assert.equal(read().planning, undefined);
  assert.equal(read().airSamples,20);
  assert.deepEqual(project().planning, planning);
  architecture.planning.focus = "private";
  assert.equal(project().planning.focus, null);
  for (const change of [{ version:2 }, { mix:[40,35,20,10] }, { opportunities:49 }, { retained:5 },
    { completed:7 }, { pressureCompleted:4 }, { pressureAttempts:7 }, { better:49 }, { diverged:13 }]) {
    architecture.planning = { ...planning, ...change };
    assert.equal(project().planning, undefined);
    assert.equal(project().trained,32);
  }
});

test("champion checks expose only verified replay control and kickoff totals", () => {
  const row = leagueReport(), read = () => competitiveSnapshot(row).metrics.exam.handoff;
  assert.equal(read(), undefined);
  const data = row.exam.handoff = { decisions:64, midpoints:30, maxAnalogError:.000004, buttonDifferences:0,
    private:"private", kickoffs:{ attempts:22, contested:12, direct:[-256,0] } };
  assert.deepEqual(read(), { decisions:64, midpoints:30, maxAnalogError:.000004, buttonDifferences:0,
    directSpawns:2, attempts:22, contested:12 });
  data.kickoffs.direct=[0,0];
  assert.equal(read(), undefined);
  data.kickoffs.direct=[];
  data.maxAnalogError=NaN;
  assert.equal(read(), undefined);
  data.decisions=0;
  assert.deepEqual(read(), { decisions:0, directSpawns:0, attempts:22, contested:12 });
});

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

test("replay study separates optimizer passes, hides replay identifiers and retains real match checks", () => {
  const score = { steer:.23, throttle:.48, jumpF1:0, boostF1:95.2, slideF1:32, score:61.3, player:"private" };
  const replayStudy = { since:57, epoch:1, index:20, total:300000, trained:15, validation:2, skipped:1,
    duplicates:2, frames:65000, examples:158000, passes:30, batches:60, replayPct:100, filename:"private",
    filesPerSecond:12.5, examplesPerSecond:387000, resumeReplayPct:75,
    bySource:{ pro:5, ssl:8, elite:2, folder:"private" }, byMode:{ 1:5, 2:5, 3:5 }, heldOut:score, baseline:score,
    noHistory:{ ...score, score:42 }, noHistoryBaseline:{ ...score, score:41 } };
  const row = { ...leagueReport(), passSince:54, replayWaves:11, maxPasses:2, optimizationPasses:5, lastPasses:2, replayStudy };
  const project = () => competitiveSnapshot(row).metrics;
  assert.equal(project().optimizationPasses,5);
  assert.equal(project().replayStudy.heldOut.jumpF1,0);
  assert.equal(project().replayStudy.noHistory.score,42);
  assert.equal(project().replayStudy.noHistoryBaseline.score,41);
  assert.equal(project().replayStudy.knownControls,null);
  assert.equal(project().replayStudy.knownControlsBaseline,null);
  replayStudy.knownControls = { ...score, score:58.4 };
  replayStudy.knownControlsBaseline = { ...score, score:43.7 };
  assert.equal(project().replayStudy.knownControls.score,58.4);
  assert.equal(project().replayStudy.knownControlsBaseline.score,43.7);
  assert.equal(project().replayStudy.bySource.ssl,8);
  assert.equal(project().replayStudy.filesPerSecond,12.5);
  assert.equal(project().replayStudy.resumeReplayPct,75);
  assert.equal(project().replayStudy.examplesPerSecond,387000);
  assert.equal(project().exam.completed,36);
  assert.equal(JSON.stringify(project()).includes("private"),false);
  replayStudy.knownControls.score = 101;
  assert.equal(project().replayStudy.knownControls,null);
  assert.equal(project().replayStudy.knownControlsBaseline.score,43.7);
  row.replayWaves = 14;
  assert.equal(project().optimizationPasses,undefined);
  replayStudy.heldOut = { ...score, steer:2.01 };
  assert.equal(project().replayStudy.heldOut,null);
  replayStudy.heldOut = { ...score, jumpF1:101 };
  assert.equal(project().replayStudy.heldOut,null);
  replayStudy.index = replayStudy.total+1;
  assert.equal(project().replayStudy,undefined);
});

test("replay play counts overlap and execution requires two complete, bounded results", () => {
  const study = { since:57, epoch:1, index:9, total:20, trained:6, validation:3, skipped:0, duplicates:0,
    frames:10000, examples:40000, passes:8, batches:12, replayPct:100,
    bySource:{pro:1,ssl:4,elite:1}, byMode:{1:2,2:2,3:2} };
  const row = { ...leagueReport(), replayStudy:study };
  const read = () => competitiveSnapshot(row).metrics.replayStudy.playStudy;
  assert.equal(read(),undefined);
  const stats = { since:60, examples:30000, distinct:27000, setups:8000, contacts:320, outcomes:290 };
  const play = study.playStudy = { ...stats, filename:"private" };
  assert.deepEqual(read(),stats);
  const trial = play.execution = { baselineUpdate:57, candidateUpdate:65, attempts:12, replay:"private",
    baseline:{ contacts:0, directions:0 }, candidate:{ contacts:8, directions:5, player:"private" } };
  assert.deepEqual(read(),{ ...stats, execution:{ baselineUpdate:57, candidateUpdate:65, attempts:12,
    baseline:{ contacts:0, directions:0 }, candidate:{ contacts:8, directions:5 } } });
  for (const bad of [{ candidate:null }, { attempts:0 }, { candidateUpdate:69 }, { baselineUpdate:66 },
    { candidate:{ contacts:4, directions:5 } }, { baseline:{ contacts:13, directions:1 } }]) {
    play.execution = { ...trial, ...bad };
    assert.deepEqual(read(),stats);
  }
  for (const bad of [{ since:56 }, { since:69 }, { outcomes:321 }, { examples:40001 },
    { contacts:-1 }, { distinct:30001 }, { setups:2.5 }]) {
    study.playStudy = { ...stats, ...bad };
    assert.equal(read(),undefined);
  }
});

test("champion checks keep measured active time for current and finished tests only when valid", () => {
  const row = leagueReport(), project = () => competitiveSnapshot(row).metrics;
  assert.equal(project().exam.activeSeconds, undefined);
  row.exam.activeSeconds = 0;
  row.lastExam.activeSeconds = 290.25;
  row.examHistory = [{...row.lastExam, activeSeconds:106.5}];
  const metrics = project();
  assert.equal(metrics.exam.activeSeconds, 0);
  assert.equal(metrics.lastExam.activeSeconds, 290.25);
  assert.equal(metrics.examHistory[0].activeSeconds, 106.5);
  for (const invalid of [-.1, Infinity, NaN, "12", null]) {
    row.exam.activeSeconds = invalid;
    assert.equal(project().exam.activeSeconds, undefined);
  }
});

test("league team rewards start at a recorded update and preserve a zero champion penalty", () => {
  const row = leagueReport();
  const project = outcomeSince => competitiveSnapshot({ ...row, anchorWeight:0, outcomeSince }).metrics;
  for (const update of [0, 15, row.updates]) {
    assert.equal(project(update).outcomeSince,update);
    assert.equal(project(update).anchorWeight,0);
  }
  for (const invalid of [undefined, null, "1", -1, .5, row.updates+1, Infinity])
    assert.equal(project(invalid).outcomeSince,undefined);
});

const rewardKeys = ["team","touch","boost","speed","demo","pickup","movement","mechanic","wrongSide",
  "rotation","spacing","challenge","fifty","possession","save","ownGoal","bonus"];
const offenseKeys = ["shot","forcedSave","beat","pass","assist","rebound","pressure","chance"];

test("match rewards project a complete rolling regulation sample without inheriting lifetime totals", () => {
  const design = {name:"large", active:true, params:100, updates:22, examples:5401, simSteps:320};
  const architecture = {version:1, large:true, stage:"practice", cycle:1, rung:1, rungs:1, trained:316,
    validation:20, index:336, total:500, skipped:0, waves:5, target:512, champion:18, games:0, planned:0,
    offset:300, designs:[design]};
  const totals = Object.fromEntries([...rewardKeys,...offenseKeys,"netIdle","boostWaste"]
    .map(k=>[k,{earned:0,cost:0,positive:0,negative:0}]));
  const sample = {version:1, since:411, windows:192, decisions:3000, byMode:{1:1000,2:2000,3:0},
    conflicts:9, blocked:5, totals};
  totals.rotation = {earned:.003,cost:.096,positive:10,negative:4};
  const project = rewardDiagnostics => competitiveSnapshot({...leagueReport(), rewardsSince:0,
    rewardTotals:{...totals,rotation:{earned:900,cost:731}}, architecture:{...architecture,rewardDiagnostics}})
    .metrics.architecture;
  assert.equal(project().rewardDiagnostics,undefined);
  const read = project({...sample, path:"private", byMode:{...sample.byMode,private:7},
    totals:{...totals,private:{},rotation:{...totals.rotation,path:"private"}}});
  assert.deepEqual(read.rewardDiagnostics,sample);
  for (const patch of [{version:2},{since:617},{windows:0},{windows:193},{conflicts:3001},{blocked:-1},
    {decisions:2999},{byMode:{1:1000,2:2000}},{totals:{...totals,netIdle:undefined}}]) {
    const current = project({...sample,...patch});
    assert.equal(current.rewardDiagnostics,undefined);
    assert.equal(current.learner,616);
  }
  for (const patch of [{negative:2991},{positive:0},{negative:-1},{positive:2.7},{earned:-.1},{cost:NaN}]) {
    const changed = {...totals,rotation:{...totals.rotation,...patch}};
    assert.equal(project({...sample,totals:changed}).rewardDiagnostics,undefined);
  }
});

test("league rewards expose only complete, nonnegative cumulative points", () => {
  const totals = Object.fromEntries(rewardKeys.map((k,i)=>[k,{earned:i/1000, cost:i*2}]));
  const row = { ...leagueReport(), rewardsSince:0, rewardTotals:totals };
  const project = patch => competitiveSnapshot({ ...row, ...patch }).metrics;
  const metrics = project({rewardTotals:{...totals, private:1, team:{...totals.team, note:"private"}}});
  assert.equal(metrics.rewardsSince,0);
  assert.deepEqual(metrics.rewardTotals,totals);
  for (const rewardsSince of [-1,.1,"1",null,row.updates+1]) {
    assert.equal(project({rewardsSince}).rewardsSince,undefined);
    assert.equal(project({rewardsSince}).rewardTotals,undefined);
  }
  for (const bad of [undefined,{}, {earned:0,cost:-1}, {earned:"1",cost:2}, {earned:Infinity,cost:NaN}]) {
    const invalid = project({rewardTotals:{...totals, rotation:bad}});
    assert.equal(invalid.rewardsSince,0);
    assert.equal(invalid.rewardTotals,undefined);
  }
});

test("offense totals start at their own update and require all eight measured categories", () => {
  const old = Object.fromEntries(rewardKeys.map((key,i)=>[key,{earned:i*2,cost:i}]));
  const offense = Object.fromEntries(offenseKeys.map((key,i)=>[key,{earned:i/100,cost:0}]));
  const totals = {...old,...offense};
  const row = {...leagueReport(),rewardsSince:8,offenseSince:60,rewardTotals:totals};
  const project = patch => competitiveSnapshot({...row,...patch}).metrics;
  for (const [rewardsSince,offenseSince] of [[0,0],[8,60],[8,row.updates]]) {
    const result = project({rewardsSince,offenseSince,rewardTotals:{...totals,private:1,shot:{...totals.shot,note:"private"}}});
    assert.equal(result.rewardsSince,rewardsSince);
    assert.equal(result.offenseSince,offenseSince);
    assert.deepEqual(result.rewardTotals,totals);
    assert.deepEqual(Object.keys(result.rewardTotals),[...rewardKeys,...offenseKeys]);
  }
  for (const offenseSince of [undefined,null,7,8.5,"9",row.updates+1]) {
    const result = project({offenseSince});
    assert.equal(result.offenseSince,undefined);
    assert.deepEqual(result.rewardTotals,old);
  }
  for (const chance of [undefined,{}, {earned:0,cost:-1}, {earned:NaN,cost:0}, {earned:"1",cost:0}]) {
    const result = project({rewardTotals:{...totals,chance}});
    assert.equal(result.offenseSince,60);
    assert.deepEqual(result.rewardTotals,old);
  }
  assert.equal(project({rewardsSince:undefined}).offenseSince,undefined);
});

test("net idle penalties preserve older totals and start no earlier than offense tracking", () => {
  const old = Object.fromEntries([...rewardKeys,...offenseKeys].map((key,i)=>[key,{earned:i,cost:0}]));
  const totals = {...old,netIdle:{earned:0,cost:.015}};
  const row = {...leagueReport(),rewardsSince:8,offenseSince:60,netIdleSince:65,rewardTotals:totals};
  const project = patch => competitiveSnapshot({...row,...patch}).metrics;
  const window={waves:8,ticks:15,decisions:2100,hz:15};
  assert.deepEqual(project({netIdleWindow:{...window,extra:true}}).netIdleWindow,window);
  for (const patch of [{ticks:2101},{waves:65},{waves:0},{ticks:-1},{ticks:1.2},{hz:0}])
    assert.equal(project({netIdleWindow:{...window,...patch}}).netIdleWindow,undefined);
  for (const [rewardsSince,offenseSince,netIdleSince] of [[0,0,0],[8,60,60],[8,60,row.updates]]) {
    const result = project({rewardsSince,offenseSince,netIdleSince,
      rewardTotals:{...old,netIdle:{...totals.netIdle,note:"private"}}});
    assert.equal(result.netIdleSince,netIdleSince);
    assert.deepEqual(result.rewardTotals,totals);
  }
  for (const netIdleSince of [undefined,null,59,60.5,"65",row.updates+1]) {
    const result = project({netIdleSince});
    assert.equal(result.netIdleSince,undefined);
    assert.deepEqual(result.rewardTotals,old);
  }
  for (const netIdle of [undefined,{}, {earned:0,cost:-1}, {earned:0,cost:NaN}, {earned:0,cost:"1"}]) {
    const result = project({rewardTotals:{...old,netIdle}});
    assert.equal(result.netIdleSince,65);
    assert.deepEqual(result.rewardTotals,old);
  }
  assert.equal(project({offenseSince:undefined}).netIdleSince,undefined);
  assert.equal(project({rewardsSince:undefined}).netIdleSince,undefined);
});

test("same-input button counts require consistent pairs and launch subsets by mode", () => {
  const row=leagueReport(), project=()=>competitiveSnapshot(row).metrics.transfer;
  assert.equal(project(),undefined);
  const v={waves:8,commands:100,sampledJump:6,directJump:2,jumpAgreement:96,
    sampledBoost:25,directBoost:21,boostAgreement:90,sampledSlide:3,directSlide:1,slideAgreement:98,
    opportunities:12,sampledLaunch:4,directLaunch:0,launchAgreement:8};
  const noLaunch={...v,opportunities:0,sampledLaunch:0,launchAgreement:0};
  row.transfer={1:{...v,secret:"private"},2:noLaunch,4:v};
  assert.deepEqual(project(),{1:v,2:noLaunch});
  for(const invalid of [{waves:65},{waves:0},{sampledBoost:1.5},{slideAgreement:101},
    {boostAgreement:91},{jumpAgreement:100},{launchAgreement:9},{opportunities:101},
    {sampledLaunch:5,launchAgreement:7},{directSlide:undefined}]) {
    row.transfer[1]={...v,...invalid};
    assert.deepEqual(project(),{2:noLaunch});
  }
});

test("trainer memory exposes only measured host capacity and preserves pressure at the limit", () => {
  const row=leagueReport(), project=hostMemory=>competitiveSnapshot({...row,hostMemory}).metrics.hostMemory;
  const sample={privateMiB:16385,limitMiB:16384,freeMiB:0,commitFreeMiB:0};
  assert.deepEqual(project({...sample,path:"private"}),sample);
  assert.deepEqual(project({...sample,commitFreeMiB:null}),{...sample,commitFreeMiB:null});
  assert.equal(project(undefined),undefined);
  for(const bad of [{privateMiB:-1},{limitMiB:0},{freeMiB:1.2},{commitFreeMiB:"24"},{commitFreeMiB:undefined}])
    assert.equal(project({...sample,...bad}),undefined);
});

test("duel priority uses practice batches while accepted passes count learner updates separately", () => {
  const row=leagueReport(), project=()=>competitiveSnapshot(row).metrics;
  assert.equal(project().maxPasses,undefined);
  assert.equal(project().duelFocusSince,undefined);
  Object.assign(row,{waves:79,duelFocusSince:72,passSince:68,maxPasses:2,optimizationPasses:0});
  assert.equal(project().lastPasses,undefined);
  assert.equal(project().optimizationPasses,0);
  assert.equal(project().duelFocusSince,72);
  Object.assign(row,{passSince:60,optimizationPasses:13,lastPasses:2});
  for(const k of ["passSince","optimizationPasses","lastPasses","maxPasses"])assert.equal(project()[k],row[k]);
  row.lastPasses=0;
  assert.equal(project().lastPasses,0);
  row.duelFocusSince=80;
  assert.equal(project().duelFocusSince,undefined);
  for(const invalid of [{passSince:69},{maxPasses:3},{optimizationPasses:7},{optimizationPasses:17}])
    assert.equal(competitiveSnapshot({...row,...invalid}).metrics.passSince,undefined);
  Object.assign(row,{lastPasses:2,maxPasses:1,optimizationPasses:8});
  assert.equal(project().maxPasses,1);
  assert.equal(project().lastPasses,undefined);
});

test("boost use separates dry commands from measured burns and preserves previous totals", () => {
  const usage = { waves:5, decisions:100, empty:67, low:73, burns:31, capped:10, cappedBurns:3,
    pickups:5, dryPickups:4, dryFollowed:3, dryBurned:2, commands:200, requests:97, dryCommands:132, dryRequests:55 };
  const old=Object.fromEntries([...rewardKeys,...offenseKeys,"netIdle"].map(k=>[k,{earned:0,cost:0}]));
  const row={...leagueReport(),rewardsSince:8,offenseSince:60,netIdleSince:65,boostSince:66,
    rewardTotals:{...old,boostWaste:{earned:0,cost:.05}},
    boostUsage:{1:{...usage,raw:[1,2]},2:{...usage,dryBurned:5},3:{...usage,cappedBurns:11}}};
  const result=competitiveSnapshot(row).metrics;
  assert.deepEqual(result.boostUsage,{1:usage});
  assert.deepEqual(result.rewardTotals,row.rewardTotals);
  const before=competitiveSnapshot({...row,boostSince:undefined}).metrics;
  assert.equal(before.boostUsage,undefined);
  assert.deepEqual(before.rewardTotals,old);
});

test("league bonuses count awarded credits and report the bounded direct learning rate", () => {
  const row = { ...leagueReport(), outcomeSince:0, impactCredits:123, entryCredits:37, speedCredits:0, learningRate:.00001 };
  const project = patch => competitiveSnapshot({ ...row, ...patch }).metrics;
  const fields = ["impactCredits", "entryCredits", "speedCredits"];
  for (const key of fields) {
    assert.equal(project()[key],row[key]);
    for (const invalid of [-1, .5, "1", Infinity, Number.MAX_SAFE_INTEGER+1])
      assert.equal(project({ [key]:invalid })[key],undefined);
  }
  for (const learningRate of [.0000075, .00001025, .000015])
    assert.equal(project({ learningRate }).learningRate,learningRate);
  for (const learningRate of [.00000749, .00001501, ".00001", NaN, Infinity])
    assert.equal(project({ learningRate }).learningRate,undefined);
  for (const key of [...fields, "learningRate"])
    assert.equal(project({ outcomeSince:undefined })[key],undefined);
});

test("fundamentals only expose verified complete counts from the fixed mirrored suite", () => {
  const row = leagueReport(), project = () => competitiveSnapshot(row).metrics;
  const score = (hits,total) => ({ hits,total });
  const clean = { update:1, left:score(4,60), right:score(25,60), recovery:score(1,18),
    positioning:score(12,24), defense:score(5,24) };
  const data = { ...clean, version:1, private:"driver", left:{ ...clean.left, path:"private" } };
  Object.assign(row, { drivingSince:1, driveTrials:325, fundamentals:[data,data,
    {...data,update:2,left:score(61,60)}, {...data,update:3,recovery:score(5,19)},
    {...data,update:row.updates+1}, {...data,version:2,update:4}] });
  assert.deepEqual(project().fundamentals, [clean]);
  assert.equal(project().driveTrials,325);
  assert.equal(project().drivingSince,1);
  Object.assign(row,{steeringSince:1,routeTests:248,routeExamples:42,turnExamples:512});
  assert.equal(project().routeExamples,42);
  assert.equal(project().turnExamples,512);
  row.routeExamples=249;
  assert.equal(project().routeExamples,undefined);
  row.steeringSince=row.updates+1;
  assert.equal(project().steeringSince,undefined);
});

test("league control and exploration telemetry exposes only verified memory counts", () => {
  const row = leagueReport(), project = () => competitiveSnapshot(row).metrics;
  const memory = { sequences:128, capacity:128, labels:1024, accepted:243, strength:.5, streak:2,
    assessedAt:16100, byKind:{ shot:32, save:12, aerial:30, challenge:35, recovery:19 }, bySource:{ autonomous:128 } };
  assert.equal(project().precision, undefined);
  Object.assign(row, { precision:true, fineDecisions:720000, exploration:.36, anchorWeight:.002,
    explorationReason:"Testing a wider range of controls.", memory:{ ...memory, states:["private"] } });
  const metrics = project();
  for (const key of ["precision", "fineDecisions", "exploration", "anchorWeight", "explorationReason"])
    assert.equal(metrics[key], row[key]);
  assert.deepEqual(metrics.memory, memory);
  Object.assign(row, { precision:1, fineDecisions:-10, exploration:Infinity, anchorWeight:-.02,
    explorationReason:"C:/private/file", memory:{ ...memory, capacity:129 } });
  for (const key of ["precision", "fineDecisions", "exploration", "anchorWeight", "explorationReason", "memory"])
    assert.equal(project()[key], undefined);
  row.memory = { ...memory, byKind:{ shot:111, secret:17 } };
  assert.equal(project().memory, undefined);
});

test("champion checks project initial strength separately from confirmation and protect sparring snapshots", () => {
  const row = leagueReport(), project = () => competitiveSnapshot(row).metrics;
  const game = { games:8, wins:4, draws:1, losses:3, goalsFor:11, goalsAgainst:9, model:"private" };
  const total = { games:24, wins:12, draws:3, losses:9, goalsFor:33, goalsAgainst:27, seed:"private" };
  const point = { candidateUpdate:20, championUpdate:0, promote:false, headToHead:total,
    modes:{1:game,2:game,3:game}, scores:"private" };
  row.strengthHistory = [point, point, { ...point, candidateUpdate:30, headToHead:{...total, goalsFor:34} },
    { ...point, candidateUpdate:40, modes:{1:game} }, { ...point, candidateUpdate:129 }];
  row.sparring = { recent:8, retained:2, capacity:6, distinct:9, selected:"retained", updates:[13,20], snapshots:["private"] };
  const combined = { ...game, games:12, wins:8, goalsFor:15 };
  const groups = score => Object.fromEntries([1,2,3].map(m => [m,{...row.exam.modes[m],headToHead:score}]));
  Object.assign(row.exam, { phase:"confirmation", total:144, completed:99,
    initial:{headToHead:total,modes:groups(game),seed:"private"},
    headToHead:{...total,games:36,wins:24,goalsFor:45},modes:groups(combined) });
  row.lastExam.phase="screen";
  const c = project();
  assert.equal(c.exam.phase,"confirmation");
  assert.equal(c.exam.initial.headToHead.games,24);
  assert.equal(c.exam.initial.modes[2].games,8);
  assert.equal(c.exam.headToHead.games,36);
  assert.equal(c.lastExam.phase,"screen");
  assert.equal(c.strengthHistory.length,1);
  assert.equal(c.strengthHistory[0].headToHead.wins,12);
  assert.equal(c.strengthHistory[0].modes[2].draws,1);
  assert.deepEqual(c.sparring.updates,[13,20]);
  assert.equal(JSON.stringify(c).includes("private"),false);
  row.exam.initial.headToHead={...total,wins:13,losses:8};
  assert.equal(project().exam.initial,undefined);
  row.sparring.updates=[0,20];
  row.exam.phase="screen";
  assert.equal(project().sparring,undefined);
  assert.equal(project().exam.phase,undefined);
  row.sparring.updates=[20,20];
  assert.equal(project().sparring,undefined);
  row.strengthHistory = Array.from({length:125},(_,i)=>({...point,candidateUpdate:i+1}));
  row.updates=125;
  assert.equal(project().strengthHistory.length,96);
});

test("only bounded mode-specific skill summaries reach the dashboard", () => {
  const row = leagueReport();
  const valid = { update:22, value:78.2, games:8, model:"private" };
  row.skillRecords = {
    1:{ kickoffs:valid, shots:{...valid,value:0}, data:valid, finishing:{...valid, value:101} },
    2:{ attack:{...valid,update:200}, defense:{...valid,value:-1}, control:{...valid,games:4} },
    3:{ control:{...valid,value:NaN}, finishing:valid }, 4:{ kickoffs:valid },
  };
  row.sparring = { recent:8, retained:1, capacity:6, distinct:9, selected:"specialist", updates:[13] };
  const c = competitiveSnapshot(row).metrics;
  const clean = { update:22, value:78.2, games:8 };
  assert.equal(c.sparring.selected,"specialist");
  assert.deepEqual(c.skillRecords,{1:{kickoffs:clean,shots:{...clean,value:0}},2:{},3:{finishing:clean}});
  assert.ok(!JSON.stringify(c).includes("private"));
});

test("champion practice exposes only comparable batches and bounded opportunity counts", () => {
  const row = { ...leagueReport(), championUpdate:5, updates:500 };
  const skill = { hits:14, attempts:40, previousHits:8, previousAttempts:32 };
  const current = { hits:0, attempts:1, previousHits:0, previousAttempts:0 };
  const full = { waves:64, firstUpdate:211, lastUpdate:400, previousWaves:64,
    previousFirstUpdate:19, previousLastUpdate:208, skills:{ defense:skill } };
  const partial = { waves:4, firstUpdate:19, lastUpdate:28, previousWaves:0,
    previousFirstUpdate:null, previousLastUpdate:null, skills:{ kickoff:current } };
  const project = patch=>competitiveSnapshot({ ...row, practiceProfiles:patch }).metrics.practiceProfiles;
  const mixed = project({
    1:{ ...full, rows:[[1,2]], skills:{ defense:{ ...skill, coordinates:[1,2] }, madeUp:skill,
      challenge:{ ...skill, hits:41 }, finishing:{ ...skill, previousHits:33 }, boost:{ ...skill, attempts:-1 } } },
    2:{ ...partial, skills:{ kickoff:current, aerial:skill } },
    3:{ ...full, previousLastUpdate:222 }, 4:full,
  });
  assert.deepEqual(mixed,{ 1:full, 2:partial });
  for (const bad of [{ waves:65 }, { previousWaves:63 }, { firstUpdate:401 }, { lastUpdate:501 },
    { previousFirstUpdate:4 }, { previousLastUpdate:212 }, { skills:[] }])
    assert.deepEqual(project({ 1:{ ...full, ...bad } }),{});
  assert.equal(competitiveSnapshot(row).metrics.practiceProfiles,undefined);
});

test("remembered plays expose current examples and cumulative outcomes without trajectories", () => {
  const row = leagueReport();
  const play = { kept:3, fromUpdate:29, offers:17, uses:12, successes:6, failures:3, retired:1 };
  const retired = { ...play, kept:0, fromUpdate:null };
  const project = (entries,since=23)=>competitiveSnapshot({ ...row, playMemory:{ since,
    modes:{ 1:{ shot:{ ...play, states:[1,2] }, private:play, pass:play }, 2:{ pass:retired }, 3:entries, 4:entries } } }).metrics.playMemory;
  assert.deepEqual(project({ control:play }),{ since:23, modes:{ 1:{ shot:play }, 2:{ pass:retired }, 3:{ control:play } } });
  for (const bad of [{ kept:4 }, { kept:0 }, { fromUpdate:22 }, { fromUpdate:69 }, { fromUpdate:null },
    { offers:11 }, { successes:11 }, { failures:-1 }, { uses:10.5 }, { retired:2 }, { uses:Infinity }])
    assert.deepEqual(project({ aerial:{ ...play, ...bad } }).modes[3],{});
  assert.equal(project({},69),undefined);
  assert.equal(competitiveSnapshot(row).metrics.playMemory,undefined);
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

test("adaptive practice exposes only bounded mixes and verified per-mode counters", () => {
  const input = leagueReport();
  const project = () => competitiveSnapshot(input).metrics;
  assert.equal(project().allocation, undefined);
  const actual = { self:40, champion:32.5, nexto:22.5, history:5, private:"private" };
  const target = { self:40, champion:35, nexto:20, history:5 };
  const stats = { ticks:900, possessionTicks:20, opposingPossessionTicks:80, touches:25,
    opposingTouches:75, challenges:5, challengeWins:3, kickoffs:2, kickoffWins:1, shots:4, conversions:1,
    threats:7, interventions:4, boostTicks:30, usefulBoostTicks:14, recoveries:4, quickRecoveries:3,
    aerials:0, aerialHits:0, goalsFor:1, goalsAgainst:3, private:"private" };
  const move = { update:62, from:"nexto", to:"champion", reason:"More contested plays." };
  const mode = { actual, target, cycles:1, required:3, reason:"Collecting evidence.", sampleComplete:false,
    changes:[move, {...move,update:200}, {...move,from:"private"}, {...move,from:move.to}],
    sample:{ self:stats, champion:stats, nexto:stats, history:stats, private:"private" } };
  input.allocation = { 1:mode, 2:mode, 3:mode, 4:{private:"private"} };
  const out = project().allocation;
  assert.equal(out[1].actual.champion, 32.5);
  assert.deepEqual(out[2].target, target);
  assert.equal(out[3].sampleComplete, false);
  assert.equal(out[1].sample.champion.usefulBoostTicks, 14);
  assert.deepEqual(out[2].changes, [move]);
  assert.equal(JSON.stringify(out).includes("private"), false);
  input.allocation[1] = { ...mode, target:{ ...target, history:10 } };
  input.allocation[2] = { ...mode, target:actual };
  input.allocation[3] = { ...mode, actual:{ ...actual, self:55, champion:17.5 } };
  assert.deepEqual(project().allocation, {1:null, 2:null, 3:null});
  const malformed = { ...mode, sampleComplete:true, reason:"C:/private/file",
    sample:{ ...mode.sample, self:{...stats, hits:1, aerialHits:1}, history:{...stats, touches:NaN} },
    changes:Array(20).fill({...move, reason:"/private"}) };
  input.allocation = {1:malformed, 3:mode};
  const cleaned = project().allocation;
  assert.equal(cleaned[1].reason, undefined);
  assert.equal(cleaned[1].sample.self, null);
  assert.equal(cleaned[1].sample.history, null);
  assert.equal(cleaned[1].sample.nexto.shots, 4);
  assert.equal(cleaned[1].changes.length, 6);
  assert.equal(cleaned[1].changes[0].reason, undefined);
  assert.equal(cleaned[2], null);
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
