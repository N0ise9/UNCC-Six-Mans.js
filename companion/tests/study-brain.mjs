import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { brainReader } from "../../scripts/study-brain.mjs";
import { listenForTraining } from "../../scripts/study-controls.mjs";

function trace(source = "training", count = 1) {
  const lan = source === "lan";
  const frames = Array.from({ length: count }, (_, tick) => ({
    tick, clock: lan ? null : 210.5, score: [1, 2],
    inputs: Array(882).fill(-100), h1: Array(96).fill(0), h2: Array(96).fill(100),
    action: [1, -.34, -1, 0, .1, 1, 0, 1], policy: [1, -.37, -.9, .01, .3, .6, .8, .1],
    value: .27, reward: lan ? null : -.15, ball: [51, -122, 93, 525, 1200, -322],
    cars: [[1, 5, 4800, 17, 1.5, 0], [0, 2250, 910, 17, -1, 0]],
    path: [[12, -113, 93], [61, -91, 95]], read: [100, 2250, 2.9, 4, 1, 0, 0],
  }));
  return { version: 1, source, driver: lan ? "assisted" : "autonomous", generation: 10005,
    updated: Date.now(), rival: lan ? "LAN" : "Nexto", side: 1, mode: 1, frames };
}

function home(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "norm-brain-"));
  t.after(() => fs.rmSync(root, { force: true, recursive: true }));
  const folder = path.join(root, "match");
  fs.mkdirSync(folder);
  function save(row, source = row.source) {
    const tmp = path.join(folder, "new.json");
    fs.writeFileSync(tmp, typeof row === "string" ? row : JSON.stringify(row));
    fs.renameSync(tmp, path.join(folder, "brain-" + source + ".json"));
  }
  return { root, folder, save, read: brainReader(root) };
}

test("Brain preserves forward and roof vectors and local hitboxes in displayed car order", t => {
  const { save, read } = home(t);
  for (const source of ["training", "lan"]) {
    const data = trace(source), row = data.frames[0];
    row.attitude = [[0,0,1,-1,0,0], [0,-1,0,0,0,-1]];
    row.hitboxes = [[120,86,39,14,0,21], [128,85,34,8,0,18]];
    save(data);
    let actual = read(source).sample.frames[0];
    assert.deepEqual(actual.attitude, row.attitude);
    assert.deepEqual(actual.hitboxes, row.hitboxes);
    row.attitude[0] = [1,0,0,1,0,0];
    row.hitboxes[1][0] = -1;
    save(data);
    actual = read(source).sample.frames[0];
    assert.deepEqual(actual.attitude, [null, row.attitude[1]]);
    assert.deepEqual(actual.hitboxes, [row.hitboxes[0], null]);
    row.attitude.length = row.hitboxes.length = 1;
    save(data);
    actual = read(source).sample.frames[0];
    assert.equal(actual.attitude, undefined);
    assert.equal(actual.hitboxes, undefined);
  }
});

test("league traces preserve zero and reject impossible or mislabeled driver identities", t => {
  const { save, read } = home(t);
  for (const leagueUpdate of [0, 50, -1, 10006, "test"]) {
    save({ ...trace(), leagueUpdate });
    assert.equal(read("training").sample?.leagueUpdate, [0, 50].includes(leagueUpdate) ? leagueUpdate : undefined);
  }
  save({ ...trace(), leagueUpdate: 50, contactCredit: true });
  assert.equal(read("training").sample.contactCredit, true);
  save({ ...trace(), contactCredit: true });
  assert.equal(read("training").sample.contactCredit, undefined);
  save({ ...trace("lan"), leagueUpdate: 0 });
  assert.equal(read("lan").sample, null);
});

test("Brain traces expose only known network names and the actual hidden width", t => {
  const { save, read } = home(t);
  for (const [architecture, hiddenWidth, valid] of [["motion",128,true],["baseline",96,true],
    ["large",512,true],["large",128,false],["motion",96,false],["baseline",128,false],["private",128,false]]) {
    save({ ...trace("lan"), driver:"autonomous", architecture, hiddenWidth });
    const sample = read("lan").sample;
    assert.equal(sample.architecture, valid ? architecture : undefined);
    assert.equal(sample.hiddenWidth, valid ? hiddenWidth : undefined);
  }
});

function shadow(action) {
  const kinds = ["driver", "press", "slow", "slide", "rollLeft", "turnRight", "jump", "reverse"];
  return { version:1, updates:3109, choice:3, options:kinds.map((kind, i) => ({
    kind, score:i===3 ? .0032 : i ? -.0164 : 0,
    action:i ? [-.4567, .8912, -.6789, -.5559, -.1168, 0, 0, 1] : action,
    ball:[[-4000, -5000, 1000], [-1000, -6000, 2000], [50000, -50000, 10]],
    car:[[-2000, -4500, 1250], [-2000, -2200, 1350], [2000, -4000, 1400]],
    touch:[.14025, .10983, .10678, .64313],
  })) };
}

const audit = { version:1, origins:100, changed:15, won:5, lost:7, tied:3 };

function tactical(plan) {
  plan.tacticalActivity=[192,384,124].map(n=>Buffer.alloc(n,46).toString("base64"));
  for(const play of plan.options){
    play.tactics={updates:478,horizons:[1,2,3,4].map(t=>({
      ms:t*1000,car:[1200,-2200,310],ball:[2050,1000,400],ballError:640,carError:350,
      first:[.10983,.64313,.14025,.10679],second:[.64313,.10983,.14025,.10679],
      possession:[.34987,.34211,.30802],goal:[.99825,.00111,.00064],
      opponents:play.forecast.others.filter(v=>!v.ally).map(()=>[.30802,.34987,.34211]),
    }))};
  }
  return plan;
}

function interactions(seats) {
  const players = Array.from({length:seats},()=>[.43213,.01452,.78903,.02345,.16431,.12345]);
  return {version:1,updates:300,network:Buffer.alloc(2304,32).toString("base64"),players,
    futures:Array.from({length:seats+1},(_,i)=>({p:i ? .12345 : 1-seats*.12345,
      path:[[-4000,-5000,1010],[-2000,-1987,1040],[4000,5100,1600]]}))};
}

function learned(plan, mode = 1) {
  plan.learned = { updates:502, groups:2098, ready:true, minUpdates:32, minGroups:256 };
  plan.options.forEach((play,index)=>{
    if(index>4)play.kind="learned";
    const point = [-12345,-34567,-10000], errors=[222.1234,1560.1234,2714.1234];
    const others = Array.from({length:2*mode-1},(_,i)=>({
      ally:i<mode-1, start:point, path:[point,point,point], error:errors,
    }));
    play.forecast = { gain:.123456, sigma:.523456, ballError:errors, carError:errors, others };
  });
  return plan;
}

test("only LAN can declare uneven teams and every frame must match the declared roster", t => {
  const { save, read } = home(t);
  const row = { ...trace("lan", 2), mode:2, teamSizes:[2, 1] };
  for (const frame of row.frames) frame.cars.push([0, 800, 2400, 17, 0, 0]);
  save(row);
  assert.deepEqual(read("lan").sample, row);
  for (const teamSizes of [undefined, null, [], [2], [2, 1, 1], [2, "1"], [2, 0], [2, 1.5],
    [4, 1], [1, 2], [2, 2]]) {
    save({ ...row, teamSizes });
    assert.equal(read("lan").sample, null);
  }
  save({ ...row, mode:3 });
  assert.equal(read("lan").sample, null);
  const practice = { ...trace(), mode:2, teamSizes:row.teamSizes };
  practice.frames[0].cars = row.frames[0].cars;
  save(practice);
  assert.equal(read("training").sample, null);
  row.frames[1].cars[2][0] = 1;
  save(row);
  assert.equal(read("lan").sample, null);
  row.frames[1].cars.pop();
  save(row);
  assert.equal(read("lan").sample, null);
});

test("LAN forecasts cannot invent teammates or rivals on the smaller side", t => {
  const { save, read } = home(t);
  const bytes = Buffer.alloc(18262);
  bytes.fill(255, 0, 4);
  for (const side of [0, 1]) {
    const row = { ...trace("lan"), driver:"autonomous", architecture:"large", hiddenWidth:512,
      teamSizes:[1, 3], mode:3, side };
    const frame = row.frames[0];
    frame.network = bytes.toString("base64");
    if (side === 0) frame.cars.reverse();
    frame.cars.push([1, 400, 1500, 17, 0, 0], [1, -400, 1500, 17, 0, 0]);
    frame.shadow = learned(shadow(frame.action), 3);
    for (const play of frame.shadow.options) {
      // The 3v3 fixture starts with two teammates, then three opponents.
      play.forecast.others = side === 0 ? play.forecast.others.slice(2) : play.forecast.others.slice(0, 3);
    }
    save(row);
    assert.deepEqual(read("lan").sample, row);
    const play = frame.shadow.options[0];
    play.forecast.others[0].ally = side === 0;
    save(row);
    delete play.forecast;
    assert.deepEqual(read("lan").sample, row);
  }
});

test("training match windows preserve the score, demo, kickoff and overtime without exposing private fields", t => {
  const { save, read } = home(t);
  const bytes = Buffer.alloc(18262);
  bytes.fill(255,0,4);
  const row = { ...trace("training",96), architecture:"large", hiddenWidth:512, precision:true,
    leagueUpdate:12, rival:"self" };
  const match = { id:Date.now(), start:192, done:true, score:[2,3] };
  row.frames.forEach((v,i) => {
    v.network=bytes.toString("base64");
    v.overtime=i>=60;
    if(i>=60)v.score=[2,2];
    if(i===60)v.read[5]=1;
    if(i>=30&&i<55){
      v.cars[0][5]=1;
      v.read=[0,0,3,4,0,0,0];
    }
  });
  save({...row,match:{...match,private:"secret"}});
  assert.deepEqual(read("training").sample,{...row,match});
  for(const invalid of [null,{...match,id:0},{...match,id:"player"},{...match,done:1},
    {...match,start:-1},{...match,score:[0,0]},{...match,score:[2,5]}]){
    save({...row,match:invalid});
    assert.equal(read("training").sample,null);
  }
  row.frames[95].tick=96;
  save({...row,match});
  assert.equal(read("training").sample,null);
  row.frames[95].tick=95;
  // Windows predating per-frame update labels are capped at 96 decisions.
  save({...row,match,frames:[...row.frames,{...row.frames[95],tick:96}]});
  assert.equal(read("training").sample,null);
  row.frames.forEach((v,i)=>{v.leagueUpdate=i<32?10:i<64?11:12;});
  save({...row,match});
  assert.deepEqual(read("training").sample,{...row,match});
  for (const [index,update] of [[40,9],[80,13],[0,undefined],[44,undefined],[95,11]]) {
    const frames=row.frames.slice();
    frames[index]={...frames[index],leagueUpdate:update};
    save({...row,match,frames});
    assert.equal(read("training").sample,null);
  }
  save({...row,match,frames:trace("training",226).frames});
  assert.equal(read("training").sample,null);
  const lan = trace("lan");
  save({...lan,match,frames:[{...lan.frames[0],overtime:true}]});
  assert.deepEqual(read("lan").sample,lan);
});

test("a 15-second self-play clip and six LAN frames can carry bounded large-network activity", async t => {
  const { save, read } = home(t);
  const server = await listenForTraining(assert.fail, null, null, null, read);
  t.after(() => server.close());
  const bytes = Buffer.alloc(18262);
  for (const offset of [0, 24, 160]) bytes.fill(255, offset, offset+4);
  const network = bytes.toString("base64");
  for (const source of ["training", "lan"]) {
    const row = { ...trace(source, source === "training" ? 225 : 6), driver:"autonomous",
      architecture:"large", hiddenWidth:512, precision:true };
    if (source === "training") {
      Object.assign(row,{ leagueUpdate: 4, rival:"self", match:{id:Date.now(),start:63,done:false,score:[1,2]} });
      row.frames.forEach((v,i)=>{v.leagueUpdate=i<33?2:i<129?3:4;});
    }
    row.frames.forEach(v => { v.network=network; });
    save(row);
    assert.deepEqual(read(source).sample, row);
    const plan = Buffer.alloc(source === "training" ? 756 : 560);
    plan[0]=128;
    row.frames.forEach(v => { v.planning=plan.toString("base64"); });
    save(row);
    assert.deepEqual(read(source).sample, row);
    const memory = Buffer.alloc(1296);
    memory.fill(255, 8, 12);
    memory[16] = 64;
    row.frames.forEach(v => { v.memory=memory.toString("base64"); });
    save(row);
    assert.deepEqual(read(source).sample, row);
    row.frames.forEach(v => { v.shadow=shadow(v.action); });
    if (source === "training") row.shadowAudit=audit;
    save(row);
    const expanded=read(source).sample;
    assert.ok(expanded, source+" exceeded its file budget at "+JSON.stringify(row).length+" bytes");
    assert.deepEqual(expanded,row);
    row.mode=3;
    row.frames.forEach(v=>{
      v.cars=[...v.cars,...v.cars,...v.cars];
      v.path=Array(15).fill([-4000,-4999,1700]);
      learned(v.shadow,row.mode);
      v.shadow.network=Buffer.alloc(3453,42).toString("base64");
      v.shadow.interactions=interactions(6);
      tactical(v.shadow);
      for(const play of v.shadow.options)
        play.impact={ms:432,velocity:[1001,-3425,543],touch:[.2,.4,.1,.3]};
    });
    save(row);
    const ranked=read(source).sample;
    assert.ok(ranked, source+" exceeded its forecast budget at "+JSON.stringify(row).length+" bytes");
    assert.deepEqual(ranked,row);
    const response=await fetch("http://127.0.0.1:"+server.config.port+"/brain/"+source,{
      method:"POST",headers:{ Origin:"null","X-Norm-Token":server.config.token },
    });
    assert.deepEqual((await response.json()).sample,row);
    save(JSON.stringify(row).padEnd(source==="training"?18_000_001:500_001),source);
    assert.equal(read(source).sample,null);
    for (const broken of [undefined, Buffer.alloc(1295).toString("base64"),
      Buffer.alloc(1296, 128).toString("base64"), Buffer.alloc(1296, 1).toString("base64")]) {
      row.frames[1].memory=broken;
      save(row);
      assert.equal(read(source).sample,null);
    }
    row.frames[1].memory=memory.toString("base64");
    row.frames.forEach(v => { delete v.planning; });
    save(row);
    assert.equal(read(source).sample,null);
    row.frames.forEach(v => { delete v.memory; v.planning=plan.toString("base64"); });
    plan[48]=128;
    row.frames[1].planning=plan.toString("base64");
    save(row);
    assert.equal(read(source).sample,null);
    if (source === "lan") {
      row.frames.forEach(v => { v.planning=Buffer.alloc(756).toString("base64"); });
      save(row);
      assert.equal(read(source).sample,null);
    }
    row.frames.forEach(v => { delete v.planning; });
    for (const broken of [network.slice(2), network.replace(/^./," "), Buffer.alloc(18262).toString("base64")]) {
      row.frames[1].network=broken;
      save(row);
      assert.equal(read(source).sample, null);
    }
  }
});

test("only complete world forecasts and reconciled held-out totals survive, independently of the driver", t => {
  const { save, read } = home(t);
  const bytes = Buffer.alloc(18262);
  for (const offset of [0, 24, 160]) bytes.fill(255, offset, offset+4);
  const row = { ...trace(), architecture:"large", hiddenWidth:512, precision:true, leagueUpdate:28, rival:"self" };
  const frame = row.frames[0], plan = shadow(frame.action);
  frame.network=bytes.toString("base64");
  const project = (candidate, totals=audit) => {
    save({...row, frames:[{...frame, shadow:candidate}], shadowAudit:totals});
    const data=read("training").sample;
    assert.ok(data?.frames[0].network, "invalid forecast must not hide its driver");
    return data;
  };
  const extra=structuredClone(plan);
  extra.name=extra.options[0].identity="private";
  assert.deepEqual(project(extra,{...audit, path:"private"}),{
    ...row, shadowAudit:audit, frames:[{...frame,shadow:plan}],
  });
  for (const change of [
    p=>p.version=2, p=>p.updates=0, p=>p.choice=-1, p=>p.choice=8, p=>p.choice=.5,
    p=>p.options.pop(), p=>p.options[1]=null, p=>p.options[0].kind="press", p=>p.options[1].kind="driver",
    p=>p.options[2].kind="private", p=>p.options[2].score=-101, p=>p.options[0].action[2]=0,
    p=>p.options[1].action[6]=.2, p=>p.options[4].car[1].pop(), p=>p.options[5].ball[0][1]=50001,
    p=>p.options[1].ball[0][2]=3.5, p=>p.options[2].touch.pop(), p=>p.options[7].touch=[.1,.3,.8,-.2],
    p=>p.options[5].touch=[0,0,.9,0],
  ]) {
    const invalid=structuredClone(plan);
    change(invalid);
    assert.deepEqual(project(invalid),{...row, shadowAudit:audit},String(change));
  }
  for (const totals of [{version:2},{origins:14},{lost:8},{tied:-1,won:9},{won:5.5,lost:6.5}])
    assert.equal(project(plan,{...audit,...totals}).shadowAudit,undefined);
  const agreed={version:1,origins:25,changed:0,won:0,lost:0,tied:0};
  assert.deepEqual(project({...plan,choice:0},agreed).shadowAudit,agreed);
  const pending={...agreed,origins:0};
  assert.deepEqual(project(plan,pending).shadowAudit,pending);
  const ranked=learned(structuredClone(plan));
  const scored={...ranked,network:Buffer.alloc(3453,30).toString("base64")};
  const expanded={...scored,interactions:interactions(2)};
  const raw=structuredClone(expanded);
  raw.interactions.weights=raw.interactions.futures[1].name="private";
  assert.deepEqual(project(raw).frames[0].shadow,expanded);
  const long=tactical(structuredClone(expanded));
  const privateData=structuredClone(long);
  privateData.options[0].tactics.horizons[0].player="private";
  assert.deepEqual(project(privateData).frames[0].shadow,long);
  for(const change of [
    t=>t.updates=-1,t=>t.horizons.pop(),t=>t.horizons[2].ms=2000,t=>t.horizons[3].first[0]=.3,
    t=>t.horizons[1].second=[-.01,1.01,0,0],t=>t.horizons[1].carError=-1,t=>t.horizons[1].ball[0]=50001,
    t=>t.horizons[2].opponents.push([1,0,0]),t=>t.horizons[3].opponents[0].push("name"),
    t=>t.horizons[0].possession=null,t=>t.horizons[0].goal[1]=1,
  ]){
    const bad=structuredClone(long);
    change(bad.options[bad.choice].tactics);
    const out=project(bad).frames[0].shadow;
    assert.equal(out.options[out.choice].tactics,undefined,String(change));
    assert.equal(out.tacticalActivity,undefined);
    assert.deepEqual(out.options[0].tactics,long.options[0].tactics);
  }
  for(const change of [v=>v.pop(),v=>v[2]=Buffer.alloc(124,128).toString("base64")]){
    const bad=structuredClone(long);
    change(bad.tacticalActivity);
    const out=project(bad).frames[0].shadow;
    assert.equal(out.tacticalActivity,undefined);
    assert.deepEqual(out.options,long.options);
  }
  for(const change of [
    v=>v.network=Buffer.alloc(2304,128).toString("base64"),v=>v.network=v.network.slice(0,-4),
    v=>v.version=2,v=>v.updates=-1,v=>v.players.splice(1,1),v=>v.players[0][1]=-1,
    v=>v.players[0][5]=.25,v=>v.futures[0].p=.81,v=>v.futures[1].path[0][2]=50001,
    v=>v.futures.pop(),v=>v.futures[1]=null,v=>v.players[1].push("private"),
  ]){
    const bad=structuredClone(expanded);
    change(bad.interactions);
    assert.deepEqual(project(bad).frames[0].shadow,scored,String(change));
  }
  const blended=structuredClone(ranked);
  blended.options[2].blend=[.56,.17,.27];
  assert.deepEqual(project(blended).frames[0].shadow,blended);
  for(const bad of [[.56,.17],[.56,.17,.22],[-.01,.6,.41],[.56,.17,.27,"private"],["private",0,1]]){
    blended.options[2].blend=bad;
    assert.deepEqual(project(blended).frames[0].shadow,ranked);
  }
  const dirty=structuredClone(ranked);
  dirty.learned.path=dirty.options[4].forecast.others[0].name="private";
  dirty.options[4].forecast.weights=[1,2];
  assert.deepEqual(project(dirty).frames[0].shadow,ranked);
  for(const change of [
    f=>f.sigma=-1, f=>f.gain=101, f=>f.carError[2]=50001, f=>f.ballError=null,
    f=>f.others[0].ally=true, f=>f.others[0].start.pop(), f=>f.others[0].path[0][1]=.5,
    f=>f.others[0].error[0]=-1, f=>f.others.push(f.others[0]),
  ]){
    const bad=structuredClone(ranked);
    change(bad.options[2].forecast);
    const out=project(bad).frames[0].shadow;
    assert.equal(out.options[2].forecast,undefined,String(change));
    assert.deepEqual(out.options[1],ranked.options[1]);
  }
  for(const change of [p=>delete p.learned,p=>p.learned.ready=1,p=>p.learned.updates=-1,p=>p.learned.groups=null]){
    const bad=structuredClone(ranked);
    change(bad);
    assert.equal(project(bad).frames[0].shadow,undefined);
  }
  const group={training:12,origins:3,changed:2,won:1,tied:0,lost:1,rejected:19,better:3,equal:12,worse:4,missed:1,regret:.5};
  const review={version:1,ground:group,aerial:group,defense:group};
  save({...row,frames:[{...frame,shadow:ranked}],shadowAudit:audit,
    shadowReview:{...review,user:"private",defense:{...group,name:"private"}}});
  assert.deepEqual(read("training").sample.shadowReview,review);
  save({...row,frames:[{...frame,shadow:ranked}],shadowAudit:audit,shadowReview:{...review,aerial:null}});
  assert.equal(read("training").sample.shadowReview,undefined);
  assert.deepEqual(read("training").sample.shadowAudit,audit);
  const lan={...trace("lan"),driver:"autonomous",architecture:"large",hiddenWidth:512,shadowAudit:audit,shadowReview:review};
  Object.assign(lan.frames[0], {network:frame.network,shadow:plan});
  save(lan);
  assert.equal(read("lan").sample.shadowAudit,undefined);
  assert.equal(read("lan").sample.shadowReview,undefined);
  assert.deepEqual(read("lan").sample.frames[0].shadow,plan);
  delete frame.network;
  save({...row, frames:[{...frame,shadow:plan}], shadowAudit:audit,shadowReview:review});
  assert.deepEqual(read("training").sample,row);
});

test("network practice accepts verified self-play with optional credits and keeps older self clips separate", t => {
  const { save, read } = home(t);
  const row = { ...trace("training", 60), driver:"autonomous", leagueUpdate:231, generation:350,
    architecture:"motion", hiddenWidth:128, precision:true, rival:"self" };
  const project = overrides => {
    save({ ...row, ...overrides });
    return read("training").sample;
  };
  assert.deepEqual(project({}), row);
  assert.equal(project({ architecture:"baseline", hiddenWidth:96, leagueUpdate:0 }).architecture, "baseline");
  assert.equal(project({ architecture:"large", hiddenWidth:512 }).architecture, "large");
  assert.equal(project({ architecture:"large", hiddenWidth:128 }), null);
  for (const invalid of [{ architecture:"unknown" }, { architecture:undefined }, { hiddenWidth:96 },
    { rival:"Nexto" }, { rival:"Champion" }, { rival:undefined }, { leagueUpdate:undefined },
    { precision:false }, { driver:"assisted" }, { generation:231 }, { generation:230 }])
    assert.equal(project(invalid), null);
  row.frames[0].credits = [-.18,.02,.01,0];
  row.frames[0].boost = { mid:0, burn:false, pickup:0, end:50 };
  assert.deepEqual(project({ contactCredit:true }), { ...row, contactCredit:true });
  const legacy = { ...trace(), rival:"self" };
  save(legacy);
  assert.deepEqual(read("training").sample, legacy);
});

test("only league practice can label a champion, with no assumption for older clips", t => {
  const { save, read } = home(t);
  for (const rival of ["Champion", "Nexto", undefined]) {
    save({ ...trace(), leagueUpdate: 12, rival });
    const sample = read("training").sample;
    assert.equal(sample.leagueUpdate, 12);
    assert.equal(sample.rival, rival);
  }
  for (const rival of ["self", "LAN", "unknown", null]) {
    save({ ...trace(), leagueUpdate: 12, rival });
    assert.equal(read("training").sample, null);
  }
  for (const source of ["training", "lan"]) {
    save({ ...trace(source), rival: "Champion" });
    assert.equal(read(source).sample, null);
  }
});

test("the precision input layout follows the selected training or LAN driver", t => {
  const { save, read } = home(t);
  for (const source of ["training", "lan"]) {
    for (const precision of [true, false, "yes"]) {
      save({ ...trace(source), precision });
      assert.equal(read(source).sample.precision, typeof precision === "boolean" ? precision : undefined);
    }
  }
});

test("training reward components are bounded, consistent with the total and absent on LAN", t => {
  const { save, read } = home(t);
  const row = { ...trace(), leagueUpdate: 50, contactCredit: true };
  const valid = [-.18, .02, .01, 0];
  row.frames[0].credits = valid;
  save(row);
  assert.deepEqual(read("training").sample.frames[0].credits, valid);
  for (const credits of [[-.15], [0, 0, 0, 0], [-.14, -.01, 0, 0], ["no", 0, 0, 0]]) {
    row.frames[0].credits = credits;
    save(row);
    assert.equal(read("training").sample.frames[0].credits, undefined);
  }
  const lan = trace("lan");
  lan.frames[0].credits = [0, 0, 0, 0];
  save(lan);
  assert.equal(read("lan").sample.frames[0].credits, undefined);
});

test("league boost observations include only the actual simulator event, midpoint input and bounded fuel", t => {
  const { save, read } = home(t);
  const row = { ...trace(), leagueUpdate: 51 };
  const valid = { mid: 1, burn: true, pickup: 12, end: 10.925 };
  const project = boost => {
    row.frames[0].boost = boost;
    save(row);
    return read("training").sample.frames[0].boost;
  };
  assert.deepEqual(project({ ...valid, extra: "private" }), valid);
  const empty = { mid: 0, burn: false, pickup: 0, end: 0 };
  assert.deepEqual(project(empty), empty);
  for (const wrong of [{ mid: true }, { mid: 2 }, { burn: "yes" }, { pickup: -1 },
    { end: 101 }, { pickup: 101 }, { end: null }]) {
    assert.equal(project({ ...valid, ...wrong }), undefined);
  }
  for (const source of ["training", "lan"]) {
    const old = trace(source);
    old.frames[0].boost = valid;
    save(old);
    assert.equal(read(source).sample.frames[0].boost, undefined);
  }
});

test("training button changes retain the initial model and reject invalid or contradictory midpoint inputs", t => {
  const { save, read } = home(t);
  const row = { ...trace(), architecture:"large", hiddenWidth:512, precision:true, leagueUpdate:51, rival:"self" };
  const project = midButtons => {
    row.frames[0].midButtons = midButtons;
    save(row);
    return read("training").sample.frames[0];
  };
  const sample = project([0,1,0]);
  assert.deepEqual(sample.midButtons,[0,1,0]);
  assert.deepEqual(sample.action,row.frames[0].action);
  assert.deepEqual(sample.policy,row.frames[0].policy);
  for (const value of [null,[],[1,0],[1,0,1,0],[1,true,0],[0,0,.5],[2,1,0],[1,0,1]])
    assert.equal(project(value).midButtons,undefined);
  row.frames[0].boost = {mid:1,burn:true,pickup:0,end:97};
  assert.deepEqual(project([1,1,1]).midButtons,[1,1,1]);
  assert.equal(project([0,0,1]).midButtons,undefined);
  const lan = { ...trace("lan"), driver:"autonomous", architecture:"large", hiddenWidth:512, precision:true };
  lan.frames[0].midButtons = [0,1,0];
  save(lan);
  assert.equal(read("lan").sample.frames[0].midButtons,undefined);
});

test("league breakdowns preserve 17, 25, 26 or 27 signed components only when they reconcile", t => {
  const { save, read } = home(t);
  const row = { ...trace(), leagueUpdate: 51, contactCredit: true };
  const valid = [8,.02,.01,0,-.05,.003,.004,.02,-.0005,-.024,.006,.04,.01,-.001,.3,-.6,.005];
  const project = (credits, drift=0) => {
    row.frames[0].reward = credits.reduce((total,n)=>total+(Number.isFinite(n)?n:0),0)+drift;
    row.frames[0].credits = credits;
    save(row);
    return read("training").sample.frames[0].credits;
  };
  const offense = [.15,.05,.10,.08,.32,.06,.00133,.04];
  for (const credits of [valid,[...valid,...offense],[...valid,...offense,-.001],[...valid,...offense,0,-.0005]]) {
    assert.deepEqual(project(credits,.0001),credits);
    assert.equal(project(credits,.0002),undefined);
    assert.equal(project([-8.21,...credits.slice(1)]),undefined);
    assert.equal(project([...credits.slice(0,-1),-1.01]),undefined);
    assert.equal(project([...credits.slice(0,-1),"1"]),undefined);
  }
  for (const length of [16,18,24,28]) assert.equal(project(Array(length).fill(0)),undefined);
});

test("each feed exposes only bounded, numerical observations and activations", t => {
  const { save, read } = home(t);
  for (const source of ["training", "lan"]) {
    const expected = trace(source, source === "lan" ? 12 : 180);
    const dirty = structuredClone(expected);
    dirty.checkpoint = "private";
    dirty.frames[0].identity = "private";
    dirty.frames[0].weights = [1, 2, 3];
    save(dirty);
    const result = read(source);
    assert.deepEqual(result.sample, expected);
    assert.equal(read(source).sample, result.sample);
    const next = trace(source);
    next.generation++;
    save(next);
    assert.deepEqual(read(source), { sample: next });
  }
});

test("inconsistent traces, malformed files and unsupported sources expose no sample", t => {
  const { folder, save, read } = home(t);
  assert.deepEqual(read("training"), { sample: null });
  for (const change of [
    t => t.version = 2, t => t.driver = "assisted", t => t.source = "lan", t => t.generation = "private",
    t => t.updated = -3, t => t.rival = "private", t => t.frames = [], t => t.frames[1].tick = 0,
    t => t.mode = 3, t => t.frames[0].cars[0][0] = 0, t => t.frames[0].cars[1][0] = 1,
    t => t.frames[0].inputs.pop(), t => t.frames[0].h1.push(4), t => t.frames[0].h2[5] = -101,
    t => t.frames[0].value = "private", t => t.frames[0].reward = null,
    t => t.frames[0].policy[6] = -.1, t => t.frames[0].action[5] = .2,
    t => t.frames[0].path.push([3, "private", 1]), t => t.frames[0].read[4] = 2,
  ]) {
    const sample = trace("training", 2);
    change(sample);
    save(sample, "training");
    assert.equal(read("training").sample, null, String(change));
  }
  for (const sample of [trace("training", 181), trace("lan", 13)]) {
    save(sample);
    assert.equal(read(sample.source).sample, null);
  }
  save(trace("lan"));
  assert.ok(read("lan").sample);
  for (const contents of ["not JSON", "", " ".repeat(160_001)]) {
    save(contents, "lan");
    assert.equal(read("lan").sample, null);
  }
  fs.unlinkSync(path.join(folder, "brain-lan.json"));
  assert.equal(read("lan").sample, null);
  assert.equal(read("../lan").sample, null);
});

test("capture leases pulse independently, only for the requested feed", t => {
  const { folder, read } = home(t);
  const training = path.join(folder, "brain-training-watch"), lan = path.join(folder, "brain-watch");
  t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
  read("training");
  assert.deepEqual(fs.readdirSync(folder), ["brain-training-watch"]);
  fs.utimesSync(training, 1000, 1000);
  read("lan");
  assert.ok(fs.existsSync(lan));
  fs.utimesSync(lan, 1000, 1000);
  t.mock.timers.tick(2999);
  read("training");
  assert.equal(fs.statSync(training).mtimeMs, 1_000_000);
  t.mock.timers.tick(1);
  read("training");
  assert.ok(fs.statSync(training).mtimeMs > 1_000_000);
  assert.equal(fs.statSync(lan).mtimeMs, 1_000_000);
  assert.deepEqual(fs.readdirSync(folder).sort(), ["brain-training-watch", "brain-watch"]);
});

function recording(folder, id, done=true) {
  const dir = path.join(folder, "brain-games", String(id));
  fs.mkdirSync(dir, {recursive:true});
  const game = {id, mode:1, side:1, updated:id+100, length:5, score:[2,1], done, starts:[0,2]};
  const manifest = (extra={}) => fs.writeFileSync(path.join(dir,"manifest.json"),
    JSON.stringify({...game, version:1, private:"secret", ...extra}));
  manifest();
  const bytes = Buffer.alloc(18262);
  bytes.fill(255,0,4);
  function chunk(start, count, final) {
    const packet = { ...trace("training", count), architecture:"large", hiddenWidth:512, precision:true,
      leagueUpdate:30+start, updated:id+start, rival:"self", match:{id, start, done:final, score:final?[2,1]:[1,1]} };
    for (const frame of packet.frames) {
      frame.network = bytes.toString("base64");
      frame.leagueUpdate = packet.leagueUpdate;
      frame.score = start || frame.tick ? [1,1] : [1,0];
      frame.overtime = !!start;
    }
    return packet;
  }
  const first = chunk(0,2,false), last = chunk(2,3,done);
  function write(start, packet) {
    const tmp = path.join(dir, "new.gz");
    fs.writeFileSync(tmp, gzipSync(JSON.stringify({...packet, private:"secret"})));
    fs.renameSync(tmp, path.join(dir,start+".json.gz"));
  }
  write(0, first);
  write(2, last);
  return {dir, game, first, last, manifest, write, lease:path.join(dir,"watch")};
}

test("full games are ordered by completion and seek by exact decision offset over authenticated POST", async t => {
  const { folder, read } = home(t);
  const server = await listenForTraining(assert.fail,null,null,null,read);
  t.after(()=>server.close());
  const {token, port} = server.config;
  const request = (query, auth=token) => fetch("http://127.0.0.1:"+port+"/brain/"+query,
    {method:"POST",headers:{Origin:"null","X-Norm-Token":auth}});
  const get = async query => (await request("training?"+query)).json();
  const id = Date.now();
  const early = recording(folder,id-10), current = recording(folder,id), warming = recording(folder,id+10,false);
  for (const query of ["training?games","training?games&watch="+id,"training?game="+id+"&start=0"])
    assert.equal((await request(query,"bad")).status,403);
  for (const query of ["lan?games","lan?game=1&start=0","training?games&watch=../1","training?games&watch=1&extra=2",
    "training?game=1","training?game=01&start=0","training?game=1&start=-1","training?game=1&start=15000",
    "training?game=1&start=2&after=0","training?game=1&start=2.0","training?game=1&start=../3"])
    assert.equal((await request(query)).status,403);
  const marker = path.join(folder,"brain-training-watch");
  assert.ok(!fs.existsSync(marker));
  const expected = {games:[current.game,early.game,warming.game]};
  assert.deepEqual(await get("games"),expected);
  assert.ok(!fs.existsSync(marker), "Full matches should not request duplicate clip exports");
  assert.deepEqual(await get("games&watch="+warming.game.id),expected);
  assert.deepEqual(await get("game="+warming.game.id+"&start=0"),{sample:null});
  assert.ok(!fs.existsSync(warming.lease));
  assert.deepEqual(await get("game="+id+"&start=1"),{sample:null});
  assert.ok(!fs.existsSync(current.lease));
  assert.deepEqual(await get("games&watch="+id),expected);
  assert.ok(fs.existsSync(current.lease));
  assert.deepEqual(await get("game="+id+"&start=2"),{sample:current.last});
  assert.deepEqual(await get("game="+id+"&start=0"),{sample:current.first});
  assert.deepEqual(await get("game="+early.game.id+"&start=0"),{sample:early.first});
  assert.ok(fs.existsSync(early.lease));
  assert.ok(!fs.existsSync(path.join(folder,"brain-watch")));
});

test("game leases survive pause and repeat reads reuse the last validated chunks", async t => {
  const {folder,read} = home(t);
  const {game,lease} = recording(folder,42);
  t.mock.timers.enable({apis:["Date"], now:Date.now()});
  const load = () => read("training",{game:game.id,start:2});
  const pulse = () => read("training",{games:true,watch:game.id});
  const result = await load();
  assert.ok(result.sample);
  fs.utimesSync(lease,1000,1000);
  t.mock.timers.tick(2999);
  assert.equal((await load()).sample,result.sample);
  await pulse();
  assert.equal(fs.statSync(lease).mtimeMs,1_000_000);
  t.mock.timers.tick(1);
  await pulse();
  assert.ok(fs.statSync(lease).mtimeMs>1_000_000);
});

test("malformed manifests, corrupt rollouts and mismatched scores never substitute a different play", async t => {
  const {folder,read} = home(t);
  const {dir,game,first,last,manifest,write} = recording(folder,99);
  const list = () => read("training",{games:true});
  const load = (start=2) => read("training",{game:99,start});
  for (const extra of [{id:100},{version:2},{mode:4},{side:-1},{length:15001},{length:99},{starts:[]},
    {starts:[1]},{starts:[0,2,2]},{starts:[0,3,2]},{starts:[0,1.5]},{starts:[0,5]},{done:1},
    {score:[1]},{updated:"private"},{padding:"x".repeat(17000)}]) {
    manifest(extra);
    assert.deepEqual(await list(),{games:[]});
    assert.deepEqual(await load(),{sample:null});
  }
  manifest();
  assert.deepEqual(await list(),{games:[game]});
  for (const data of [{id:1},{start:1},{done:false},{score:[1,1]}]) {
    write(2,{...last,match:{...last.match,...data}});
    assert.deepEqual(await load(),{sample:null});
  }
  for (const data of [{frames:last.frames.slice(1)},{frames:last.frames.map(v=>({...v,network:undefined}))},
    {frames:last.frames.map(v=>({...v,leagueUpdate:undefined}))}]) {
    write(2,{...last,...data});
    assert.deepEqual(await load(),{sample:null});
  }
  write(0,{...first,match:{...first.match,done:true}});
  assert.deepEqual(await load(0),{sample:null});
  write(2,last);
  manifest({side:0});
  assert.deepEqual(await load(),{sample:null});
  manifest();
  assert.deepEqual(await load(),{sample:last});
  const file = path.join(dir,"2.json.gz");
  fs.writeFileSync(file,"damaged");
  assert.deepEqual(await load(),{sample:null});
  write(2,{...last,padding:"x".repeat(16*1024*1024)});
  assert.deepEqual(await load(),{sample:null});
  fs.truncateSync(file,16*1024*1024+1);
  assert.deepEqual(await load(),{sample:null});
  fs.unlinkSync(file);
  assert.deepEqual(await load(),{sample:null});
});

test("a linked game directory cannot load rollouts or place a lease outside the cache", async t => {
  const {folder,read} = home(t);
  const {dir,lease} = recording(folder,123);
  const external = path.join(folder,"external");
  fs.renameSync(dir,external);
  fs.symlinkSync(external,dir,"junction");
  assert.deepEqual(await read("training",{games:true,watch:123}),{games:[]});
  assert.deepEqual(await read("training",{game:123,start:0}),{sample:null});
  assert.ok(!fs.existsSync(path.join(external,path.basename(lease))));
});

test("only authenticated empty dashboard POSTs can request the two brain feeds", async t => {
  const requests = [];
  const host = await listenForTraining(assert.fail, null, null, null, source => {
    requests.push(source);
    return { sample: null };
  });
  t.after(() => host.close());
  const { token, port } = host.config;
  const headers = { Origin: "null", "X-Norm-Token": token };
  const request = (route, options = {}) => fetch("http://127.0.0.1:" + port + route,
    { method: "POST", headers, ...options });
  for (const route of ["/brain", "/brain/", "/brain/train", "/brain/lan/", "/brain/%6can", "/brain/training?name=test"])
    assert.equal((await request(route)).status, 403);
  for (const options of [{ method: "GET" }, { body: "{}" }, { headers: { Origin: "null" } },
    { headers: { ...headers, Origin: "http://localhost" } }, { headers: { ...headers, "X-Norm-Token": "wrong" } }])
    assert.equal((await request("/brain/lan", options)).status, 403);
  assert.equal((await request("/brain/training", { method: "OPTIONS", headers: {
    Origin: "null", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-norm-token",
  } })).status, 204);
  assert.deepEqual(requests, []);
  for (const source of ["training", "lan"]) {
    const response = await request("/brain/" + source);
    assert.equal(response.headers.get("cache-control"), "no-store");
    assert.deepEqual(await response.json(), { sample: null });
  }
  assert.deepEqual(requests, ["training", "lan"]);
  const cached = await listenForTraining(assert.fail, null, null, null, () => ({sample:{ updated:777 }}));
  t.after(() => cached.close());
  const query = after => fetch("http://127.0.0.1:"+cached.config.port+"/brain/training?after="+after,
    { method:"POST", headers:{ ...headers, "X-Norm-Token":cached.config.token } });
  assert.equal((await query("777")).status,204);
  assert.deepEqual(await (await query("776")).json(), { sample:{ updated:777 } });
  assert.equal((await query("777&extra=1")).status,403);
  const other = await listenForTraining(assert.fail);
  t.after(() => other.close());
  assert.equal((await fetch("http://127.0.0.1:" + other.config.port + "/brain/lan", {
    method: "POST", headers: { ...headers, "X-Norm-Token": other.config.token },
  })).status, 403);
});
