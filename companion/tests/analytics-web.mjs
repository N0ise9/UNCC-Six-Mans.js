import assert from "node:assert/strict";
import { test } from "node:test";
import { boostProjection, carStateReading, finishingProjection, focusAreas, measurement, monthlyComparison, monthlySeries,
  onFieldHabits, recentGames, styleReading } from "../cloudflare/public/companion-assets/analytics-math.mjs";
import { readSnapshot } from "../cloudflare/public/companion-assets/analytics-pages.mjs";
import { boostBands, cellAt, cellName, defaultLayer, fieldGrid, fieldRoutes } from "../cloudflare/public/companion-assets/analytics-field.mjs";
import { observedFrame } from "../cloudflare/public/companion-assets/walkthrough-field.mjs";
import { walkthroughFormat } from "../cloudflare/public/companion-assets/walkthrough.mjs";

test("walkthrough roles reflect confirmed team size and avoid guessing at missing formats",()=>{
  for (const [size,roles] of [[1,["solo"]],[2,["first","last"]],[3,["first","support","last"]],[4,["first","support","last"]]]) {
    const format=walkthroughFormat(size);
    assert.equal(format.label,size+"v"+size);
    assert.deepEqual(Object.keys(format.roles),roles);
  }
  assert.match(walkthroughFormat(2).roles.last,/2nd man/);
  assert.match(walkthroughFormat(3).roles.support,/2nd man/);
  assert.match(walkthroughFormat(3).roles.last,/3rd man/);
  assert.match(walkthroughFormat(4).roles.support,/Middle/);
  assert.match(walkthroughFormat(4).roles.last,/4th man/);
  assert.equal(walkthroughFormat(5).label,"5v5");
  assert.deepEqual(walkthroughFormat(5).roles,{});
  for (const unknown of [null,undefined,0,2.5,"2",9]) {
    assert.equal(walkthroughFormat(unknown).label,"Format unknown");
    assert.deepEqual(walkthroughFormat(unknown).roles,{});
  }
});

test("walkthrough playback preserves missing heights, camera cuts, gaps and anonymous observation identities",()=>{
  const a={t:0,ball:[0,0,null],cars:[{id:"linked",p:[0,0,100]},{id:"anonymous",p:[100,200,0]}]};
  const b={t:1000,ball:[200,0,300],cars:[{id:"linked",p:[200,100,200]},{id:"anonymous",p:[300,0,0]}]};
  const actors=new Map([["anonymous",{tracked:false}]]);
  assert.deepEqual(observedFrame([a,b],500,actors),{ball:[100,0,null],
    cars:[{id:"linked",p:[100,50,150]},{id:"anonymous",p:[100,200,0]}]});
  assert.equal(observedFrame([a,{...b,cut:true}],500,actors),null);
  assert.equal(observedFrame([a,{...b,t:10000}],3000,actors),null);
  assert.equal(observedFrame([a,b],4000,actors),null);
  assert.deepEqual(observedFrame([a,{...b,t:4000}],2000,actors,4000).ball,[100,0,null]);
});

test("boost distribution pools reported seconds and preserves unavailable historical measurements", () => {
  assert.deepEqual(boostBands([{boostSamples:500},{boostBands:[1,2,7,0]},{boostBands:[0,4,1,5]}]),
    {counts:[1,6,8,5],total:20});
  assert.deepEqual(boostBands([{boostBands:[-1,2,0,2]}]),{counts:[0,0,0,0],total:0});
});

test("field maps pool reported positions by cell and preserve separate event and time denominators", () => {
  const a={observedSeconds:90,events:{BallHit:8,BoostPickup:5},
    field:{columns:12,rows:15,occupancy:[],touches:[[0,1],[143,2],[179,3]],pickups:[[104,3]]}};
  const b={observedSeconds:25,events:{BallHit:20},field:{columns:12,rows:15,occupancy:[[64,12]],touches:[[0,15],[179,2]]}};
  assert.equal(defaultLayer([a]),"touches");
  assert.equal(defaultLayer([b]),"occupancy");
  const touches=fieldGrid([a,b],"touches");
  assert.equal(touches.total,23);assert.equal(touches.known,28);assert.equal(touches.peak,0);
  assert.deepEqual(touches.thirds,[16,0,7]);
  assert.equal(fieldGrid([a,b],"occupancy").total,12);assert.equal(fieldGrid([a,b],"pickups").total,3);
  assert.deepEqual(fieldGrid([{}],"occupancy").thirds,[0,0,0]);
  assert.equal(cellAt(0,0),0);assert.equal(cellAt(1,1),179);
  assert.match(cellName(cellAt(.5,.5)),/Middle third.*central lane/);
});

test("rotation layers use only complete ordered normalized point sequences", () => {
  const route={at:"2026-12-08T12:00:00Z",points:[[0,0,0],[1000,.5,.5],[2000,1,1]]};
  const broken={...route,points:[route.points[0],[0,.5,.5]]};
  assert.deepEqual(fieldRoutes({field:{routes:[route,broken,{...route,points:[[0,0,0],[500,1.2,1]]}]}}),[route]);
  assert.deepEqual(fieldRoutes({}),[]);
});

function player(goals, shots, saves, games, savesReported) {
  return {windows:{all:{totals:{goals,shots,saves},reported:{goals:games,shots:games,saves:savesReported},shooting:{goals,shots,games}}}};
}
test("comparisons pool the relevant reported games or shots; missing is distinct from zero",() => {
  const a=player(2,5,null,2,0), b=player(5,15,0,5,4);
  assert.equal(measurement([a,b],"all","goals").value,1);
  assert.equal(measurement([a,b],"all","conversion").value,35);
  assert.deepEqual(measurement([a,b],"all","saves"),{sum:0,samples:4,value:0});
  assert.equal(measurement([a],"all","saves").value,null);
  const spec={key:"groundPercent",flag:"ground"};
  assert.deepEqual(styleReading([{styles:{all:{groundPercent:25,flagSamples:{ground:4}}}},
    {styles:{all:{groundPercent:100,flagSamples:{ground:2}}}}],"all",spec),{samples:6,value:50});
});
test("periods use UTC calendar days, exclude future records and keep missing months distinct",() => {
  const a=player(0,0,null,1,0);
  a.recent=["2026-01-08T03:22:00Z","2026-01-02T00:00:00Z","2026-01-01T23:59:59Z","2026-01-08T03:23:00Z"].map(at=>({at}));
  const now="2026-01-08T03:22:00Z";
  assert.deepEqual(recentGames(a,"week",now),a.recent.slice(0,2));
  a.months=[{month:"2025-12",goals:0,reported:{goals:3}},{month:"2026-01",goals:6,reported:{goals:4}}];
  const points=monthlySeries(a,now,"goals");
  assert.equal(points.length,12);assert.equal(points.at(-3).value,null);assert.equal(points.at(-2).value,0);assert.equal(points.at(-1).value,1.5);
});
test("monthly trend comparisons pool only reporting games in the displayed 12 months",() => {
  const now = "2026-01-08T03:22:00Z";
  const row = (month,goals,n) => ({month,goals,reported:{goals:n}});
  const a={months:[row("2025-01",99,1),row("2025-12",3,2),row("2026-01",7,1)]};
  const b={months:[row("2026-01",0,2),row("2025-03",null,0)]};
  assert.equal(monthlyComparison([a,b],now,"goals"),2);
  assert.equal(monthlyComparison([a,b],now,"assists"),null);
});
test("an unusable goals and shots pair leaves conversion unavailable and raw goals visible",() => {
  const invalid = player(3,1,0,1,1), valid=player(1,2,0,1,1);
  assert.equal(measurement([invalid],"all","conversion").value,null);
  assert.equal(measurement([invalid],"all","goals").value,3);
  assert.equal(measurement([invalid,valid],"all","conversion").value,50);
});
test("coaching requires comparable evidence and distinguishes observed differences from thin samples",() => {
  assert.deepEqual(focusAreas(player(5,12,1,1,1),[player(1,2,1,1,1)],"all"),{compared:0,strength:undefined,practice:undefined});
  const focus=focusAreas(player(15,40,0,8,8),[player(8,40,12,8,8)],"all");
  assert.ok(focus.strength);assert.equal(focus.practice.key,"saves");
  const peer=player(0,4,0,1,1);
  const pooled=focusAreas(player(3,12,0,3,3),[peer,peer,peer],"all");
  assert.equal(pooled.compared,3);
  assert.equal(pooled.strength.key,"goals");
  assert.equal(pooled.strength.peer.value,0);
  assert.equal(pooled.practice,undefined);
});
test("boost coaching uses the selected window and a sufficiently sampled weighted comparison",() => {
  const boost = (boostSamples,lowBoostPercent) => ({boostSamples,lowBoostPercent});
  const owner = {name:"Player",styles:{all:boost(1000,35),week:boost(123,0)}};
  const peer = (samples,percent) => ({styles:{all:boost(samples,percent),week:boost(samples,percent)}});
  const card = (peers,period="all") => onFieldHabits({player:owner,peers,peerLabel:"Server peers",period})
    .find(note => note.tag === "Boost management");
  const baseline = peer(1000,15.6);
  assert.equal(card([baseline]).practice,true);
  assert.equal(card([baseline],"week").practice,false);
  assert.notEqual(card([baseline],"week").title,card([baseline]).title);
  assert.equal(card([]).practice,false);
  assert.equal(card([peer(1,0)]).practice,false);
  assert.equal(card([peer(150,0),peer(1000,40)]).practice,false);
  assert.equal(card([baseline],"month"),undefined);
});
test("eight measured contacts below three meters do not generate a high-touch drill",() => {
  const style = {contactHeightSamples:8,highContactPercent:0};
  const notes = onFieldHabits({player:{name:"Player",styles:{all:style}},peers:[],period:"all",peerLabel:"Server peers"});
  const contact = notes.find(note => note.tag === "Ball contact");
  assert.equal(contact.practice,false);
  assert.match(contact.body,/\b8\b/);
  assert.match(contact.body,/below 3 m\./);
  assert.doesNotMatch(contact.body,/pick a high touch|review a high touch|find a high touch/i);
});

test("boost coaching scales observation time while preserving the boost scale", () => {
  const style = {boostSamples:86400, observedSeconds:86400, lowBoostSeconds:0, lowBoostPercent:0, boostBands:[0,0,0,86400]};
  const note = onFieldHabits({player:{name:"Player",styles:{all:style}},peers:[],period:"all",peerLabel:"Server peers"})[0];
  assert.match(note.body,/throughout 24 hours of observed play/);
  assert.match(note.body,/75–100 range totaled 24 hours/);
});

test("a single low-boost reading in a large history remains visible even when the stored rate rounds to zero",() => {
  const style = {boostSamples:40000, lowBoostSeconds:1, lowBoostPercent:0};
  const player = {name:"Player",styles:{all:style}};
  const row = onFieldHabits({player,peers:[],period:"all",peerLabel:"Server peers"})[0];
  assert.match(row.body,/<0\.1%/);
  assert.equal(row.practice,false);
  assert.deepEqual(boostProjection(style),{baseline:1,projected:1});
  assert.deepEqual(boostProjection(style,0),{baseline:1,projected:0});
});
test("car-state coverage separates active, reported, and observed seconds across players",() => {
  const flag = {key:"wallPercent",flag:"wall"};
  const profile = stats => ({styles:{all:stats}});
  const sparse = profile({observedSeconds:123,flagSamples:{wall:2},wallPercent:100});
  const measured = profile({observedSeconds:50,flagSamples:{wall:40},flagTrueSeconds:{wall:10},wallPercent:25});
  const absent = profile({observedSeconds:7});
  assert.deepEqual(carStateReading([sparse,measured,absent],"all",flag),{active:12,known:42,observed:180,exact:true});
  const rounded = profile({observedSeconds:40000,flagSamples:{wall:40000},wallPercent:100});
  assert.equal(carStateReading([rounded],"all",flag).exact,false);
  rounded.styles.all.flagTrueSeconds = {wall:39999};
  assert.deepEqual(carStateReading([rounded],"all",flag),{active:39999,known:40000,observed:40000,exact:true});
});
test("practice models preserve the measured baseline and bound inputs at physically possible rates",() => {
  const shooting={games:10,goals:5,shots:20};
  assert.deepEqual(finishingProjection(shooting,0,0,10),{baseline:5,projected:5,conversion:.25,shots:2,observedConversion:.25,observedShots:2});
  assert.equal(finishingProjection(shooting,-5,100,3).projected,0);
  assert.equal(finishingProjection({games:1,goals:1,shots:0},1,0,10),null);
  assert.equal(finishingProjection({games:1,goals:2,shots:1},1,0,10),null);
  assert.deepEqual(boostProjection({lowBoostPercent:40,boostSamples:200},15),{baseline:80,projected:30});
  assert.equal(boostProjection({lowBoostPercent:null,boostSamples:0},20),null);
});
test("server comparisons use all snapshot pages from the same guild and viewer", async () => {
  const page = (part=0) => ({part,parts:3,request:"the-snapshot",viewer:"alex",
    snapshot:{version:1,guild:{id:"guild-1"},playerCount:3,players:[{id:String(part)}]}});
  const calls=[];
  const whole = await readSnapshot(page(),async (part,parts,request) => {
    calls.push([part,parts,request]);return page(part);
  });
  assert.deepEqual(calls,[[1,3,"the-snapshot"],[2,3,"the-snapshot"]]);
  assert.deepEqual(whole.snapshot.players.map(p=>p.id),["0","1","2"]);
  assert.deepEqual(whole.viewer,"alex");
  for (const change of [{request:"new"},{viewer:"other"},{part:0},{parts:4},
    {snapshot:{...page(1).snapshot,generatedAt:"another time"}},{snapshot:{...page(1).snapshot,playerCount:1}},
    {snapshot:{...page(1).snapshot,indexing:true}},{snapshot:{...page(1).snapshot,guild:{id:"guild-2"}}},
    {snapshot:page().snapshot}]) {
    await assert.rejects(readSnapshot(page(),async () => ({...page(1),...change})));
  }
  const duplicate = {...page(),snapshot:{...page().snapshot,players:[{id:"0"},{id:"0"}]}};
  await assert.rejects(readSnapshot(duplicate,async () => { throw Error("Unexpected paging"); }),/Duplicate player/);
  const old = {viewer:"alex",snapshot:page().snapshot};
  assert.equal(await readSnapshot(old,() => {throw Error("Unexpected paging");}),old);
  const seriesPage = part => {
    const p = page(part);
    p.snapshot.seriesCount = 2;
    p.snapshot.seriesGameplay = part === 1 ? [] : [{id:"series-"+part}];
    return p;
  };
  const seriesReport = await readSnapshot(seriesPage(0), async part => seriesPage(part));
  assert.deepEqual(seriesReport.snapshot.seriesGameplay.map(s=>s.id),["series-0","series-2"]);
  await assert.rejects(readSnapshot(seriesPage(0),async part => {
    const p=seriesPage(part);
    if(part===2) p.snapshot.seriesGameplay=p.snapshot.seriesGameplay.map(()=>({id:"series-0"}));
    return p;
  }),/Duplicate series/);
  await assert.rejects(readSnapshot(seriesPage(0),async part => {
    const p=seriesPage(part);
    p.snapshot.seriesGameplay=[];
    return p;
  }),/Incomplete series/);
});
