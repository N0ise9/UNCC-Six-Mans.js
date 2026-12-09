import assert from "node:assert/strict";
import { test } from "node:test";
import { boostProjection, finishingProjection, focusAreas, measurement, monthlySeries, recentGames, styleReading } from "../cloudflare/public/companion-assets/analytics-math.mjs";
import { readSnapshot } from "../cloudflare/public/companion-assets/analytics-pages.mjs";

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
test("coaching requires comparable evidence and distinguishes observed differences from thin samples",() => {
  assert.deepEqual(focusAreas(player(5,12,1,1,1),[player(1,2,1,1,1)],"all"),{strength:undefined,practice:undefined});
  const focus=focusAreas(player(15,40,0,8,8),[player(8,40,12,8,8)],"all");
  assert.ok(focus.strength);assert.equal(focus.practice.key,"saves");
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
  for (const change of [{request:"new"},{viewer:"other"},{part:0},{parts:4},{snapshot:{...page(1).snapshot,guild:{id:"guild-2"}}},
    {snapshot:page().snapshot}]) {
    await assert.rejects(readSnapshot(page(),async () => ({...page(1),...change})));
  }
  const old = {viewer:"alex",snapshot:page().snapshot};
  assert.equal(await readSnapshot(old,() => {throw Error("Unexpected paging");}),old);
});
