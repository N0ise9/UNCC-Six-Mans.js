import assert from "node:assert/strict";
import { test } from "node:test";
import { gzipSync } from "node:zlib";
import { loadTrainingPatterns, loadWalkthroughPage } from "../cloudflare/public/companion-assets/walkthrough-transport.mjs";
import { parseTrainingRequest, parseWalkthroughCatalog } from "../../src/services/companionProtocol.ts";

const guild="800000000000000000", playerId="811111111111111111";
const cursor="1789012345678."+"a".repeat(32);
function relay(t, result) {
  const keys=[];
  t.mock.method(globalThis,"fetch",async (url,{headers,cache})=>{
    assert.equal(url,"/v2/analytics/walkthrough");
    assert.equal(cache,"no-store");
    assert.equal(headers["X-Analytics-Guild"],guild);
    keys.push(headers["X-Walkthrough-Item"]);
    const data=gzipSync(JSON.stringify(result)).toString("base64");
    return Response.json({part:0,parts:1,request:"one",data});
  });
  return keys;
}

test("walkthrough search sends one exact catalog key without requesting intervening pages",async t=>{
  const response={matches:[],total:1234,nextCursor:null};
  const keys=relay(t,response);
  const filter={day:"2026-11-01",teamSize:2,playerId};
  assert.deepEqual(await loadWalkthroughPage(guild,null,null,{...filter,offset:800}),response);
  assert.deepEqual(keys,[`catalog/?day=2026-11-01&size=2&offset=800&player=${playerId}`]);
  assert.deepEqual(parseWalkthroughCatalog(keys[0].slice(8)),{
    day:filter.day,id:null,offset:800,player:playerId,size:2,time:null,
  });
  await loadWalkthroughPage(guild,cursor,null,filter);
  assert.deepEqual(parseWalkthroughCatalog(keys[1].slice(8)),{
    day:filter.day,id:"a".repeat(32),offset:0,player:playerId,size:2,time:new Date(1789012345678),
  });
});

test("training requests separate the latest games from samples across the library",async t=>{
  const keys=relay(t,{games:12});
  await loadTrainingPatterns(guild,3,"pro",null,false);
  await loadTrainingPatterns(guild,3,"pro",null,true);
  assert.deepEqual(keys,["training/3/pro","training/3/pro/sample"]);
  assert.deepEqual(keys.map(parseTrainingRequest),[false,true].map(sample=>({sample,size:3,source:"pro"})));
  for (const key of ["training/5/all","training/1/mixed","training/1/ssl/file"]) assert.equal(parseTrainingRequest(key),null);
});

test("previous hosts can still return unfiltered history and never masquerade as empty search results",async t=>{
  const response={matches:[],nextCursor:null};
  const keys=relay(t,response);
  assert.deepEqual(await loadWalkthroughPage(guild,null,null,{day:"",teamSize:null,offset:0}),response);
  assert.deepEqual(await loadWalkthroughPage(guild,cursor),response);
  await assert.rejects(loadWalkthroughPage(guild,null,null,{offset:40}),/Update the Norm bot/);
  assert.deepEqual(keys,["catalog/","catalog/"+cursor,"catalog/?day=&size=&offset=40&player="]);
});
