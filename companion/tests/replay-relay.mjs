import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { startTestRelay } from "../cloudflare/test-fixture.mjs";
import { batchQueue } from "../relay/batches.mjs";
import { createRelay } from "../relay/server.mjs";

const body = gzipSync(JSON.stringify({ capture: randomUUID(), seq: 1 }) + "\n");
const migration = name => readFileSync(new URL("../cloudflare/migrations/" + name, import.meta.url), "utf8");

test("pairing migration bounds legacy grants with evidence of actual device use", () => {
  const db = new DatabaseSync(":memory:");
  try {
    db.exec(migration("0001_relay.sql"));
    db.exec(migration("0012_device_profiles.sql"));
    const add = db.prepare("INSERT INTO links(link,guild,user,player,expires,token) VALUES(?,'g','u',?,?,?)");
    add.run("redeemed", "Steam|123|0", 100, "t");
    add.run("unused", "Steam|456|0", 200, null);
    add.run("epic", "Epic|abc|0", 50, "e");
    add.run("unknown", "Steam|789|0", null, "s");
    db.exec("INSERT INTO device_profiles(link,refreshed) VALUES('epic',250)");
    const start = Date.now();
    db.exec(migration("0014_device_pairing_time.sql"));
    const since = id => db.prepare("SELECT paired_since FROM links WHERE link=?").get(id).paired_since;
    assert.equal(since("redeemed"),100999);
    assert.equal(since("unused"),null);
    assert.equal(since("epic"),250999);
    assert.ok(since("unknown") >= start && since("unknown") <= Date.now());
  } finally { db.close(); }
});

test("standalone pairing upgrade retains redeemed millisecond expiries", () => {
  const db = new DatabaseSync(":memory:");
  try {
    db.exec("CREATE TABLE links(link TEXT PRIMARY KEY, expires INTEGER, token BLOB)");
    db.exec("INSERT INTO links VALUES('past',1640995200123,x'01'),('unused',1,NULL),('future',4102444800000,x'02')");
    const start = Date.now();
    db.exec(readFileSync(new URL("../relay/device-pairing.sql", import.meta.url),"utf8"));
    const since = id => db.prepare("SELECT paired_since FROM links WHERE link=?").get(id).paired_since;
    assert.equal(since("past"),1640995200123);
    assert.equal(since("unused"),null);
    assert.ok(since("future") >= start && since("future") <= Date.now());
  } finally { db.close(); }
});

test("Cloudflare migration retains pending live rows and byte accounting", () => {
  const db = new DatabaseSync(":memory:");
  try {
    db.exec(migration("0001_relay.sql"));
    const link = randomUUID(), id = randomUUID();
    db.prepare("INSERT INTO links(link,guild,user,player) VALUES(?,?,?,?)").run(link,"g","u","p");
    db.prepare("INSERT INTO pending(link,batch,created,digest,body) VALUES(?,?,?,?,?)").run(link,id,123,"digest",body);
    db.exec(migration("0005_replay_batches.sql"));
    db.exec(migration("0006_replay_summaries.sql"));
    db.exec(migration("0007_replay_mechanics.sql"));
    db.exec(migration("0008_batch_format.sql"));
    const row = db.prepare("SELECT * FROM pending WHERE link=? AND batch=?").get(link,id);
    assert.equal(row.replay_only, 0);
    assert.equal(row.replay_summary, 0);
    assert.equal(row.replay_mechanics, 0);
    assert.equal(row.format_version, null);
    assert.deepEqual(Buffer.from(row.body), body);
    assert.equal(db.prepare("SELECT bytes_waiting FROM queue_budget").get().bytes_waiting, body.length);
  } finally { db.close(); }
});

test("standalone relay migrates existing live rows on startup and can reopen its queue", () => {
  const db = new DatabaseSync(":memory:");
  try {
    db.exec("CREATE TABLE links(link TEXT PRIMARY KEY); CREATE TABLE pending(id INTEGER PRIMARY KEY)");
    batchQueue(db);
    db.exec("ALTER TABLE batches DROP COLUMN replay_only");
    db.exec("ALTER TABLE batches DROP COLUMN replay_summary");
    db.exec("ALTER TABLE batches DROP COLUMN replay_mechanics");
    db.exec("ALTER TABLE batches DROP COLUMN format_version");
    const id = randomUUID(), link = randomUUID();
    db.prepare("INSERT INTO links VALUES(?)").run(link);
    db.prepare("INSERT INTO batches(link,id,digest,data,updated) VALUES(?,?,?,?,?)").run(link,id,"digest",body,123);
    for (let i=0; i<2; i++) {
      const queue = batchQueue(db);
      assert.deepEqual(queue.pull({}).items, [{ link, id, body: body.toString("base64") }]);
      assert.equal(db.prepare("SELECT bytes FROM queue_size").get().bytes, body.length);
    }
  } finally { db.close(); }
});

test("one paired companion can cover players whose unused pairing codes expire", () => {
  const db = new DatabaseSync(":memory:");
  try {
    db.exec(migration("0001_relay.sql"));
    db.exec(migration("0009_series_scopes.sql"));
    const paired = randomUUID(), unused = randomUUID();
    const add = db.prepare("INSERT INTO links(link,guild,user,player,token) VALUES(?,'g',?,?,?)");
    add.run(paired,"one","one","token");
    add.run(unused,"two","two",null);
    db.exec("INSERT INTO series_scopes VALUES('s','g','start',NULL,'[]','[]',1,0)");
    db.prepare("INSERT INTO series_scope_grants VALUES(?,'s'),(?,'s')").run(paired,unused);
    const withdrawn = () => db.prepare("SELECT withdrawn FROM series_scopes WHERE series='s'").get().withdrawn;
    db.prepare("DELETE FROM links WHERE link=?").run(unused);
    assert.equal(withdrawn(),0);
    db.prepare("DELETE FROM links WHERE link=?").run(paired);
    assert.equal(withdrawn(),1);
  } finally { db.close(); }
});

for (const kind of ["Cloudflare Worker", "Docker relay"]) {
  test(kind + " keeps replay-only uploads pending for a compatible Norm host", async t => {
    const admin = randomBytes(32).toString("base64url");
    let dispatch;
    if (kind === "Cloudflare Worker") {
      const mf = await startTestRelay(admin, { requestLimit: 500 });
      t.after(() => mf.dispose());
      dispatch = (path, opts) => mf.dispatchFetch("https://norm.test" + path, opts);
    } else {
      const server = createRelay({ filename: ":memory:", adminKey: admin });
      server.listen(0, "127.0.0.1");
      await once(server, "listening");
      t.after(() => new Promise(resolve => server.close(resolve)));
      dispatch = (path, opts) => fetch("http://127.0.0.1:" + server.address().port + path, opts);
    }
    async function call(path, data, token=admin, status=200, method="POST", headers={}) {
      const binary = Buffer.isBuffer(data);
      const res = await dispatch(path, { method, headers: { "Content-Type": binary ? "application/gzip" : "application/json",
        ...(token ? { Authorization: "Bearer " + token } : {}), ...headers }, body: binary ? data : JSON.stringify(data) });
      const result = await res.json();
      assert.equal(res.status, status, path + " " + JSON.stringify(result));
      return result;
    }
    async function pair(user) {
      const link = randomUUID(), playerId = "Steam|" + user + "|0";
      const { code } = await call("/v1/admin/enroll", { guild: "111111111111111111", user, link, playerId });
      return { link, ...(await call("/v1/pair", { code, playerId }, null)) };
    }
    const beforePair = Date.now();
    const replay = await pair("222222222222222222"), live = await pair("333333333333333333");
    const guild = "111111111111111111";
    const paired = (links, guildId=guild) => call("/v2/admin/device/paired",{guild:guildId,links});
    const ownGrant = (await paired([replay.link])).paired;
    assert.equal(ownGrant.length,1);
    assert.equal(ownGrant[0].link,replay.link);
    assert.ok(ownGrant[0].since >= beforePair && ownGrant[0].since <= Date.now());
    assert.deepEqual(await paired([replay.link],"999999999999999999"),{paired:[]});
    await call("/v2/admin/device/paired",{guild,links:[replay.link]},replay.token,401);
    await call("/v2/admin/device/paired",{guild,links:Array(129).fill(replay.link)},admin,400);
    const unpaired = {link:randomUUID(),guild,user:"444444444444444445",playerId:"Steam|444444444444444445|0"};
    await call("/v1/admin/enroll",unpaired);
    assert.deepEqual(await paired([unpaired.link]),{paired:[]});
    const rotation = await call("/v1/admin/enroll",{guild,link:replay.link,user:"222222222222222222",playerId:"Steam|222222222222222222|0"});
    replay.token = (await call("/v1/pair",{code:rotation.code,playerId:"Steam|222222222222222222|0"},null)).token;
    assert.deepEqual((await paired([replay.link])).paired,ownGrant);
    const put = (lane,id,token,status=202) => call("/v2/" + lane + "/" + id, body, token, status, "PUT");
    const pull = opts => call("/v2/admin/pull",opts);
    const ack = items => call("/v2/admin/ack",{ items: items.map(({ id,link }) => ({ id,link,status:"committed" })) });
    const seriesBlue = await pair("211111111111111111"), seriesOrange = await pair("311111111111111111");
    const getScopes = (token, legacy=false) => call("/v2/series/scopes", undefined, token, 200, "GET",
      legacy ? {} : {"X-Norm-Series-Version":"8"});
    const series = "777777777777777777", openedAt = new Date(Date.now()-120000).toISOString();
    const teams = [["Steam|211111111111111111|0"], ["Steam|311111111111111111|0"]];
    const publish = {series, guild:"111111111111111111", openedAt, closedAt:null, teams, links:[seriesBlue.link,seriesOrange.link]};
    const seriesId = randomUUID();
    const sendSeries = (token, status) => call("/v7/series-batches/"+seriesId, body, token, status, "PUT");
    await sendSeries(seriesBlue.token,403);
    await call("/v2/admin/series/scope",publish,seriesBlue.token,401);
    await call("/v2/admin/series/scope",publish);
    assert.deepEqual((await getScopes(seriesBlue.token)).scopes, [{series,openedAt,closedAt:null,teams}]);
    const atScope = (when, status=200) => call("/v2/series/scopes?at="+encodeURIComponent(when),undefined,seriesBlue.token,status,"GET");
    assert.equal((await atScope(openedAt)).scopes.length,1);
    assert.deepEqual((await atScope(new Date(Date.parse(openedAt)-1).toISOString())).scopes,[]);
    await atScope("invalid",400);
    const outsider = await pair("888888888888888888");
    assert.deepEqual((await getScopes(outsider.token)).scopes, []);
    await sendSeries(outsider.token,403);
    await sendSeries(seriesBlue.token,202);
    assert.deepEqual((await pull({replayCoaching:true})).items, []);
    const seriesPage = await pull({seriesGameplay:true});
    assert.deepEqual(seriesPage.items, [{link:seriesBlue.link,id:seriesId,body:body.toString("base64"),format:7}]);
    await ack(seriesPage.items);
    const ordinaryId = randomUUID(), partialId = randomUUID();
    const partialSeries = "777777777777777778";
    const partial = { ...publish, series:partialSeries, teams:[[teams[0][0]],[null]], links:[seriesBlue.link] };
    await call("/v2/admin/series/scope",partial);
    assert.deepEqual((await getScopes(seriesBlue.token)).scopes.find(s => s.series === partialSeries).teams,partial.teams);
    assert.deepEqual((await getScopes(seriesBlue.token,true)).scopes.map(s=>s.series),[series]);
    await call("/v8/series-batches/"+partialId,body,outsider.token,403,"PUT");
    await call("/v8/series-batches/"+partialId,body,seriesBlue.token,202,"PUT");
    await call("/v9/context-batches/"+ordinaryId,body,null,401,"PUT");
    await call("/v9/context-batches/"+ordinaryId,body,outsider.token,202,"PUT");
    const finalId = randomUUID();
    await call("/v10/context-batches/"+finalId,body,outsider.token,202,"PUT");
    const taggedId = randomUUID();
    assert.equal((await call("/v11/context-batches/"+taggedId,body,null,401,"PUT")).error,"invalid_device");
    assert.equal((await call("/v11/context-batches/"+taggedId,body,admin,401,"PUT")).error,"invalid_device");
    await call("/v11/context-batches/"+taggedId,body,outsider.token,202,"PUT");
    assert.deepEqual((await pull({seriesGameplay:true})).items,[]);
    const contextPage = await pull({playerContext:true});
    assert.deepEqual(contextPage.items,[{link:outsider.link,id:ordinaryId,body:body.toString("base64"),format:9}]);
    await ack(contextPage.items);
    assert.deepEqual((await pull({playerContext:true})).items,[],"older hosts cannot consume richer replay scoreboards");
    const scoreboardPage = await pull({replayContextScoreboards:true});
    assert.deepEqual(scoreboardPage.items,[{link:outsider.link,id:finalId,body:body.toString("base64"),format:10}]);
    await ack(scoreboardPage.items);
    const oldHost = {playerContext:true,replayContextScoreboards:true,walkthrough:true,walkthroughPlayers:"true"};
    assert.deepEqual((await pull(oldHost)).items,[]);
    const tagged = await pull({walkthroughPlayers:true});
    assert.deepEqual(tagged.items,[{link:outsider.link,id:taggedId,body:body.toString("base64"),format:11}]);
    await ack(tagged.items);
    assert.deepEqual((await call("/v2/receipts",{ids:[taggedId]},outsider.token)).committed,[taggedId]);
    const partialPage = await pull({anonymousSeries:true});
    assert.deepEqual(partialPage.items,[{link:seriesBlue.link,id:partialId,body:body.toString("base64"),format:8}]);
    await ack(partialPage.items);
    const since = new Date().toISOString();
    const expanded = {...partial,teams,links:[seriesBlue.link,seriesOrange.link], linkedSince:[[openedAt],[since]]};
    await call("/v2/admin/series/scope",expanded);
    await call("/v2/admin/series/scope",partial,admin,409);
    assert.deepEqual((await getScopes(seriesOrange.token)).scopes.find(s => s.series === partialSeries).linkedSince,expanded.linkedSince);
    assert.deepEqual((await getScopes(seriesOrange.token,true)).scopes.map(s=>s.series),[series]);
    const closedAt = new Date().toISOString();
    await call("/v2/admin/series/scope",{...publish,closedAt});
    await call("/v2/admin/series/scope",publish);
    assert.equal((await getScopes(seriesOrange.token)).scopes.find(s => s.series === series).closedAt, closedAt);
    await call("/v2/admin/series/scope",{...publish,teams:[teams[1],teams[0]]},admin,409);
    const fieldIds = Array.from({ length: 9 }, () => randomUUID()), liveId = randomUUID();
    const summaryDevice = await pair("444444444444444444");
    const summaryId = randomUUID();
    const mechanicsId = randomUUID();
    const boostId = randomUUID();
    const boostDevice = await pair("555555555555555555");
    const putBoost = status => call("/v5/replay-batches/" + boostId, body, boostDevice.token, status, "PUT");
    const coachId = randomUUID();
    const coachDevice = await pair("666666666666666666");
    const putCoach = status => call("/v6/replay-batches/" + coachId, body, coachDevice.token, status, "PUT");
    await putCoach(202);
    await putBoost(202);
    await call("/v4/replay-batches/" + boostId, body, boostDevice.token,409,"PUT");
    const putMechanics = (status) => call("/v4/replay-batches/" + mechanicsId, body, summaryDevice.token, status, "PUT");
    await putMechanics(202);
    await put("replay-batches",mechanicsId,summaryDevice.token,409);
    const putSummary = (id,token,status) => call("/v3/replay-batches/" + id, body, token, status, "PUT");
    await putSummary(summaryId,null,401);
    await putSummary(summaryId,summaryDevice.token,202);
    await put("replay-batches",summaryId,summaryDevice.token,409);
    assert.equal((await put("replay-batches",fieldIds[0],null,401)).error,"invalid_device");
    for (const id of fieldIds) await put("replay-batches",id,replay.token);
    await put("batches",liveId,live.token);
    await put("replay-batches",liveId,live.token,409);
    await put("batches",liveId,live.token); // Idempotent original lane.
    let oldPage;
    for (const opts of [{}, { analytics:true }, { replayPositions:"true" }, { replayPositions:false }]) {
      oldPage = await pull(opts);
      assert.deepEqual(oldPage.items,[{ id:liveId, link:live.link, body:body.toString("base64") }]);
      assert.equal(oldPage.more,false);
    }
    await ack(oldPage.items);
    const empty = await pull({});
    assert.deepEqual(empty.items,[]);
    assert.equal(empty.more,false);
    assert.deepEqual((await call("/v2/receipts",{ ids:fieldIds },replay.token)).pending,fieldIds);
    const first = await pull({ replayPositions:true, analytics:true });
    assert.deepEqual(first.items.map(row => row.id),fieldIds.slice(0,8));
    assert.ok(first.more);
    for (const row of first.items) assert.deepEqual(Buffer.from(row.body,"base64"),body);
    await ack(first.items);
    const last = await pull({ replayPositions:true });
    assert.deepEqual(last.items.map(row => row.id),fieldIds.slice(8));
    assert.equal(last.more,false);
    await ack(last.items);
    assert.deepEqual((await call("/v2/receipts",{ ids:fieldIds },replay.token)).committed,fieldIds);
    assert.equal((await put("replay-batches",fieldIds[0],replay.token,200)).status,"committed");
    assert.deepEqual((await pull({replayPositions:true,replaySummaries:"true"})).items,[]);
    assert.deepEqual((await call("/v2/receipts",{ids:[summaryId]},summaryDevice.token)).pending,[summaryId]);
    const scorePage = await pull({replayPositions:true,replaySummaries:true});
    assert.deepEqual(scorePage.items.map(row => row.id),[summaryId]);
    await ack(scorePage.items);
    assert.equal((await putSummary(summaryId,summaryDevice.token,200)).status,"committed");
    assert.deepEqual((await pull({replayPositions:true,replaySummaries:true,replayMechanics:"true"})).items,[]);
    const mechanicsPage = await pull({replayMechanics:true});
    assert.deepEqual(mechanicsPage.items.map(row => row.id),[mechanicsId]);
    await ack(mechanicsPage.items);
    assert.equal((await putMechanics(200)).status,"committed");
    assert.deepEqual((await pull({replayMechanics:true,replayPositions:true,replaySummaries:true,replayBoost:"true"})).items,[]);
    const boostPage = await pull({replayBoost:true});
    assert.deepEqual(boostPage.items.map(row => row.id),[boostId]);
    await ack(boostPage.items);
    assert.equal((await putBoost(200)).status,"committed");
    assert.deepEqual((await pull({replayBoost:true,replayCoaching:"true"})).items,[]);
    const coachPage = await pull({replayCoaching:true});
    assert.deepEqual(coachPage.items.map(row => row.id),[coachId]);
    await ack(coachPage.items);
    assert.equal((await putCoach(200)).status,"committed");
    await call("/v1/admin/revoke",{link:seriesOrange.link});
    assert.deepEqual(await paired([seriesOrange.link]),{paired:[]});
    assert.deepEqual((await getScopes(seriesBlue.token)).scopes, []);
    assert.equal((await sendSeries(seriesBlue.token,200)).status,"committed");
    await call("/v7/series-batches/"+randomUUID(),body,seriesBlue.token,403,"PUT");
  });
}
