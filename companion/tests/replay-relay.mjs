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
    async function call(path, data, token=admin, status=200, method="POST") {
      const binary = Buffer.isBuffer(data);
      const res = await dispatch(path, { method, headers: { "Content-Type": binary ? "application/gzip" : "application/json",
        ...(token ? { Authorization: "Bearer " + token } : {}) }, body: binary ? data : JSON.stringify(data) });
      const result = await res.json();
      assert.equal(res.status, status, path + " " + JSON.stringify(result));
      return result;
    }
    async function pair(user) {
      const link = randomUUID(), playerId = "Steam|" + user + "|0";
      const { code } = await call("/v1/admin/enroll", { guild: "111111111111111111", user, link, playerId });
      return { link, ...(await call("/v1/pair", { code, playerId }, null)) };
    }
    const replay = await pair("222222222222222222"), live = await pair("333333333333333333");
    const put = (lane,id,token,status=202) => call("/v2/" + lane + "/" + id, body, token, status, "PUT");
    const pull = opts => call("/v2/admin/pull",opts);
    const ack = items => call("/v2/admin/ack",{ items: items.map(({ id,link }) => ({ id,link,status:"committed" })) });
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
  });
}
