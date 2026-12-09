import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { gzipSync } from "node:zlib";
import { startTestRelay } from "./test-fixture.mjs";
const admin = randomBytes(32).toString("base64url");
const mf = await startTestRelay(admin);
const req = (path, data, token = admin, method = "POST") => mf.dispatchFetch("https://norm.test" + path, {
  method,
  headers: { ...(token ? { Authorization: "Bearer " + token } : {}),
    ...(data ? { "Content-Type": Buffer.isBuffer(data) ? "application/gzip" : "application/json" } : {}) },
  body: data ? (Buffer.isBuffer(data) ? data : JSON.stringify(data)) : undefined,
});
const ask = async (path, data, token, status = 200, method = "POST") => {
  const response = await req(path, data, token, method);
  const json = await response.json();
  assert.equal(response.status, status, path + " " + JSON.stringify(json));
  return json;
};
const owner = { link: randomUUID(), guild: "111111111111111111", user: "222222222222222222", playerId: "Steam|1234|0" };
const pair = async (member = owner) => {
  const { code } = await ask("/v1/admin/enroll", member);
  await ask("/v1/pair", { code, playerId: "Epic|other|0" }, null, 403);
  const paired = await ask("/v1/pair", { code, playerId: member.playerId }, null);
  assert.equal(paired.protocol, 2);
  await ask("/v1/pair", { code, playerId: member.playerId }, null, 403);
  return paired.token;
};
const batch = (id, payload, token, status) => ask("/v2/batches/" + id, payload, token, status, "PUT");
const source = Buffer.from('{"capture":"' + randomUUID() + '","seq":1,"record":{"kind":"sample","utc":"2026-12-07T01:00:00Z","game":{},"self":{"Goals":2}}}\n');
const body = gzipSync(source);
try {
  const db = await mf.getD1Database("DB");
  await ask("/v2/admin/health", {}, "wrong", 401);
  assert.equal((await ask("/v2/admin/health", {})).protocol, 2);
  const token = await pair();
  const otherLink = randomUUID();
  const other = await pair({ ...owner, user: "333333333333333333", link: otherLink });
  const id = randomUUID(), bad = randomUUID();
  assert.deepEqual(await batch(id, body, null, 401), { error: "invalid_device", protocol: 2 });
  await batch(id, Buffer.alloc(18), token, 400);
  await batch(id, Buffer.alloc(1048577), token, 413);
  await ask("/v1/records", { records: [] }, token, 426);
  await batch(id, body, token, 202);
  await batch(id, body, token, 202);
  await batch(id, gzipSync("different contents"), token, 409);
  assert.deepEqual(await ask("/v2/receipts", { ids: [id] }, other), { committed: [], pending: [], rejected: [] });
  assert.deepEqual(await ask("/v2/receipts", { ids: [id] }, token), { committed: [], pending: [id], rejected: [] });
  const page = await ask("/v2/admin/pull", {});
  assert.deepEqual(page, { items: [{ id, link: owner.link, body: body.toString("base64") }], more: false });
  const ack = { items: [{ id, link: owner.link, status: "committed" }] };
  await ask("/v2/admin/ack", ack, other, 401);
  await ask("/v2/admin/ack", ack);
  await ask("/v2/admin/ack", ack);
  assert.deepEqual(await ask("/v2/receipts", { ids: [id] }, token), { committed: [id], pending: [], rejected: [] });
  assert.equal((await batch(id, body, token, 200)).status, "committed");
  await batch(id, gzipSync("different contents"), token, 409);
  await batch(bad, body, token, 202);
  await ask("/v2/admin/ack", { items: [{ id: bad, link: owner.link, status: "rejected" }] });
  assert.equal((await batch(bad, body, token, 422)).status, "rejected");
  assert.deepEqual(await ask("/v2/receipts", { ids: [bad] }, token), { committed: [], pending: [], rejected: [bad] });
  const counts = () => db.prepare("SELECT accepted,bytes_waiting FROM queue_budget WHERE id=1").first();
  assert.deepEqual(await counts(), { accepted: 2, bytes_waiting: 0 });
  const expired = randomUUID();
  await batch(expired, body, token, 202);
  await db.prepare("UPDATE pending SET created=0 WHERE batch=?").bind(expired).run();
  await (await mf.getWorker()).scheduled({ cron: "*/15 * * * *", scheduledTime: Date.now() });
  assert.deepEqual(await ask("/v2/receipts", { ids: [expired] }, token), { committed: [], pending: [], rejected: [] });
  assert.equal((await counts()).bytes_waiting, 0);
  await batch(expired, body, token, 202);
  await ask("/v2/admin/ack", { items: [{ id: expired, link: owner.link, status: "committed" }] });
  // Two individually valid large batches exceed the combined pull limit. Only one payload is returned.
  const bigBody = gzipSync(randomBytes(1048000));
  assert.ok(bigBody.length > 1000000 && bigBody.length <= 1048576);
  for (let n = 0; n < 2; n++) await batch(randomUUID(), bigBody, token, 202);
  const large = await ask("/v2/admin/pull", {});
  assert.equal(large.more, true); assert.equal(large.items.length, 1);
  assert.deepEqual(Buffer.from(large.items[0].body, "base64"), bigBody);
  const dailyLimit = async (device = token) => {
    const before = Math.floor(Date.now()/1000);
    const response = await req("/v2/batches/" + randomUUID(), body, device, "PUT");
    const after = Math.floor(Date.now()/1000);
    const midnight = (Math.floor(before/86400) + 1) * 86400;
    assert.equal(response.status, 429);
    assert.deepEqual(await response.json(), { error: "daily_upload_limit" });
    const delay = Number(response.headers.get("retry-after"));
    assert.ok(delay >= Math.max(1, midnight - after) && delay <= midnight - before);
  };
  await db.prepare("UPDATE queue_budget SET accepted=19999 WHERE id=1").run();
  await batch(randomUUID(), body, token, 202);
  await dailyLimit(other);
  await batch(large.items[0].id, bigBody, token, 202);
  await batch(large.items[0].id, body, token, 409);
  assert.equal((await batch(id, body, token, 200)).status, "committed");
  assert.equal((await counts()).accepted, 20000);
  await db.prepare("UPDATE queue_budget SET utc_day=-1 WHERE id=1").run();
  await batch(randomUUID(), body, token, 202);
  assert.equal((await counts()).accepted, 1);
  // Simulate cross-midnight pending backlog near the reserved limit. Retiring these is
  // allowed; even if today's accepted count is low the relay does not spend their reserve.
  await db.prepare("UPDATE queue_budget SET charged=180000 - (pending_count+1)*5 - 4 WHERE id=1").run();
  await batch(randomUUID(), body, token, 202);
  await dailyLimit();
  await db.prepare("UPDATE queue_budget SET work_day=-1 WHERE id=1").run();
  await batch(randomUUID(), body, token, 202);
  await db.prepare("UPDATE links SET accepted=799 WHERE link=?").bind(owner.link).run();
  await batch(randomUUID(), body, token, 202);
  await dailyLimit();
  assert.deepEqual((await ask("/v2/receipts", { ids: [id] }, token)).committed, [id]);
  const otherId = randomUUID();
  await batch(otherId, body, other, 202);
  await ask("/v2/admin/ack", { items: [{ link: otherLink, id: otherId, status: "committed" }] });
  await db.prepare("UPDATE links SET utc_day=-1 WHERE link=?").bind(owner.link).run();
  await batch(randomUUID(), body, token, 202);
  assert.equal(await db.prepare("SELECT accepted FROM links WHERE link=?").bind(owner.link).first("accepted"), 1);
  await db.prepare("UPDATE queue_budget SET bytes_waiting=bytes_waiting+? WHERE id=1").bind(260*1024*1024).run();
  const full = await req("/v2/batches/" + randomUUID(), body, token, "PUT");
  assert.equal(full.status, 429);
  assert.equal(full.headers.get("retry-after"), "300");
  assert.notEqual((await full.json()).error, "daily_upload_limit");
  await db.prepare("UPDATE queue_budget SET bytes_waiting=bytes_waiting-? WHERE id=1").bind(260*1024*1024).run();
  await ask("/v1/admin/revoke", { link: owner.link });
  await batch(id, body, token, 401);
  await ask("/v1/admin/enroll", owner, admin, 403);
  assert.equal((await counts()).bytes_waiting, 0);
  assert.deepEqual(await ask("/v2/admin/pull", {}), { items: [], more: false });
  // The D1 emulator accounts for writes to indexes and by triggers too. Exercise the same
  // table columns as normal acceptance, terminal receipt update and DELETE for a redeemed link.
  const second = await db.prepare("SELECT link FROM links WHERE token IS NOT NULL").first();
  const meteredId = randomUUID();
  const create = await db.prepare("INSERT INTO pending(link,batch,created,digest,body) VALUES(?,?,?,?,?)")
    .bind(second.link, meteredId, Math.floor(Date.now()/1000), "a".repeat(64), body).run();
  const close = await db.batch([
    db.prepare("UPDATE links SET receipts=substr(receipts||?, -52224) WHERE link=?")
      .bind("|C" + meteredId + "a".repeat(64), second.link),
    db.prepare("DELETE FROM pending WHERE link=? AND batch=?").bind(second.link, meteredId),
  ]);
  console.log("D1 local row writes for insert/complete/delete:", create.meta.rows_written, ...close.map(q => q.meta.rows_written));
  assert.ok(create.meta.rows_written <= 4 && close.reduce((sum,q) => sum + q.meta.rows_written,0) <= 5);
  await ask("/v1/device", null, other, 200, "DELETE");
  await ask("/v2/receipts", { ids: [id] }, other, 401);
  console.log("Cloudflare Worker, D1 migrations, budgets, paging, receipts and revocation passed locally.");
} finally { await mf.dispose(); }
