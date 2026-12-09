import assert from "node:assert/strict";
import { randomBytes, randomUUID } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { startTestRelay } from "./test-fixture.mjs";

const key = randomBytes(32).toString("base64url");
async function fixture() {
  if (!process.argv.includes("--sqlite")) {
    const mf = await startTestRelay(key, { requestLimit: 500 });
    return { dispatch: mf.dispatchFetch.bind(mf), db: await mf.getD1Database("DB"), endpoint: "https://norm.test", close: () => mf.dispose() };
  }
  const { createRelay } = await import("../relay/server.mjs");
  const { DatabaseSync } = await import("node:sqlite");
  const temp = mkdtempSync(path.join(tmpdir(), "norm-analytics-relay-")), filename = path.join(temp, "queue.sqlite");
  const server = createRelay({ filename, adminKey: key });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const endpoint = "http://127.0.0.1:" + server.address().port;
  const db = new DatabaseSync(filename);
  return { dispatch: fetch, endpoint, db, async close() {
    await new Promise(resolve => server.close(resolve));
    db.close();
    rmSync(temp, { recursive: true, force: true });
  } };
}
const { dispatch, endpoint, db, close } = await fixture();
async function call(path, status, { body, token, cookie, guild, part, request, origin, method = "POST" } = {}) {
  const res = await dispatch(endpoint + path, { method, headers: {
    ...(body ? { "Content-Type": "application/json" } : {}), ...(token ? { Authorization: "Bearer " + token } : {}),
    ...(cookie ? { Cookie: cookie } : {}), ...(guild ? { "X-Analytics-Guild": guild } : {}), ...(origin ? { Origin: origin } : {}),
    ...(part !== undefined ? { "X-Analytics-Part": String(part) } : {}), ...(request ? { "X-Analytics-Request": request } : {})
  }, ...(body ? { body: JSON.stringify(body) } : {}) });
  const data = await res.json();
  assert.equal(res.status, status, path + " " + JSON.stringify(data).slice(0, 200));
  assert.equal(res.headers.get("Cache-Control"), "no-store");
  return { data, headers: res.headers };
}
const admin = (path, body, status = 200) => call("/v2/admin/" + path, status, { body, token: key }).then(r => r.data);
const page = (cookie, status, guild, part, request) => call("/v2/analytics/data", status, { method: "GET", cookie, guild, part, request });
const result = (job, snapshot, status = 200) => admin("analytics/result", { ...job, snapshot }, status);
const makeSnapshot = guild => ({ version: 1, guild: { id: guild, name: "Fixture server" }, players: [] });
const alpha = "111111111111111111", beta = "222222222222222222", user = "333333333333333333", other = "444444444444444444";
const open = (guild, viewer = user) => admin("analytics/open", { guild, user: viewer });
async function redeem({ url }, expectedGuild) {
  const landing = new URL(url);
  assert.equal(landing.origin, endpoint);
  assert.equal(landing.pathname, "/analytics");
  assert.match(landing.hash, /^#[A-Za-z0-9_-]{43}$/);
  const body = { ticket: new URL(url).hash.slice(1) };
  await call("/v2/analytics/session", 403, { body, origin: "https://elsewhere.test" });
  const res = await call("/v2/analytics/session", 200, { body, origin: endpoint });
  assert.deepEqual(res.data, { guild: expectedGuild });
  const header = res.headers.get("set-cookie");
  for (const flag of ["Path=/", "Secure", "HttpOnly", "SameSite=Strict"]) assert.ok(header.includes(flag));
  await call("/v2/analytics/session", 401, { body });
  return header.split(";")[0];
}
async function device() {
  const member = { guild: alpha, user, link: randomUUID(), playerId: "Steam|12345|0" };
  const enrollment = await call("/v1/admin/enroll", 200, { body: member, token: key });
  const paired = await call("/v1/pair", 200, { body: { code: enrollment.data.code, playerId: member.playerId } });
  return { token: paired.data.token, link: member.link };
}
try {
  const paired = await device();
  await call("/v2/analytics/open", 401, { body: {} });
  await call("/v2/analytics/open", 400, { token: paired.token, body: { guild: beta, user: other } });
  await call("/v2/admin/analytics/open", 401, { token: paired.token, body: { guild: beta, user: other } });
  await page(null, 401);
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  const landing = (await call("/v2/analytics/open", 200, { token: paired.token })).data;
  assert.equal((await admin("pull", {})).analytics, undefined); // Older hosts keep pulling telemetry normally.
  const a = (await admin("pull", { analytics: true })).analytics;
  assert.equal(a.guild, alpha);
  const own = await redeem(landing, alpha);
  await page(own, 401, beta);
  assert.equal((await page(own, 202, alpha)).headers.get("retry-after"), "15");
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  assert.deepEqual(await result({ ...a, request: randomUUID() }, makeSnapshot(alpha)), { accepted: false });
  await admin("analytics/result", { ...a, snapshot: makeSnapshot(beta) }, 400);
  const snapshot = { ...makeSnapshot(alpha), players: [{ name: "a".repeat(36_000) }] };
  assert.deepEqual(await result(a, snapshot), { accepted: true });
  const second = await redeem(await open(beta), beta);
  const both = own + "; " + second;
  await page(both, 401);
  assert.deepEqual((await page(both, 200, alpha)).data, { viewer: user, part:0, parts:1, request:a.request, snapshot });
  await page(both, 202, beta);
  const b = (await admin("pull", { analytics: true })).analytics;
  assert.equal(b.guild, beta);
  await result(b, null);
  await page(second, 503, beta);
  const sameGuild = await redeem(await open(alpha, other), alpha);
  assert.deepEqual((await page(sameGuild, 200)).data.viewer, other);
  assert.equal((await admin("pull", { analytics: true })).analytics, undefined);
  await db.prepare(`UPDATE analytics_snapshots SET expires=0 WHERE guild='${alpha}'`).run();
  await page(own, 202, alpha);
  await page(sameGuild, 202, alpha);
  const refreshJob = (await admin("pull", { analytics:true })).analytics;
  assert.equal(refreshJob.guild,alpha);
  assert.notEqual(refreshJob.request,a.request);
  assert.equal((await admin("pull", { analytics:true })).analytics,undefined);
  const refreshed = {...snapshot,generatedAt:"2026-12-09T06:05:00Z"};
  await result(refreshJob,refreshed);
  assert.deepEqual((await page(own,200,alpha)).data.snapshot,refreshed);
  assert.deepEqual((await page(sameGuild,200,alpha)).data.snapshot,refreshed);
  await call("/v1/admin/revoke", 200, { body: { link: paired.link }, token: key });
  await page(own, 401);
  await page(sameGuild, 202);
  const pending = (await admin("pull", { analytics: true })).analytics;
  await admin("analytics/clear", { guild: alpha, dataOnly: true });
  assert.deepEqual(await result(pending, snapshot), { accepted: false });
  await page(sameGuild, 202);
  await admin("analytics/clear", { guild: alpha });
  await page(sameGuild, 401);
  await page(second, 503);
  const gamma = "555555555555555555";
  const wide = await redeem(await open(gamma), gamma);
  const first = (await admin("pull", { analytics: true })).analytics;
  assert.equal(first.guild, gamma);
  const pages = [0,1,2].map(i => ({ ...makeSnapshot(gamma), generatedAt:"2026-12-09T06:00:00Z", players:[{id:String(i)}] }));
  await result({ ...first, part:2, parts:3 }, pages[2]);
  await page(wide, 202, gamma);
  await result({ ...first, part:2, parts:3 }, { ...pages[2], players:[] }, 409);
  await result({ ...first, part:1, parts:2 }, pages[1], 409);
  await result({ ...first, part:1, parts:3 }, { ...pages[1], generatedAt:"2026-12-09T06:10:00Z" }, 409);
  await result({ ...first, part:0, parts:129 }, pages[0], 400);
  // Simulate an interrupted upload. The next lease gets a fresh generation and drops partial pages.
  await db.prepare("UPDATE analytics_snapshots SET eligible=0 WHERE state='pending'").run();
  const retry = (await admin("pull", { analytics: true })).analytics;
  assert.equal(retry.guild, gamma); assert.notEqual(retry.request, first.request);
  assert.deepEqual(await result({ ...first, part:1, parts:3 }, pages[1]), {accepted:false});
  for (const i of [1,1,0]) assert.deepEqual(await result({ ...retry, part:i, parts:3 }, pages[i]), {accepted:true});
  await page(wide, 202, gamma);
  await result({ ...retry, part:2, parts:3 }, pages[2]);
  await result({ ...retry, part:1, parts:3 }, pages[1]); // Retry after a lost final acknowledgement.
  await result({ ...retry, part:1, parts:3 }, { ...pages[1], players:[] }, 409);
  assert.deepEqual((await page(wide, 200, gamma)).data, {viewer:user, part:0, parts:3, request:retry.request, snapshot:pages[0]});
  for (const i of [1,2]) {
    assert.deepEqual((await page(wide, 200, gamma, i, retry.request)).data, {viewer:user, part:i, parts:3, request:retry.request, snapshot:pages[i]});
  }
  await page(wide, 400, gamma, 1); // A follow-up must pin the report generation.
  await page(wide, 409, gamma, 1, a.request);
  await page(second, 401, gamma, 1, retry.request);
  await page(wide, 400, gamma, 3, retry.request);
  await admin("analytics/clear", { guild: gamma, dataOnly:true });
  await page(wide, 409, gamma, 1, retry.request);
  await page(wide, 202, gamma);
  await admin("analytics/result", { ...a, snapshot: { ...snapshot, padding: "x".repeat(1024 * 1024) } }, 413);
  const expired = await open(beta, other);
  await db.prepare("UPDATE analytics_access SET expires=0 WHERE session=0").run();
  await call("/v2/analytics/session", 401, { body: { ticket: new URL(expired.url).hash.slice(1) } });
  if (process.argv.includes("--sqlite")) db.prepare("UPDATE analytics_access SET expires=0 WHERE guild=?").run(beta);
  else await db.prepare("UPDATE analytics_access SET expires=0 WHERE guild=?").bind(beta).run();
  await page(second, 401);
  console.log("Guild analytics passed one-time access, server isolation, lease, bounded results, stale results, revocation and expiration.");
} finally { await close(); }
