import { bytes, DeviceError, digest, fail, hashText, HttpError, json, jsonBody, limit, secret } from './relay-http.mjs';
import { adminVerification, browserVerification, deviceVerification, issueEpicClaim } from './verification.mjs';
import { analyticsData, analyticsRateBucket, clearAnalytics, finishAnalytics, nextAnalyticsJob, openAnalytics, redeemAnalytics } from "./analytics.mjs";
import { Buffer } from "node:buffer";
import { timingSafeEqual } from "node:crypto";
import { object, playerId, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { queuedFormat, supportedFormats, uploadFormat } from "../relay/batch-formats.mjs";
import { publishSeriesScope, readSeriesScopes, scopeExpiry } from "./series-scopes.mjs";
import { noteCompanionSettings, pendingCompanionSettings, acknowledgeCompanionSettings } from "./companion-settings.mjs";
import { pairedDevices, publishDeviceProfiles, readDeviceProfile, requestDeviceProfiles, noteCompanionVersion, pendingCompanionVersions, acknowledgeCompanionVersions } from "./device-profile.mjs";
import { finishWalkthrough, nextWalkthroughJob, walkthroughData } from "./walkthrough.mjs";

const MAX_COMPRESSED = 1024 * 1024;
const MAX_EXPANDED = 32 * 1024 * 1024;
const MAX_PULL = Math.floor(1.8 * 1024 * 1024);
const MAX_DAILY = 20_000;
const DEVICE_DAILY = 800;
const DAY = 86400;
// The queue triggers charge four writes per admission and reserve five for its receipt and
// removal. Outstanding batches carry that removal reserve across UTC midnight.
const WRITE_BUDGET = MAX_DAILY * (4 + 5);
// Use the D1 statement's clock for admission and its insert trigger, including requests in flight at midnight.
const utcDay = `unixepoch()/${DAY}`;
const withinDailyBudget = `(l.utc_day<>${utcDay} OR l.accepted<?) AND (q.utc_day<>${utcDay} OR q.accepted<?)
  AND (CASE WHEN q.work_day=${utcDay} THEN q.charged ELSE 0 END)+4+(q.pending_count+1)*5<=?`;
const MAX_WAITING = 260 * 1024 * 1024;
const DEVICE_WAITING = 32 * 1024 * 1024;
const TTL = DAY;
const ID = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
const SECRET = /^[A-Za-z0-9_-]{43}$/;
// Each device remembers 512 terminal IDs and their digests (38 + 64 ASCII characters per receipt).
// A client offline longer can replay an older batch; the host still deduplicates that immutable ID.
const RECEIPT_CHARS = 512 * 102;
const now = () => Math.floor(Date.now() / 1000);
function terminal(ring, id) {
  for (const [marker, status] of [["C", "committed"], ["R", "rejected"]]) {
    const index = ring.indexOf("|" + marker + id);
    if (index >= 0) return { status, digest: ring.slice(index + 38, index + 102) };
  }
}
function terminalResponse(previous, hash) {
  if (previous.digest !== hash) fail(409);
  return json({ status: previous.status }, previous.status === "committed" ? 200 : 422);
}
const queryLink = (db, tokenHash) => db.prepare(
  "SELECT link, receipts FROM links WHERE token=?").bind(tokenHash).first();

async function upload(req, db, device, tokenHash, id, format) {
  if (req.headers.get("Content-Type")?.split(";")[0].trim() !== "application/gzip" || req.headers.has("Content-Encoding")) fail(415);
  const body = await bytes(req, MAX_COMPRESSED);
  // This is temporary, quota-limited ingress. Gzip's size hint is untrusted: Norm enforces
  // the actual inflated byte/record limits and validates every field before its PostgreSQL transaction.
  if (body.length < 18 || body[0] !== 0x1f || body[1] !== 0x8b || body[2] !== 8 || body[3] !== 0 ||
      !body.readUInt32LE(body.length - 4) || body.readUInt32LE(body.length - 4) > MAX_EXPANDED) fail(400);
  const hash = (await digest(body)).toString("hex");
  const previous = terminal(device.receipts, id);
  if (previous) return terminalResponse(previous, hash);
  if ((format === 7 || format === 8) && !(await readSeriesScopes(db, device.link)).length) fail(403);
  // D1.bind expands a Buffer into a JS number array. Native hex encoding avoids that CPU
  // cost, and two halves fit D1's 2,000,000-byte bound-string limit.
  // The single guarded insert and triggers account for races among revocation, retries and other devices.
  const inserted = await db.prepare(`
    INSERT INTO pending(link,batch,created,digest,replay_only,replay_summary,replay_mechanics,format_version,body)
    SELECT l.link,?,unixepoch(),?,?,?,?,?,CAST(unhex(?) || unhex(?) AS BLOB) FROM links l CROSS JOIN queue_budget q
    WHERE l.token=? AND q.id=1 AND l.bytes_waiting+?<=? AND q.bytes_waiting+?<=?
      AND ${withinDailyBudget}
      AND instr(l.receipts,?)=0 AND instr(l.receipts,?)=0
    ON CONFLICT(link,batch) DO NOTHING RETURNING batch`)
    .bind(id, hash, Number(format > 1), Number(format === 3), Number(format === 4), format,
      body.toString("hex", 0, 524288), body.toString("hex", 524288),
      tokenHash, body.length, DEVICE_WAITING, body.length, MAX_WAITING,
      DEVICE_DAILY, MAX_DAILY, WRITE_BUDGET, "|C" + id, "|R" + id).first();
  if (inserted) return json({ status: "pending" }, 202);
  const current = await db.prepare(`SELECT l.receipts,p.digest,${queuedFormat} AS format,
    CASE WHEN q.id IS NULL OR (${withinDailyBudget}) THEN 0 ELSE ${DAY} - (unixepoch()%${DAY}) END AS daily_wait
    FROM links l LEFT JOIN queue_budget q ON q.id=1
    LEFT JOIN pending p ON p.link=l.link AND p.batch=? WHERE l.token=?`)
    .bind(DEVICE_DAILY, MAX_DAILY, WRITE_BUDGET, id, tokenHash).first();
  if (!current) throw new DeviceError();
  const finished = terminal(current.receipts, id);
  if (finished) return terminalResponse(finished, hash);
  if (current.digest) {
    if (current.digest !== hash || current.format !== format) fail(409);
    return json({ status: "pending" }, 202);
  }
  if (current.daily_wait) return json({ error: "daily_upload_limit" }, 429, current.daily_wait);
  // Pending bytes can be freed by the next host acknowledgement.
  fail(429, 300);
}

async function receipts(req, db, device) {
  const { ids } = await jsonBody(req);
  if (!Array.isArray(ids) || ids.length > 48 || !ids.every(id => typeof id === "string" && ID.test(id)) ||
      new Set(ids).size !== ids.length) fail(400);
  const answer = { committed: [], pending: [], rejected: [] };
  if (!ids.length) return json(answer);
  const marks = ids.map(() => "?").join(",");
  const pending = await db.prepare("SELECT batch FROM pending WHERE link=? AND batch IN (" + marks + ")")
    .bind(device.link, ...ids).all();
  const waiting = new Set(pending.results.map(row => row.batch));
  for (const id of ids) {
    const result = terminal(device.receipts, id);
    if (result) answer[result.status].push(id);
    else if (waiting.has(id)) answer.pending.push(id);
  }
  return json(answer);
}

async function enroll(db, b) {
  if (!uuid(b.link) || !snowflake(b.guild) || !snowflake(b.user) || !playerId(b.playerId)) fail(400);
  const code = secret();
  const row = await db.prepare(`
    INSERT INTO links(link,guild,user,player,code,expires)
    SELECT ?,?,?,?,?,? WHERE NOT EXISTS(SELECT 1 FROM revoked WHERE link=?)
    ON CONFLICT(link) DO UPDATE SET code=excluded.code,expires=excluded.expires
    WHERE guild=excluded.guild AND user=excluded.user AND player=excluded.player RETURNING link`)
    .bind(b.link, b.guild, b.user, b.playerId, await hashText(code), now() + 600, b.link).first();
  if (!row) fail(403);
  return json({ code });
}
async function pair(db, b) {
  if (typeof b.code !== "string" || !SECRET.test(b.code) || !playerId(b.playerId)) fail(400);
  const token = secret();
  const row = await db.prepare("UPDATE links SET token=?,code=NULL WHERE code=? AND player=? AND expires>=? RETURNING link")
    .bind(await hashText(token), await hashText(b.code), b.playerId, now()).first();
  if (!row) fail(403);
  return json({ token, protocol: 2 });
}

async function pull(db, capabilities) {
  // Choose byte-bounded rows BEFORE loading their blobs. FIFO rowids keep the query indexed.
  const { results } = await db.prepare(`
    WITH oldest AS (SELECT rowid AS id,length(body) AS size FROM pending
      WHERE ${queuedFormat} IN (1,?,?,?,?,?,?,?,?,?,?) ORDER BY rowid LIMIT 9),
    measured AS (SELECT id,sum(size) OVER (ORDER BY id) AS bytes,
      row_number() OVER (ORDER BY id) AS position,count(*) OVER () AS candidates FROM oldest)
    SELECT p.link,p.batch,p.format_version,hex(substr(p.body,1,524288)) AS part1,hex(substr(p.body,524289)) AS part2,m.candidates
    FROM measured m JOIN pending p ON p.rowid=m.id WHERE m.bytes<=? AND m.position<=8 ORDER BY m.id`)
    .bind(...supportedFormats(capabilities), MAX_PULL).all();
  const items = results.map(row => ({
    link: row.link, id: row.batch, body: Buffer.from(row.part1 + row.part2, "hex").toString("base64"),
    ...(row.format_version >= 7 ? {format:row.format_version} : {})
  }));
  const analytics = capabilities.analytics === true ? await nextAnalyticsJob(db) : null;
  const walkthrough = capabilities.walkthrough === true ? await nextWalkthroughJob(db) : null;
  const profileRequests = capabilities.deviceProfiles === true ? await requestDeviceProfiles(db) : [];
  const versions = capabilities.companionVersions === true ? await pendingCompanionVersions(db).catch(() => []) : [];
  const snapshots = capabilities.companionSettings === true ? await pendingCompanionSettings(db).catch(() => []) : [];
  return json({ items, more: (results[0]?.candidates ?? 0) > items.length, ...(analytics ? { analytics } : {}),
    ...(walkthrough ? {walkthrough} : {}), ...(profileRequests.length ? { profileRequests } : {}),
    ...(versions.length ? { companionVersions: versions } : {}), ...(snapshots.length ? { companionSettings: snapshots } : {}) });
}

async function acknowledge(db, b) {
  if (!Array.isArray(b.items) || b.items.length > 8 ||
      !b.items.every(v => object(v) && uuid(v.link) && typeof v.id === "string" && ID.test(v.id) &&
        (v.status === "committed" || v.status === "rejected"))) fail(400);
  const statements = [];
  for (const item of b.items) {
    const marker = item.status === "committed" ? "|C" : "|R";
    statements.push(db.prepare(`UPDATE links SET receipts=substr(receipts || ? || (
      SELECT digest FROM pending WHERE link=? AND batch=?), -?)
      WHERE link=? AND EXISTS(SELECT 1 FROM pending WHERE link=? AND batch=?)`)
      .bind(marker + item.id, item.link, item.id, RECEIPT_CHARS, item.link, item.link, item.id));
    statements.push(db.prepare("DELETE FROM pending WHERE link=? AND batch=?").bind(item.link, item.id));
  }
  if (statements.length) await db.batch(statements);
  return json({});
}

async function handle(req, env) {
  const url = new URL(req.url);
  if (url.protocol !== "https:" && !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) fail(400);
  const path = url.pathname;
  const ip = req.headers.get("CF-Connecting-IP") ?? "local";
  if (path.startsWith("/verify/")) {
    await limit(env, "verify:" + ip);
    return browserVerification(req, env, url);
  }
  if (url.search && !(req.method === "GET" && path === "/v2/series/scopes" &&
      url.searchParams.size === 1 && url.searchParams.has("at"))) fail(400);
  const format = uploadFormat(path);
  if (!path.startsWith("/v1/") && !path.startsWith("/v2/") && !format) fail(404);
  if (typeof env.NORM_RELAY_KEY !== "string" || env.NORM_RELAY_KEY.length < 32) fail(503, 300);
  const route = req.method + " " + path;
  const bearer = /^Bearer ([^\s]{1,512})$/.exec(req.headers.get("Authorization") ?? "")?.[1];
  const db = env.DB;
  if (path.startsWith("/v1/admin/") || path.startsWith("/v2/admin/")) {
    if (!bearer || !timingSafeEqual(await digest(Buffer.from(bearer)), await digest(Buffer.from(env.NORM_RELAY_KEY)))) fail(401);
    const body = await jsonBody(req, ["POST /v2/admin/analytics/result","POST /v2/admin/walkthrough/result"].includes(route) ? 1024 * 1024 : undefined);
    if (req.method === "POST" && (path === "/v2/admin/verify" || path.startsWith("/v2/admin/verify/"))) {
      return adminVerification(path, body, db, url.origin);
    }
    switch (route) {
      case "POST /v2/admin/analytics/open": return openAnalytics(db, url.origin, body);
      case "POST /v2/admin/device/profiles": return publishDeviceProfiles(db, body);
      case "POST /v2/admin/device/settings/ack": return acknowledgeCompanionSettings(db, body);
      case "POST /v2/admin/device/versions/ack": return acknowledgeCompanionVersions(db, body);
      case "POST /v2/admin/device/paired": return pairedDevices(db, body);
      case "POST /v2/admin/series/scope": return publishSeriesScope(db, body);
      case "POST /v2/admin/analytics/result": return finishAnalytics(db, body);
      case "POST /v2/admin/walkthrough/result": return finishWalkthrough(db, body);
      case "POST /v2/admin/analytics/clear": return clearAnalytics(db, body);
      case "POST /v2/admin/epic-link": return issueEpicClaim(body, db, url.origin);
      case "POST /v1/admin/enroll": return enroll(db, body);
      case "POST /v1/admin/revoke":
        if (!uuid(body.link)) fail(400);
        await db.batch([
          db.prepare("INSERT OR REPLACE INTO revoked(link,created) VALUES(?,?)").bind(body.link, now()),
          db.prepare("UPDATE series_scopes SET withdrawn=1 WHERE series IN (SELECT series FROM series_scope_grants WHERE link=?)").bind(body.link),
          db.prepare("DELETE FROM verification WHERE id=? OR link=?").bind(body.link, body.link),
          db.prepare("DELETE FROM links WHERE link=?").bind(body.link)
        ]);
        return json({});
      case "POST /v2/admin/pull": return pull(db, body);
      case "POST /v2/admin/ack": return acknowledge(db, body);
      case "POST /v2/admin/health":
        await db.prepare("SELECT 1 FROM links LIMIT 1").first();
        return json({ protocol: 2 });
      default: fail(404);
    }
  }
  if (route === "POST /v2/analytics/session" || route === "GET /v2/analytics/data" || route === "GET /v2/analytics/walkthrough") {
    const bucket = req.method === "GET" ? analyticsRateBucket(req.headers.get("X-Analytics-Part"), req.headers.get("X-Analytics-Request")) : 0;
    await limit(env, "analytics-browser:" + ip + ":" + bucket);
    if (route === "GET /v2/analytics/walkthrough") return walkthroughData(req, db);
    return req.method === "POST" ? redeemAnalytics(req, db, url.origin) : analyticsData(req, db);
  }
  if (route === "POST /v2/verify/preview" || route === "POST /v2/verify/redeem") {
    await limit(env, "verify-device:" + ip);
    return deviceVerification(path, await jsonBody(req), db);
  }
  if (route === "POST /v1/pair") {
    await limit(env, "pair:" + ip);
    return pair(db, await jsonBody(req));
  }
  const requireDevice = () => {
    if (path.startsWith("/v2/") || format) throw new DeviceError();
    fail(401);
  };
  if (!bearer || !SECRET.test(bearer)) requireDevice();
  await limit(env, "device:" + ip);
  const tokenHash = await hashText(bearer);
  const device = await queryLink(db, tokenHash);
  if (!device) requireDevice();
  // Optional inventory cannot interrupt telemetry if the relay schema is still being upgraded.
  if (route === "GET /v2/device/profile" || route === "POST /v2/receipts")
    await noteCompanionVersion(db, tokenHash, req.headers.get("User-Agent")).catch(() => {});
  if (route === "GET /v2/device/profile") return readDeviceProfile(db, tokenHash);
  if (route === "POST /v2/device/settings") return noteCompanionSettings(db, tokenHash, await jsonBody(req, 1024));
  if (route === "GET /v2/series/scopes") return json({scopes:await readSeriesScopes(db, device.link,
    url.searchParams.get("at"), req.headers.get("X-Norm-Series-Version") === "8")});
  if (route === "POST /v2/analytics/open") {
    if (req.headers.has("Content-Type")) {
      if (Object.keys(await jsonBody(req)).length) fail(400);
    } else if (req.body) await bytes(req, 0);
    return openAnalytics(db, url.origin, null, tokenHash);
  }
  if (route === "POST /v1/records") return json({ error: "Download the updated Norm Companion App to sync." }, 426);
  if (route === "DELETE /v1/device") {
    await db.prepare("DELETE FROM links WHERE token=?").bind(tokenHash).run();
    return json({});
  }
  if (route === "POST /v2/receipts") return receipts(req, db, device);
  if (req.method === "PUT" && format) {
    const id = path.slice(path.lastIndexOf("/") + 1);
    if (path.split("/").length !== 4) fail(400);
    if (!ID.test(id)) fail(400);
    return upload(req, db, device, tokenHash, id, format);
  }
  fail(404);
}

export async function expire(db, time = now()) {
  await db.batch([
    db.prepare(`DELETE FROM pending WHERE rowid IN (SELECT id FROM (
      SELECT rowid AS id,created FROM pending ORDER BY rowid LIMIT 128) WHERE created<?)`).bind(time - TTL),
    db.prepare("DELETE FROM revoked WHERE created<?").bind(time - DAY),
    db.prepare("DELETE FROM epic_claim_handoffs WHERE expires<=?").bind(time),
    db.prepare("DELETE FROM links WHERE token IS NULL AND expires<? AND NOT EXISTS "
      + "(SELECT 1 FROM epic_claim_handoffs WHERE link=links.link)").bind(time),
    db.prepare("DELETE FROM verification WHERE expires<?").bind(time),
    db.prepare("DELETE FROM analytics_access WHERE expires<=?").bind(time),
    db.prepare("DELETE FROM series_scopes WHERE refreshed<?").bind(scopeExpiry(time)),
    db.prepare("DELETE FROM analytics_snapshots WHERE expires<=?").bind(time),
    db.prepare("DELETE FROM walkthrough_jobs WHERE expires<=?").bind(time)
  ]);
}
export default {
  async fetch(req, env) {
    try { return await handle(req, env); }
    catch (e) {
      if (e instanceof DeviceError) return json({ error: "invalid_device", protocol: 2 }, 401);
      if (e instanceof HttpError) return json({ error: e.message }, e.status, e.retry);
      return json({ error: "Relay temporarily unavailable." }, 503, 60);
    }
  },
  async scheduled(_event, env) { await expire(env.DB); }
};
