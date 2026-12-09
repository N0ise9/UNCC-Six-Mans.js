import { object, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { fail, hashText, json, jsonBody, secret } from "./relay-http.mjs";

const ticketSeconds = 120;
const sessionSeconds = 30 * 60;
const queueSeconds = 15 * 60;
const freshSeconds = 5 * 60;
const minimumRefreshAge = 60;
const retrySeconds = 15;
const cookiePrefix = "__Host-norm-analytics-";
const isSecret = value => typeof value === "string" && /^[A-Za-z0-9_-]{43}$/.test(value);
const now = () => Math.floor(Date.now() / 1000);

// A full roster may need more than 60 pages. Give page reads a fixed number of rate-limit buckets.
export function analyticsRateBucket(part, request) {
  return uuid(request) && /^(?:[1-9][0-9]?|1[01][0-9]|12[0-7])$/.test(part) ? 1 + Number(part) % 8 : 0;
}

async function requestSnapshot(db, credential, guild, phase, time, refresh = false) {
  // Recheck the grant inside the write so a late request cannot recreate work after revocation.
  await db.prepare(`INSERT INTO analytics_snapshots(guild,request,state,eligible,expires)
    SELECT guild,?,'pending',?,? FROM analytics_access WHERE credential=? AND guild=? AND session=? AND expires>?
    ON CONFLICT(guild) DO UPDATE SET request=excluded.request,state='pending',parts=NULL,manifest=NULL,
    eligible=excluded.eligible,expires=excluded.expires WHERE analytics_snapshots.expires<=?
    OR (? AND analytics_snapshots.state='ready' AND analytics_snapshots.expires<=?)`)
    .bind(crypto.randomUUID(), time, time + queueSeconds, credential, guild, phase, time, time,
      refresh ? 1 : 0, time + freshSeconds - minimumRefreshAge).run();
}

// Device grants derive their scope from the paired link in the same statement which creates the ticket.
export async function openAnalytics(db, origin, member, tokenHash) {
  const ticket = secret();
  const hash = await hashText(ticket);
  const expires = now() + ticketSeconds;
  let minted;
  if (tokenHash) {
    minted = await db.prepare(`INSERT OR REPLACE INTO analytics_access(credential,guild,viewer,session,expires,link)
      SELECT ?,guild,user,0,?,link FROM links WHERE token=? RETURNING guild`)
      .bind(hash, expires, tokenHash).first();
  } else {
    if (!snowflake(member.guild) || !snowflake(member.user)) fail(400);
    minted = await db.prepare(`INSERT OR REPLACE INTO analytics_access(credential,guild,viewer,session,expires)
      VALUES(?,?,?,0,?) RETURNING guild`).bind(hash, member.guild, member.user, expires).first();
  }
  if (!minted) fail(401);
  await requestSnapshot(db, hash, minted.guild, 0, now());
  return json({ url: origin + "/analytics#" + ticket });
}

export async function redeemAnalytics(req, db, origin) {
  if (req.headers.has("Origin") && req.headers.get("Origin") !== origin) fail(403);
  const { ticket } = await jsonBody(req);
  if (!isSecret(ticket)) fail(400);
  const session = secret(), time = now();
  const changed = await db.prepare(`UPDATE OR REPLACE analytics_access SET credential=?,session=1,expires=?
    WHERE credential=? AND session=0 AND expires>? RETURNING guild`)
    .bind(await hashText(session), time + sessionSeconds, await hashText(ticket), time).first();
  if (!changed) fail(401);
  const response = json({ guild: changed.guild });
  response.headers.set("Set-Cookie", cookiePrefix + changed.guild + "=" + session +
    "; Path=/; Max-Age=" + sessionSeconds + "; HttpOnly; Secure; SameSite=Strict");
  return response;
}

export function browserCredential(req) {
  const guild = req.headers.get("X-Analytics-Guild");
  if (guild !== null && !snowflake(guild)) fail(400);
  const candidates = [];
  for (const pair of (req.headers.get("Cookie") ?? "").split(";")) {
    const [name, value] = pair.trim().split("=");
    if (!name.startsWith(cookiePrefix) || !isSecret(value)) continue;
    const scope = name.slice(cookiePrefix.length);
    if (snowflake(scope) && (!guild || scope === guild)) candidates.push({ guild: scope, value });
  }
  if (candidates.length !== 1) fail(401);
  return candidates[0];
}

export async function analyticsData(req, db) {
  const cookie = browserCredential(req), hash = await hashText(cookie.value), time = now();
  const partHeader = req.headers.get("X-Analytics-Part") ?? "0", requested = req.headers.get("X-Analytics-Request");
  if (!/^(0|[1-9][0-9]{0,2})$/.test(partHeader)) fail(400);
  const part = Number(partHeader);
  if (part >= 128 || (requested !== null && !uuid(requested)) || (part > 0 && !requested)) fail(400);
  const refresh = req.headers.get("X-Analytics-Refresh");
  if (refresh !== null && (refresh !== "1" || part || requested)) fail(400);
  if (refresh && req.headers.has("Origin") && req.headers.get("Origin") !== new URL(req.url).origin) fail(403);
  const row = await db.prepare(`SELECT a.viewer,s.state,s.parts,s.request,s.expires,p.snapshot
    FROM analytics_access a LEFT JOIN analytics_snapshots s ON s.guild=a.guild AND s.expires>?
    LEFT JOIN analytics_pages p ON p.guild=s.guild AND s.state='ready' AND p.part=? AND (? IS NULL OR s.request=?)
    WHERE a.credential=? AND a.guild=? AND a.session=1 AND a.expires>?`)
    .bind(time, part, requested, requested, hash, cookie.guild, time).first();
  if (!row) fail(401);
  if (requested && (requested !== row.request || row.state !== "ready")) {
    const previous = await db.prepare(`SELECT a.viewer,p.request,p.parts,p.snapshot FROM analytics_previous_pages p
      JOIN analytics_access a ON a.guild=p.guild WHERE a.credential=? AND a.guild=? AND a.session=1 AND a.expires>?
      AND p.request=? AND p.part=? AND p.expires>?`).bind(hash,cookie.guild,time,requested,part,time).first();
    if (!previous) fail(409);
    return pageResponse(previous,part);
  }
  if (row.state === "ready") {
    if (refresh && row.expires <= time + freshSeconds - minimumRefreshAge) {
      await requestSnapshot(db,hash,cookie.guild,1,time,true);
      return json({status:"pending"},202,retrySeconds);
    }
    if (part >= row.parts) fail(400);
    if (!row.snapshot) fail(503, retrySeconds);
    return pageResponse(row,part);
  }
  if (row.state === "failed") fail(503, 60);
  if (!row.state) await requestSnapshot(db, hash, cookie.guild, 1, time);
  return json({ status: "pending" }, 202, retrySeconds);
}

function pageResponse(row,part) {
  const metadata = JSON.stringify({ viewer: row.viewer, part, parts: row.parts, request: row.request });
  return new Response(metadata.slice(0, -1) + ',"snapshot":' + row.snapshot + '}', {
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" }
  });
}

// A lease prevents a busy relay poller from delivering the same request repeatedly. A crashed host can retry.
export async function nextAnalyticsJob(db) {
  const time = now();
  // A new host attempt may see newer PostgreSQL data. Start a new generation on every lease.
  return db.prepare(`UPDATE analytics_snapshots SET eligible=?,request=?,parts=NULL,manifest=NULL
    WHERE guild=(SELECT guild FROM analytics_snapshots
    WHERE state='pending' AND eligible<=? AND expires>? ORDER BY eligible,guild LIMIT 1) RETURNING guild,request`)
    .bind(time + 90, crypto.randomUUID(), time, time).first();
}

export async function finishAnalytics(db, body) {
  const { guild, request, snapshot, part = 0, parts = 1 } = body;
  if (!snowflake(guild) || !uuid(request) || !(snapshot === null ||
    (object(snapshot) && snapshot.version === 1 && snapshot.guild?.id === guild && Array.isArray(snapshot.players) &&
      (snapshot.seriesGameplay === undefined || Array.isArray(snapshot.seriesGameplay))))) fail(400);
  if (!Number.isInteger(parts) || parts < 1 || parts > 128 || !Number.isInteger(part) || part < 0 || part >= parts) fail(400);
  const time = now();
  if (snapshot === null) {
    if (part || parts !== 1) fail(400);
    await db.prepare(`UPDATE analytics_snapshots SET state='failed',expires=?
      WHERE guild=? AND request=? AND state='pending' AND expires>?`).bind(time + 60, guild, request, time).run();
    const done = await db.prepare("SELECT 1 AS ok FROM analytics_snapshots WHERE guild=? AND request=? AND state='failed' AND expires>?")
      .bind(guild, request, time).first();
    return json({ accepted: !!done });
  }
  // Every part repeats the same report metadata. A different generation or report cannot be spliced into this one.
  const metadata = { ...snapshot };
  delete metadata.players;
  delete metadata.seriesGameplay;
  const data = JSON.stringify(snapshot);
  const [manifest, digest] = await Promise.all([hashText(JSON.stringify(metadata)), hashText(data)]);
  await db.batch([
    db.prepare(`UPDATE analytics_snapshots SET manifest=?,parts=? WHERE guild=? AND request=?
      AND state='pending' AND parts IS NULL AND expires>?`).bind(manifest, parts, guild, request, time),
    db.prepare(`INSERT OR IGNORE INTO analytics_pages(guild,part,digest,snapshot) SELECT guild,?,?,?
      FROM analytics_snapshots WHERE guild=? AND request=? AND manifest=? AND parts=? AND state='pending' AND expires>?`)
      .bind(part, digest, data, guild, request, manifest, parts, time),
    db.prepare(`WITH progress AS (SELECT count(*)=? AS complete FROM analytics_pages WHERE guild=?)
      UPDATE analytics_snapshots SET state=CASE WHEN (SELECT complete FROM progress) THEN 'ready' ELSE 'pending' END,
      eligible=?,expires=CASE WHEN (SELECT complete FROM progress) THEN ? ELSE ? END
      WHERE guild=? AND request=? AND manifest=? AND parts=? AND state='pending' AND expires>?
      AND EXISTS(SELECT 1 FROM analytics_pages WHERE guild=? AND part=? AND digest=?)`)
      .bind(parts, guild, time + 90, time + freshSeconds, time + queueSeconds, guild, request, manifest, parts, time, guild, part, digest)
  ]);
  const current = await db.prepare(`SELECT s.state,s.manifest,s.parts,p.digest FROM analytics_snapshots s
    LEFT JOIN analytics_pages p ON p.guild=s.guild AND p.part=? WHERE s.guild=? AND s.request=? AND s.expires>?`)
    .bind(part, guild, request, time).first();
  if (!current || current.state === "failed") return json({ accepted: false });
  if (current.manifest !== manifest || current.parts !== parts || current.digest !== digest) fail(409);
  return json({ accepted: true });
}

export async function clearAnalytics(db, body) {
  if (!snowflake(body.guild) || (body.dataOnly !== undefined && typeof body.dataOnly !== "boolean")) fail(400);
  const commands = [db.prepare("DELETE FROM analytics_snapshots WHERE guild=?").bind(body.guild),
    db.prepare("DELETE FROM walkthrough_jobs WHERE guild=?").bind(body.guild)];
  if (!body.dataOnly) commands.push(db.prepare("DELETE FROM analytics_access WHERE guild=?").bind(body.guild));
  await db.batch(commands);
  return json({});
}
