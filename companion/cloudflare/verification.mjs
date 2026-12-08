import { normalizeEpicPlayerId, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { fail, hashText, HttpError, json, jsonBody, secret } from "./relay-http.mjs";
import { authorizeURL, epicEnabled, unique, verifyProvider } from "./providers.mjs";
import { browserError, companionPage, finishPage, providerComplete, startPage } from "./verification-pages.mjs";

const opaque = /^[A-Za-z0-9_-]{43}$/;
const player = /^(Steam\|\d{17}|Epic\|[a-f0-9]{32})\|0$/;
const now = () => Math.floor(Date.now() / 1000);
const validSecret = v => typeof v === "string" && opaque.test(v);
const cookieName = "__Host-norm-verify";
const liveClaim = "SELECT link FROM epic_claim_handoffs WHERE handoff=? AND expires>?";

export async function issueEpicClaim(body, db, origin) {
  const { link, guild, user, playerId } = body;
  if (!uuid(link) || !snowflake(guild) || !snowflake(user) || typeof playerId !== "string" ||
      normalizeEpicPlayerId(playerId) !== playerId) fail(400);
  const handoff = secret(), expires = now() + 600;
  // The ticket is an explicit self-report from this Discord member. Keep it outside provider verification.
  const [, issued] = await db.batch([
    db.prepare("INSERT INTO links(link,guild,user,player,expires) SELECT ?,?,?,?,? "
      + "WHERE NOT EXISTS (SELECT 1 FROM revoked WHERE link=?) ON CONFLICT(link) DO NOTHING")
      .bind(link, guild, user, playerId, expires, link),
    db.prepare("INSERT INTO epic_claim_handoffs(link,handoff,expires) SELECT link,?,? FROM links "
      + "WHERE link=? AND guild=? AND user=? AND player=? AND NOT EXISTS (SELECT 1 FROM revoked WHERE link=?) "
      + "ON CONFLICT(link) DO UPDATE SET handoff=excluded.handoff,expires=excluded.expires RETURNING link")
      .bind(await hashText(handoff), expires, link, guild, user, playerId, link)
  ]);
  if (!issued.results.length) fail(403);
  return json({ url: origin + "/verify/epic-companion#" + handoff });
}

function browserCookie(request) {
  const values = (request.headers.get("Cookie") || "").split(";").map(s => s.trim())
    .filter(s => s.startsWith(cookieName + "=")).map(s => s.slice(cookieName.length + 1));
  return values.length === 1 && validSecret(values[0]) ? values[0] : null;
}
async function browserHash(request) {
  const cookie = browserCookie(request);
  if (!cookie) fail(403);
  return hashText(cookie);
}

export async function adminVerification(path, body, db, origin) {
  if (!snowflake(body.guild)) fail(400);
  if (path === "/v2/admin/verify/cancel") {
    if ((body.user !== undefined && !snowflake(body.user)) || (body.id !== undefined && !uuid(body.id))) fail(400);
    await db.prepare("DELETE FROM verification WHERE guild=? AND (? IS NULL OR user=?) AND (? IS NULL OR id=?)")
      .bind(body.guild, body.user ?? null, body.user ?? null, body.id ?? null, body.id ?? null).run();
    return json({});
  }
  if (!snowflake(body.user)) fail(400);
  if (path === "/v2/admin/verify") {
    const id = crypto.randomUUID(), start = secret(), finish = secret(), expires = now() + 900;
    await db.prepare("INSERT INTO verification(id,guild,user,expires,start,finish) VALUES(?,?,?,?,?,?) "
      + "ON CONFLICT(guild,user) DO UPDATE SET id=excluded.id,expires=excluded.expires,start=excluded.start,finish=excluded.finish,"
      + "browser=NULL,state=NULL,provider=NULL,player=NULL,verified=0,link=NULL,bridge=NULL,handoff=NULL,handoff_expires=NULL")
      .bind(id, body.guild, body.user, expires, await hashText(start), await hashText(finish)).run();
    return json({ id, expires, url: origin + "/verify/" + id + "#" + start, finishUrl: origin + "/verify/finish#" + finish });
  }
  if (!uuid(body.id)) fail(400);
  const params = [body.id, body.guild, body.user, now()];
  if (path === "/v2/admin/verify/status") {
    const row = await db.prepare("SELECT verified,player FROM verification WHERE id=? AND guild=? AND user=? AND expires>?").bind(...params).first();
    if (!row) fail(404);
    return json(row.verified ? {status: "verified", playerId: row.player} : {status: "pending"});
  }
  if (path !== "/v2/admin/verify/confirm") fail(404);
  if (!uuid(body.link) || typeof body.playerId !== "string" || !player.test(body.playerId)) fail(400);
  const bridge = secret(), until = now() + 300;
  const valid = " id=? AND guild=? AND user=? AND expires>? AND verified=1 AND player=? AND (link IS NULL OR link=?)"
    + " AND NOT EXISTS (SELECT 1 FROM revoked WHERE link=?)";
  const checks = [...params, body.playerId, body.link, body.link];
  // Both tables change atomically. Existing tokens are valid until a new device actually redeems.
  const [, session] = await db.batch([
    db.prepare("INSERT INTO links(link,guild,user,player,expires) SELECT ?,guild,user,player,? FROM verification WHERE" + valid
      + " ON CONFLICT(link) DO UPDATE SET expires=excluded.expires WHERE links.guild=excluded.guild AND links.user=excluded.user AND links.player=excluded.player")
      .bind(body.link, until, ...checks),
    db.prepare("UPDATE verification SET link=?,bridge=?,handoff=NULL,handoff_expires=? WHERE" + valid
      + " AND EXISTS(SELECT 1 FROM links WHERE link=? AND guild=? AND user=? AND player=?) RETURNING id")
      .bind(body.link, await hashText(bridge), until, ...checks, body.link, body.guild, body.user, body.playerId)
  ]);
  if (!session.results.length) fail(403);
  return json({url: origin + "/verify/companion#" + bridge});
}

async function browserPost(request, url, env) {
  if (request.headers.get("Origin") !== url.origin || url.search) fail(403);
  const data = await jsonBody(request);
  if (!validSecret(data.ticket)) fail(400);
  const ticket = await hashText(data.ticket), db = env.DB;
  if (url.pathname === "/verify/epic-claim") {
    const row = await db.prepare("SELECT guild,user,player AS playerId FROM links WHERE link=(" + liveClaim + ")")
      .bind(ticket, now()).first();
    if (!row) fail(403);
    return json(row);
  }
  if (url.pathname === "/verify/inspect" || url.pathname === "/verify/begin") {
    if (!uuid(data.id)) fail(400);
    if (url.pathname === "/verify/inspect") {
      const row = await db.prepare("SELECT guild,user FROM verification WHERE id=? AND start=? AND expires>?").bind(data.id,ticket,now()).first();
      if (!row) fail(404);
      return json(row);
    }
    const cookie = browserCookie(request) || secret(), hash = await hashText(cookie), state = secret();
    const location = authorizeURL(data.provider, url.origin, state, env);
    const row = await db.prepare("UPDATE verification SET browser=?,state=?,provider=? WHERE id=? AND start=? AND expires>?"
      + " AND player IS NULL AND (browser IS NULL OR browser=?) RETURNING id")
      .bind(hash, await hashText(state), data.provider, data.id, ticket, now(), hash).first();
    if (!row) fail(403);
    const response = json({url: location});
    response.headers.set("Set-Cookie", cookieName + "=" + cookie + "; Path=/; Max-Age=1200; Secure; HttpOnly; SameSite=Lax");
    return response;
  }
  const browser = await browserHash(request);
  if (url.pathname === "/verify/review" || url.pathname === "/verify/finish") {
    // The finish proof exists only in the original private Discord reply. The provider callback
    // cannot obtain it. Seeing just a forwarded start URL cannot create a verified identity.
    const where = " WHERE finish=? AND browser=? AND expires>? AND player IS NOT NULL";
    const query = url.pathname === "/verify/review" ? "SELECT guild,user,player AS playerId FROM verification" + where :
      "UPDATE verification SET verified=1" + where + " RETURNING guild,user,player AS playerId";
    const row = await db.prepare(query).bind(ticket, browser, now()).first();
    if (!row) fail(403);
    return json(row);
  }
  if (url.pathname === "/verify/launch") {
    const handoff = secret();
    const row = await db.prepare("UPDATE verification SET handoff=? WHERE bridge=? AND browser=? AND verified=1 AND expires>? AND handoff_expires>?"
      + " AND EXISTS(SELECT 1 FROM links WHERE link=verification.link) RETURNING guild,user,player AS playerId")
      .bind(await hashText(handoff), ticket, browser, now(), now()).first();
    if (!row) fail(403);
    return json({...row, handoff});
  }
  fail(404);
}

export async function browserVerification(req, env, url) {
  if (req.method === "POST") return browserPost(req, url, env);
  if (req.method !== "GET") fail(405);
  if (!url.search) {
    if (uuid(url.pathname.slice("/verify/".length))) return startPage(epicEnabled(env));
    if (url.pathname === "/verify/finish") return finishPage();
    if (url.pathname === "/verify/companion") return companionPage();
    if (url.pathname === "/verify/epic-companion") return companionPage(true);
  }
  if (!["/verify/callback/steam", "/verify/callback/epic"].includes(url.pathname) || req.url.length > 12000) fail(404);
  try {
    const provider = url.pathname.split("/").pop(), state = unique(url.searchParams, "state");
    if (!validSecret(state)) fail(400);
    const hash = await hashText(state), browser = await browserHash(req);
    const check = " WHERE state=? AND browser=? AND provider=? AND expires>? AND player IS NULL";
    if (!await env.DB.prepare("SELECT id FROM verification" + check).bind(hash,browser,provider,now()).first()) fail(403);
    const verified = await verifyProvider(provider, url, state, env);
    const saved = await env.DB.prepare("UPDATE verification SET state=NULL,player=?" + check + " RETURNING id")
      .bind(verified,hash,browser,provider,now()).first();
    if (!saved) fail(403);
    return providerComplete();
  } catch (error) {
    return browserError(error instanceof HttpError ? error.status : 503);
  }
}

export async function deviceVerification(path, data, db) {
  if (!validSecret(data.handoff)) fail(400);
  const hash = await hashText(data.handoff), time = now();
  const claim = await db.prepare("SELECT player AS playerId FROM links WHERE link=(" + liveClaim + ")")
    .bind(hash, time).first();
  if (claim) {
    if (data.acceptSelfReported !== true) fail(426);
    if (path === "/v2/verify/preview") return json({ ...claim, source: "self-reported" });
    const token = secret();
    const [grant] = await db.batch([
      db.prepare("UPDATE links SET token=?,code=NULL WHERE link=(" + liveClaim + ") RETURNING player AS playerId")
        .bind(await hashText(token), hash, now()),
      db.prepare("DELETE FROM epic_claim_handoffs WHERE handoff=?").bind(hash)
    ]);
    if (!grant.results.length) fail(403);
    return json({ protocol: 2, token, playerId: grant.results[0].playerId, source: "self-reported" });
  }
  const match = "SELECT v.link FROM verification v WHERE v.handoff=? AND v.verified=1 AND v.expires>? AND v.handoff_expires>?";
  if (path === "/v2/verify/preview") {
    const row = await db.prepare("SELECT player AS playerId FROM links WHERE link=(" + match + ")").bind(hash,time,time).first();
    if (!row) fail(403);
    return json(row);
  }
  const token = secret();
  const [grant] = await db.batch([
    db.prepare("UPDATE links SET token=?,code=NULL WHERE link=(" + match + ") RETURNING player AS playerId")
      .bind(await hashText(token),hash,time,time),
    db.prepare("UPDATE verification SET handoff=NULL,bridge=NULL WHERE handoff=?").bind(hash)
  ]);
  if (!grant.results.length) fail(403);
  return json({protocol: 2, token, playerId: grant.results[0].playerId});
}
