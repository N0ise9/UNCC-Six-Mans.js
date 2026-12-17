import { parseTrainingRequest, parseWalkthroughCatalog, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { browserCredential } from "./analytics.mjs";
import { fail, hashText, json } from "./relay-http.mjs";

const validItem = value => typeof value === "string" &&
  (/^game\/[0-9a-f]{32}$/.test(value) || parseTrainingRequest(value) ||
    (value.startsWith("catalog/") && parseWalkthroughCatalog(value.slice(8))));
const maxParts = 48;
const now = () => Math.floor(Date.now() / 1000);

export async function walkthroughData(req, db) {
  const { guild, value } = browserCredential(req);
  const hash = await hashText(value), time = now();
  const item = req.headers.get("X-Walkthrough-Item"), generation = req.headers.get("X-Analytics-Request");
  const partText = req.headers.get("X-Analytics-Part") ?? "0", part = Number(partText);
  if (!validItem(item) || !/^(0|[1-9]\d?)$/.test(partText) || part >= maxParts ||
      (generation !== null && !uuid(generation)) || (part > 0 && !generation)) fail(400);
  const access = "SELECT guild FROM analytics_access WHERE credential=? AND guild=? AND session=1 AND expires>?";
  const job = await db.prepare(`SELECT j.state,j.request,j.parts,p.data FROM (${access}) a
    LEFT JOIN walkthrough_jobs j ON j.guild=a.guild AND j.item=? AND j.expires>?
    LEFT JOIN walkthrough_parts p ON j.state='ready' AND p.request=j.request AND p.part=?
    AND (? IS NULL OR j.request=?)`).bind(hash,guild,time,item,time,part,generation,generation).first();
  if (!job) fail(401);
  if (generation && generation !== job.request) fail(409);
  if (job.state === "missing") fail(404);
  if (job.state === "failed") fail(503, 15);
  if (job.state === "ready") {
    if (part >= job.parts) fail(400);
    if (!job.data) fail(503, 3);
    return json({ request:job.request, part, parts:job.parts, data:job.data });
  }
  if (!job.state) {
    // Make room for another selection. Recheck the session in the insert so a late
    // browser request cannot recreate a job after its guild access was withdrawn.
    const admitted = await db.batch([
      db.prepare("DELETE FROM walkthrough_jobs WHERE expires<=?").bind(time),
      db.prepare(`DELETE FROM walkthrough_jobs WHERE request=(
        SELECT request FROM walkthrough_jobs WHERE guild=? AND state<>'pending'
        AND (SELECT count(*) FROM walkthrough_jobs WHERE guild=?)>=12
        AND NOT EXISTS (SELECT 1 FROM walkthrough_jobs WHERE guild=? AND item=?) ORDER BY expires LIMIT 1)`)
        .bind(guild,guild,guild,item),
      db.prepare(`INSERT INTO walkthrough_jobs(guild,item,request,state,eligible,expires)
        SELECT guild,?,?,'pending',?,? FROM (${access})
        WHERE (SELECT count(*) FROM walkthrough_jobs WHERE guild=?)<12 AND
        (SELECT count(*) FROM walkthrough_jobs)<64 ON CONFLICT(guild,item) DO NOTHING`)
        .bind(item,crypto.randomUUID(),time,time+300,hash,guild,time,guild),
    ]);
    // The SQLite relay uses the same transaction and does not return D1 result metadata.
    if (!admitted || !admitted[2]?.meta?.changes) {
      if (!await db.prepare("SELECT 1 AS ok FROM walkthrough_jobs WHERE guild=? AND item=?").bind(guild,item).first()) fail(429, 5);
    }
  }
  return json({ status:"pending" }, 202, 3);
}

export async function nextWalkthroughJob(db) {
  const time = now();
  // A restarted host sends a fresh set of parts. Discard unfinished parts when re-leasing.
  const row = await db.prepare(`SELECT guild,item,request FROM walkthrough_jobs
    WHERE state='pending' AND eligible<=? AND expires>? ORDER BY eligible LIMIT 1`).bind(time,time).first();
  if (!row) return null;
  const request = crypto.randomUUID();
  await db.batch([
    db.prepare(`DELETE FROM walkthrough_parts WHERE request=? AND EXISTS (SELECT 1 FROM walkthrough_jobs
      WHERE request=? AND state='pending' AND eligible<=?)`).bind(row.request,row.request,time),
    db.prepare(`UPDATE walkthrough_jobs SET eligible=?,request=?,parts=NULL
      WHERE request=? AND state='pending' AND eligible<=? AND expires>?`).bind(time+180,request,row.request,time,time)
  ]);
  return db.prepare("SELECT guild,item,request FROM walkthrough_jobs WHERE request=?").bind(request).first();
}

export async function finishWalkthrough(db, body) {
  const {guild, request, status, data, part, parts} = body, time = now();
  if (!snowflake(guild) || !uuid(request)) fail(400);
  if (status === "missing" || status === "failed") {
    await db.prepare(`UPDATE walkthrough_jobs SET state=?,expires=? WHERE guild=? AND request=?
      AND state='pending' AND expires>?`).bind(status,time+30,guild,request,time).run();
    const receipt = await db.prepare("SELECT 1 AS ok FROM walkthrough_jobs WHERE guild=? AND request=? AND state=? AND expires>?")
      .bind(guild,request,status,time).first();
    return json({ accepted:!!receipt });
  }
  if (status !== undefined || !Number.isInteger(parts) || parts < 1 || parts > maxParts ||
      !Number.isInteger(part) || part < 0 || part >= parts || typeof data !== "string" ||
      !data.length || data.length > 512*1024 || data.length%4 || !/^[A-Za-z0-9+/]+=*$/.test(data)) fail(400);
  await db.batch([
    db.prepare(`INSERT OR IGNORE INTO walkthrough_parts(request,part,data)
      SELECT request,?,? FROM walkthrough_jobs WHERE guild=? AND request=? AND state='pending'
      AND (parts IS NULL OR parts=?) AND expires>?`).bind(part,data,guild,request,parts,time),
    db.prepare(`UPDATE walkthrough_jobs SET parts=?,eligible=?,expires=?,state=CASE WHEN
      (SELECT count(*) FROM walkthrough_parts WHERE request=?)=? THEN 'ready' ELSE 'pending' END
      WHERE guild=? AND request=? AND state='pending' AND expires>? AND (parts IS NULL OR parts=?)`)
      .bind(parts,time+180,time+300,request,parts,guild,request,time,parts)
  ]);
  const receipt = await db.prepare(`SELECT EXISTS(SELECT 1 FROM walkthrough_parts
    WHERE request=? AND part=? AND data=?) AS ok FROM walkthrough_jobs WHERE guild=? AND request=? AND parts=?`)
    .bind(request,part,data,guild,request,parts).first();
  if (receipt && !receipt.ok) fail(409);
  return json({ accepted:!!receipt });
}
