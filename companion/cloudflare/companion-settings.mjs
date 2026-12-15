import { object, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { validCompanionSettings } from "../../src/services/companionSettings.ts";
import { fail, json } from "./relay-http.mjs";

export async function noteCompanionSettings(db, tokenHash, { launch, settings, ...extra }) {
  const at = Date.now();
  if (Object.keys(extra).length || !Number.isSafeInteger(launch) ||
      launch < at - 86400_000 || launch > at + 300_000 || !validCompanionSettings(settings)) fail(400);
  await db.prepare(`INSERT INTO companion_settings(link,launch_at,reported_at,settings)
    SELECT link,?,?,? FROM links WHERE token=?
    ON CONFLICT(link) DO UPDATE SET launch_at=excluded.launch_at,reported_at=excluded.reported_at,
      settings=excluded.settings,pending=1
    WHERE excluded.launch_at>companion_settings.launch_at`).bind(launch,at,JSON.stringify(settings),tokenHash).run();
  return json({});
}

export async function pendingCompanionSettings(db) {
  const { results } = await db.prepare(`SELECT s.link,l.guild,s.launch_at AS launch,s.reported_at AS at,s.settings
    FROM companion_settings s JOIN links l USING(link) WHERE s.pending=1 AND l.token IS NOT NULL
    ORDER BY s.reported_at,s.link LIMIT ?`).bind(32).all();
  return results.map(row => ({ ...row, settings: JSON.parse(row.settings) }));
}

export async function acknowledgeCompanionSettings(db, { snapshots }) {
  if (!Array.isArray(snapshots) || snapshots.length > 32 || !snapshots.every(row =>
    object(row) && uuid(row.link) && snowflake(row.guild) && Number.isSafeInteger(row.launch) &&
    Number.isSafeInteger(row.at))) fail(400);
  if (snapshots.length) await db.batch(snapshots.map(row => db.prepare(`UPDATE companion_settings SET pending=0
    WHERE link=? AND launch_at=? AND reported_at=?
      AND EXISTS(SELECT 1 FROM links WHERE link=? AND guild=? AND token IS NOT NULL)`)
    .bind(row.link,row.launch,row.at,row.link,row.guild)));
  return json({});
}
