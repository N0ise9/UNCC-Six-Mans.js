import { object, playerId, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { fail, json } from "./relay-http.mjs";

const now = () => Math.floor(Date.now() / 1000);

export async function pairedDevices(db, { guild, links }) {
  if (!snowflake(guild) || !Array.isArray(links) || links.length > 128 || !links.every(uuid)) fail(400);
  const { results } = await db.prepare(`SELECT link,paired_since AS since FROM links
    WHERE guild=? AND link IN (SELECT value FROM json_each(?))
      AND token IS NOT NULL AND paired_since IS NOT NULL ORDER BY link`).bind(guild, JSON.stringify(links)).all();
  return json({ paired: results });
}
const validName = (name, max) => name === null || (typeof name === "string" && name.trim().length > 0 &&
  [...name].length <= max && !/[\p{Cc}\p{Zl}\p{Zp}]/u.test(name));

export async function readDeviceProfile(db, tokenHash) {
  const time = now();
  // The device supplies no account selector. Token rotation or revocation also applies to the final read.
  await db.prepare(`INSERT INTO device_profiles(link,due) SELECT link,? FROM links WHERE token=?
    ON CONFLICT(link) DO UPDATE SET due=excluded.due
    WHERE device_profiles.due IS NULL AND device_profiles.refreshed<=?`)
    .bind(time, tokenHash, time - 900).run();
  const profile = await db.prepare(`SELECT l.player AS playerId,l.user AS discordId,
      p.discord_name AS discordUsername,p.platform_name AS platformUsername
    FROM links l LEFT JOIN device_profiles p USING(link) WHERE l.token=?`).bind(tokenHash).first();
  return profile ? json(profile) : json({ error: "invalid_device", protocol: 2 }, 401);
}

export async function requestDeviceProfiles(db) {
  const time = now();
  const { results } = await db.prepare(`UPDATE device_profiles SET due=? WHERE link IN
    (SELECT link FROM device_profiles WHERE due<=? ORDER BY due,link LIMIT 16) RETURNING link`)
    .bind(time + 90, time).all();
  return results.map(row => row.link);
}

export async function publishDeviceProfiles(db, body) {
  if (!Array.isArray(body.profiles) || body.profiles.length > 16 || !body.profiles.every(p =>
    object(p) && uuid(p.link) && snowflake(p.guild) && snowflake(p.user) && playerId(p.playerId) &&
    validName(p.discordUsername, 32) && validName(p.platformUsername, 128))) fail(400);
  const time = now();
  const updates = body.profiles.map(p => db.prepare(`UPDATE device_profiles
    SET discord_name=?, platform_name=?, refreshed=?, due=NULL
    WHERE link=? AND due IS NOT NULL AND EXISTS
      (SELECT 1 FROM links WHERE link=? AND guild=? AND user=? AND player=? AND token IS NOT NULL)`)
    .bind(p.discordUsername, p.platformUsername, time, p.link, p.link, p.guild, p.user, p.playerId));
  if (updates.length) await db.batch(updates);
  return json({});
}
