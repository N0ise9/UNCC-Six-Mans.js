import { playerId, snowflake, uuid } from "../../src/services/companionProtocol.ts";
import { fail, json } from "./relay-http.mjs";

const lease = 600, history = 30 * 86400;
const time = () => Math.floor(Date.now() / 1000);
const instant = value => typeof value === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?Z$/.test(value)
  && Number.isFinite(Date.parse(value)) && new Date(value).toISOString().slice(0,19) === value.slice(0,19);

export async function publishSeriesScope(db, body) {
  const { guild, series, teams, links } = body;
  if (!snowflake(guild) || !snowflake(series) || !instant(body.openedAt) ||
      !(body.closedAt === null || (instant(body.closedAt) && Date.parse(body.closedAt) >= Date.parse(body.openedAt))) ||
      !Array.isArray(teams) || teams.length !== 2 || !teams.every(team => Array.isArray(team) &&
        team.length >= 1 && team.length <= 8 && team.every(playerId)) || teams[0].length !== teams[1].length ||
      new Set(teams.flat().map(id => id.toLowerCase())).size !== teams.flat().length ||
      !Array.isArray(links) || links.length !== teams.flat().length || !links.every(uuid) ||
      new Set(links.map(id => id.toLowerCase())).size !== links.length) fail(400);
  const opened = new Date(body.openedAt).toISOString();
  const closed = body.closedAt && new Date(body.closedAt).toISOString();
  // Slot order is part of the data contract. The unordered list of device grants is independent.
  const roster = JSON.stringify(teams), grants = JSON.stringify(links.map(link => link.toLowerCase()).sort());
  await db.batch([
    db.prepare(`INSERT INTO series_scopes(series,guild,opened_at,closed_at,teams,links,refreshed,withdrawn)
      VALUES(?,?,?,?,?,?,?,EXISTS(SELECT 1 FROM revoked WHERE link IN (SELECT value FROM json_each(?))))
      ON CONFLICT(series) DO UPDATE SET closed_at=coalesce(series_scopes.closed_at,excluded.closed_at),
        refreshed=excluded.refreshed WHERE series_scopes.guild=excluded.guild AND series_scopes.teams=excluded.teams
        AND series_scopes.links=excluded.links AND series_scopes.opened_at=excluded.opened_at`)
      .bind(series, guild, opened, closed, roster, grants, time(), grants),
    db.prepare(`INSERT OR IGNORE INTO series_scope_grants(link,series)
      SELECT g.value,s.series FROM series_scopes s,json_each(s.links) g WHERE s.series=?`).bind(series),
  ]);
  const stored = await db.prepare("SELECT guild,opened_at,closed_at,teams,links FROM series_scopes WHERE series=?").bind(series).first();
  if (!stored || stored.guild !== guild || stored.opened_at !== opened || stored.teams !== roster ||
      stored.links !== grants || (closed && stored.closed_at !== closed)) fail(409);
  return json({});
}

export async function readSeriesScopes(db, link, at = null) {
  const now = time();
  if (at !== null && !instant(at)) fail(400);
  const played = at && new Date(at).toISOString();
  // Check the current grant, guild and Rocket League identity, even when the same Discord user has re-paired.
  const { results } = await db.prepare(`SELECT s.series,s.opened_at,s.closed_at,s.teams
    FROM series_scope_grants g JOIN links l ON l.link=g.link JOIN series_scopes s ON s.series=g.series AND s.guild=l.guild
    WHERE g.link=? AND s.withdrawn=0 AND EXISTS (
      SELECT 1 FROM json_each(s.teams) t,json_each(t.value) p WHERE p.value=l.player COLLATE NOCASE)
      AND ((s.closed_at IS NULL AND s.refreshed>=?) OR s.closed_at>=?)
      AND (? IS NULL OR (s.opened_at<=? AND (s.closed_at IS NULL OR s.closed_at>=?)))
    ORDER BY (s.closed_at IS NULL) DESC,s.opened_at DESC LIMIT 12`)
    .bind(link, now - lease, new Date((now - history) * 1000).toISOString(), played, played, played).all();
  return results.map(s => ({ series:s.series, openedAt:s.opened_at, closedAt:s.closed_at, teams:JSON.parse(s.teams) }));
}

export const scopeExpiry = now => now - history;
