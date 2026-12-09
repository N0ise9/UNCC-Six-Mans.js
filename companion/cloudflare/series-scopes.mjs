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
        team.length >= 1 && team.length <= 8 && team.every(id => id === null || playerId(id))) || teams[0].length !== teams[1].length ||
      !Array.isArray(links) || !links.length || links.length !== teams.flat().filter(Boolean).length || !links.every(uuid) ||
      new Set(teams.flat().filter(Boolean).map(id => id.toLowerCase())).size !== links.length ||
      new Set(links.map(id => id.toLowerCase())).size !== links.length) fail(400);
  const opened = new Date(body.openedAt).toISOString();
  const closed = body.closedAt && new Date(body.closedAt).toISOString();
  const dates = body.linkedSince ?? teams.map(team => team.map(id => id && opened));
  if (!Array.isArray(dates) || dates.length !== 2 || !teams.every((team,t) => Array.isArray(dates[t]) &&
      dates[t].length === team.length && team.every((id,i) => id === null ? dates[t][i] === null :
        instant(dates[t][i]) && Date.parse(dates[t][i]) >= Date.parse(opened) &&
          (!closed || Date.parse(dates[t][i]) <= Date.parse(closed))))) fail(400);
  const since = dates.map(team => team.map(at => at && new Date(at).toISOString()));
  // Slot order is part of the data contract. The unordered list of device grants is independent.
  const roster = JSON.stringify(teams), grants = JSON.stringify(links.map(link => link.toLowerCase()).sort());
  const previous = await db.prepare("SELECT guild,opened_at,closed_at,teams,links,linked_since FROM series_scopes WHERE series=?").bind(series).first();
  if (previous) {
    const oldTeams = JSON.parse(previous.teams);
    const oldSince = previous.linked_since ? JSON.parse(previous.linked_since) : oldTeams.map(team => team.map(id => id && opened));
    if (previous.guild !== guild || previous.opened_at !== opened || (closed && previous.closed_at && closed !== previous.closed_at) ||
        !JSON.parse(previous.links).every(link => links.some(l => l.toLowerCase() === link)) ||
        !oldTeams.every((team,t) => team.length === teams[t].length && team.every((id,i) => id === null ||
            (id === teams[t][i] && oldSince[t][i] === since[t][i]))) ||
        (previous.closed_at && previous.teams !== roster)) fail(409);
  }
  await db.batch([
    db.prepare(`INSERT INTO series_scopes(series,guild,opened_at,closed_at,teams,links,refreshed,linked_since,withdrawn)
      VALUES(?,?,?,?,?,?,?,?,EXISTS(SELECT 1 FROM revoked WHERE link IN (SELECT value FROM json_each(?))))
      ON CONFLICT(series) DO UPDATE SET closed_at=coalesce(series_scopes.closed_at,excluded.closed_at),
        refreshed=excluded.refreshed,teams=excluded.teams,links=excluded.links,linked_since=excluded.linked_since,
        withdrawn=max(series_scopes.withdrawn,excluded.withdrawn)
      WHERE series_scopes.teams=? AND series_scopes.links=? AND series_scopes.closed_at IS ?
        AND series_scopes.linked_since IS ? AND series_scopes.guild=excluded.guild AND series_scopes.opened_at=excluded.opened_at`)
      .bind(series, guild, opened, closed, roster, grants, time(), JSON.stringify(since), grants,
        previous?.teams ?? null, previous?.links ?? null,previous?.closed_at ?? null,previous?.linked_since ?? null),
    db.prepare(`INSERT OR IGNORE INTO series_scope_grants(link,series)
      SELECT g.value,s.series FROM series_scopes s,json_each(s.links) g WHERE s.series=?`).bind(series),
  ]);
  const stored = await db.prepare("SELECT guild,opened_at,closed_at,teams,links,linked_since FROM series_scopes WHERE series=?").bind(series).first();
  if (!stored || stored.guild !== guild || stored.opened_at !== opened || stored.teams !== roster ||
      stored.links !== grants || stored.linked_since !== JSON.stringify(since) || (closed && stored.closed_at !== closed)) fail(409);
  return json({});
}

export async function readSeriesScopes(db, link, at = null, supportsPartial = true) {
  const now = time();
  if (at !== null && !instant(at)) fail(400);
  const played = at && new Date(at).toISOString();
  // Check the current grant, guild and Rocket League identity, even when the same Discord user has re-paired.
  const { results } = await db.prepare(`SELECT s.series,s.opened_at,s.closed_at,s.teams,s.linked_since
    FROM series_scope_grants g JOIN links l ON l.link=g.link JOIN series_scopes s ON s.series=g.series AND s.guild=l.guild
    WHERE g.link=? AND s.withdrawn=0 AND EXISTS (
      SELECT 1 FROM json_each(s.teams) t,json_each(t.value) p WHERE p.value=l.player COLLATE NOCASE)
      AND (?=1 OR (NOT EXISTS (SELECT 1 FROM json_each(s.teams) t,json_each(t.value) p WHERE p.type='null')
        AND NOT EXISTS (SELECT 1 FROM json_each(s.linked_since) t,json_each(t.value) p WHERE p.value<>s.opened_at)))
      AND ((s.closed_at IS NULL AND s.refreshed>=?) OR s.closed_at>=?)
      AND (? IS NULL OR (s.opened_at<=? AND (s.closed_at IS NULL OR s.closed_at>=?)))
    ORDER BY (s.closed_at IS NULL) DESC,s.opened_at DESC LIMIT 12`)
    .bind(link, Number(supportsPartial), now - lease, new Date((now - history) * 1000).toISOString(), played, played, played).all();
  return results.map(s => {
    const dates = s.linked_since && JSON.parse(s.linked_since);
    return { series:s.series, openedAt:s.opened_at, closedAt:s.closed_at, teams:JSON.parse(s.teams),
      ...(dates && dates.flat().some(at => at && at !== s.opened_at) ? {linkedSince:dates} : {}) };
  });
}

export const scopeExpiry = now => now - history;
