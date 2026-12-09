import { createHash } from "node:crypto";
import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool, PoolClient } from "pg";
import {
  normalizeEpicPlayerId,
  object,
  snowflake,
  type SeriesFrame,
  validSeriesEntry,
} from "../services/companionProtocol";
import { maxBatchBytes } from "./telemetryBatch";

const unzip = promisify(gunzip);
type Teams = [string[], string[]];
const counterKeys = ["Score", "Goals", "Shots", "Assists", "Saves", "Touches", "CarTouches", "Demos"] as const;
const linkedSlots = `INSERT INTO norm_stats.gameplay_roster(guild_id,series_id,slot,discord_id,member_id,player_id,link)
  SELECT s.guild_id,s.series_id,p.i-1,m.discord_id,m.id,m.player_id,m.link
  FROM norm_stats.gameplay_series s CROSS JOIN LATERAL unnest(s.expected) WITH ORDINALITY p(id,i)
  JOIN norm_stats.members m ON m.discord_id=p.id
  WHERE m.guild_id=s.guild_id AND m.link IS NOT NULL AND s.closed_at IS NULL
    AND (m.player_id ~ '^Steam[|][0-9]{17}[|]0$' OR m.player_id ~ '^Epic[|][0-9A-Fa-f]{32}[|]0$'
      OR (m.player_id ~ '^[A-Za-z0-9_-]{1,32}[|][A-Za-z0-9_.:-]{1,128}[|]0$'
        AND split_part(m.player_id,'|',1) !~* '^(Steam|Epic|None|Unknown|Local|SplitScreen|Bot)$'
        AND split_part(m.player_id,'|',2) !~ '^0+$'))`;
export async function openGameplay(
  db: PoolClient,
  guild: string,
  series: string,
  match: string,
  teams: Teams,
  at: Date
) {
  const members = teams.flat();
  if (
    !snowflake(series) ||
    !teams[0].length ||
    teams[0].length > 8 ||
    teams[0].length !== teams[1].length ||
    members.some((id) => !snowflake(id)) ||
    new Set(members).size !== members.length
  )
    return;
  await db.query(
    `INSERT INTO norm_stats.gameplay_series(guild_id,series_id,match_id,team_size,expected,opened_at)
    VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT DO NOTHING`,
    [guild, series, match, teams[0].length, members, at]
  );
  // A very short match can be reported before the first relay poll. Its eligible replays may arrive later.
  await db.query(linkedSlots + " AND s.guild_id=$1 AND s.series_id=$2 ON CONFLICT DO NOTHING", [guild, series]);
}

export async function closeGameplay(db: PoolClient, guild: string, match: string, at: Date | null) {
  await db.query(
    `UPDATE norm_stats.gameplay_series SET closed_at=greatest(opened_at,coalesce($3,confirmed_at)), published_at=NULL
    WHERE guild_id=$1 AND match_id=$2 AND closed_at IS NULL`,
    [guild, match, at]
  );
}

export type Scope = {
  guild: string;
  series: string;
  openedAt: string;
  closedAt: string | null;
  teams: Teams;
  links: string[];
};
export async function publishGameplayScopes(
  pool: Pool,
  enabled: (guild: string, match: string) => boolean | undefined,
  publish: (scope: Scope) => Promise<unknown>
) {
  // Wait for the guild's match database to confirm a restored binding. Close orphaned windows at the
  // last confirmed active instant if a crash lost the timestamp of the manual report.
  const active = await pool.query<{ guild_id: string; match_id: string }>(
    "SELECT guild_id,match_id FROM norm_stats.gameplay_series WHERE closed_at IS NULL"
  );
  for (const r of active.rows) {
    const state = enabled(r.guild_id, r.match_id);
    if (state === undefined) continue;
    if (state) {
      await pool.query(
        `UPDATE norm_stats.gameplay_series SET confirmed_at=now()
        WHERE guild_id=$1 AND match_id=$2 AND closed_at IS NULL`,
        [r.guild_id, r.match_id]
      );
      // A roster can finish linking during the match. Only a corroborated active match gains new identities.
      await pool.query(linkedSlots + " AND s.guild_id=$1 AND s.match_id=$2 ON CONFLICT DO NOTHING",
        [r.guild_id, r.match_id]);
    } else
      await pool.query(
        `UPDATE norm_stats.gameplay_series SET closed_at=greatest(opened_at,confirmed_at),published_at=NULL
        WHERE guild_id=$1 AND match_id=$2 AND closed_at IS NULL`,
        [r.guild_id, r.match_id]
      );
  }
  const { rows } = await pool.query<{
    guild_id: string;
    series_id: string;
    match_id: string;
    opened_at: Date;
    closed_at: Date | null;
    team_size: number;
    ids: string[];
    links: string[];
  }>(`SELECT s.guild_id,s.series_id,s.match_id,s.opened_at,s.closed_at,s.team_size,
      array_agg(r.player_id ORDER BY r.slot) ids,array_agg(r.link ORDER BY r.slot) links
    FROM norm_stats.gameplay_series s JOIN norm_stats.gameplay_roster r USING (guild_id,series_id)
    JOIN norm_stats.members m ON m.id=r.member_id AND m.link=r.link
    WHERE (s.closed_at IS NULL AND (s.published_at IS NULL OR s.published_at < now()-interval '4 minutes'))
      OR (s.closed_at > now()-interval '30 days' AND s.published_at IS NULL)
    GROUP BY s.guild_id,s.series_id HAVING count(*)=2*s.team_size
    ORDER BY s.published_at NULLS FIRST,s.opened_at LIMIT 24`);
  let failure: unknown;
  for (const r of rows) {
    if (!r.closed_at && !enabled(r.guild_id, r.match_id)) continue;
    const ids = r.ids.map((id) => normalizeEpicPlayerId(id) ?? id);
    try {
      await publish({
        closedAt: r.closed_at?.toISOString() ?? null,
        guild: r.guild_id,
        links: r.links,
        openedAt: r.opened_at.toISOString(),
        series: r.series_id,
        teams: [ids.slice(0, r.team_size), ids.slice(r.team_size)],
      });
    } catch (error) {
      failure = error;
      continue;
    }
    // A report can close the match while the open grant is in flight. Leave its closing update pending.
    await pool.query(
      `UPDATE norm_stats.gameplay_series SET published_at=now()
      WHERE guild_id=$1 AND series_id=$2 AND closed_at IS NOT DISTINCT FROM $3::timestamptz`,
      [r.guild_id, r.series_id, r.closed_at]
    );
  }
  if (failure) throw failure;
}

export async function inspectSeriesBatch(encoded: unknown) {
  if (
    typeof encoded !== "string" ||
    !encoded.length ||
    encoded.length > 4 * Math.ceil(maxBatchBytes / 3) ||
    encoded.length % 4 !== 0 ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(encoded)
  )
    throw new Error("Invalid series batch.");
  const gzip = Buffer.from(encoded, "base64");
  if (gzip.length > maxBatchBytes) throw new Error("Invalid series batch.");
  const raw = await unzip(gzip, { maxOutputLength: 32 * 1024 * 1024 });
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const records: SeriesFrame[] = [];
  const games = new Set<string>();
  let offset = 0;
  while (offset < raw.length) {
    const end = raw.indexOf(10, offset);
    if (end <= offset || end - offset > 16384 || records.length >= 50000) throw new Error("Invalid series frame.");
    const entry: unknown = JSON.parse(decoder.decode(raw.subarray(offset, end)));
    if (!validSeriesEntry(entry)) throw new Error("Invalid series frame.");
    games.add(entry.record.series + ":" + entry.record.match);
    if (games.size > 16) throw new Error("Too many different games in a series batch.");
    records.push(entry.record);
    offset = end + 1;
    if (records.length % 128 === 0) await yieldToBot();
  }
  if (!records.length) throw new Error("Empty series batch.");
  return { compressedBytes: gzip.length, hash: createHash("sha256").update(gzip).digest(), records };
}

type ParsedBatch = Awaited<ReturnType<typeof inspectSeriesBatch>>;
type AuthRoster = {
  series_id: string; match_id: string; opened_at: Date; closed_at: Date | null; team_size: number; ids: string[];
};
type Sample = {
  slot: number;
  at: string;
  recorded: string;
  source: string;
  data: Record<string, unknown>;
  game: Record<string, unknown>;
};
type Game = {
  series: string;
  key: string;
  start: string;
  end: string;
  live: boolean;
  replay: boolean;
  complete: boolean;
  scores: Record<string, number>;
  players: Map<number, Record<string, number>>;
  frames: Map<string, Sample>;
};
function maximize(dest: Record<string, number>, key: string, value: unknown) {
  if (typeof value === "number") dest[key] = Math.max(dest[key] ?? value, value);
}
function aggregate(games: Map<string, Game>, roster: AuthRoster, record: SeriesFrame, now: number) {
  const at = Date.parse(record.utc),
    start = Date.parse(record.startedAt);
  if (
    start < roster.opened_at.getTime() ||
    at < start ||
    at > now + 5000 ||
    (roster.closed_at && at > roster.closed_at.getTime())
  )
    return false;
  if (record.players.length !== roster.ids.length) return false;
  const blue = record.players[0].TeamNum;
  if (
    !record.players.every(
      (p, i) => p.slot === i && p.id === roster.ids[i] && p.TeamNum === (i < roster.team_size ? blue : 1 - blue)
    )
  )
    return false;
  const key = record.series + ":" + record.match;
  const started = new Date(start).toISOString(),
    recorded = new Date(at).toISOString();
  const game: Game = games.get(key) ?? {
    complete: false,
    end: recorded,
    frames: new Map(),
    key: record.match,
    live: false,
    players: new Map(),
    replay: false,
    scores: {},
    series: record.series,
    start: started,
  };
  games.set(key, game);
  game.start = started < game.start ? started : game.start;
  game.end = recorded > game.end ? recorded : game.end;
  game[record.source] = true;
  game.complete ||= record.complete === true;
  maximize(game.scores, blue === 0 ? "blue" : "orange", record.game.blueScore);
  maximize(game.scores, blue === 0 ? "orange" : "blue", record.game.orangeScore);
  const bucket = new Date(Math.floor(at / 1000) * 1000).toISOString();
  for (const { slot, ...data } of record.players) {
    Reflect.deleteProperty(data, "id");
    const totals = game.players.get(slot) ?? {};
    for (const field of counterKeys) maximize(totals, field, data[field]);
    maximize(totals, "boostPickups", data.boostPickups);
    if (object(data.mechanics))
      for (const [field, value] of Object.entries(data.mechanics)) maximize(totals, field, value);
    game.players.set(slot, totals);
    const frameKey = record.source + bucket + "/" + slot;
    const previous = game.frames.get(frameKey);
    if (!previous || previous.recorded <= recorded)
      game.frames.set(frameKey, { at: bucket, data, game: record.game, recorded, slot, source: record.source });
  }
  return true;
}

// Retain the highest reported cumulative counter across perspectives and late/out-of-order chunks.
const maxJson = (
  table: string,
  column: string
) => `(SELECT coalesce(jsonb_object_agg(k,greatest(${table}.${column}->k,excluded.${column}->k)),'{}')
  FROM jsonb_object_keys(${table}.${column} || excluded.${column}) k)`;

export async function storeSeriesBatch(
  db: PoolClient,
  guild: string,
  reporter: string,
  id: string,
  batch: ParsedBatch,
  confirmedOpen: (match: string) => boolean = () => true
) {
  const receipt = await db.query("SELECT source_hash FROM norm_stats.gameplay_receipts WHERE reporter=$1 AND id=$2", [
    reporter,
    id,
  ]);
  if (receipt.rowCount) return receipt.rows[0].source_hash.equals(batch.hash) ? 0 : -1;
  const requested = [...new Set(batch.records.map((r) => r.series))];
  const { rows } = await db.query<AuthRoster>(
    `WITH eligible AS (
    SELECT s.* FROM norm_stats.gameplay_series s JOIN norm_stats.gameplay_roster r USING (guild_id,series_id)
    WHERE s.guild_id=$1 AND s.series_id=ANY($3::text[]) AND r.member_id=$2 FOR SHARE OF s
  ) SELECT s.series_id,s.match_id,s.opened_at,s.closed_at,s.team_size,array_agg(r.player_id ORDER BY r.slot) ids
    FROM eligible s JOIN norm_stats.gameplay_roster r USING(guild_id,series_id)
    JOIN norm_stats.members m ON m.id=r.member_id AND m.link=r.link
    GROUP BY s.series_id,s.match_id,s.opened_at,s.closed_at,s.team_size HAVING count(*)=s.team_size*2`,
    [guild, reporter, requested]
  );
  if (rows.some(row => !row.closed_at && !confirmedOpen(row.match_id))) return null;
  const rosters = new Map(
    rows.map((r) => [
      r.series_id,
      {
        ...r,
        ids: r.ids.map((player) =>
          createHash("sha256")
            .update("norm-series-player-v1\n" + r.series_id + "\n" + (normalizeEpicPlayerId(player) ?? player))
            .digest("hex")
        ),
      },
    ])
  );
  const games = new Map<string, Game>();
  let count = 0;
  const now = Date.now();
  for (const record of batch.records) {
    const roster = rosters.get(record.series);
    if (roster && aggregate(games, roster, record, now)) count++;
  }
  if (!count) return -1;
  // Serializes a duplicate delivery from two host instances without counting the same data twice.
  const inserted = await db.query("INSERT INTO norm_stats.gameplay_receipts VALUES ($1,$2,$3) ON CONFLICT DO NOTHING", [
    reporter,
    id,
    batch.hash,
  ]);
  if (!inserted.rowCount) {
    const same = await db.query(
      "SELECT 1 FROM norm_stats.gameplay_receipts WHERE reporter=$1 AND id=$2 AND source_hash=$3",
      [reporter, id, batch.hash]
    );
    return same.rowCount ? 0 : -1;
  }
  for (const g of [...games.values()].sort((a, b) => (a.series + a.key).localeCompare(b.series + b.key))) {
    await db.query(
      `INSERT INTO norm_stats.gameplay_games AS old
      (guild_id,series_id,game_key,started_at,last_at,live,replay,complete,team_scores)
      VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
      ON CONFLICT (guild_id,series_id,game_key) DO UPDATE SET started_at=least(old.started_at,excluded.started_at),
      last_at=greatest(old.last_at,excluded.last_at),live=old.live OR excluded.live,
      replay=old.replay OR excluded.replay,
      complete=old.complete OR excluded.complete,team_scores=${maxJson("old", "team_scores")}`,
      [guild, g.series, g.key, g.start, g.end, g.live, g.replay, g.complete, g.scores]
    );
    await db.query(
      `INSERT INTO norm_stats.gameplay_player_summaries AS old
      SELECT $1,$2,$3,p.slot,p.scoreboard FROM jsonb_to_recordset($4) p(slot smallint, scoreboard jsonb)
      ON CONFLICT (guild_id,series_id,game_key,slot) DO UPDATE SET scoreboard=${maxJson("old", "scoreboard")}`,
      [guild, g.series, g.key, JSON.stringify([...g.players].map(([slot, scoreboard]) => ({ scoreboard, slot })))]
    );
    // Keep one sample per second/perspective. Queries can choose one perspective per game without inflating playtime.
    const frames = [...g.frames.values()];
    for (let i = 0; i < frames.length; i += 2000)
      await db.query(
        `INSERT INTO norm_stats.gameplay_player_frames AS old
      (guild_id,series_id,game_key,slot,reporter,source,at,recorded_at,data,game)
      SELECT $1,$2,$3,f.slot,$4,f.source,f.at,f.recorded,f.data,f.game FROM jsonb_to_recordset($5)
      f(slot smallint,source text,at timestamptz,recorded timestamptz,data jsonb,game jsonb)
      ON CONFLICT (guild_id,series_id,game_key,reporter,source,at,slot) DO UPDATE SET
        recorded_at=excluded.recorded_at,data=excluded.data,game=excluded.game
        WHERE old.recorded_at<excluded.recorded_at`,
        [guild, g.series, g.key, reporter, JSON.stringify(frames.slice(i, i + 2000))]
      );
  }
  return count;
}
