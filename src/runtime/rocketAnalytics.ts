import type { Pool } from "pg";
import { analyticsIndexPending, emptyAnalyticsStyle, readAnalyticsTelemetry } from "./analyticsTelemetry";

const counters = ["goals", "shots", "assists", "saves", "touches", "demos", "score"] as const;
const monthlyCounters = ["goals", "shots", "assists", "saves"] as const;
type Counter = typeof counters[number];
type Counts = Record<Counter, number | null>;
type Period = "all" | "week" | "month" | "quarter";
type Window = {
  totals: Counts & { games: number; finished: number };
  reported: Record<Counter, number>;
  shooting: { goals: number; shots: number; games: number };
};
type Game = Counts & { at: string; finished: boolean };
type Month = Record<typeof monthlyCounters[number], number | null> & {
  month: string;
  games: number;
  reported: Record<typeof monthlyCounters[number], number>;
};
type PlayerScoreboard = {
  discord_id: string;
  discord_username: string | null;
  steam_name: string | null;
  windows: Record<Period, Window>;
  recent: Game[];
  months: Month[];
};

// Keep filter windows on UTC calendar days. All scoreboard calculations use a player's last observed
// scoreboard per game, including early exits. A missing counter has neither a zero nor a denominator.
function counterColumn(key: Counter) {
  const field = key[0].toUpperCase() + key.slice(1);
  const value = `(scoreboard->>'${field}')::numeric`;
  return `CASE WHEN jsonb_typeof(scoreboard->'${field}')='number' THEN
    CASE WHEN ${value} >= 0 AND trunc(${value})=${value} THEN ${value} END END AS ${key}`;
}
function fields(keys: readonly Counter[], select: (key: Counter) => string) {
  return keys.map(key => `'${key}', ${select(key)}`).join(", ");
}

const scoreboardSql = `
WITH members AS (
  SELECT id,discord_id,discord_username,steam_name
  FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL
), segments AS (
  SELECT a.member_id,a.capture,lower(opening.payload->>'gameKey') AS game_key,
    latest.sample_at,latest.seq,latest.scoreboard,
    EXISTS (SELECT FROM norm_stats.records r WHERE r.member_id=a.member_id AND r.capture=a.capture
      AND r.payload->>'kind'='end' AND r.payload->>'partial'='false') AS finished,0 AS source
  FROM norm_stats.analytics_legacy a JOIN members m ON a.member_id=m.id
  LEFT JOIN norm_stats.records opening ON opening.member_id=a.member_id AND opening.capture=a.capture
    AND opening.seq=0 AND opening.payload->>'kind'='start'
  LEFT JOIN LATERAL (
    SELECT (r.payload->>'utc')::timestamptz AS sample_at,r.seq,r.payload->'self' AS scoreboard
    FROM norm_stats.records r WHERE r.member_id=a.member_id AND r.capture=a.capture AND r.payload->>'kind'='sample'
    ORDER BY r.seq DESC LIMIT 1
  ) latest ON true
  UNION ALL
  SELECT member_id,capture,game_key::text,sample_at,seq,scoreboard,finished,1 AS source
  FROM norm_stats.capture_summaries JOIN members ON member_id=members.id
), keyed AS (
  SELECT *,coalesce(max(game_key) OVER (PARTITION BY member_id,capture),capture::text) AS game
  FROM segments
), latest AS (
  SELECT DISTINCT ON (member_id,game) member_id,game,sample_at,scoreboard,
    coalesce(bool_or(finished) OVER (PARTITION BY member_id,game),false) AS finished
  FROM keyed
  ORDER BY member_id,game,sample_at DESC NULLS LAST,seq DESC NULLS LAST,source DESC,capture
), games AS (
  SELECT member_id,game,sample_at,(sample_at AT TIME ZONE 'UTC')::date AS day,finished,
    ${counters.map(counterColumn).join(", ")}
  FROM latest WHERE scoreboard IS NOT NULL AND sample_at <= $2::timestamptz
), periods(period,days) AS (VALUES ('all',NULL::integer),('week',7),('month',30),('quarter',90)),
period_totals AS (
  SELECT m.id,p.period,jsonb_build_object(
    'totals',jsonb_build_object('games',count(g.game),'finished',count(g.game) FILTER (WHERE g.finished),
      ${fields(counters, key => `sum(g.${key})`)}),
    'reported',jsonb_build_object(${fields(counters, key => `count(g.${key})`)}),
    'shooting',jsonb_build_object('games',count(*) FILTER (WHERE goals IS NOT NULL AND shots IS NOT NULL),
      'goals',coalesce(sum(goals) FILTER (WHERE shots IS NOT NULL),0),
      'shots',coalesce(sum(shots) FILTER (WHERE goals IS NOT NULL),0))) AS result
  FROM members m CROSS JOIN periods p LEFT JOIN games g ON g.member_id=m.id AND
    (p.days IS NULL OR g.day >= ($2::timestamptz AT TIME ZONE 'UTC')::date - (p.days - 1))
  GROUP BY m.id,p.period
), windows AS (
  SELECT id,jsonb_object_agg(period,result) AS windows FROM period_totals GROUP BY id
), numbered AS (
  SELECT *,row_number() OVER (PARTITION BY member_id ORDER BY sample_at DESC,game) AS row_number FROM games
), recent AS (
  SELECT member_id,max(sample_at) AS latest_at,jsonb_agg(jsonb_build_object(
    'at',to_char(sample_at AT TIME ZONE 'UTC','YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
    'finished',finished,${fields(counters, key => key)}) ORDER BY row_number) AS recent
  FROM numbered WHERE row_number <= 12 GROUP BY member_id
), months AS (
  SELECT member_id,to_char(day,'YYYY-MM') AS month,jsonb_build_object('month',to_char(day,'YYYY-MM'),
    'games',count(*),${fields(monthlyCounters, key => `sum(${key})`)},
    'reported',jsonb_build_object(${fields(monthlyCounters, key => `count(${key})`)})) AS result
  FROM games WHERE day >= date_trunc('month',$2::timestamptz AT TIME ZONE 'UTC')::date - interval '11 months'
  GROUP BY member_id,to_char(day,'YYYY-MM')
), trends AS (
  SELECT member_id,jsonb_agg(result ORDER BY month) AS months FROM months GROUP BY member_id
)
SELECT m.discord_id,m.discord_username,m.steam_name,w.windows,
  coalesce(r.recent,'[]'::jsonb) AS recent,coalesce(t.months,'[]'::jsonb) AS months
FROM members m JOIN windows w ON w.id=m.id LEFT JOIN recent r ON r.member_id=m.id
LEFT JOIN trends t ON t.member_id=m.id ORDER BY r.latest_at DESC NULLS LAST,m.discord_id`;

export async function buildRocketAnalytics(pool: Pool, guild: string, guildName?: string) {
  const generatedAt = new Date().toISOString();
  const scores = await pool.query<PlayerScoreboard>(scoreboardSql, [guild, generatedAt]);
  const telemetry = await readAnalyticsTelemetry(pool, guild);
  const indexing = await analyticsIndexPending(pool, guild);
  const empty = emptyAnalyticsStyle();
  const players = scores.rows.map(row => ({
    id: row.discord_id,
    months: row.months,
    name: row.discord_username || row.steam_name || row.discord_id,
    recent: row.recent,
    steamName: row.steam_name,
    styles: telemetry.get(row.discord_id) ?? { all: empty, month: empty, quarter: empty, week: empty },
    windows: row.windows,
  }));
  return {
    generatedAt,
    guild: { id: guild, name: guildName?.trim().slice(0, 100) || "Discord server" },
    indexing,
    playerCount: players.length,
    players,
    version: 1 as const,
  };
}

type Snapshot = Awaited<ReturnType<typeof buildRocketAnalytics>>;

// Account for UTF-8 names and JSON escaping. The remaining space below the relay's
// 1 MiB limit accommodates the request ID and multipart envelope.
export function analyticsPages(snapshot: Snapshot): Snapshot[] {
  const limit = 950_000;
  const newPage = (): Snapshot => ({ ...snapshot, players: [] });
  const pages: Snapshot[] = [];
  let page = newPage();
  const baseBytes = Buffer.byteLength(JSON.stringify(page));
  let bytes = baseBytes;
  for (const player of snapshot.players) {
    const playerBytes = Buffer.byteLength(JSON.stringify(player));
    if (baseBytes + playerBytes >= limit) throw new Error("A player analytics summary exceeds the page size.");
    if (bytes + playerBytes + (page.players.length ? 1 : 0) >= limit) {
      pages.push(page);
      page = newPage();
      bytes = baseBytes;
    }
    bytes += playerBytes + (page.players.length ? 1 : 0);
    page.players.push(player);
  }
  pages.push(page);
  return pages;
}
