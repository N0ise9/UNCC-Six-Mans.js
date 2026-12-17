import type { Pool } from "pg";
import { trainingLibrary, type TrainingFormat } from "./proReplayLibrary";
import { readAnalyticsMechanics } from "./analyticsMechanics";
import { readPlayerContext } from "./analyticsPlayerContext";
import { readReplayTeammates } from "./analyticsReplayTeammates";
import { readAnalyticsCoaching } from "./analyticsCoaching";
import { emptyTeamCoaching, readAnalyticsCoachTeams } from "./analyticsCoachTeams";
import { analyticsIndexPending, emptyAnalyticsStyle, readAnalyticsTelemetry } from "./analyticsTelemetry";
import { scoreboardCounters as counters, scoreboardCtes } from "./rocketScoreboards";
import { readSeriesGameplay, seriesHistoryLimit } from "./analyticsSeriesGameplay";

const monthlyCounters = ["goals", "shots", "assists", "saves"] as const;
type Counter = typeof counters[number];
type Counts = Record<Counter, number | null>;
type Period = "all" | "week" | "month" | "quarter";
type Window = {
  totals: Counts & { games: number; finished: number };
  reported: Record<Counter, number>;
  shooting: { goals: number; shots: number; games: number };
};
type Game = Counts & {
  at: string; finished: boolean; source: "live" | "replay" | "both";
  replay: { arena?: string; blue?: number; orange?: number; durationMs?: number } | null;
};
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

function fields(keys: readonly Counter[], select: (key: Counter) => string) {
  return keys.map(key => `'${key}', ${select(key)}`).join(", ");
}

const scoreboardSql = `
WITH members AS (
  SELECT id,discord_id,discord_username,steam_name
  FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL
), ${scoreboardCtes("$2::timestamptz")}, games AS (
  SELECT *, (sample_at AT TIME ZONE 'UTC')::date AS day FROM game_scores WHERE sample_at <= $2::timestamptz
), periods(period,days) AS (VALUES ('all',NULL::integer),('week',7),('month',30),('quarter',90)),
period_totals AS (
  SELECT m.id,p.period,jsonb_build_object(
    'totals',jsonb_build_object('games',count(g.game),'finished',count(g.game) FILTER (WHERE g.finished),
      ${fields(counters, key => `sum(g.${key})`)}),
    'reported',jsonb_build_object(${fields(counters, key => `count(g.${key})`)}),
    'shooting',jsonb_build_object('games',count(*) FILTER (WHERE goals<=shots),
      'goals',coalesce(sum(goals) FILTER (WHERE goals<=shots),0),
      'shots',coalesce(sum(shots) FILTER (WHERE goals<=shots),0))) AS result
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
    'finished',finished,'source',source,'replay',context,${fields(counters, key => key)}) ORDER BY row_number) AS recent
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

// The training library is shared. Several guilds refreshing together only
// need one count per minute. Historical snapshots always use their own cutoff.
const libraryTotals = new WeakMap<Pool, { at: number; rows: TrainingFormat[] }>();
export async function buildRocketAnalytics(pool: Pool, guild: string, guildName?: string, asOf?: string) {
  const generatedAt = asOf ?? new Date().toISOString();
  const cached = asOf ? undefined : libraryTotals.get(pool);
  const now = Date.parse(generatedAt);
  const client = await pool.connect();
  try {
    // An upload or indexing pass may commit while a large roster's scoreboards and maps are being read.
    await client.query("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY");
    const scores = await client.query<PlayerScoreboard>(scoreboardSql, [guild, generatedAt]);
    const mechanics = await readAnalyticsMechanics(client, guild, generatedAt);
    const telemetry = await readAnalyticsTelemetry(client, guild, generatedAt);
    const context = await readPlayerContext(client, guild, generatedAt);
    const replayTeammates = await readReplayTeammates(client, guild, generatedAt);
    const coaching = await readAnalyticsCoaching(client, guild, generatedAt);
    const coachTeams = await readAnalyticsCoachTeams(client, guild, generatedAt);
    const seriesGameplay = await readSeriesGameplay(client, guild, generatedAt);
    const indexing = await analyticsIndexPending(client, guild);
    const reuse = cached && now >= cached.at && now - cached.at < 60000;
    const training = reuse ? cached.rows : await trainingLibrary(client, generatedAt);
    const empty = emptyAnalyticsStyle();
    const players = scores.rows.map(row => ({
      coachTeams: coachTeams.get(row.discord_id) ?? emptyTeamCoaching(),
      coaching: coaching.get(row.discord_id) ?? { games: [], version: 1 as const },
      context: context.get(row.discord_id),
      id: row.discord_id,
      mechanics: mechanics.get(row.discord_id),
      months: row.months,
      name: row.discord_username || row.steam_name || row.discord_id,
      recent: row.recent,
      replayTeammates: replayTeammates.get(row.discord_id) ?? [],
      steamName: row.steam_name,
      styles: telemetry.get(row.discord_id) ?? { all: empty, month: empty, quarter: empty, week: empty },
      windows: row.windows,
    }));
    await client.query("COMMIT");
    if (!reuse && training && !asOf) libraryTotals.set(pool, { at: now, rows: training });
    return {
      generatedAt,
      guild: { id: guild, name: guildName?.trim().slice(0, 100) || "Discord server" },
      indexing,
      playerCount: players.length,
      players,
      seriesCount: seriesGameplay.length,
      seriesGameplay,
      seriesHistoryLimit,
      ...(training && { training }),
      version: 1 as const,
      walkthrough: true,
    };
  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

type Snapshot = Awaited<ReturnType<typeof buildRocketAnalytics>>;

// Account for UTF-8 names and JSON escaping. The remaining space below the relay's
// 1 MiB limit accommodates the request ID and multipart envelope.
export function analyticsPages(snapshot: Snapshot): Snapshot[] {
  const limit = 950_000;
  const newPage = (): Snapshot => ({ ...snapshot, players: [], seriesGameplay: [] });
  const pages: Snapshot[] = [];
  let page = newPage();
  const baseBytes = Buffer.byteLength(JSON.stringify(page));
  let bytes = baseBytes;
  function append<T>(value: T, items: (p: Snapshot) => T[]) {
    const itemBytes = Buffer.byteLength(JSON.stringify(value));
    if (baseBytes + itemBytes >= limit) throw new Error("An analytics summary exceeds the page size.");
    if (bytes + itemBytes + (items(page).length ? 1 : 0) >= limit) {
      pages.push(page);
      page = newPage();
      bytes = baseBytes;
    }
    bytes += itemBytes + (items(page).length ? 1 : 0);
    items(page).push(value);
  }
  for (const player of snapshot.players) append(player, p => p.players);
  for (const series of snapshot.seriesGameplay) append(series, p => p.seriesGameplay);
  pages.push(page);
  return pages;
}
