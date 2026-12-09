import type { Pool, PoolClient } from "pg";
import { replayMechanicNames } from "../services/companionProtocol";

type Period = "all" | "week" | "month" | "quarter";
type Counts = Partial<Record<typeof replayMechanicNames[number], { count: number; games: number }>>;
type Windows = Partial<Record<Period, Counts>>;

export async function readAnalyticsMechanics(
  client: Pool | PoolClient, guild: string, generatedAt: string, player?: string
) {
  // One measurement per mechanic and game, including explicit zeroes. Copies of a replay
  // can have different coverage. Keep each metric from the latest copy that measured it.
  const { rows } = await client.query<{ discord_id: string; period: Period; counts: Counts }>(`
    WITH replay_counts AS (
      SELECT m.discord_id,coalesce(r.game_key,r.capture) AS game,r.capture,r.started_at,
        min(r.started_at) OVER (PARTITION BY m.id,coalesce(r.game_key,r.capture)) AS game_at,
        r.context->'mechanics' AS counts
      FROM norm_stats.replay_summaries r JOIN norm_stats.members m ON m.id=r.member_id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL AND r.started_at<=$2::timestamptz
        AND ($4::text IS NULL OR m.discord_id=$4)
        AND jsonb_typeof(r.context->'mechanics')='object'
    ), per_game AS (
      SELECT DISTINCT ON (discord_id,game,key) discord_id,key,game_at,(value::text)::numeric AS occurrences
      FROM replay_counts CROSS JOIN LATERAL jsonb_each(counts)
      WHERE key=ANY($3::text[]) AND jsonb_typeof(value)='number'
        -- The initial decoder could emit a zero for flicks without observing dodge inputs.
        -- It emitted these movement counters only when those inputs were present.
        AND (key<>'Flick' OR value<>'0'::jsonb OR counts ?| ARRAY['Wavedash','HalfFlip','SpeedFlip'])
      ORDER BY discord_id,game,key,started_at DESC,capture
    ), period_totals AS (
      SELECT discord_id,period,key,jsonb_build_object('count',sum(occurrences),'games',count(*)) AS metric
      FROM per_game CROSS JOIN (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)) p(period,days)
      WHERE ($4::text IS NULL OR p.period='all') AND
        (p.days IS NULL OR (game_at AT TIME ZONE 'UTC')::date >= ($2::timestamptz AT TIME ZONE 'UTC')::date-p.days)
      GROUP BY discord_id,period,key
    )
    SELECT discord_id,period,jsonb_object_agg(key,metric) AS counts FROM period_totals GROUP BY discord_id,period`,
  [guild, generatedAt, replayMechanicNames, player ?? null]);
  const results = new Map<string, Windows>();
  for (const row of rows) {
    const periods = results.get(row.discord_id) ?? {};
    periods[row.period] = row.counts;
    results.set(row.discord_id, periods);
  }
  return results;
}
