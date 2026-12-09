import type { Pool } from "pg";

export type PickupPeriod = "all" | "week" | "month" | "quarter";
export interface PickupMap {
  discord_id: string;
  period: PickupPeriod;
  observed: number;
  live_mapped: number;
  replay_mapped: number;
  replay_games: number;
  cells: [number, number][];
}

// Counts can survive even when a location or a supported pitch is missing. When both sources
// identify the same game, use one heatmap and keep the highest observed event count.
export async function readBoostPadMaps(
  pool: Pick<Pool, "query">, guild: string, generatedAt: string, partial: string, boostIndex: number,
  arenas: ReadonlySet<string>, columns: number, rows: number, halfWidth: number, halfLength: number,
) {
  const result = await pool.query<PickupMap>(`
    WITH members AS (
      SELECT id,discord_id FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL
    ), live_minutes AS (
      SELECT a.member_id,a.capture,a.minute AS at,a.measured[$4]::bigint AS observed,a.field_bins
      FROM members m JOIN norm_stats.analytics_minutes a ON a.member_id=m.id
      WHERE a.minute<date_trunc('minute',$2::timestamptz) AND a.measured[$4]>0
      UNION ALL SELECT m.id,p.capture,date_trunc('minute',$2::timestamptz),p.measured[$4]::bigint,p.field_bins
      FROM jsonb_to_recordset($3::jsonb) p(discord_id text,capture uuid,measured float8[],field_bins jsonb)
      JOIN members m USING(discord_id) WHERE p.measured[$4]>0
    ), live_maps AS (
      SELECT l.member_id,coalesce(s.game_key::text,lower(opening.payload->>'gameKey'),l.capture::text) AS game,
        l.at,l.observed,p.cells,coalesce(p.mapped,0) AS mapped,false AS replay
      FROM live_minutes l LEFT JOIN norm_stats.capture_summaries s USING(member_id,capture)
      LEFT JOIN norm_stats.records opening ON opening.member_id=l.member_id AND opening.capture=l.capture
        AND opening.seq=0 AND opening.payload->>'kind'='start'
      CROSS JOIN LATERAL (SELECT jsonb_agg(jsonb_build_array(cell->0,cell->3)) AS cells,
        sum((cell->>3)::int) AS mapped FROM jsonb_array_elements(l.field_bins) cell WHERE (cell->>3)::int>0) p
    ), replay_maps AS (
      SELECT r.member_id,coalesce(r.game_key,r.capture)::text AS game,r.capture,r.started_at AS at,
        (bp->>'pickups')::bigint AS observed,p.cells,coalesce(p.mapped,0) AS mapped,true AS replay
      FROM members m JOIN norm_stats.replay_summaries r ON m.id=r.member_id
      CROSS JOIN LATERAL (SELECT r.context->'boostPads' AS bp) summary
      CROSS JOIN LATERAL (
        SELECT jsonb_agg(jsonb_build_array(
          least($6::int-1,floor((1-dir*x/$8::numeric)/2*$6)::int) +
          $6*least($7::int-1,floor((1+dir*y/$9::numeric)/2*$7)::int),n)) AS cells,sum(n) AS mapped
        FROM jsonb_array_elements(bp->'pads') pad
        CROSS JOIN LATERAL (SELECT CASE (pad->>0)::int WHEN 0 THEN 1 WHEN 1 THEN -1 END AS dir,
          (pad->>1)::numeric AS x,(pad->>2)::numeric AS y,(pad->>3)::int AS n) coords
        WHERE lower(bp->>'arena')=ANY($5::text[]) AND abs(x)<=$8 AND abs(y)<=$9 AND dir IS NOT NULL AND n>0
      ) p
      WHERE r.started_at<=$2::timestamptz AND r.context ? 'boostPads'
    ), replay_games AS (
      SELECT DISTINCT ON (member_id,game) member_id,game,
        min(at) OVER (PARTITION BY member_id,game) AS at,max(observed) OVER (PARTITION BY member_id,game) AS observed,
        cells,mapped,replay FROM replay_maps r ORDER BY member_id,game,mapped DESC,r.observed DESC,r.at,capture
    ), periods AS MATERIALIZED (
      SELECT s.*,w.period FROM (SELECT * FROM live_maps UNION ALL SELECT * FROM replay_games) s
      CROSS JOIN (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)) w(period,days)
      WHERE days IS NULL OR (at AT TIME ZONE 'UTC')::date>=($2::timestamptz AT TIME ZONE 'UTC')::date-days
    ), per_source AS (
      SELECT member_id,period,game,replay,sum(observed) AS observed,sum(mapped) AS mapped
      FROM periods GROUP BY member_id,period,game,replay
    ), chosen AS (
      SELECT DISTINCT ON (member_id,period,game) member_id,period,game,replay,mapped,
        max(observed) OVER game_window AS observed,bool_or(replay) OVER game_window AS has_replay
      FROM per_source WINDOW game_window AS (PARTITION BY member_id,period,game)
      ORDER BY member_id,period,game,mapped DESC,replay DESC
    ), cells AS (
      SELECT p.member_id,p.period,(cell->>0)::int AS cell,sum((cell->>1)::int) AS n
      FROM periods p JOIN chosen USING(member_id,period,game,replay)
      CROSS JOIN LATERAL jsonb_array_elements(p.cells) cell
      GROUP BY p.member_id,p.period,(cell->>0)::int
    ), grids AS (
      SELECT member_id,period,jsonb_agg(jsonb_build_array(cell,n) ORDER BY cell) AS cells
      FROM cells GROUP BY member_id,period
    ), totals AS (
      SELECT member_id,period,sum(observed)::float8 AS observed,
        coalesce(sum(mapped) FILTER (WHERE NOT replay),0)::float8 AS live_mapped,
        coalesce(sum(mapped) FILTER (WHERE replay),0)::float8 AS replay_mapped,
        count(*) FILTER (WHERE has_replay)::int AS replay_games FROM chosen GROUP BY member_id,period
    )
    SELECT m.discord_id,t.*,coalesce(g.cells,'[]'::jsonb) AS cells FROM totals t
    JOIN members m ON m.id=t.member_id LEFT JOIN grids g USING(member_id,period)`,
  [guild, generatedAt, partial, boostIndex + 1, [...arenas], columns, rows, halfWidth, halfLength]);
  return result.rows;
}
