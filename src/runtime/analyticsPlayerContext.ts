import type { Pool, PoolClient } from "pg";

type Period = "all" | "week" | "month" | "quarter";
export type PositionContext = {
  teammateSpacingSeconds: number; averageTeammateDistanceM: number | null;
  opponentDistanceSeconds: number; averageNearestOpponentM: number | null;
  rotationSeconds: number; lastBackSeconds: number; furthestForwardSeconds: number;
};
type ContextWindow = PositionContext & {
  games: number;
  ballDistanceSeconds: number; averageBallDistanceM: number | null;
  teammateBallDistanceSeconds: number; averageNearestTeammateBallM: number | null;
  opponentBallDistanceSeconds: number; averageNearestOpponentBallM: number | null;
};

// The per-game UTC-day rollups count each measured second once. Only frames after
// the requested instant on the cutoff day can need subtracting from a daily total.
export async function readPlayerContext(client: Pool | PoolClient, guild: string, at: string, player?: string) {
  const { rows } = await client.query<{discord_id: string; period: Period; context: ContextWindow}>(`
    WITH members AS (
      SELECT id,discord_id FROM norm_stats.members
      WHERE guild_id=$1 AND link IS NOT NULL AND ($3::text IS NULL OR discord_id=$3)
    ), cutoff AS (
      SELECT ($2::timestamptz AT TIME ZONE 'UTC')::date AS day
    ), beyond AS (
      SELECT f.member_id,f.game_key,
        sum(teammate_distance) AS spacing,count(teammate_distance) AS spacing_n,
        sum(opponent_distance) AS opponent,count(opponent_distance) AS opponent_n,
        sum(ball_distance) AS ball,count(ball_distance) AS ball_n,
        sum(teammate_ball_distance) AS teammate_ball,count(teammate_ball_distance) AS teammate_ball_n,
        sum(opponent_ball_distance) AS opponent_ball,count(opponent_ball_distance) AS opponent_ball_n,
        count(last_back) FILTER (WHERE furthest_forward IS NOT NULL) AS rotation_n,
        count(*) FILTER (WHERE last_back AND furthest_forward IS NOT NULL) AS back_n,
        count(*) FILTER (WHERE furthest_forward AND last_back IS NOT NULL) AS forward_n
      FROM members m JOIN norm_stats.player_context_frames f ON f.member_id=m.id CROSS JOIN cutoff
      WHERE f.recorded_at>$2::timestamptz AND f.recorded_at<((cutoff.day+1)::timestamp AT TIME ZONE 'UTC')
      GROUP BY f.member_id,f.game_key
    ), daily AS (
      SELECT m.discord_id,d.game_key,d.day,
        d.spacing-coalesce(b.spacing,0) AS spacing,d.spacing_n-coalesce(b.spacing_n,0) AS spacing_n,
        d.opponent-coalesce(b.opponent,0) AS opponent,d.opponent_n-coalesce(b.opponent_n,0) AS opponent_n,
        d.ball-coalesce(b.ball,0) AS ball,d.ball_n-coalesce(b.ball_n,0) AS ball_n,
        d.teammate_ball-coalesce(b.teammate_ball,0) AS teammate_ball,
        d.teammate_ball_n-coalesce(b.teammate_ball_n,0) AS teammate_ball_n,
        d.opponent_ball-coalesce(b.opponent_ball,0) AS opponent_ball,
        d.opponent_ball_n-coalesce(b.opponent_ball_n,0) AS opponent_ball_n,
        d.rotation_n-coalesce(b.rotation_n,0) AS rotation_n,d.back_n-coalesce(b.back_n,0) AS back_n,
        d.forward_n-coalesce(b.forward_n,0) AS forward_n
      FROM members m JOIN norm_stats.player_context_days d ON d.member_id=m.id CROSS JOIN cutoff
      LEFT JOIN beyond b ON b.member_id=d.member_id AND b.game_key=d.game_key AND d.day=cutoff.day
      WHERE d.day<=cutoff.day
    ), observed AS (
      -- In every trailing window, a game counts once on its latest measured day before the cutoff.
      SELECT daily.*,lead(day) OVER (PARTITION BY discord_id,game_key ORDER BY day) AS next_day FROM daily
      WHERE (spacing_n+opponent_n+rotation_n+ball_n+teammate_ball_n+opponent_ball_n)>0
    ), day_totals AS (
      SELECT discord_id,day,count(*) FILTER (WHERE next_day IS NULL) AS games,
        sum(spacing) AS spacing,sum(spacing_n) AS spacing_n,sum(opponent) AS opponent,sum(opponent_n) AS opponent_n,
        sum(ball) AS ball,sum(ball_n) AS ball_n,sum(teammate_ball) AS teammate_ball,
        sum(teammate_ball_n) AS teammate_ball_n,sum(opponent_ball) AS opponent_ball,
        sum(opponent_ball_n) AS opponent_ball_n,sum(rotation_n) AS rotation_n,sum(back_n) AS back_n,
        sum(forward_n) AS forward_n
      FROM observed GROUP BY discord_id,day
    )
    SELECT discord_id,period,jsonb_build_object(
      'games',sum(games),
      'teammateSpacingSeconds',sum(spacing_n),'averageTeammateDistanceM',sum(spacing)/nullif(sum(spacing_n),0)/100,
      'opponentDistanceSeconds',sum(opponent_n),'averageNearestOpponentM',sum(opponent)/nullif(sum(opponent_n),0)/100,
      'rotationSeconds',sum(rotation_n),'lastBackSeconds',sum(back_n),'furthestForwardSeconds',sum(forward_n),
      'ballDistanceSeconds',sum(ball_n),'averageBallDistanceM',sum(ball)/nullif(sum(ball_n),0)/100,
      'teammateBallDistanceSeconds',sum(teammate_ball_n),
      'averageNearestTeammateBallM',sum(teammate_ball)/nullif(sum(teammate_ball_n),0)/100,
      'opponentBallDistanceSeconds',sum(opponent_ball_n),
      'averageNearestOpponentBallM',sum(opponent_ball)/nullif(sum(opponent_ball_n),0)/100
    ) AS context
    FROM day_totals CROSS JOIN (VALUES ('all',NULL::int),('week',6),('month',29),('quarter',89)) p(period,days)
    WHERE (days IS NULL OR day>=($2::timestamptz AT TIME ZONE 'UTC')::date-days)
    GROUP BY discord_id,period`, [guild,at,player ?? null]);
  const result = new Map<string, Partial<Record<Period, ContextWindow>>>();
  for (const row of rows) {
    const periods = result.get(row.discord_id) ?? {};
    periods[row.period] = row.context;
    result.set(row.discord_id, periods);
  }
  return result;
}
