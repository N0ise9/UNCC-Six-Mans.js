import type { PoolClient } from "pg";

type RosterSlot = { id: string; slot: number; username?: string };
type Scoreboard = Partial<Record<"Score" | "Goals" | "Assists" | "Shots" | "Saves" | "Touches" | "Demos" |
  "AirDribble" | "DoubleTouch" | "Whiff" | "OwnGoal" | "Flick" | "Wavedash" | "HalfFlip" | "SpeedFlip" |
  "FlipReset" | "boostPickups", number>>;
type Movement = {
  positionSeconds: number; aheadSeconds: number;
  boostSeconds: number; averageBoost: number | null;
  speedSeconds: number; averageSpeedKmh: number | null;
};
type SeriesGame = {
  key: string; started: string; live: boolean; replay: boolean; complete: boolean;
  scores: { blue?: number; orange?: number };
  players: { slot: number; scoreboard: Scoreboard; movement?: Movement }[];
};
type GameplaySeries = {
  id: string; opened: string; closed: string | null; teamSize: number; roster: RosterSlot[]; games: SeriesGame[];
  recordedGameCount: number;
};

export const seriesHistoryLimit = 30;

export async function readSeriesGameplay(
  client: PoolClient, guild: string, generatedAt: string, lookup?: { members: readonly string[]; post?: string }
): Promise<GameplaySeries[]> {
  const list = await client.query<{ series_id: string; opened_at: Date; closed_at: Date | null; team_size: number }>(`
    SELECT series_id,opened_at,CASE WHEN closed_at <= $2 THEN closed_at END AS closed_at,team_size
    FROM norm_stats.gameplay_series s WHERE guild_id=$1 AND opened_at <= $2
      AND ($4::text IS NULL OR s.series_id=$4)
      AND NOT EXISTS (SELECT FROM unnest($5::text[]) target(id) WHERE NOT EXISTS (
        SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id
        WHERE r.guild_id=s.guild_id AND r.series_id=s.series_id AND m.guild_id=$1
          AND m.link IS NOT NULL AND m.discord_id=target.id))
      AND EXISTS (SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id
        WHERE r.guild_id=s.guild_id AND r.series_id=s.series_id AND m.guild_id=$1 AND m.link IS NOT NULL)
    ORDER BY opened_at DESC,series_id DESC LIMIT $3`,
  [guild, generatedAt, lookup ? 1 : seriesHistoryLimit, lookup?.post ?? null, lookup?.members ?? []]);
  if (!list.rows.length) return [];
  const series = new Map<string, GameplaySeries>(list.rows.map(s => [s.series_id, {
    closed: s.closed_at?.toISOString() ?? null, games: [], id: s.series_id,
    opened: s.opened_at.toISOString(), recordedGameCount: 0, roster: [], teamSize: s.team_size,
  }]));
  const keys = [...series.keys()];
  const roster = await client.query<{
    series_id: string; slot: number; discord_id: string; discord_username: string | null;
  }>(`
    SELECT r.series_id,r.slot,m.discord_id,m.discord_username FROM norm_stats.gameplay_roster r
    JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link IS NOT NULL
    WHERE r.guild_id=$1 AND r.series_id=ANY($2::text[]) ORDER BY r.slot`, [guild, keys]);
  for (const r of roster.rows) series.get(r.series_id)!.roster.push({
    id: r.discord_id, slot: r.slot, ...(lookup && r.discord_username ? { username: r.discord_username } : {}),
  });
  const games = await client.query<{
    series_id: string; game_key: string; started_at: Date; live: boolean; replay: boolean; complete: boolean;
    team_scores: SeriesGame["scores"]; recorded_count: number;
  }>(`SELECT series_id,game_key,started_at,live,replay,complete,team_scores,
    (count(*) OVER (PARTITION BY series_id))::int AS recorded_count FROM norm_stats.gameplay_games
    WHERE guild_id=$1 AND series_id=ANY($2::text[]) AND started_at <= $3 ORDER BY started_at,game_key LIMIT $4`,
  [guild, keys, generatedAt, lookup ? 5 : null]);
  for (const g of games.rows) {
    const match = series.get(g.series_id)!;
    match.recordedGameCount = g.recorded_count;
    match.games.push({
      complete: g.complete, key: g.game_key, live: g.live, players: [], replay: g.replay,
      scores: g.team_scores ?? {}, started: g.started_at.toISOString(),
    });
  }
  if (games.rows.length) {
    // Select the best-covered track separately for each measure. Two perspectives of
    // the same game must never contribute twice to a player's observed duration.
    const players = await client.query<{
      series_id: string; game_key: string; slot: number; scoreboard: Scoreboard | null; movement: Movement | null;
    }>(`
      WITH selected AS (SELECT * FROM unnest($2::text[],$4::text[]) AS g(series_id,game_key)), tracks AS (
        SELECT f.series_id,f.game_key,f.slot,f.source,f.reporter,
          count(boost)::int AS boost_n,avg(boost) AS avg_boost,
          count(speed)::int AS speed_n,avg(speed) AS avg_speed,
          count(ahead)::int AS position_n,count(*) FILTER (WHERE ahead)::int AS ahead_n
        FROM norm_stats.gameplay_player_frames f
        JOIN selected USING(series_id,game_key)
        JOIN norm_stats.gameplay_roster r USING(guild_id,series_id,slot)
        JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link IS NOT NULL
        CROSS JOIN LATERAL (SELECT
          (data->>'Boost')::float8 AS boost,(data->>'Speed')::float8 AS speed,
          CASE data->>'TeamNum' WHEN '0' THEN car_y > ball_y WHEN '1' THEN car_y < ball_y END AS ahead
          FROM (SELECT coalesce(data#>>'{Location,Y}',data#>>'{Position,Y}')::float8 AS car_y,
            (game#>>'{BallLocation,Y}')::float8 AS ball_y) coords
        ) metrics
        WHERE f.guild_id=$1 AND f.at <= $3
          AND coalesce(game->>'bReplay','false') <> 'true' AND coalesce(game->>'bHasWinner','false') <> 'true'
          AND coalesce(data->>'bDemolished','false') <> 'true' AND coalesce(data->>'bHasCar','true') <> 'false'
        GROUP BY f.series_id,f.game_key,f.slot,f.source,f.reporter
      ), movement AS (
        SELECT series_id,game_key,slot,jsonb_build_object(
          'boostSeconds',max(boost_n),'averageBoost',(array_agg(avg_boost ORDER BY boost_n DESC,source,reporter))[1],
          'speedSeconds',max(speed_n),'averageSpeedKmh',(array_agg(avg_speed ORDER BY speed_n DESC,source,reporter))[1],
          'positionSeconds',max(position_n),
          'aheadSeconds',(array_agg(ahead_n ORDER BY position_n DESC,source,reporter))[1]
        ) AS movement FROM tracks GROUP BY series_id,game_key,slot
      ), scores AS (
        SELECT s.series_id,s.game_key,s.slot,s.scoreboard FROM norm_stats.gameplay_player_summaries s
        JOIN selected USING(series_id,game_key)
        JOIN norm_stats.gameplay_roster r USING(guild_id,series_id,slot)
        JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link IS NOT NULL
        WHERE s.guild_id=$1
      )
      SELECT series_id,game_key,slot,scoreboard,movement
      FROM scores FULL JOIN movement USING(series_id,game_key,slot) ORDER BY series_id,game_key,slot`,
    [guild, games.rows.map(g => g.series_id), generatedAt, games.rows.map(g => g.game_key)]);
    for (const p of players.rows) {
      const game = series.get(p.series_id)?.games.find(g => g.key === p.game_key);
      if (game) game.players.push({ movement: p.movement ?? undefined, scoreboard: p.scoreboard ?? {}, slot: p.slot });
    }
  }
  return [...series.values()];
}
