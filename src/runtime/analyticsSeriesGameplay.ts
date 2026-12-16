import type { PoolClient } from "pg";
import type { PositionContext } from "./analyticsPlayerContext";

type RosterSlot = { id: string; slot: number; username?: string };
type Scoreboard = Partial<Record<"Score" | "Goals" | "Assists" | "Shots" | "Saves" | "Touches" | "Demos" |
  "AirDribble" | "DoubleTouch" | "Whiff" | "OwnGoal" | "Flick" | "Wavedash" | "HalfFlip" | "SpeedFlip" |
  "FlipReset" | "boostPickups", number>>;
type Movement = {
  positionSeconds: number; aheadSeconds: number;
  boostSeconds: number; averageBoost: number | null;
  speedSeconds: number; averageSpeedKmh: number | null;
};
type TeamSummary = { anonymousPlayers: number; totals: Scoreboard; reported: Scoreboard };
type SeriesGame = {
  key: string; started: string; live: boolean; replay: boolean; complete: boolean;
  scores: { blue?: number; orange?: number };
  players: { slot: number; scoreboard: Scoreboard; movement?: Movement; context?: PositionContext }[];
  teams: { blue: TeamSummary; orange: TeamSummary };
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
    FROM norm_stats.gameplay_series s WHERE guild_id=$1 AND NOT s.withdrawn AND opened_at <= $2
      AND ($4::text IS NULL OR s.series_id=$4)
      AND NOT EXISTS (SELECT FROM unnest($5::text[]) target(id) WHERE NOT EXISTS (
        SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id
        WHERE r.guild_id=s.guild_id AND r.series_id=s.series_id AND m.guild_id=$1
          AND m.link=r.link AND m.discord_id=target.id))
      AND EXISTS (SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id
        WHERE r.guild_id=s.guild_id AND r.series_id=s.series_id AND m.guild_id=$1 AND m.link=r.link)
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
    JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link=r.link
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
      teams: {
        blue: { anonymousPlayers: 0, reported: {}, totals: {} },
        orange: { anonymousPlayers: 0, reported: {}, totals: {} },
      },
    });
  }
  // Keep the raw-frame part of each query bounded even when every player submits a replay.
  // A single snapshot can contain up to thirty series and many perspectives on each game.
  const gamesPerQuery = 5;
  for (let offset = 0; offset < games.rows.length; offset += gamesPerQuery) {
    const selectedGames = games.rows.slice(offset, offset + gamesPerQuery);
    // Select the best-covered track separately for each measure. Two perspectives of
    // the same game must never contribute twice to a player's observed duration.
    const players = await client.query<{
      series_id: string; game_key: string; slot: number | null; scoreboard: Scoreboard | null;
      movement: Movement | null;
      context: PositionContext | null; side: "blue" | "orange" | null; team: TeamSummary | null;
    }>(`
      WITH selected AS (SELECT * FROM unnest($2::text[],$4::text[],$5::smallint[]) AS g(series_id,game_key,team_size)),
      linked AS (
        SELECT r.guild_id,r.series_id,r.slot FROM norm_stats.gameplay_roster r JOIN norm_stats.members m
          ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link=r.link
        WHERE r.guild_id=$1 AND r.series_id=ANY($2::text[])
      ), frames AS (
        SELECT f.series_id,f.game_key,f.slot,f.source,f.reporter,f.at,f.recorded_at,team_size,f.data,f.game
          FROM norm_stats.gameplay_player_frames f JOIN selected USING(series_id,game_key)
          JOIN linked USING(guild_id,series_id,slot) WHERE f.guild_id=$1 AND f.at <= $3
        UNION ALL
        SELECT f.series_id,f.game_key,f.slot,f.source,f.reporter,f.at,f.recorded_at,team_size,f.data,f.game
          FROM norm_stats.gameplay_anonymous_frames f JOIN selected USING(series_id,game_key)
          WHERE f.guild_id=$1 AND f.at <= $3
      ), samples AS (
        SELECT series_id,game_key,slot,source,reporter,at,recorded_at,team_size,(data->>'TeamNum')::int AS side,
          coalesce(data#>>'{Location,X}',data#>>'{Position,X}')::float8 AS x,
          coalesce(data#>>'{Location,Y}',data#>>'{Position,Y}')::float8 AS y,
          (game#>>'{BallLocation,Y}')::float8 AS ball_y,(data->>'Boost')::float8 AS boost,
          (data->>'Speed')::float8 AS speed
        FROM frames
        WHERE coalesce(game->>'bReplay','false') <> 'true' AND coalesce(game->>'bHasWinner','false') <> 'true'
          AND coalesce(data->>'bDemolished','false') <> 'true' AND coalesce(data->>'bHasCar','true') <> 'false'
      ), tracks AS (
        SELECT series_id,game_key,slot,source,reporter,count(boost)::int AS boost_n,avg(boost) AS avg_boost,
          count(speed)::int AS speed_n,avg(speed) AS avg_speed,
          count(y-ball_y) FILTER (WHERE side IN (0,1))::int AS position_n,
          count(*) FILTER (WHERE CASE side WHEN 0 THEN y>ball_y WHEN 1 THEN y<ball_y END)::int AS ahead_n
        FROM samples WHERE slot < 16 GROUP BY series_id,game_key,slot,source,reporter
      ), movement AS (
        SELECT series_id,game_key,slot,jsonb_build_object(
          'boostSeconds',max(boost_n),'averageBoost',(array_agg(avg_boost ORDER BY boost_n DESC,source,reporter))[1],
          'speedSeconds',max(speed_n),'averageSpeedKmh',(array_agg(avg_speed ORDER BY speed_n DESC,source,reporter))[1],
          'positionSeconds',max(position_n),
          'aheadSeconds',(array_agg(ahead_n ORDER BY position_n DESC,source,reporter))[1]
        ) AS movement FROM tracks GROUP BY series_id,game_key,slot
      ), located AS (
        -- Each frame has at most eight cars per side. Keep both short arrays with the frame
        -- instead of joining every located player to the full history a second time.
        SELECT series_id,game_key,slot,source,reporter,team_size,side,point(x,y) AS pos,
          array_agg(point(x,y)) FILTER (WHERE side=0) OVER frame AS blue,
          array_agg(point(x,y)) FILTER (WHERE side=1) OVER frame AS orange
        FROM samples WHERE x IS NOT NULL AND y IS NOT NULL AND side IN (0,1)
        WINDOW frame AS (PARTITION BY series_id,game_key,source,reporter,at,recorded_at)
      ), aligned AS (
        SELECT series_id,game_key,slot,source,reporter,spacing,nearest,last_back,forward FROM located
        CROSS JOIN LATERAL (VALUES(CASE side WHEN 0 THEN blue ELSE orange END,
          CASE side WHEN 0 THEN orange ELSE blue END)) sides(own,opponents)
        LEFT JOIN LATERAL (
          -- The owner's distance to self contributes zero. Strict depth comparisons also exclude self and ties.
          SELECT sum(pos <-> p)/nullif(team_size-1,0)/100 AS spacing,
            count(*) FILTER (WHERE CASE side WHEN 0 THEN pos[1]<p[1] ELSE pos[1]>p[1] END)=team_size-1 AS last_back,
            count(*) FILTER (WHERE CASE side WHEN 0 THEN pos[1]>p[1] ELSE pos[1]<p[1] END)=team_size-1 AS forward
          FROM unnest(own) AS p
        ) teammates ON team_size>1 AND cardinality(own)=team_size
        LEFT JOIN LATERAL (SELECT min(pos <-> p)/100 AS nearest FROM unnest(opponents) AS p)
          opposition ON cardinality(opponents)=team_size
        WHERE slot < 16
      ), context_tracks AS (
        SELECT series_id,game_key,slot,source,reporter,
          count(spacing)::int AS teammate_n,avg(spacing) AS spacing,
          count(nearest)::int AS opponent_n,avg(nearest) AS nearest,
          count(last_back)::int AS rotation_n,count(*) FILTER (WHERE last_back)::int AS back_n,
          count(*) FILTER (WHERE forward)::int AS forward_n
        FROM aligned GROUP BY series_id,game_key,slot,source,reporter
      ), positioning AS (
        SELECT series_id,game_key,slot,jsonb_build_object(
          'teammateSpacingSeconds',max(teammate_n),
          'averageTeammateDistanceM',(array_agg(spacing ORDER BY teammate_n DESC,source,reporter))[1],
          'opponentDistanceSeconds',max(opponent_n),
          'averageNearestOpponentM',(array_agg(nearest ORDER BY opponent_n DESC,source,reporter))[1],
          'rotationSeconds',max(rotation_n),
          'lastBackSeconds',(array_agg(back_n ORDER BY rotation_n DESC,source,reporter))[1],
          'furthestForwardSeconds',(array_agg(forward_n ORDER BY rotation_n DESC,source,reporter))[1]
        ) AS context FROM context_tracks GROUP BY series_id,game_key,slot
        HAVING max(teammate_n)>0 OR max(opponent_n)>0
      ), scores AS (
        SELECT s.series_id,s.game_key,s.slot,s.scoreboard,
          CASE WHEN s.slot<team_size THEN 'blue' ELSE 'orange' END AS side
        FROM norm_stats.gameplay_player_summaries s
        JOIN selected USING(series_id,game_key)
        JOIN linked USING(guild_id,series_id,slot)
        WHERE s.guild_id=$1
        UNION ALL
        SELECT s.series_id,s.game_key,s.slot,s.scoreboard,CASE WHEN s.slot<24 THEN 'blue' ELSE 'orange' END AS side
        FROM norm_stats.gameplay_anonymous_summaries s
        JOIN selected USING(series_id,game_key)
        WHERE s.guild_id=$1
      ), counters AS (
        SELECT series_id,game_key,side,c.key,sum(c.value::bigint) AS total,count(*) AS reported
        FROM scores CROSS JOIN LATERAL jsonb_each_text(scoreboard) c GROUP BY series_id,game_key,side,c.key
      ), team_totals AS (
        SELECT series_id,game_key,side,jsonb_object_agg(key,total) AS totals,jsonb_object_agg(key,reported) AS reported
        FROM counters GROUP BY series_id,game_key,side
      ), team_counts AS (
        SELECT series_id,game_key,side,count(*) FILTER (WHERE slot>=16) AS anonymous
        FROM scores GROUP BY series_id,game_key,side
      )
      SELECT series_id,game_key,slot,scoreboard,movement,context,NULL::text AS side,NULL::jsonb AS team
      FROM (SELECT * FROM scores WHERE slot<16) s FULL JOIN movement USING(series_id,game_key,slot)
      LEFT JOIN positioning USING(series_id,game_key,slot)
      UNION ALL
      SELECT series_id,game_key,NULL,NULL,NULL,NULL,side,jsonb_build_object('anonymousPlayers',anonymous,
        'totals',coalesce(totals,'{}'),'reported',coalesce(reported,'{}'))
      FROM team_counts LEFT JOIN team_totals USING(series_id,game_key,side) ORDER BY series_id,game_key,slot`,
    [guild, selectedGames.map(g => g.series_id), generatedAt, selectedGames.map(g => g.game_key),
      selectedGames.map(g => series.get(g.series_id)!.teamSize)]);
    for (const p of players.rows) {
      const game = series.get(p.series_id)?.games.find(g => g.key === p.game_key);
      if (!game) continue;
      if (p.team && p.side) game.teams[p.side] = p.team;
      else if (p.slot !== null) game.players.push({
        ...(p.context ? { context: p.context } : {}),
        movement: p.movement ?? undefined, scoreboard: p.scoreboard ?? {}, slot: p.slot,
      });
    }
  }
  return [...series.values()];
}
