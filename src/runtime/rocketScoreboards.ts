export const scoreboardCounters = ["goals", "shots", "assists", "saves", "touches", "demos", "score"] as const;
export type ScoreboardCounter = typeof scoreboardCounters[number];

function measuredCounter(key: ScoreboardCounter) {
  const field = key[0].toUpperCase() + key.slice(1);
  const value = `(live.scoreboard->>'${field}')::numeric`;
  // Only valid observed counts override a replay, including an explicit zero.
  return `coalesce(CASE WHEN jsonb_typeof(live.scoreboard->'${field}')='number' THEN
    CASE WHEN ${value} >= 0 AND trunc(${value})=${value} THEN ${value} END END,
    (replays.scoreboard->>'${field}')::numeric) AS ${key}`;
}

// The caller scopes members to a guild or player. Either source may arrive first.
export const scoreboardCtes = `
segments AS (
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
), live AS (
  SELECT DISTINCT ON (member_id,game) member_id,game,sample_at,scoreboard,
    coalesce(bool_or(finished) OVER (PARTITION BY member_id,game),false) AS finished
  FROM keyed
  ORDER BY member_id,game,sample_at DESC NULLS LAST,seq DESC NULLS LAST,source DESC,capture
), replays AS (
  SELECT r.member_id,coalesce(r.game_key,r.capture)::text AS game,min(r.started_at) AS started_at,
    (array_agg(jsonb_strip_nulls(jsonb_build_object('arena',r.context->'arena','blue',r.context->'blue',
      'orange',r.context->'orange','durationMs',r.context->'durationMs'))
      ORDER BY r.started_at DESC,r.capture))[1] AS context,
    jsonb_object_agg(counter.key,counter.value ORDER BY r.started_at,r.capture) AS scoreboard
  FROM norm_stats.replay_summaries r JOIN members ON members.id=r.member_id
  CROSS JOIN LATERAL jsonb_each(r.scoreboard) counter
  WHERE counter.key IN ('Score','Goals','Shots','Assists','Saves')
  GROUP BY r.member_id,coalesce(r.game_key,r.capture)
), game_scores AS (
  SELECT member_id,game,coalesce(live.sample_at,replays.started_at) AS sample_at,
    coalesce(live.finished,false) AS finished,replays.context,
    CASE WHEN replays.game IS NULL THEN 'live' WHEN live.scoreboard IS NULL THEN 'replay' ELSE 'both' END AS source,
    ${scoreboardCounters.map(measuredCounter).join(", ")}
  FROM live FULL JOIN replays USING(member_id,game)
  WHERE live.scoreboard IS NOT NULL OR replays.game IS NOT NULL
)`;
