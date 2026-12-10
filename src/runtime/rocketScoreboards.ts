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

// The caller scopes members and the timestamp of its snapshot. Apply the cutoff before
// selecting each source's latest sample or pooling duplicate replay scoreboards.
export function scoreboardCtes(cutoff: "$2::timestamptz" | "now()") {
  return `
segments AS (
  SELECT a.member_id,a.capture,lower(opening.payload->>'gameKey') AS game_key,
    latest.sample_at,latest.seq,latest.scoreboard,
    (SELECT min((r.payload->>'utc')::timestamptz) FROM norm_stats.records r
      WHERE r.member_id=a.member_id AND r.capture=a.capture
      AND r.payload->>'kind'='end' AND r.payload->>'partial'='false'
      AND (r.payload->>'utc')::timestamptz<=${cutoff}) AS finished_at,0 AS source
  FROM norm_stats.analytics_legacy a JOIN members m ON a.member_id=m.id
  LEFT JOIN norm_stats.records opening ON opening.member_id=a.member_id AND opening.capture=a.capture
    AND opening.seq=0 AND opening.payload->>'kind'='start'
  LEFT JOIN LATERAL (
    SELECT (r.payload->>'utc')::timestamptz AS sample_at,r.seq,r.payload->'self' AS scoreboard
    FROM norm_stats.records r WHERE r.member_id=a.member_id AND r.capture=a.capture AND r.payload->>'kind'='sample'
      AND (r.payload->>'utc')::timestamptz<=${cutoff}
    ORDER BY r.seq DESC LIMIT 1
  ) latest ON true
  UNION ALL
  SELECT member_id,capture,game_key::text,
    CASE WHEN sample_at<=${cutoff} THEN sample_at END,seq,
    CASE WHEN sample_at<=${cutoff} THEN scoreboard END,
    CASE WHEN s.finished THEN coalesce(s.finished_at,(
      -- An older host can still commit a batch between the database upgrade and host restart.
      -- Its coaching index retains the terminal time, including for an end-only upload.
      SELECT to_timestamp(max((e.value->>'at')::double precision)/1000) + interval '1 millisecond'
      FROM norm_stats.analytics_coach_minutes a CROSS JOIN LATERAL jsonb_each(a.observations->'events') e
      WHERE a.member_id=s.member_id AND a.capture=s.capture AND e.value->>'kind'='end'
        AND NOT EXISTS (SELECT 1 FROM norm_stats.analytics_archives q
          WHERE q.member_id=s.member_id AND NOT q.coach_indexed)
    )) END,1 AS source
  FROM norm_stats.capture_summaries s JOIN members ON member_id=members.id
), keyed AS (
  SELECT *,coalesce(max(game_key) OVER (PARTITION BY member_id,capture),capture::text) AS game
  FROM segments
), game_ends AS (
  SELECT *,max(finished_at) FILTER (WHERE finished_at<=${cutoff}) OVER (PARTITION BY member_id,game) AS game_end
  FROM keyed
), live AS (
  SELECT DISTINCT ON (member_id,game) member_id,game,sample_at,scoreboard,
    game_end IS NOT NULL AS finished
  FROM game_ends
  -- A partial capture made while watching a finished replay can report an earlier in-game score.
  WHERE game_end IS NULL OR sample_at IS NULL OR sample_at<=game_end OR finished_at<=${cutoff}
  ORDER BY member_id,game,sample_at DESC NULLS LAST,seq DESC NULLS LAST,source DESC,capture
), replays AS (
  SELECT r.member_id,coalesce(r.game_key,r.capture)::text AS game,min(r.started_at) AS started_at,
    (array_agg(jsonb_strip_nulls(jsonb_build_object('arena',r.context->'arena','blue',r.context->'blue',
      'orange',r.context->'orange','durationMs',r.context->'durationMs'))
      ORDER BY r.started_at DESC,r.capture))[1] AS context,
    jsonb_object_agg(counter.key,counter.value ORDER BY r.started_at,r.capture) AS scoreboard
  FROM norm_stats.replay_summaries r JOIN members ON members.id=r.member_id
  CROSS JOIN LATERAL jsonb_each(r.scoreboard) counter
  WHERE r.started_at<=${cutoff} AND counter.key IN ('Score','Goals','Shots','Assists','Saves')
  GROUP BY r.member_id,coalesce(r.game_key,r.capture)
), game_scores AS (
  SELECT member_id,game,coalesce(live.sample_at,replays.started_at) AS sample_at,
    coalesce(live.finished,false) AS finished,replays.context,
    CASE WHEN replays.game IS NULL THEN 'live' WHEN live.scoreboard IS NULL THEN 'replay' ELSE 'both' END AS source,
    ${scoreboardCounters.map(measuredCounter).join(", ")}
  FROM live FULL JOIN replays USING(member_id,game)
  WHERE live.scoreboard IS NOT NULL OR replays.game IS NOT NULL
)`;
}
