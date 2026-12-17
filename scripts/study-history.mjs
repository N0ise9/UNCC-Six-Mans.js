import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import path from "node:path";
import { Client } from "pg";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { playerStatsDatabase } = require("../src/runtime/playerStatsDatabase.ts");
const { matchPhases } = require("../src/runtime/walkthroughLiveClock.ts");
const { normalizeEpicPlayerId, playerId } = require("../src/services/companionProtocol.ts");

// Live starts use gameKey when available and otherwise session (= capture).
// Never join two games by date, score, or the player's identity alone.
export function historyId(gameKey, session) {
  const key = String(gameKey || session || "")
    .trim()
    .toLowerCase();
  if (!key) throw Error("Missing recording key.");
  return createHash("sha256")
    .update("norm-study-v1\n" + key)
    .digest("hex");
}

// Use the live index only. A synced replay can describe the very same game.
// measured[] is the fixed 1-based PostgreSQL layout in analyticsTelemetry.
const history = `
  SELECT s.capture, s.game_key, c.first_at, coalesce(s.finished_at,c.last_at) AS ended, s.finished,
    s.scoreboard, (c.report->>'format')::int AS declared, sizes.*, totals.*, events.marks,
    (SELECT (f.value->>'clock')::int FROM norm_stats.analytics_coach_minutes a
      CROSS JOIN LATERAL jsonb_each(a.observations->'frames') f
      WHERE a.member_id=s.member_id AND a.capture=s.capture
      ORDER BY a.minute,(f.value->>'seq')::int LIMIT 1) AS clock
  FROM norm_stats.members m JOIN norm_stats.capture_summaries s ON s.member_id=m.id
  JOIN norm_stats.analytics_coach_captures c USING(member_id,capture)
  CROSS JOIN LATERAL (
    SELECT max((teammate_review->>'balanced')::int) AS balanced,
      max((teammate_review->>'largest')::int) AS largest
    FROM norm_stats.player_context_evidence e
    WHERE e.member_id=s.member_id AND e.capture=s.capture AND e.source='live'
  ) sizes
  CROSS JOIN LATERAL (
    SELECT sum(measured[1]) AS seconds,sum(measured[2]) AS boost,sum(measured[3]) AS boosts,
      sum(measured[4]) AS low_boost,sum(measured[5]) AS speed,sum(measured[6]) AS speeds,
      sum(measured[9]) AS high_hits,sum(measured[10]) AS heights,sum(measured[21]) AS hits
    FROM norm_stats.analytics_minutes a WHERE a.member_id=s.member_id AND a.capture=s.capture
  ) totals
  CROSS JOIN LATERAL (
    SELECT jsonb_agg(e.value) AS marks FROM norm_stats.analytics_coach_minutes a
    CROSS JOIN LATERAL jsonb_each(a.observations->'events') e
    WHERE a.member_id=s.member_id AND a.capture=s.capture
      AND e.value->>'kind' IN ('start','end','RoundStarted','GoalScored')
  ) events
  WHERE m.link IS NOT NULL AND (m.player_id=$1 OR ($3 AND lower(m.player_id)=lower($1)))
    AND c.first_at >= $2::timestamptz AND s.sample_at IS NOT NULL AND (s.finished OR $4)
  ORDER BY s.finished, s.sample_at, s.seq`;

const count = (n) => (Number.isSafeInteger(n) && n >= 0 ? n : null);
const average = (sum, n) => (count(n) && Number.isFinite(sum) && sum >= 0 ? Math.round((sum / n) * 100) / 100 : null);

function summarize(row) {
  const marks = row.marks ?? [];
  if (!marks.some((e) => e.kind === "end")) return;
  const board = row.scoreboard ?? {};
  const team = [0, 1].includes(board.TeamNum) ? board.TeamNum : null;
  const goals = count(board.Goals);
  const size = row.declared ?? row.balanced;
  // Goal packets may repeat during cinematics. Only derive team totals for
  // complete captures with a visible opening clock and unambiguous scorers.
  const phases = matchPhases(marks, 0, false);
  const scores = [0, 0];
  for (const p of phases) if (p.kind === "goal") scores[p.team]++;
  const scored =
    row.finished &&
    row.clock === 300 &&
    phases[0]?.kind === "kickoff" &&
    marks.some((e) => e.kind === "start") &&
    marks.every((e) => e.kind !== "GoalScored" || [0, 1].includes(e.team)) &&
    (team == null || goals == null || goals <= scores[team]);
  return {
    id: historyId(row.game_key, row.capture),
    source: "history",
    finished: row.finished === true,
    partial: !row.finished,
    start: row.first_at.toISOString(),
    end: row.ended.toISOString(),
    size: count(size) && size <= 8 && size >= (row.largest ?? 0) ? size : null,
    team,
    goals,
    assists: count(board.Assists),
    shots: count(board.Shots),
    saves: count(board.Saves),
    touches: count(board.Touches),
    score: count(board.Score),
    blueScore: scored ? scores[0] : null,
    orangeScore: scored ? scores[1] : null,
    scoreSource: scored ? "goal-events" : null,
    seconds: count(row.seconds),
    meanBoost: average(row.boost, row.boosts),
    boostSamples: count(row.boosts),
    meanSpeed: average(row.speed, row.speeds),
    speedSamples: count(row.speeds),
    lowBoostPct: row.low_boost == null ? null : average(row.low_boost * 100, row.boosts),
    ballHits: count(row.hits),
    ballHitHeights: count(row.heights),
    highBallHits: count(row.heights) ? count(row.high_hits) : null,
  };
}

// A one-time read for a selected local player. No tracks, input flags or
// forecast trials are available from these reduced observations.
export async function loadHistory({ since, player, env = process.env, includePartial = false }, Database = Client) {
  const id = typeof player === "string" ? player.trim() : "";
  const epic = normalizeEpicPlayerId(id);
  if (!playerId(epic ?? id)) throw Error("Invalid Companion player selection.");
  if (
    typeof since !== "string" ||
    !/^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$/.test(since) ||
    !Number.isFinite(Date.parse(since))
  )
    throw Error("Choose an ISO start time with a time zone.");
  let client;
  try {
    const ca = env.NORM_STATS_CA_FILE?.trim();
    const config = playerStatsDatabase(env.NORM_STATS_DATABASE_URL, ca && path.resolve(env.NORM_HOME || ".", ca));
    client = new Database({
      connectionString: config.url.href,
      ...(config.tls ? { ssl: { ca: config.tls.ca, rejectUnauthorized: true } } : {}),
      connectionTimeoutMillis: 4000,
      statement_timeout: 12000,
      options: "-c default_transaction_read_only=on",
    });
    await client.connect();
    await client.query("BEGIN READ ONLY");
    const { rows } = await client.query(history, [epic ?? id, new Date(since), !!epic, includePartial === true]);
    await client.query("ROLLBACK");
    // Reconnects and separate links can supply multiple copies of one
    // scoreboard. Keep the latest completed observation without summing it.
    const games = new Map();
    for (const row of rows) {
      const game = summarize(row);
      if (game) games.set(game.id, game);
    }
    return [...games.values()].sort((a, b) => a.start.localeCompare(b.start));
  } catch {
    throw Error("Could not read linked match history from NormPlayerStats.");
  } finally {
    await client?.end().catch(() => {});
  }
}
