import { setImmediate as yieldToBot } from "node:timers/promises";
import type { Pool } from "pg";
import { analyzeCoachCapture, type CoachGame } from "./analyticsCoachGame";
import type { CoachEvent, CoachFrame } from "./analyticsCoachIndex";

type Capture = {
  member_id: string;
  capture: string;
  started_at: Date | null;
  blue: number | null;
  orange: number | null;
};
type IndexedCapture = Capture & { discord_id: string; game: string; report: CoachGame | null };
type Minute = {
  member_id: string;
  capture: string;
  observations: { frames: Record<string, CoachFrame>; events: Record<string, CoachEvent> };
};
export type CoachReport = { version: 1; games: CoachGame[] };
const historyLimit = 12,
  minuteLimit = 45;

async function readCapture(client: Pick<Pool, "query">, row: Capture, cutoff: Date) {
  const minutes = await client.query<Minute>(
    `SELECT observations FROM norm_stats.analytics_coach_minutes
    WHERE member_id=$1 AND capture=$2 AND minute<=$3 ORDER BY minute LIMIT $4`,
    [row.member_id, row.capture, cutoff, minuteLimit + 1]
  );
  const frames: CoachFrame[] = [],
    events: CoachEvent[] = [];
  for (const m of minutes.rows.slice(0, minuteLimit)) {
    frames.push(...Object.values(m.observations.frames).filter((v) => v.at <= cutoff.getTime()));
    for (const e of Object.values(m.observations.events)) if (e.at <= cutoff.getTime()) events.push(e);
  }
  if (!frames.length && !events.length) return null;
  const game = analyzeCoachCapture(frames, events, row.started_at?.getTime() ?? null);
  if (game.format === null && row.blue && row.blue === row.orange) game.format = row.blue;
  game.truncated = minutes.rows.length > minuteLimit;
  return game;
}

// Run in the indexer's transaction. A late/overlapping upload dirties the capture and rebuilds
// it from the deduplicated observations. A dashboard request only reads the compact result.
export async function projectCoachCapture(client: Pick<Pool, "query">) {
  const dirty = await client.query<Capture & { last_at: Date }>(`
    SELECT c.member_id,c.capture,c.last_at,r.started_at,(r.context->>'blue')::int AS blue,
      (r.context->>'orange')::int AS orange
    FROM norm_stats.analytics_coach_captures c JOIN norm_stats.members m ON c.member_id=m.id
    LEFT JOIN norm_stats.replay_summaries r USING(member_id,capture)
    WHERE c.dirty AND m.link IS NOT NULL ORDER BY c.member_id,c.capture LIMIT 1 FOR UPDATE OF c SKIP LOCKED`);
  for (const row of dirty.rows) {
    const game = await readCapture(client, row, row.last_at);
    await client.query(
      `UPDATE norm_stats.analytics_coach_captures SET dirty=false,report=$3
      WHERE member_id=$1 AND capture=$2`,
      [row.member_id, row.capture, game ? JSON.stringify(game) : null]
    );
  }
  return dirty.rows.length > 0;
}

// Each category uses one recording of a game. The live feed and its saved replay can both
// describe the same touch or transition with different timestamps and different coverage.
function combineGame(captures: CoachGame[]) {
  function best(measure: (v: CoachGame) => number) {
    return captures.reduce((a, b) => (measure(b) > measure(a) ? b : a));
  }
  const recovery = best((v) => v.recovery.opportunities),
    boost = best((v) => v.boostRoutes.reduce((n, r) => n + r.count, 0));
  const clear = best((v) => v.clearances.reduce((n, r) => n + r.count + r.tracked + r.retained + r.opponent, 0));
  const kickoff = best((v) => v.kickoffs.reduce((n, r) => n + r.count + r.ourNext + r.theirNext, 0));
  const shots = best((v) => v.shots.reduce((n, s) => n + (s.goal === null ? 1 : 2), 0));
  const review = [
    ...recovery.review.filter((r) => r.kind === "recovery"),
    ...boost.review.filter((r) => r.kind === "boost"),
    ...clear.review.filter((r) => r.kind === "clearance"),
    ...kickoff.review.filter((r) => r.kind === "kickoff"),
    ...shots.review.filter((r) => r.kind === "shot"),
  ];
  const source: CoachGame["source"] = captures.some((v) => v.source !== captures[0].source)
    ? "both"
    : captures[0].source;
  return {
    ...captures[0],
    boostRoutes: boost.boostRoutes,
    clearances: clear.clearances,
    kickoffs: kickoff.kickoffs,
    recovery: recovery.recovery,
    review,
    shots: shots.shots,
    shotsOmitted: shots.shotsOmitted,
    source,
    truncated: captures.some((v) => v.truncated),
    unlocatedShots: shots.unlocatedShots,
  };
}

export async function readAnalyticsCoaching(client: Pick<Pool, "query">, guild: string, generatedAt: string) {
  const captures = await client.query<IndexedCapture>(
    `
    WITH recent AS (
      SELECT c.member_id,m.discord_id,c.capture,c.first_at,c.last_at
      FROM norm_stats.members m JOIN norm_stats.analytics_coach_captures c ON c.member_id=m.id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL AND c.first_at<=$2::timestamptz AND c.report IS NOT NULL
    ), keyed AS (
      SELECT a.*,coalesce(r.game_key::text,l.game_key::text,lower(opening.payload->>'gameKey'),a.capture::text) AS game,
        r.started_at,(r.context->>'blue')::int AS blue,(r.context->>'orange')::int AS orange,
        (r.member_id IS NOT NULL) AS replay
      FROM recent a LEFT JOIN norm_stats.replay_summaries r USING(member_id,capture)
      LEFT JOIN norm_stats.capture_summaries l USING(member_id,capture)
      LEFT JOIN norm_stats.records opening ON opening.member_id=a.member_id AND opening.capture=a.capture
        AND opening.seq=0 AND opening.payload->>'kind'='start'
    ), choices AS (
      SELECT *,min(coalesce(started_at,first_at)) OVER (PARTITION BY member_id,game) AS game_at,
        row_number() OVER (PARTITION BY member_id,game,replay ORDER BY (last_at-first_at) DESC,capture) AS candidate
      FROM keyed
    ), ranking AS (
      SELECT *,dense_rank() OVER (PARTITION BY member_id ORDER BY game_at DESC,game) AS rank
      FROM choices WHERE candidate=1
    )
    SELECT discord_id,member_id,capture,game,started_at,blue,orange,
      CASE WHEN c.last_at<=$2::timestamptz THEN c.report END AS report
    FROM ranking JOIN norm_stats.analytics_coach_captures c USING(member_id,capture)
    WHERE rank<=$3 ORDER BY member_id,rank,replay DESC`,
    [guild, generatedAt, historyLimit]
  );
  const result = new Map<string, CoachReport>(),
    byGame = new Map<string, CoachGame[]>();
  const cutoff = new Date(generatedAt);
  for (const row of captures.rows) {
    const game = row.report ?? (await readCapture(client, row, cutoff));
    if (!game) continue;
    // A scoreboard can arrive after all of this replay's spatial samples were indexed.
    if (game.format === null && row.blue && row.blue === row.orange) game.format = row.blue;
    if (game.source === "replay" && row.started_at && row.started_at <= cutoff) {
      game.at = row.started_at.toISOString();
      for (const play of game.review) {
        const offset = Date.parse(play.at) - row.started_at.getTime();
        if (play.elapsedMs === null && offset >= 0) play.elapsedMs = offset;
      }
    }
    const key = row.discord_id + " " + row.game;
    const sameGame = byGame.get(key) ?? [];
    sameGame.push(game);
    byGame.set(key, sameGame);
    if (!result.has(row.discord_id)) result.set(row.discord_id, { games: [], version: 1 });
    await yieldToBot();
  }
  for (const [key, values] of byGame) result.get(key.split(" ")[0])!.games.push(combineGame(values));
  return result;
}
