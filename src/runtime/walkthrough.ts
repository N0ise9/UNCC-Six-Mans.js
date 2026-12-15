import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool } from "pg";
import type { PlayerContext } from "../services/companionProtocol";
import type { CoachEvent, CoachFrame } from "./analyticsCoachIndex";
import { WalkthroughTimeline } from "./walkthroughTimeline";
import { liveClockOffset, matchPhases } from "./walkthroughLiveClock";
import { replayPositionOffset } from "./walkthroughReplayClock";

type Database = Pick<Pool, "query">;
const unzip = promisify(gunzip);
const pageSize = 40;
const gameId = /^[0-9a-f]{32}$/;

// Guild and active membership are enforced before resolving recording identities. Only an explicit
// shared replay fingerprint joins different recorders. Member-local keys join their own sources.
const catalog = `WITH members AS MATERIALIZED (
  SELECT id,discord_username FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL
), capture_sources AS (
  SELECT r.member_id,r.capture,r.game_key,r.context->>'sharedGame' AS shared,r.started_at AS first_at,
    r.started_at+coalesce((r.context->>'durationMs')::int,0)*interval '1 millisecond' AS last_at,
    true AS replay,false AS live,r.started_at AS replay_start,
    CASE WHEN r.context->>'exactStart'='true' AND (r.context->>'durationMs')::int>0
      THEN (r.context->>'durationMs')::int END AS exact_duration,NULL::timestamptz AS finished_at,
    CASE WHEN r.context->>'blue'=r.context->>'orange' THEN (r.context->>'blue')::int END AS declared,
    CASE WHEN r.context->>'blue'=r.context->>'orange' THEN (r.context->>'blue')::int END AS balanced,
    greatest((r.context->>'blue')::int,(r.context->>'orange')::int) AS largest,NULL::int AS active_size
  FROM norm_stats.replay_summaries r JOIN members m ON m.id=r.member_id
  UNION ALL
  SELECT c.member_id,c.capture,NULL,NULL,c.first_at,c.last_at,
    c.report->>'source'='replay',c.report->>'source'='live',NULL,NULL,NULL,
    CASE WHEN c.report->>'source'='live' THEN (c.report->>'format')::int END,
    (c.report->>'format')::int,(c.report->>'format')::int,NULL
  FROM norm_stats.analytics_coach_captures c JOIN members m ON m.id=c.member_id
  UNION ALL
  SELECT l.member_id,l.capture,l.game_key,NULL,least(l.sample_at,l.finished_at),greatest(l.sample_at,l.finished_at),
    false,true,NULL,NULL,CASE WHEN l.finished THEN l.finished_at END,NULL,NULL,NULL,NULL
  FROM norm_stats.capture_summaries l JOIN members m ON m.id=l.member_id
  UNION ALL
  SELECT e.member_id,e.capture,nullif(e.game_key,e.capture),NULL,min(e.recorded_start),max(e.recorded_end),
    bool_or(e.source='replay'),bool_or(e.source='live'),NULL,NULL,NULL,NULL,
    max((e.teammate_review->>'balanced')::int),max((e.teammate_review->>'largest')::int),
    max((e.teammate_review->>'active')::int)
  FROM norm_stats.player_context_evidence e JOIN members m ON m.id=e.member_id
  WHERE e.recorded_start IS NOT NULL GROUP BY e.member_id,e.capture,e.game_key
  UNION ALL
  SELECT a.member_id,a.capture,NULL,NULL,coalesce(min(a.first_at),min(a.minute)),coalesce(max(a.last_at),max(a.minute)),
    false,true,NULL,NULL,NULL,NULL,NULL,NULL,NULL FROM norm_stats.analytics_minutes a JOIN members m ON m.id=a.member_id
  WHERE NOT EXISTS(SELECT FROM norm_stats.analytics_coach_captures c
    WHERE c.member_id=a.member_id AND c.capture=a.capture)
    AND NOT EXISTS(SELECT FROM norm_stats.replay_summaries r WHERE r.member_id=a.member_id AND r.capture=a.capture)
  GROUP BY a.member_id,a.capture
), captures AS (
  SELECT member_id,capture,coalesce(max(game_key::text),capture::text) AS personal,max(shared) AS shared,
    min(first_at) AS first_at,max(last_at) AS last_at,bool_or(replay) AS replay,bool_or(live) AS live,
    min(replay_start) AS replay_start,max(last_at) FILTER (WHERE replay_start IS NOT NULL) AS replay_end,
    max(exact_duration) AS exact_duration,max(finished_at) AS finished_at,
    min(declared) AS declared,max(balanced) AS balanced,max(largest) AS largest,max(active_size) AS active_size
  FROM capture_sources GROUP BY member_id,capture
), local_games AS (
  SELECT *,min(replay_start) FILTER (WHERE exact_duration IS NOT NULL) OVER local_game AS exact_start,
    max(replay_start+exact_duration*interval '1 millisecond') OVER local_game AS exact_end,
    max(finished_at) OVER local_game AS game_end,
    md5($1||'/recording/'||coalesce(max(shared) OVER local_game,
    member_id::text||'/'||personal)) AS id FROM captures
    WINDOW local_game AS (PARTITION BY member_id,personal)
), game_captures AS (
  -- The feed can reuse the original game ID when the player watches or seeks a saved replay.
  -- Keep live sessions that intersect the match, including reconnects and genuine overtime.
  SELECT * FROM local_games WHERE replay OR (
    (game_end IS NULL OR first_at<=game_end) AND
    (exact_start IS NULL OR (first_at<=exact_end AND last_at>=exact_start)))
), kickoffs AS (
  SELECT *,coalesce(exact_start,min(replay_start) OVER local_game,min(first_at) OVER local_game) AS kickoff,
    min(first_at) FILTER (WHERE live AND NOT replay) OVER local_game AS live_start,
    max(replay_end) OVER local_game AS file_end
  FROM game_captures WINDOW local_game AS (PARTITION BY member_id,personal)
), recording_clocks AS (
  -- Without a kickoff timestamp, a file saved from Match History can be dated hours later.
  -- A completed live session with the same game key independently dates the actual game.
  SELECT *,CASE WHEN exact_start IS NULL AND game_end IS NOT NULL
    AND (kickoff>game_end OR (file_end>kickoff AND file_end<live_start)) THEN live_start END AS dated_live_start
  FROM kickoffs
), personal AS (
  SELECT *,CASE WHEN dated_live_start IS NOT NULL AND NOT replay THEN dated_live_start
    WHEN bool_or(exact_start IS NOT NULL OR dated_live_start IS NOT NULL) OVER shared_game THEN kickoff
    ELSE kickoff-max(kickoff-first_at) OVER shared_game END AS origin
  FROM recording_clocks WINDOW shared_game AS (PARTITION BY id)
), recorded AS (
  SELECT p.id,date_trunc('milliseconds',coalesce(min(exact_start),min(dated_live_start),min(origin))) AS started_at,
    coalesce(max(exact_duration)::float8,
      greatest(0,extract(epoch FROM max(last_at-origin))*1000)::float8) AS duration_ms,
    CASE WHEN bool_or(replay) AND bool_or(live) THEN 'both' WHEN bool_or(live) THEN 'live' ELSE 'replay' END AS source,
    string_agg(DISTINCT coalesce(m.discord_username,'Linked player'),', '
      ORDER BY coalesce(m.discord_username,'Linked player')) AS recorder,
    -- Mirror WalkthroughFormat using compact indexes only. Older recordings
    -- without indexed counts can still resolve when their frames are opened.
    CASE WHEN coalesce(min(declared),max(balanced))=max(largest) THEN nullif(max(largest),0)
      WHEN max(active_size)>=max(balanced) AND (min(declared) IS NULL OR min(declared)=max(active_size))
      THEN max(active_size) END AS team_size
  FROM personal p JOIN members m ON m.id=p.member_id WHERE p.first_at IS NOT NULL GROUP BY p.id
), authorized_series AS (
  SELECT s.guild_id,s.series_id,g.game_key,g.started_at,g.last_at,s.team_size,
    md5($1||'/series/'||s.series_id||'/'||g.game_key) AS id
  FROM norm_stats.gameplay_series s JOIN norm_stats.gameplay_games g USING(guild_id,series_id)
  WHERE s.guild_id=$1 AND NOT s.withdrawn AND EXISTS (
    SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id AND m.link=r.link
    WHERE r.guild_id=s.guild_id AND r.series_id=s.series_id AND m.guild_id=s.guild_id)
), catalog AS (
  SELECT * FROM recorded UNION ALL
  SELECT id,date_trunc('milliseconds',started_at),greatest(0,extract(epoch FROM(last_at-started_at))*1000)::float8,
    'series','Series roster',team_size FROM authorized_series
)`;

type CatalogEntry = {
  id: string; started_at: Date; duration_ms: number; source: string; recorder: string; team_size: number | null;
};
const publicEntry = (r: CatalogEntry) => ({
  durationMs: Math.round(r.duration_ms),
  id: r.id,
  recorder: r.recorder,
  source: r.source,
  startedAt: r.started_at.toISOString(),
  teamSize: r.team_size,
});
export async function buildWalkthroughPage(pool: Database, guild: string, cursor: string | null = null) {
  let time: Date | null = null,
    id: string | null = null;
  if (cursor) {
    const m = /^(\d{1,13})\.([0-9a-f]{32})$/.exec(cursor);
    if (!m) return { matches: [], nextCursor: null };
    time = new Date(Number(m[1]));
    id = m[2];
  }
  const { rows } = await pool.query<CatalogEntry>(
    catalog +
      `
    SELECT * FROM catalog WHERE ($2::timestamptz IS NULL OR (started_at,id)<($2::timestamptz,$3::text))
    ORDER BY started_at DESC,id DESC LIMIT $4`,
    [guild, time, id, pageSize + 1]
  );
  const page = rows.slice(0, pageSize),
    last = page.at(-1);
  return {
    matches: page.map(publicEntry),
    nextCursor: rows.length > pageSize && last ? last.started_at.getTime() + "." + last.id : null,
  };
}

type Recording = {
  member_id: string;
  capture: string;
  personal: string;
  name: string;
  local_start: Date;
  replay: boolean;
  replay_start: Date | null;
  replay_duration_ms: number | null;
  blue: number | null;
  orange: number | null;
  arena: string | null;
  context: boolean;
};
type CoachMinute = { observations: { frames: Record<string, CoachFrame>; events: Record<string, CoachEvent> } };

async function* readContext(pool: Database, guild: string, r: Recording) {
  // A long match can contain hundreds of compressed minutes. Only keep one page in
  // memory at a time and release each decoded minute before reading the next one.
  type Evidence = { game_key: string; source: string; minute: number; gzip: Buffer };
  let after: Evidence | undefined;
  for (;;) {
    const { rows }: { rows: Evidence[] } = await pool.query<Evidence>(`SELECT e.game_key,e.source,e.minute,e.gzip
      FROM norm_stats.player_context_evidence e JOIN norm_stats.members m ON m.id=e.member_id AND m.link IS NOT NULL
      WHERE m.guild_id=$1 AND e.member_id=$2 AND e.capture=$3 AND e.game_key=ANY($4::uuid[])
        AND ($5::uuid IS NULL OR (e.game_key,e.source,e.minute)>($5::uuid,$6::text,$7::int))
      ORDER BY e.game_key,e.source,e.minute LIMIT 12`,
    [guild, r.member_id, r.capture, [r.personal, r.capture], after?.game_key, after?.source, after?.minute]);
    for (const row of rows) {
      const samples: Omit<PlayerContext, "gameKey" | "source">[] = JSON.parse(
        (await unzip(row.gzip, { maxOutputLength: 2097152 })).toString("utf8")
      );
      for (const sample of samples) yield sample;
    }
    if (rows.length < 12) return;
    after = rows.at(-1);
  }
}

async function personalTimeline(pool: Database, guild: string, id: string, entry: CatalogEntry) {
  const { rows: recordings } = await pool.query<Recording>(
    catalog +
      `
    SELECT p.member_id,p.capture,p.personal,p.origin AS local_start,p.replay,
      r.started_at AS replay_start,(r.context->>'durationMs')::int AS replay_duration_ms,
      (r.context->>'blue')::int AS blue,(r.context->>'orange')::int AS orange,
      r.context->>'arena' AS arena,coalesce(m.discord_username,'Linked player') AS name,
      EXISTS(SELECT FROM norm_stats.player_context_evidence e WHERE e.member_id=p.member_id AND e.capture=p.capture
        AND e.game_key IN(p.personal::uuid,p.capture))
        AS context
    FROM personal p JOIN members m ON m.id=p.member_id LEFT JOIN norm_stats.replay_summaries r USING(member_id,capture)
    WHERE p.id=$2 ORDER BY p.replay DESC NULLS LAST, p.member_id,p.first_at,p.capture`,
    [guild, id]
  );
  if (!recordings.length) return null;
  const duration = Math.round(entry.duration_ms);
  const hasContext = recordings.some((r) => r.context);
  const interval = Math.max(hasContext || entry.source === "live" ? 1000 : 250, Math.ceil(duration / 4800 / 250) * 250);
  const timeline = new WalkthroughTimeline(duration, interval);
  for (const r of recordings) timeline.format.observe(r.blue, r.orange, true);
  const members = [...new Set(recordings.map((r) => r.member_id))];
  const named = await pool.query<{ id: string; subject: string; name: string }>(`
    SELECT p.id,p.subject,coalesce(m.discord_username,'Linked player') AS name
    FROM unnest($2::uuid[],$3::uuid[]) AS capture(recorder,id)
    JOIN norm_stats.walkthrough_players p ON p.capture=capture.id AND p.recorder=capture.recorder
    JOIN norm_stats.members r ON r.id=p.recorder AND r.guild_id=$1 AND r.link IS NOT NULL
    JOIN norm_stats.members m ON m.id=p.subject AND m.guild_id=r.guild_id AND m.link=p.grant_link`,
  [guild, recordings.map(r => r.member_id), recordings.map(r => r.capture)]);
  // Public player handles exist only within this walkthrough. A guest and a recorder
  // with the same verified membership share one handle across all perspectives.
  const handles = new Map(members.map((member, i) => [member, "p" + i]));
  const guests = new Map<string, { id: string; name: string }>();
  for (const row of named.rows) {
    if (!handles.has(row.subject)) handles.set(row.subject, "p" + handles.size);
    guests.set(row.id, { id: handles.get(row.subject)!, name: row.name });
  }
  let replayPhases: ReturnType<typeof matchPhases> = [];
  let sawReplay = false;
  for (const [index, r] of recordings.entries()) {
    const player = handles.get(r.member_id)!,
      scope = "c" + index;
    let anchor = +r.local_start;
    timeline.player(player, r.name, null, true);
    if (r.arena && (!timeline.arena || timeline.arena === "Unknown")) timeline.arena = r.arena;
    const args = [guild, r.member_id, r.capture];
    const minutes = await pool.query<CoachMinute>(
      `SELECT a.observations FROM norm_stats.analytics_coach_minutes a
      JOIN norm_stats.members m ON m.id=a.member_id AND m.link IS NOT NULL
      WHERE m.guild_id=$1 AND a.member_id=$2 AND a.capture=$3 ORDER BY minute`,
      args
    );
    const events = minutes.rows.flatMap(row => Object.values(row.observations.events));
    const secondary = !r.replay && sawReplay;
    if (r.replay) {
      sawReplay = true;
      const phases = matchPhases(events, anchor, true);
      if (phases.length > replayPhases.length) replayPhases = phases;
    } else if (replayPhases.length) {
      const offset = liveClockOffset(replayPhases, matchPhases(events, anchor, false));
      if (offset === null) continue;
      anchor += offset;
    }
    const positionOffset = r.replay_start && r.replay_duration_ms
      ? replayPositionOffset(minutes.rows, +r.replay_start, r.replay_duration_ms) : 0;
    for (const row of minutes.rows) {
      for (const f of Object.values(row.observations.frames).sort((a, b) => a.at - b.at)) {
        const t = f.at - anchor - (f.source === "replay" ? positionOffset : 0);
        timeline.personal(t, f, player, r.name, scope, secondary);
      }
      for (const e of Object.values(row.observations.events)) {
        // Decoded phase markers already give the whistle and scoring side. Keep
        // the live packet in its touch ledger without publishing another marker.
        const phase = e.kind === "RoundStarted" ? "kickoff" : e.kind === "GoalScored" ? "goal" : null;
        const hideMarker = secondary && phase !== null && replayPhases.some(p => p.kind === phase);
        timeline.coachEvent(e.at - anchor, e, player, scope, hideMarker, secondary);
      }
    }
    if (!r.context) continue;
    for await (const s of readContext(pool, guild, r)) {
      timeline.context(Date.parse(s.utc) - anchor, s, player, r.name, scope, guests, secondary);
    }
  }
  return { ...publicEntry(entry), durationMs: duration, ...timeline.finish() };
}

async function seriesTimeline(pool: Database, guild: string, id: string, entry: CatalogEntry) {
  const selected = await pool.query<{ series_id: string; game_key: string; team_size: number }>(
    catalog +
      `
    SELECT series_id,game_key,team_size FROM authorized_series WHERE id=$2`,
    [guild, id]
  );
  if (!selected.rowCount) return null;
  const { series_id, game_key } = selected.rows[0];
  const interval = Math.max(1000, Math.ceil(entry.duration_ms / 4800 / 1000) * 1000);
  const timeline = new WalkthroughTimeline(Math.round(entry.duration_ms), interval, selected.rows[0].team_size);
  type Sample = {
    reporter: string;
    source: string;
    slot: number;
    at: Date;
    name: string | null;
    linked: boolean;
    data: Record<string, unknown>;
    game: Record<string, unknown>;
  };
  // Select a single reporter for the whole team observation at each tick. Combining each
  // reporter's "best" per-car sample would create a formation that nobody observed.
  const { rows } = await pool.query<Sample>(
    `WITH named AS (
    SELECT f.slot,f.at,f.recorded_at,f.reporter,f.source,f.data,f.game,
      coalesce(m.discord_username,'Linked player') AS name,true AS linked
    FROM norm_stats.gameplay_player_frames f JOIN norm_stats.gameplay_roster r USING(guild_id,series_id,slot)
    JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link=r.link
    WHERE f.guild_id=$1 AND f.series_id=$2 AND f.game_key=$3
  ), samples AS (
    SELECT * FROM named UNION ALL SELECT slot,at,recorded_at,reporter,source,data,game,NULL,false
    FROM norm_stats.gameplay_anonymous_frames WHERE guild_id=$1 AND series_id=$2 AND game_key=$3
  ), tracks AS (
    SELECT at,reporter,source,count(*) FILTER(WHERE data ? 'Location' OR data ? 'Position') AS n
    FROM samples s WHERE EXISTS (
      SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id AND m.link=r.link
      WHERE r.guild_id=$1 AND r.series_id=$2 AND r.member_id=s.reporter AND m.guild_id=$1)
    GROUP BY at,reporter,source
  ), selected AS (
    SELECT DISTINCT ON (at) at,reporter,source FROM tracks ORDER BY at,n DESC,source='replay' DESC,reporter
  ) SELECT s.slot,s.recorded_at AS at,s.name,s.linked,s.data,s.game,s.reporter,s.source FROM samples s
    JOIN selected USING(at,reporter,source)
    WHERE EXISTS(SELECT FROM norm_stats.gameplay_series WHERE guild_id=$1 AND series_id=$2 AND NOT withdrawn)
    ORDER BY s.recorded_at,s.slot`,
    [guild, series_id, game_key]
  );
  for (const r of rows) {
    const team = r.data.TeamNum === 1 ? "Orange car " : r.data.TeamNum === 0 ? "Blue car " : "Car ";
    timeline.series(
      +r.at - +entry.started_at,
      "s" + r.slot,
      r.name ?? team + ((r.slot % 8) + 1),
      r.linked,
      r.data,
      r.game,
      r.reporter + "/" + r.source
    );
  }
  return { ...publicEntry(entry), ...timeline.finish() };
}

export async function buildWalkthroughMatch(pool: Database, guild: string, id: string) {
  if (!gameId.test(id)) return null;
  const { rows } = await pool.query<CatalogEntry>(catalog + " SELECT * FROM catalog WHERE id=$2", [guild, id]);
  if (rows.length !== 1) return null;
  return rows[0].source === "series"
    ? seriesTimeline(pool, guild, id, rows[0])
    : personalTimeline(pool, guild, id, rows[0]);
}
