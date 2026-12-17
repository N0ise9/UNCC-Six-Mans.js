import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool } from "pg";
import { parseWalkthroughCatalog, type PlayerContext } from "../services/companionProtocol";
import type { CoachEvent, CoachFrame } from "./analyticsCoachIndex";
import { WalkthroughTimeline } from "./walkthroughTimeline";
import { liveClockOffset, matchPhases } from "./walkthroughLiveClock";
import { replayPositionOffset } from "./walkthroughReplayClock";
import type { MatchSample } from "./walkthroughLearningSamples";
import { combineSamples, personalize, type LearnedGame } from "./walkthroughLearning";
import { reviewAlternatives } from "./walkthroughAlternatives";
import { readStudy } from "./walkthroughStudy";
import { coachDecisions, illustrateReview } from "./walkthroughDecisionCoach";
import { livePlayReads, type MotionPredictor } from "./walkthroughPlayForecast";
import { readProReference } from "./proReplayLibrary";
import { coachingDigest } from "./normCoachingDigest";
import type { WalkthroughCoachEvent, WalkthroughCoachFrame } from "./walkthroughCoaching";

type Database = Pick<Pool, "query">;
const unzip = promisify(gunzip);
const pageSize = 40;
const gameId = /^[0-9a-f]{32}$/;

// Guild and active membership are enforced before resolving recording identities. Only an explicit
// shared replay fingerprint joins different recorders. Member-local keys join their own sources.
const catalog = `WITH members AS MATERIALIZED (
  SELECT id,discord_id,discord_username,link FROM norm_stats.members WHERE guild_id=$1 AND link IS NOT NULL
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
export async function buildWalkthroughPage(pool: Database, guild: string, key: string | null = null) {
  const filter = parseWalkthroughCatalog(key ?? "");
  if (!filter) return { matches: [], nextCursor: null };
  const { time, id, day, player, size, offset } = filter;
  // Resolve each match before filtering. Different perspectives can cross
  // midnight, and selecting one member must not discard the other perspectives.
  // Joining the count to the page keeps totals correct even after a withdrawal
  // empties the last page between requests. No frames or replay blobs are read.
  const { rows } = await pool.query<CatalogEntry & { total: number }>(
    catalog + `,
    target AS (
      SELECT id,link FROM members WHERE discord_id=$7
    ), matches AS MATERIALIZED (
      SELECT * FROM catalog WHERE
        ($5::date IS NULL OR (started_at >= ($5::date::timestamp AT TIME ZONE 'America/New_York')
          AND started_at < (($5::date + 1)::timestamp AT TIME ZONE 'America/New_York')))
        AND ($6::int IS NULL OR team_size=$6)
        AND ($7::text IS NULL OR id IN (
          SELECT p.id FROM personal p JOIN target m ON m.id=p.member_id
          UNION ALL
          SELECT p.id FROM personal p JOIN norm_stats.walkthrough_players w
            ON w.recorder=p.member_id AND w.capture=p.capture
          JOIN target m ON m.id=w.subject AND m.link=w.grant_link
          UNION ALL
          SELECT a.id FROM authorized_series a JOIN norm_stats.gameplay_roster r USING(guild_id,series_id)
          JOIN target m ON m.id=r.member_id AND m.link=r.link
        ))
    ), page AS (
      SELECT * FROM matches WHERE ($2::timestamptz IS NULL OR (started_at,id)<($2::timestamptz,$3::text))
      ORDER BY started_at DESC,id DESC LIMIT $4 OFFSET $8
    )
    SELECT page.*,counts.total FROM (SELECT count(*)::int AS total FROM matches) counts
    LEFT JOIN page ON true ORDER BY page.started_at DESC,page.id DESC`,
    [guild, time, id, pageSize + 1, day, size, player, offset]
  );
  const page = rows[0]?.id ? rows.slice(0, pageSize) : [],
    last = page.at(-1);
  return {
    matches: page.map(publicEntry),
    nextCursor: rows.length > pageSize && last ? last.started_at.getTime() + "." + last.id : null,
    total: rows[0]?.total ?? 0,
  };
}

type Recording = {
  member_id: string;
  capture: string;
  personal: string;
  name: string;
  local_start: Date;
  first_at: Date;
  last_at: Date;
  replay: boolean;
  replay_start: Date | null;
  replay_duration_ms: number | null;
  blue: number | null;
  orange: number | null;
  arena: string | null;
  context: boolean;
};
type CoachMinute = { observations: { frames: Record<string, CoachFrame>; events: Record<string, CoachEvent> } };

function resolveTimeline(timeline: WalkthroughTimeline, entry: CatalogEntry,
  identities: Map<string, string>, historyOnly: boolean) {
  let samples: MatchSample[] = [];
  let measured: WalkthroughCoachFrame[] = [];
  let evidence: WalkthroughCoachEvent[] = [];
  const report = { ...publicEntry(entry), ...timeline.finish(historyOnly, learned => {
    samples = learned.filter(s => identities.has(s.playerId));
  }, (frames, events) => { measured = frames; evidence = events; }) };
  const linked = new Map([...identities].filter(([id]) => report.players.some(p => p.id === id && p.linked)));
  return { evidence, identities: linked, measured, report, samples };
}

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

async function personalTimeline(pool: Database, guild: string, id: string, entry: CatalogEntry, historyOnly: boolean) {
  const { rows: recordings } = await pool.query<Recording>(
    catalog +
      `
    SELECT p.member_id,p.capture,p.personal,p.origin AS local_start,p.first_at,p.last_at,p.replay,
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
  const primary = new WalkthroughTimeline(duration, interval);
  // A delayed or incomplete replay must not discard a valid live observation.
  // Keep independent clocks for learning if the phase markers cannot be aligned.
  const separate = historyOnly && entry.source === "both" ? recordings.filter(r => !r.replay) : [];
  const liveStart = Math.min(...separate.map(r => +r.first_at));
  const liveDuration = Math.max(...separate.map(r => +r.last_at)) - liveStart;
  const live = separate.length ? new WalkthroughTimeline(liveDuration,
    Math.max(1000, Math.ceil(liveDuration / 4800000) * 1000)) : null;
  for (const r of recordings) primary.format.observe(r.blue, r.orange, true);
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
    const timeline = !r.replay && live ? live : primary;
    let anchor = timeline === live ? liveStart : +r.local_start;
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
    const secondary = !r.replay && sawReplay && timeline === primary;
    const phases = matchPhases(events, anchor, r.replay);
    const goals = new Set(phases.filter(p => p.kind === "goal").map(p => p.t + anchor));
    if (r.replay) {
      sawReplay = true;
      if (phases.length > replayPhases.length) replayPhases = phases;
    } else if (secondary && replayPhases.length) {
      const offset = liveClockOffset(replayPhases, phases);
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
        // The live feed can repeat GoalScored during the cinematic, even
        // with a different team. Use the same phase clock as alignment.
        const echo = !r.replay && phase === "goal" && e.team !== undefined && !goals.has(e.at);
        const hideMarker = echo || secondary && phase !== null && replayPhases.some(p => p.kind === phase);
        timeline.coachEvent(e.at - anchor, e, player, scope, hideMarker, secondary);
      }
    }
    if (!r.context) continue;
    for await (const s of readContext(pool, guild, r)) {
      timeline.context(Date.parse(s.utc) - anchor, s, player, r.name, scope, guests, secondary);
    }
  }
  const identities = new Map([...handles].map(([member, player]) => [player, member]));
  const result = resolveTimeline(primary, entry, identities, historyOnly);
  if (!live) return result;
  const backup = resolveTimeline(live, entry, identities, true);
  if (!result.samples.length) return backup;
  if (result.report.teamSize !== backup.report.teamSize) return result;
  // Never add two sets of decisions for one player in one game.
  const motion = result.samples.find(s => s.motion)?.motion ?? backup.samples.find(s => s.motion)?.motion;
  for (const sample of backup.samples) {
    const i = result.samples.findIndex(s => s.playerId === sample.playerId);
    if (i < 0) result.samples.push(sample);
    else result.samples[i] = combineSamples(result.samples[i], sample);
    result.identities.set(sample.playerId, identities.get(sample.playerId)!);
  }
  if (motion) {
    for (const sample of result.samples) delete sample.motion;
    result.samples[0].motion = motion;
  }
  return result;
}

async function seriesTimeline(pool: Database, guild: string, id: string, entry: CatalogEntry, historyOnly: boolean) {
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
    member: string | null;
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
      coalesce(m.discord_username,'Linked player') AS name,true AS linked,m.id AS member
    FROM norm_stats.gameplay_player_frames f JOIN norm_stats.gameplay_roster r USING(guild_id,series_id,slot)
    JOIN norm_stats.members m ON m.id=r.member_id AND m.guild_id=r.guild_id AND m.link=r.link
    WHERE f.guild_id=$1 AND f.series_id=$2 AND f.game_key=$3
  ), samples AS (
    SELECT * FROM named UNION ALL SELECT slot,at,recorded_at,reporter,source,data,game,NULL,false,NULL
    FROM norm_stats.gameplay_anonymous_frames WHERE guild_id=$1 AND series_id=$2 AND game_key=$3
  ), tracks AS (
    SELECT at,reporter,source,count(*) FILTER(WHERE data ? 'Location' OR data ? 'Position') AS n
    FROM samples s WHERE EXISTS (
      SELECT FROM norm_stats.gameplay_roster r JOIN norm_stats.members m ON m.id=r.member_id AND m.link=r.link
      WHERE r.guild_id=$1 AND r.series_id=$2 AND r.member_id=s.reporter AND m.guild_id=$1)
    GROUP BY at,reporter,source
  ), selected AS (
    SELECT DISTINCT ON (at) at,reporter,source FROM tracks ORDER BY at,n DESC,source='replay' DESC,reporter
  ) SELECT s.slot,s.recorded_at AS at,s.name,s.linked,s.data,s.game,s.reporter,s.source,s.member FROM samples s
    JOIN selected USING(at,reporter,source)
    WHERE EXISTS(SELECT FROM norm_stats.gameplay_series WHERE guild_id=$1 AND series_id=$2 AND NOT withdrawn)
    ORDER BY s.recorded_at,s.slot`,
    [guild, series_id, game_key]
  );
  const identities = new Map<string, string>();
  for (const r of rows) {
    if (r.member) identities.set("s" + r.slot, r.member);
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
  return resolveTimeline(timeline, entry, identities, historyOnly);
}

const load = (pool: Database, guild: string, entry: CatalogEntry, historyOnly: boolean) =>
  entry.source === "series" ? seriesTimeline(pool, guild, entry.id, entry, historyOnly)
    : personalTimeline(pool, guild, entry.id, entry, historyOnly);

// The source recordings remain authoritative. Validate stored observations
// against today's grants and recording revisions before every use.
type Versioned = CatalogEntry & { revision: string | null };
type Index = Map<string, { revision: string; game?: LearnedGame }>;
// Older installations can still serve walkthroughs during a rolling migration.
const legacy = new WeakMap<Database, Map<string, Index>>();
const migrated = new WeakSet<Database>();

async function hasLearningTable(pool: Database) {
  if (migrated.has(pool)) return true;
  const { rows } = await pool.query("SELECT to_regclass('norm_stats.walkthrough_learning') IS NOT NULL AS ready");
  if (rows[0]?.ready) migrated.add(pool);
  return migrated.has(pool);
}

async function historyInventory(pool: Database, guild: string, reviewId?: string) {
  // xmin and ctid are change tokens, never identities. A table rewrite may
  // cause a safe rebuild. Bump the model prefix when extraction rules change.
  // A late replay, corrected minute, replacement approval or guest withdrawal
  // invalidates the affected game instead of adding another training example.
  const { rows } = await pool.query<Versioned>(catalog + `,
    evidence AS (
      SELECT e.member_id,e.capture,string_agg(e.xmin::text||e.ctid::text,',' ORDER BY e.ctid) AS rev
      FROM norm_stats.player_context_evidence e JOIN members m ON m.id=e.member_id GROUP BY 1,2
    ), minutes AS (
      SELECT a.member_id,a.capture,string_agg(a.xmin::text||a.ctid::text,',' ORDER BY a.ctid) AS rev
      FROM norm_stats.analytics_coach_minutes a JOIN members m ON m.id=a.member_id GROUP BY 1,2
    ), guests AS (
      SELECT w.recorder,w.capture,string_agg(w.id::text,',' ORDER BY w.id) AS rev
      FROM norm_stats.walkthrough_players w JOIN members m ON m.id=w.subject AND m.link=w.grant_link GROUP BY 1,2
    ), versions AS (
      SELECT p.id,md5(string_agg(concat_ws('/',m.link,p.capture,p.origin,e.rev,w.rev,a.rev,
        r.xmin,r.ctid,c.xmin,c.ctid),',' ORDER BY p.member_id,p.capture)) AS rev
      FROM personal p JOIN members m ON m.id=p.member_id
      LEFT JOIN evidence e ON e.member_id=p.member_id AND e.capture=p.capture
      LEFT JOIN minutes a ON a.member_id=p.member_id AND a.capture=p.capture
      LEFT JOIN guests w ON w.recorder=p.member_id AND w.capture=p.capture
      LEFT JOIN norm_stats.replay_summaries r ON r.member_id=p.member_id AND r.capture=p.capture
      LEFT JOIN norm_stats.analytics_coach_captures c ON c.member_id=p.member_id AND c.capture=p.capture
      GROUP BY p.id HAVING bool_or(e.rev IS NOT NULL) OR count(DISTINCT p.member_id)>1
      UNION ALL
      SELECT a.id,md5(string_agg(concat_ws('/',r.slot,m.link,g.xmin,g.ctid),',' ORDER BY r.slot))
      FROM authorized_series a JOIN norm_stats.gameplay_games g USING(guild_id,series_id,game_key)
      JOIN norm_stats.gameplay_roster r USING(guild_id,series_id)
      JOIN members m ON m.id=r.member_id AND m.link=r.link GROUP BY a.id
    )
    SELECT c.*,CASE WHEN v.rev IS NOT NULL
      THEN md5(concat_ws('/','model3',v.rev,c.started_at,c.duration_ms,c.team_size,c.source))
      END AS revision FROM catalog c LEFT JOIN versions v ON v.id=c.id ORDER BY started_at DESC,id`, [guild]);
  if (await hasLearningTable(pool)) {
    legacy.delete(pool);
    const index: Index = new Map();
    const reviewed = rows.find(r => r.id === reviewId);
    // Background scans only need revision tokens. Limit the full observation
    // read to earlier games of this format when the user opens a walkthrough.
    const eligible = reviewed ? rows.filter(r => r.revision &&
      +r.started_at + r.duration_ms < +reviewed.started_at) : [];
    const stored = await pool.query<{
      game_id: string; revision: string; team_size: number; samples: MatchSample[] | null;
    }>(`SELECT game_id,revision,team_size,CASE WHEN game_id=ANY($2::text[])
        AND ($3::int IS NULL OR team_size=$3) THEN samples END AS samples
        FROM norm_stats.walkthrough_learning WHERE guild_id=$1`,
    [guild, eligible.map(r => r.id), reviewed?.team_size ?? null]);
    const current = new Map(rows.map(r => [r.id, r]));
    const stale: string[] = [];
    for (const saved of stored.rows) {
      const row = current.get(saved.game_id);
      if (!row?.revision || row.revision !== saved.revision) {
        // Never read a superseded version. Replace it atomically after a
        // successful rebuild. Missing or withdrawn sources still expire.
        if (!row?.revision) stale.push(saved.game_id);
        continue;
      }
      const game = saved.samples?.length ? {
        at: +row.started_at, duration: row.duration_ms, samples: saved.samples,
        size: saved.team_size, source: row.source,
      } : undefined;
      index.set(row.id, { game, revision: row.revision });
    }
    if (!reviewId && stale.length) await pool.query(
      "DELETE FROM norm_stats.walkthrough_learning WHERE guild_id=$1 AND game_id=ANY($2::text[])", [guild, stale]
    );
    return { durable: true, index, rows };
  }
  let guilds = legacy.get(pool);
  if (!guilds) legacy.set(pool, guilds = new Map());
  let index = guilds.get(guild);
  if (!index) guilds.set(guild, index = new Map());
  const current = new Map(rows.map(row => [row.id, row.revision]));
  for (const [id, item] of index) if (current.get(id) !== item.revision) index.delete(id);
  return { durable: false, index, rows };
}

// Process whole games in small batches outside the telemetry transaction.
// No player movement, names, database IDs or pairing grants are sent to a model provider.
export async function indexWalkthroughHistory(pool: Database, guild: string, limit = 2) {
  const { durable, index, rows } = await historyInventory(pool, guild);
  let processed = 0;
  for (const row of rows) {
    if (!row.revision || index.get(row.id)?.revision === row.revision) continue;
    if (processed++ >= limit) return true;
    const data = await load(pool, guild, row, true);
    const learned = data ? data.samples.map(s => ({ ...s, playerId: data.identities.get(s.playerId)! })) : [];
    const game = data && learned.length ? {
      at: +row.started_at, duration: row.duration_ms, samples: learned, size: data.report.teamSize!, source: row.source,
    } : undefined;
    if (durable) {
      const participants = data ? [...data.identities.values()] : [];
      // Check grants again after loading the evidence. Lock the member rows
      // through the write so a concurrent withdrawal clears this result too.
      await pool.query(`WITH active AS (
        SELECT id FROM norm_stats.members WHERE guild_id=$1 AND id=ANY($4::uuid[]) AND link IS NOT NULL FOR SHARE
      ) INSERT INTO norm_stats.walkthrough_learning(guild_id,game_id,revision,participants,team_size,samples)
        SELECT $1,$2,$3,$4,$5,$6 WHERE (SELECT count(*) FROM active)=cardinality($4::uuid[])
        ON CONFLICT(guild_id,game_id) DO UPDATE SET revision=excluded.revision,participants=excluded.participants,
          team_size=excluded.team_size,samples=excluded.samples`,
      [guild, row.id, row.revision, participants, game?.size ?? null, JSON.stringify(learned)]);
    } else index.set(row.id, { game, revision: row.revision });
  }
  return false;
}

async function reviewMatch(pool: Database, guild: string, id: string, audience: "analytics" | "chat") {
  if (!gameId.test(id)) return null;
  const { rows, index } = await historyInventory(pool, guild, id);
  const entry = rows.find(r => r.id === id);
  if (!entry) return null;
  const data = await load(pool, guild, entry, false);
  if (!data) return null;
  const { report, identities } = data;
  const history: LearnedGame[] = [];
  let pending = false;
  for (const row of rows) {
    if (!row.revision || row.id === id || +row.started_at + row.duration_ms >= +entry.started_at) continue;
    const cached = index.get(row.id);
    if (cached?.revision !== row.revision) {
      if (!row.team_size || row.team_size === report.teamSize) pending = true;
    } else if (cached.game && cached.game.size === report.teamSize) history.push(cached.game);
  }
  const supported = (report.standardPitch || data.samples.some(s => s.counters));
  // Training examples never enter the guild history, catalog, personal
  // profiles, peer cohorts, validation checks or match totals.
  const tracked = report.standardPitch && data.measured.length && identities.size;
  const reference = tracked ? await readProReference(pool, report.teamSize, +entry.started_at) : undefined;
  const study = tracked ? await readStudy(report.teamSize, +entry.started_at) : undefined;
  let comparisons = 0;
  let movement: MotionPredictor | undefined;
  const checks = tracked ? reviewAlternatives(history, { ...report, events: data.evidence },
    data.measured, data.samples, reference, audience, () => { comparisons++; },
    predict => { movement = predict; }, study) : undefined;
  const learning = supported && report.teamSize && report.teamSize <= 4
    ? personalize(history, data.samples, identities, report.suggestions, pending) : [];
  for (const review of learning) review.validation = checks?.get(review.playerId);
  const liveReads = tracked ? livePlayReads(report.players, data.measured, data.evidence, report.teamSize,
    report.sampleMs, report.touchQuality, movement, { history, identities }) : [];
  if (tracked && audience === "analytics") illustrateReview(report, data.measured, data.evidence, liveReads);
  else if (tracked) coachDecisions(report.players, data.measured, data.evidence, report.teamSize,
    report.sampleMs, report.suggestions, report.touchQuality, liveReads);
  const training = audience === "analytics" && reference ? { ...reference.usage, comparisons } : undefined;
  const proExamples = audience === "analytics" && reference ? reference.proExamples(report.players, data.samples) : [];
  return {
    evidence: data.evidence, identities, measured: data.measured,
    report: {
      ...report, learning, ...(liveReads.length && { liveReads }),
      ...(training && { training }), ...(proExamples.length > 0 && { proExamples }),
    },
  };
}

export async function buildWalkthroughMatch(pool: Database, guild: string, id: string) {
  return (await reviewMatch(pool, guild, id, "analytics"))?.report ?? null;
}

export type CoachingSelection = {
  recent?: number;
  teamSize?: number;
  seriesGame?: number;
  seriesPostId?: string;
  atSeconds?: number;
};

// The caller holds one read-only snapshot across selection, review and projection.
// Resolve by current grant, never by a recorder name or a player handle from chat.
export async function readCoachingMatch(pool: Database, guild: string, discordId: string,
  options: CoachingSelection = {}) {
  const { seriesPostId, seriesGame, recent, teamSize, atSeconds } = options;
  type Target = { id: string; member: string };
  // Series numbers use the same capture order as readSeriesGameplay. Choose the
  // series first so a missing game can't silently select a different series.
  const { rows } = seriesGame !== undefined
    ? await pool.query<Target>(catalog + `,
      chosen AS (
        SELECT s.series_id,m.id AS member FROM norm_stats.gameplay_series s
        JOIN norm_stats.gameplay_roster r USING(guild_id,series_id)
        JOIN members m ON m.id=r.member_id AND m.link=r.link
        WHERE s.guild_id=$1 AND NOT s.withdrawn AND m.discord_id=$2 AND s.opened_at<=now()
          AND ($3::text IS NULL OR s.series_id=$3)
        ORDER BY s.opened_at DESC,s.series_id DESC LIMIT 1
      )
      SELECT a.id,c.member FROM authorized_series a JOIN chosen c USING(series_id)
      WHERE a.started_at<=now() ORDER BY a.started_at,a.game_key LIMIT 1 OFFSET $4`,
    [guild, discordId, seriesPostId ?? null, seriesGame - 1])
    : await pool.query<Target>(catalog + `
      SELECT g.id,m.id AS member FROM recorded g JOIN members m ON m.discord_id=$2
      WHERE ($3::int IS NULL OR g.team_size=$3)
        AND EXISTS (SELECT FROM personal p WHERE p.id=g.id AND
          (p.member_id=m.id OR EXISTS (SELECT FROM norm_stats.walkthrough_players w
            WHERE w.recorder=p.member_id AND w.capture=p.capture AND w.subject=m.id AND w.grant_link=m.link)))
      ORDER BY g.started_at DESC,g.id DESC LIMIT 1 OFFSET $4`,
    [guild, discordId, teamSize ?? null, (recent ?? 1) - 1]);
  const target = rows[0];
  if (!target) return null;
  const review = await reviewMatch(pool, guild, target.id, "chat");
  if (!review || (teamSize !== undefined && teamSize !== review.report.teamSize)) return null;
  const player = [...review.identities].find(([, member]) => member === target.member);
  if (!player) return null;
  return coachingDigest(review.report, player[0], atSeconds, review.measured, review.evidence) ?? null;
}
