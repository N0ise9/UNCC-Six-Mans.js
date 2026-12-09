import type { Pool, PoolClient } from "pg";
import { setImmediate as yieldToBot } from "node:timers/promises";
import { standardArenas } from "./analyticsField";
import type { CoachEvent, CoachFrame, XY } from "./analyticsCoachIndex";
import { analyzeCoachCapture } from "./analyticsCoachGame";

type Replay = {
  id: string;
  member: string;
  capture: string;
  at: number;
  arena: string;
  format: number | null;
  shared: string | null;
  side?: 0 | 1;
  series: string | null;
  ordinal: number | null;
};
export type TeamReplay = Replay & { frames: CoachFrame[]; events: CoachEvent[] };
type Sample = { car: XY; ball: XY; side: 0 | 1; size?: number };
type PairGame = {
  at: string;
  seconds: number;
  averageSpacing: number;
  partnerTouches: number;
  coveredPartnerTouches: number;
  bothAheadSeconds: number;
  coveredSeconds: number;
  fullTeamSeconds: number;
  exposedSeconds: number;
};
type SeriesGame = {
  game: number;
  at: string;
  format: number | null;
  seconds: number;
  aheadSeconds: number;
  kickoffs: number;
  nextKickoffShotsFor: number;
  nextKickoffShotsAgainst: number;
  recoveryCount: number;
  medianRecoverySeconds: number | null;
};
export type TeamCoaching = {
  partners: { id: string; format: number; games: PairGame[] }[];
  series: { id: string; games: SeriesGame[] }[];
};
export const emptyTeamCoaching = (): TeamCoaching => ({ partners: [], series: [] });

// Car and ball must be continuously observed. Never interpolate across a demolition,
// goal replay, changed team, long gap or other segment break.
function positionAt(track: TeamReplay, at: number): Sample | undefined {
  const frames = track.frames;
  let lo = 0,
    hi = frames.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (frames[mid].at < at) lo = mid + 1;
    else hi = mid;
  }
  const b = frames[lo],
    a = b?.at === at ? b : frames[lo - 1];
  if (
    !a ||
    !b ||
    a.at > at ||
    b.at < at ||
    b.at - a.at > 650 ||
    a.barrier ||
    b.barrier ||
    a.side === undefined ||
    a.side !== b.side ||
    a.segment !== b.segment ||
    !a.car ||
    !b.car ||
    !a.ball ||
    !b.ball
  )
    return;
  const f = a.at === b.at ? 0 : (at - a.at) / (b.at - a.at);
  const lerp = (x: XY, y: XY): XY => [x[0] + f * (y[0] - x[0]), x[1] + f * (y[1] - x[1])];
  const size = a.side === 0 ? a.blue : a.orange;
  return {
    ball: lerp(a.ball, b.ball),
    car: lerp(a.car, b.car),
    side: a.side,
    size: size === (b.side === 0 ? b.blue : b.orange) ? size : undefined,
  };
}

const ahead = (s: Sample) => (s.side === 0 ? s.car[1] > s.ball[1] : s.car[1] < s.ball[1]);
const distance = (a: XY, b: XY) => Math.hypot(a[0] - b[0], a[1] - b[1]);
function possiblePair(a: Replay, b: Replay) {
  if (
    a.id === b.id ||
    (a.side !== undefined && b.side !== undefined && a.side !== b.side) ||
    a.format === null ||
    a.format !== b.format ||
    a.arena !== b.arena ||
    !standardArenas.has(a.arena)
  )
    return false;
  if (a.shared && b.shared) return a.shared === b.shared;
  return Math.abs(a.at - b.at) <= 15000;
}

// Independent replay files can begin at different frames. Align using the actual
// moving ball. Historic device-private game keys must never be used across owners.
function alignment(a: TeamReplay, b: TeamReplay): number | undefined {
  if (!possiblePair(a, b) || !a.frames.length || !b.frames.length) return;
  const sameId = !!a.shared && a.shared === b.shared;
  const anchors: { at: number; sample: Sample }[] = [];
  const cells = new Set<string>();
  let previous: Sample | undefined;
  const step = Math.max(1000, Math.floor((a.frames[a.frames.length - 1].at - a.frames[0].at) / 55));
  for (let at = a.frames[0].at; at <= a.frames[a.frames.length - 1].at; at += step) {
    const sample = positionAt(a, at);
    if (sample && previous && distance(sample.ball, previous.ball) > 400) {
      anchors.push({ at, sample });
      cells.add(Math.floor(sample.ball[0] / 800) + "/" + Math.floor(sample.ball[1] / 800));
    }
    previous = sample;
  }
  if (cells.size < (sameId ? 3 : 8)) return;
  let bestCount = 0,
    bestError = Infinity,
    best: number | undefined;
  const tolerance = sameId ? 300 : 175;
  const minimum = sameId ? 8 : 18;
  const agreement = sameId ? 0.8 : 0.95;
  for (let i = 0; i <= 128; i++) {
    const offset = Math.ceil(i / 2) * (i % 2 ? -125 : 125);
    const delta = b.at - a.at + offset;
    let count = 0,
      compared = 0,
      error = 0;
    for (const anchor of anchors) {
      const other = positionAt(b, anchor.at + delta);
      if (!other) continue;
      compared++;
      const d = distance(anchor.sample.ball, other.ball);
      if (other.side === anchor.sample.side && d <= tolerance) {
        count++;
        error += d;
      }
      if (compared - count > anchors.length * (1 - agreement)) break;
    }
    if (count < minimum || count < compared * agreement || count < anchors.length * 0.65) continue;
    if (count >= anchors.length * 0.95 && error / count <= 25) return delta;
    if (count > bestCount || (count === bestCount && error < bestError)) {
      bestCount = count;
      bestError = error;
      best = delta;
    }
  }
  return best;
}

function samples(track: TeamReplay, visit: (s: Sample, at: number) => void) {
  let last = -Infinity;
  for (const frame of track.frames) {
    const at = Math.floor(frame.at / 1000) * 1000;
    if (at === last) continue;
    last = at;
    const sample = positionAt(track, at);
    if (sample) visit(sample, at);
  }
}

function seriesGame(track: TeamReplay): SeriesGame {
  let seconds = 0,
    aheadSeconds = 0;
  samples(track, (point) => {
    seconds++;
    if (ahead(point)) aheadSeconds++;
  });
  const personal = analyzeCoachCapture(track.frames, track.events, track.at);
  const recovery = personal.recovery.seconds.slice().sort((a, b) => a - b);
  const middle = Math.floor(recovery.length / 2);
  const median = !recovery.length
    ? null
    : recovery.length % 2
      ? recovery[middle]
      : (recovery[middle - 1] + recovery[middle]) / 2;
  const nextKickoffShotsFor = personal.kickoffs.reduce((sum, k) => sum + k.ourShot, 0);
  const nextKickoffShotsAgainst = personal.kickoffs.reduce((sum, k) => sum + k.theirShot, 0);
  return {
    aheadSeconds,
    at: new Date(track.at).toISOString(),
    format: track.format,
    game: track.ordinal!,
    kickoffs: nextKickoffShotsFor + nextKickoffShotsAgainst,
    medianRecoverySeconds: median,
    nextKickoffShotsAgainst,
    nextKickoffShotsFor,
    recoveryCount: recovery.length,
    seconds,
  };
}

type Aligned = { offset: number; track: TeamReplay };
function observations(owner: TeamReplay, matches: Aligned[], output: TeamCoaching) {
  if (!owner.format) return;
  // Multiple captures that match the same teammate make the assignment ambiguous.
  const ids = new Set(matches.map((m) => m.track.id));
  if (ids.size !== matches.length || matches.length >= owner.format || !matches.length) return;
  const games = matches.map((): PairGame => ({
    at: new Date(owner.at).toISOString(),
    averageSpacing: 0,
    bothAheadSeconds: 0,
    coveredPartnerTouches: 0,
    coveredSeconds: 0,
    exposedSeconds: 0,
    fullTeamSeconds: 0,
    partnerTouches: 0,
    seconds: 0,
  }));
  samples(owner, (point, at) => {
    if (point.size !== undefined && point.size !== owner.format) return;
    const others = matches.map(({ track, offset }) => {
      const other = positionAt(track, at + offset);
      return other?.side === point.side &&
        (other.size === undefined || other.size === owner.format) &&
        distance(other.ball, point.ball) <= 320
        ? other
        : undefined;
    });
    const full =
      point.size === owner.format &&
      others.length + 1 === owner.format &&
      others.every((s) => s && s.size === owner.format);
    const exposed = full && ahead(point) && others.every((s) => s && ahead(s));
    others.forEach((other, i) => {
      if (!other) return;
      const game = games[i];
      game.seconds++;
      game.averageSpacing += distance(point.car, other.car);
      if (ahead(point) && ahead(other)) game.bothAheadSeconds++;
      else game.coveredSeconds++;
      if (full) game.fullTeamSeconds++;
      if (exposed) game.exposedSeconds++;
    });
  });
  matches.forEach(({ offset, track }, i) => {
    const game = games[i];
    if (game.seconds < 8) return;
    game.averageSpacing = Math.round(game.averageSpacing / game.seconds);
    for (const event of track.events) {
      if (event.event !== "touch") continue;
      const actor = positionAt(track, event.at),
        partner = positionAt(owner, event.at - offset);
      if (
        !actor ||
        !partner ||
        actor.side !== partner.side ||
        (actor.size !== undefined && actor.size !== owner.format) ||
        (partner.size !== undefined && partner.size !== owner.format) ||
        distance(actor.ball, partner.ball) > 320
      )
        continue;
      game.partnerTouches++;
      if (!ahead(partner)) game.coveredPartnerTouches++;
    }
    let partner = output.partners.find((p) => p.id === track.id && p.format === owner.format);
    if (!partner) output.partners.push((partner = { format: owner.format!, games: [], id: track.id }));
    partner.games.push(game);
  });
}

function summarizeOwner(track: TeamReplay, matches: Aligned[], result: Map<string, TeamCoaching>) {
  let member = result.get(track.id);
  if (!member) result.set(track.id, (member = emptyTeamCoaching()));
  if (track.series && track.ordinal) {
    let series = member.series.find((s) => s.id === track.series);
    if (!series) member.series.push((series = { games: [], id: track.series }));
    series.games.push(seriesGame(track));
    series.games.sort((a, b) => a.game - b.game);
  }
  observations(track, matches, member);
}

export function summarizeTeamReplays(tracks: TeamReplay[]) {
  const result = new Map<string, TeamCoaching>();
  for (const track of tracks) {
    const matches = tracks.flatMap((other) => {
      const offset = alignment(track, other);
      return offset === undefined ? [] : [{ offset, track: other }];
    });
    summarizeOwner(track, matches, result);
  }
  return result;
}

// Only read full tracks for a possible shared replay or a player's explicitly linked
// series game. Unrelated time windows release their frames before the next query.
export async function readAnalyticsCoachTeams(client: Pool | PoolClient, guild: string, generatedAt: string) {
  const meta = await client.query<{
    id: string;
    member: string;
    capture: string;
    started_at: Date;
    arena: string;
    format: number | null;
    shared: string | null;
    team: 0 | 1 | null;
    series: string | null;
    ordinal: number | null;
  }>(
    `SELECT m.discord_id AS id,m.id AS member,q.capture,q.started_at,lower(q.context->>'arena') AS arena,
        CASE WHEN q.context->>'blue'=q.context->>'orange' AND q.context->>'blue' IN ('2','3','4')
          THEN (q.context->>'blue')::int END AS format,q.context->>'sharedGame' AS shared,
        CASE WHEN q.team IN ('0','1') THEN q.team::int END AS team,g.series_id AS series,g.ordinal
      FROM norm_stats.members m CROSS JOIN LATERAL (
        WITH recent AS (
          SELECT * FROM (
            SELECT DISTINCT ON (coalesce(r.game_key,r.capture))
              r.capture,r.started_at,r.context,r.scoreboard->>'TeamNum' AS team
            FROM norm_stats.replay_summaries r WHERE r.member_id=m.id AND r.started_at <= $2::timestamptz
            ORDER BY coalesce(r.game_key,r.capture),r.started_at DESC,r.capture
          ) games ORDER BY started_at DESC,capture LIMIT 12
        ), linked_series AS (
          SELECT sr.series_id FROM norm_stats.coach_series_rosters sr WHERE sr.member_id=m.id
            AND sr.opened_at <= $2::timestamptz AND EXISTS (SELECT FROM norm_stats.coach_series_games sg
              WHERE sg.member_id=sr.member_id AND sg.series_id=sr.series_id)
          ORDER BY sr.opened_at DESC,sr.series_id LIMIT 5
        )
        SELECT * FROM recent UNION ALL
        SELECT r.capture,r.started_at,r.context,r.scoreboard->>'TeamNum' AS team
          FROM linked_series s JOIN norm_stats.coach_series_games sg
          ON sg.series_id=s.series_id AND sg.member_id=m.id
          JOIN norm_stats.replay_summaries r USING (member_id,capture)
          WHERE r.started_at <= $2::timestamptz AND NOT EXISTS (SELECT FROM recent WHERE recent.capture=r.capture)
      ) q LEFT JOIN norm_stats.coach_series_games g ON g.member_id=m.id AND g.capture=q.capture
      WHERE m.guild_id=$1 AND m.link IS NOT NULL ORDER BY q.started_at`,
    [guild, generatedAt]
  );
  const all: Replay[] = meta.rows.map((row) => ({ ...row, at: row.started_at.getTime(), side: row.team ?? undefined }));
  const peers = new Map<Replay, Set<Replay>>();
  const connect = (a: Replay, b: Replay) => {
    if (!possiblePair(a, b)) return;
    if (!peers.has(a)) peers.set(a, new Set());
    if (!peers.has(b)) peers.set(b, new Set());
    peers.get(a)!.add(b);
    peers.get(b)!.add(a);
  };
  const shared = new Map<string, Replay[]>();
  all.forEach((r, i) => {
    if (r.shared) {
      const previous = shared.get(r.shared) ?? [];
      previous.forEach((other) => connect(other, r));
      previous.push(r);
      shared.set(r.shared, previous);
    }
    for (let j = i - 1; j >= 0 && r.at - all[j].at <= 15000; j--) connect(all[j], r);
  });
  const result = new Map<string, TeamCoaching>();
  const cutoff = Date.parse(generatedAt);
  const cache = new Map<Replay, TeamReplay>();
  let cachedPoints = 0;
  async function load(requested: Replay[]) {
    const available = new Map<Replay, TeamReplay>();
    for (const r of requested) {
      const hit = cache.get(r);
      if (hit) {
        available.set(r, hit);
        cache.delete(r);
        cache.set(r, hit);
      }
    }
    const missing = requested.filter((r) => !available.has(r));
    if (!missing.length) return requested.map((r) => available.get(r)!);
    const tracks: TeamReplay[] = missing.map((r) => ({ ...r, events: [], frames: [] }));
    const byCapture = new Map(tracks.map((t) => [t.member + "/" + t.capture, t]));
    const { rows } = await client.query<{
      member: string;
      capture: string;
      observations: {
        frames: Record<string, CoachFrame>;
        events: Record<string, CoachEvent>;
      };
    }>(
      `SELECT cm.member_id AS member,cm.capture,cm.observations FROM jsonb_to_recordset($1::jsonb)
        AS wanted(member uuid,capture uuid,started timestamptz) JOIN norm_stats.analytics_coach_minutes cm
        ON cm.member_id=wanted.member AND cm.capture=wanted.capture
        WHERE cm.minute >= date_trunc('minute',wanted.started) AND
          cm.minute <= least($2::timestamptz,wanted.started + interval '6 hours')
        ORDER BY cm.member_id,cm.capture,cm.minute`,
      [
        JSON.stringify(missing.map(({ member, capture, at }) => ({ capture, member, started: new Date(at) }))),
        generatedAt,
      ]
    );
    for (const row of rows) {
      const track = byCapture.get(row.member + "/" + row.capture)!;
      for (const frame of Object.values(row.observations.frames))
        if (frame.source === "replay" && frame.at <= cutoff) track.frames.push(frame);
      for (const e of Object.values(row.observations.events))
        if (e.kind === "replayCoach" && e.at <= cutoff) track.events.push(e);
    }
    tracks.forEach((t, i) => {
      t.frames.sort((a, b) => a.at - b.at);
      cache.set(missing[i], t);
      available.set(missing[i], t);
      cachedPoints += t.frames.length + t.events.length;
    });
    while (cache.size > 1 && (cache.size > 12 || cachedPoints > 40000)) {
      const oldest = cache.keys().next().value!,
        oldTrack = cache.get(oldest)!;
      cachedPoints -= oldTrack.frames.length + oldTrack.events.length;
      cache.delete(oldest);
    }
    return requested.map((r) => available.get(r)!);
  }
  // A busy guild can have many unrelated games that start a few seconds apart.
  // Work per owner, never pulling a transitive chain of concurrent games into memory.
  for (const owner of all) {
    const candidates = [...(peers.get(owner) ?? [])];
    if (!owner.series && !candidates.length) continue;
    const [track] = await load([owner]);
    const matches: Aligned[] = [];
    for (let i = 0; i < candidates.length && matches.length < (owner.format ?? 0); i += 4) {
      for (const other of await load(candidates.slice(i, i + 4))) {
        const offset = alignment(track, other);
        if (offset !== undefined) matches.push({ offset, track: other });
      }
      await yieldToBot();
    }
    summarizeOwner(track, matches, result);
  }
  return result;
}
