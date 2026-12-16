import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool, PoolClient } from "pg";
import { type CaptureEntry, object, validEntry } from "../services/companionProtocol";
import { type CoachMinute, collectCoach, mergeCoachMinutes } from "./analyticsCoachIndex";
import { projectCoachCapture } from "./analyticsCoaching";
import { indexReplayTeammates } from "./analyticsReplayTeammates";
import { earlierRecordedUtc } from "./telemetryBatch";
import {
  emptyField,
  fieldSummary,
  type FieldObservations,
  mergeField,
  newFieldObservations,
  observeField,
  readAnalyticsFields,
} from "./analyticsField";

const unzip = promisify(gunzip);
const flags = ["boosting", "ground", "wall", "powerslide", "supersonic"] as const;
const feedFlags = ["bBoosting", "bOnGround", "bOnWall", "bPowersliding", "bSupersonic"] as const;
const eventNames = [
  "BallHit",
  "BoostPickup",
  "CrossbarHit",
  "Demolish",
  "Save",
  "EpicSave",
  "Shot",
  "Goal",
  "Assist",
  "Center",
  "Clear",
  "AerialGoal",
  "FirstTouch",
  "HatTrick",
] as const;
const boostBands = ["boost0", "boost25", "boost50", "boost75"] as const;
// Fixed order is part of the PostgreSQL format. Append new counters at the end.
const measures = [
  "seconds",
  "boostSum",
  "boostN",
  "lowBoost",
  "speedSum",
  "speedN",
  "contactSpeed",
  "contactSpeedN",
  "highContact",
  "contactHeightN",
  ...flags.flatMap((name) => [name, name + "N"]),
  ...eventNames,
  ...boostBands,
];
const index = Object.fromEntries(measures.map((name, i) => [name, i]));
type Frame = { seq: number; at: number; boost: number | null; speed: number | null; flags: (boolean | null)[] };
type Event = { at?: number; name: string; speed: number | null; height: number | null };
type Observations = { frames: Record<string, Frame>; events: Record<string, Event>; field?: FieldObservations };
type Minute = Observations & { capture: string; minute: string };
type Period = "week" | "month" | "quarter" | "all";
const fresh = (): Observations => ({ events: {}, frames: {} });
const nonnegative = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null);

function collect(minutes: Map<string, Minute>, { capture, seq, record }: CaptureEntry) {
  // Replay scoreboards are projected at ingest and have no per-minute observations.
  if (
    record.kind === "replaySummary" ||
    record.kind === "replayMechanics" ||
    record.kind === "replayBoost" ||
    record.kind === "replayCoach"
  )
    return;
  const at = Date.parse(String(record.utc));
  const minute = new Date(Math.floor(at / 60000) * 60000).toISOString();
  const key = capture + minute;
  let row = minutes.get(key);
  if (!row) {
    row = { capture, minute, ...fresh(), field: newFieldObservations() };
    minutes.set(key, row);
  }
  observeField(row.field!, record, seq, at);
  let frame: Frame | undefined, event: Event | undefined;
  if (record.kind === "sample" && object(record.self) && object(record.game)) {
    const self = record.self;
    if (
      record.game.bReplay === true ||
      record.game.bHasWinner === true ||
      self.bHasCar === false ||
      self.bDemolished === true
    )
      return;
    const boost = nonnegative(self.Boost);
    frame = {
      at,
      boost: boost !== null && boost <= 100 ? boost : null,
      flags: feedFlags.map((k) => (typeof self[k] === "boolean" ? (self[k] as boolean) : null)),
      seq,
      speed: nonnegative(self.Speed),
    };
  } else {
    const name = record.kind === "StatfeedEvent" ? record.stat : record.kind;
    if (typeof name !== "string" || !eventNames.some((n) => n === name)) return;
    event = {
      at,
      height: object(record.Location) && typeof record.Location.Z === "number" ? record.Location.Z : null,
      name,
      speed: nonnegative(record.PostHitSpeed),
    };
  }
  const second = Math.floor(at / 1000) % 60;
  if (frame && (!row.frames[second] || row.frames[second].seq < seq)) row.frames[second] = frame;
  if (event) row.events[seq] = event;
}

function summarize(data: Observations) {
  const sums = measures.map(() => 0);
  const frames = Object.values(data.frames);
  for (const f of frames) {
    sums[index.seconds]++;
    if (f.boost !== null) {
      sums[index.boostSum] += f.boost;
      sums[index.boostN]++;
      if (f.boost < 25) sums[index.lowBoost]++;
      sums[index[boostBands[Math.min(3, Math.floor(f.boost / 25))]]]++;
    }
    if (f.speed !== null) {
      sums[index.speedSum] += f.speed;
      sums[index.speedN]++;
    }
    flags.forEach((key, i) => {
      if (typeof f.flags[i] === "boolean") {
        sums[index[key + "N"]]++;
        if (f.flags[i]) sums[index[key]]++;
      }
    });
  }
  for (const e of Object.values(data.events)) {
    sums[index[e.name]]++;
    if (e.name !== "BallHit") continue;
    if (e.speed !== null) {
      sums[index.contactSpeed] += e.speed;
      sums[index.contactSpeedN]++;
    }
    if (e.height !== null) {
      if (e.height >= 300) sums[index.highContact]++;
      sums[index.contactHeightN]++;
    }
  }
  const times = frames.map((f) => f.at);
  return {
    first_at: times.length ? new Date(Math.min(...times)) : null,
    last_at: times.length ? new Date(Math.max(...times)) : null,
    measured: sums,
  };
}

async function mergeMinutes(client: PoolClient, member: string, minutes: Map<string, Minute>) {
  const entries = [...minutes.values()];
  for (let i = 0; i < entries.length; i += 128) {
    const slice = entries.slice(i, i + 128);
    const existing = await client.query<{ capture: string; minute: Date; observations: Observations }>(
      `
      SELECT m.capture,m.minute,m.observations FROM norm_stats.analytics_minutes m
      JOIN jsonb_to_recordset($2::jsonb) AS k(capture uuid,minute timestamptz) USING(capture,minute)
      WHERE m.member_id=$1`,
      [member, JSON.stringify(slice.map(({ capture, minute }) => ({ capture, minute })))]
    );
    const prior = new Map(existing.rows.map((r) => [r.capture + r.minute.toISOString(), r.observations]));
    const merged = slice.map((m) => {
      const data = prior.get(m.capture + m.minute) ?? fresh();
      for (const [sec, f] of Object.entries(m.frames))
        if (!data.frames[sec] || data.frames[sec].seq < f.seq) data.frames[sec] = f;
      for (const [seq, e] of Object.entries(m.events)) if (!data.events[seq]) data.events[seq] = e;
      const field = data.field ?? (data.field = newFieldObservations());
      if (m.field) mergeField(field, m.field);
      const { bins, routes } = fieldSummary(field);
      return {
        capture: m.capture,
        field_bins: bins.length ? bins : null,
        field_routes: routes.length ? routes : null,
        minute: m.minute,
        observations: data,
        ...summarize(data),
      };
    });
    await client.query(
      `INSERT INTO norm_stats.analytics_minutes(member_id,capture,minute,observations,measured,first_at,last_at,
        field_bins,field_routes)
      SELECT $1,capture,minute,observations,measured,first_at,last_at,field_bins,field_routes
      FROM jsonb_to_recordset($2::jsonb)
      AS rows(capture uuid,minute timestamptz,observations jsonb,measured double precision[],
        first_at timestamptz,last_at timestamptz,field_bins jsonb,field_routes jsonb)
      ON CONFLICT(member_id,capture,minute) DO UPDATE SET observations=excluded.observations,measured=excluded.measured,
      first_at=excluded.first_at,last_at=excluded.last_at,
      field_bins=excluded.field_bins,field_routes=excluded.field_routes`,
      [member, JSON.stringify(merged)]
    );
  }
}

// Process one archived upload and a page of legacy records. A transaction commits measurements and progress together.
export async function indexAnalyticsPage(pool: Pool): Promise<boolean> {
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    const lock = await client.query("SELECT pg_try_advisory_xact_lock(67490011, 2) AS acquired");
    if (!lock.rows[0].acquired) {
      await client.query("COMMIT");
      return false;
    }
    const archive = await client.query<{ member_id: string; id: string; gzip: Buffer; core: boolean; coach: boolean }>(`
      SELECT a.member_id,a.id,b.gzip,(NOT a.indexed OR NOT a.field_indexed) AS core,
        (NOT a.coach_indexed OR NOT a.walkthrough_indexed) AS coach
      FROM norm_stats.analytics_archives a
      JOIN norm_stats.members m ON m.id=a.member_id
      JOIN norm_stats.telemetry_batches b ON b.member_id=a.member_id AND b.id=a.id
      WHERE (NOT a.indexed OR NOT a.field_indexed OR NOT a.coach_indexed OR NOT a.walkthrough_indexed)
        AND m.link IS NOT NULL
        AND (a.retry_after IS NULL OR a.retry_after < now())
      LIMIT 1 FOR UPDATE OF a SKIP LOCKED`);
    for (const row of archive.rows) {
      const minutes = new Map<string, Minute>();
      const coaching = new Map<string, CoachMinute>();
      const finishes = new Map<string, string>();
      try {
        const raw = await unzip(row.gzip, { maxOutputLength: 32 * 1024 * 1024 });
        let count = 0;
        for (let start = 0; start < raw.length;) {
          const end = raw.indexOf(10, start);
          if (end <= start || end - start > 16384 || ++count > 50000) throw new Error("Invalid telemetry archive");
          const entry: unknown = JSON.parse(raw.toString("utf8", start, end));
          if (!validEntry(entry)) throw new Error("Invalid archived record");
          if (entry.record.kind === "end" && entry.record.partial === false) {
            finishes.set(entry.capture, earlierRecordedUtc(finishes.get(entry.capture), entry.record.utc as string));
          }
          if (row.core) collect(minutes, entry);
          if (row.coach) collectCoach(coaching, entry);
          start = end + 1;
          if (count % 256 === 0) await yieldToBot();
        }
      } catch {
        // Leave the source available for recovery without holding up other players' histories.
        await client.query(
          `UPDATE norm_stats.analytics_archives SET retry_after=now()+interval '1 day'
          WHERE member_id=$1 AND id=$2`,
          [row.member_id, row.id]
        );
        continue;
      }
      await mergeMinutes(client, row.member_id, minutes);
      await mergeCoachMinutes(client, row.member_id, coaching);
      // During the upgrade an earlier host can still write untimed finish flags.
      if (finishes.size)
        await client.query(
          `
        UPDATE norm_stats.capture_summaries s SET finished_at=e.at
        FROM jsonb_to_recordset($2::jsonb) e(capture uuid,at timestamptz)
        WHERE s.member_id=$1 AND s.capture=e.capture AND s.finished AND (s.finished_at IS NULL OR e.at<s.finished_at)`,
          [row.member_id, JSON.stringify([...finishes].map(([capture, at]) => ({ at, capture })))]
        );
      await client.query(
        `UPDATE norm_stats.analytics_archives
        SET indexed=true,field_indexed=true,coach_indexed=true,walkthrough_indexed=true
        WHERE member_id=$1 AND id=$2`,
        [row.member_id, row.id]
      );
    }
    const legacy = await client.query<{ member_id: string; capture: string; pending_from: number }>(`
      SELECT a.member_id,a.capture,least(a.pending_from,a.field_from,a.coach_from,a.walkthrough_from) AS pending_from
      FROM norm_stats.analytics_legacy a
      JOIN norm_stats.members m ON m.id=a.member_id
      WHERE (a.pending_from IS NOT NULL OR a.field_from IS NOT NULL OR a.coach_from IS NOT NULL
        OR a.walkthrough_from IS NOT NULL) AND m.link IS NOT NULL
      LIMIT 1 FOR UPDATE OF a SKIP LOCKED`);
    for (const row of legacy.rows) {
      const page = await client.query<CaptureEntry>(
        `SELECT capture,seq,payload AS record FROM norm_stats.records
        WHERE member_id=$1 AND capture=$2 AND seq >= $3 ORDER BY seq LIMIT 2001`,
        [row.member_id, row.capture, row.pending_from]
      );
      const minutes = new Map<string, Minute>();
      const coaching = new Map<string, CoachMinute>();
      for (const entry of page.rows.slice(0, 2000))
        if (validEntry(entry)) {
          collect(minutes, entry);
          collectCoach(coaching, entry);
        }
      await mergeMinutes(client, row.member_id, minutes);
      await mergeCoachMinutes(client, row.member_id, coaching);
      await client.query(
        `UPDATE norm_stats.analytics_legacy SET pending_from=$3,field_from=$3,coach_from=$3,walkthrough_from=$3
          WHERE member_id=$1 AND capture=$2`,
        [row.member_id, row.capture, page.rows[2000]?.seq ?? null]
      );
    }
    const projected = await projectCoachCapture(client);
    const teammates = await indexReplayTeammates(client);
    await client.query("COMMIT");
    return !!(archive.rowCount || legacy.rowCount || projected || teammates);
  } catch (e) {
    await client.query("ROLLBACK");
    throw e;
  } finally {
    client.release();
  }
}

function style(values: number[], recordings: number, from: Date | null, to: Date | null) {
  const n = (key: string) => Number(values[index[key]] ?? 0);
  const ratio = (num: string, den: string, mult = 1) =>
    n(den) ? Math.round((n(num) / n(den)) * mult * 100) / 100 : null;
  return {
    boostAverage: ratio("boostSum", "boostN"),
    boostBands: boostBands.map(n),
    boostSamples: n("boostN"),
    boostingPercent: ratio("boosting", "boostingN", 100),
    contactHeightSamples: n("contactHeightN"),
    contactSpeedAverage: ratio("contactSpeed", "contactSpeedN"),
    contactSpeedSamples: n("contactSpeedN"),
    contacts: n("BallHit"),
    events: Object.fromEntries(eventNames.filter((key) => n(key) > 0).map((key) => [key, n(key)])),
    field: emptyField(),
    flagSamples: Object.fromEntries(flags.map((key) => [key, n(key + "N")])),
    flagTrueSeconds: Object.fromEntries(flags.map((key) => [key, n(key)])),
    from: from?.toISOString() ?? null,
    groundPercent: ratio("ground", "groundN", 100),
    highContactCount: n("highContact"),
    highContactPercent: ratio("highContact", "contactHeightN", 100),
    lowBoostPercent: ratio("lowBoost", "boostN", 100),
    lowBoostSeconds: n("lowBoost"),
    observedSeconds: n("seconds"),
    powerslidePercent: ratio("powerslide", "powerslideN", 100),
    recordings,
    speedAverage: ratio("speedSum", "speedN"),
    speedSamples: n("speedN"),
    supersonicPercent: ratio("supersonic", "supersonicN", 100),
    to: to?.toISOString() ?? null,
    wallPercent: ratio("wall", "wallN", 100),
  };
}
export const emptyAnalyticsStyle = () => style([], 0, null, null);
export type AnalyticsStyle = ReturnType<typeof emptyAnalyticsStyle>;

export async function analyticsIndexPending(pool: Pick<Pool, "query">, guild: string) {
  const { rows } = await pool.query(
    `SELECT EXISTS(SELECT 1 FROM norm_stats.analytics_archives a JOIN norm_stats.members m
    ON m.id=a.member_id WHERE m.guild_id=$1 AND m.link IS NOT NULL
      AND (NOT a.indexed OR NOT a.field_indexed OR NOT a.coach_indexed OR NOT a.walkthrough_indexed))
    OR EXISTS(SELECT 1
    FROM norm_stats.analytics_legacy l JOIN norm_stats.members m ON m.id=l.member_id
    WHERE m.guild_id=$1 AND m.link IS NOT NULL
      AND (l.pending_from IS NOT NULL OR l.field_from IS NOT NULL OR l.coach_from IS NOT NULL
        OR l.walkthrough_from IS NOT NULL))
    OR EXISTS(SELECT 1 FROM norm_stats.analytics_coach_captures c JOIN norm_stats.members m ON m.id=c.member_id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL AND c.dirty)
    OR EXISTS(SELECT 1 FROM norm_stats.player_context_evidence e JOIN norm_stats.members m ON m.id=e.member_id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL
        AND (e.recorded_start IS NULL OR (e.source='replay' AND e.teammate_review IS NULL))) AS pending`,
    [guild]
  );
  return rows[0].pending === true;
}

export async function readAnalyticsTelemetry(pool: Pick<Pool, "query">, guild: string, generatedAt: string) {
  // Completed minutes use stored rollups. Only the minute straddling the snapshot needs individual timestamps.
  const boundary = await pool.query<{ discord_id: string; capture: string; observations: Observations }>(
    `
    SELECT m.discord_id,b.capture,b.observations FROM norm_stats.analytics_minutes b
    JOIN norm_stats.members m ON m.id=b.member_id
    WHERE m.guild_id=$1 AND m.link IS NOT NULL AND b.minute=date_trunc('minute',$2::timestamptz)`,
    [guild, generatedAt]
  );
  const until = Date.parse(generatedAt);
  const partial = JSON.stringify(
    boundary.rows.map(({ discord_id, capture, observations }) => {
      const frames = Object.fromEntries(Object.entries(observations.frames).filter(([, frame]) => frame.at <= until));
      // Older event records without a timestamp can be placed once this minute is complete.
      const events = Object.fromEntries(
        Object.entries(observations.events).filter(
          ([seq, event]) => (event.at ?? observations.field?.events[seq]?.at ?? Infinity) <= until
        )
      );
      const field = observations.field && fieldSummary(observations.field, until);
      return {
        capture,
        discord_id,
        field_bins: field?.bins,
        field_routes: field?.routes,
        has_events: Object.keys(events).length > 0,
        ...summarize({ events, frames }),
      };
    })
  );
  const sums = measures.map((_, i) => "sum(measured[" + (i + 1) + "])").join(",");
  const { rows } = await pool.query<{
    discord_id: string;
    period: Period;
    values: number[];
    first_at: Date | null;
    last_at: Date | null;
    captures: number;
  }>(
    `
    WITH day AS (SELECT date_trunc('day',$2::timestamptz AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS today),
    minutes AS (
      SELECT m.discord_id,b.minute,b.capture,b.first_at,b.last_at,b.measured,
        b.observations->'events'<>'{}'::jsonb AS has_events
      FROM norm_stats.analytics_minutes b JOIN norm_stats.members m ON m.id=b.member_id
      WHERE m.guild_id=$1 AND m.link IS NOT NULL AND b.minute<date_trunc('minute',$2::timestamptz)
      UNION ALL SELECT p.discord_id,date_trunc('minute',$2::timestamptz),p.capture,
        p.first_at,p.last_at,p.measured,p.has_events
      FROM jsonb_to_recordset($3::jsonb) p(discord_id text,capture uuid,first_at timestamptz,
        last_at timestamptz,measured float8[],has_events boolean))
    SELECT b.discord_id,r.period,ARRAY[${sums}] AS values,min(b.first_at) AS first_at,max(b.last_at) AS last_at,
      count(DISTINCT b.capture) FILTER (WHERE b.first_at IS NOT NULL OR b.has_events)::int AS captures
    FROM minutes b CROSS JOIN day
    CROSS JOIN (VALUES ('all',null::int),('week',6),('month',29),('quarter',89)) r(period,days)
    WHERE r.days IS NULL OR b.minute>=day.today-r.days*interval '1 day'
    GROUP BY b.discord_id,r.period`,
    [guild, generatedAt, partial]
  );
  const result = new Map<string, Record<Period, AnalyticsStyle>>();
  const fields = await readAnalyticsFields(pool, guild, generatedAt, partial, index.BoostPickup);
  function stylesFor(discordId: string) {
    let periods = result.get(discordId);
    if (!periods) {
      periods = {
        all: emptyAnalyticsStyle(),
        month: emptyAnalyticsStyle(),
        quarter: emptyAnalyticsStyle(),
        week: emptyAnalyticsStyle(),
      };
      result.set(discordId, periods);
    }
    return periods;
  }
  for (const row of rows)
    stylesFor(row.discord_id)[row.period] = style(row.values, row.captures, row.first_at, row.last_at);
  // A saved replay can contribute an identified pickup without a surviving position minute.
  for (const [discordId, field] of fields) {
    const periods = stylesFor(discordId);
    for (const p of ["all", "month", "quarter", "week"] as const) periods[p].field = field[p];
  }
  return result;
}
