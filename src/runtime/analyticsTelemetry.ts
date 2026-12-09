import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool, PoolClient } from "pg";
import { type CaptureEntry, object, validEntry } from "../services/companionProtocol";
import {
  emptyField, fieldSummary, type FieldObservations, mergeField, newFieldObservations, observeField, readAnalyticsFields,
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
type Event = { name: string; speed: number | null; height: number | null };
type Observations = { frames: Record<string, Frame>; events: Record<string, Event>; field?: FieldObservations };
type Minute = Observations & { capture: string; minute: string };
type Period = "week" | "month" | "quarter" | "all";
const fresh = (): Observations => ({ events: {}, frames: {} });
const nonnegative = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;

function collect(minutes: Map<string, Minute>, { capture, seq, record }: CaptureEntry) {
  // Replay scoreboards are projected at ingest and have no per-minute observations.
  if (record.kind === "replaySummary") return;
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
        capture: m.capture, field_bins: bins.length ? bins : null, field_routes: routes.length ? routes : null,
        minute: m.minute, observations: data, ...summarize(data),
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
    const archive = await client.query<{ member_id: string; id: string; gzip: Buffer }>(`
      SELECT a.member_id,a.id,b.gzip FROM norm_stats.analytics_archives a
      JOIN norm_stats.members m ON m.id=a.member_id
      JOIN norm_stats.telemetry_batches b ON b.member_id=a.member_id AND b.id=a.id
      WHERE (NOT a.indexed OR NOT a.field_indexed) AND m.link IS NOT NULL
        AND (a.retry_after IS NULL OR a.retry_after < now())
      LIMIT 1 FOR UPDATE OF a SKIP LOCKED`);
    for (const row of archive.rows) {
      const minutes = new Map<string, Minute>();
      try {
        const raw = await unzip(row.gzip, { maxOutputLength: 32 * 1024 * 1024 });
        let count = 0;
        for (let start = 0; start < raw.length;) {
          const end = raw.indexOf(10, start);
          if (end <= start || end - start > 16384 || ++count > 50000) throw new Error("Invalid telemetry archive");
          const entry: unknown = JSON.parse(raw.toString("utf8", start, end));
          if (!validEntry(entry)) throw new Error("Invalid archived record");
          collect(minutes, entry);
          start = end + 1;
          if (count % 256 === 0) await yieldToBot();
        }
      } catch {
        // Leave the source available for recovery without holding up other players' histories.
        await client.query(`UPDATE norm_stats.analytics_archives SET retry_after=now()+interval '1 day'
          WHERE member_id=$1 AND id=$2`, [row.member_id, row.id]);
        continue;
      }
      await mergeMinutes(client, row.member_id, minutes);
      await client.query(`UPDATE norm_stats.analytics_archives SET indexed=true,field_indexed=true
        WHERE member_id=$1 AND id=$2`, [
        row.member_id,
        row.id,
      ]);
    }
    const legacy = await client.query<{ member_id: string; capture: string; pending_from: number }>(`
      SELECT a.member_id,a.capture,least(a.pending_from,a.field_from) AS pending_from FROM norm_stats.analytics_legacy a
      JOIN norm_stats.members m ON m.id=a.member_id
      WHERE (a.pending_from IS NOT NULL OR a.field_from IS NOT NULL) AND m.link IS NOT NULL
      LIMIT 1 FOR UPDATE OF a SKIP LOCKED`);
    for (const row of legacy.rows) {
      const page = await client.query<CaptureEntry>(
        `SELECT capture,seq,payload AS record FROM norm_stats.records
        WHERE member_id=$1 AND capture=$2 AND seq >= $3 ORDER BY seq LIMIT 2001`,
        [row.member_id, row.capture, row.pending_from]
      );
      const minutes = new Map<string, Minute>();
      for (const entry of page.rows.slice(0, 2000)) if (validEntry(entry)) collect(minutes, entry);
      await mergeMinutes(client, row.member_id, minutes);
      await client.query(
        "UPDATE norm_stats.analytics_legacy SET pending_from=$3,field_from=$3 WHERE member_id=$1 AND capture=$2",
        [row.member_id, row.capture, page.rows[2000]?.seq ?? null]
      );
    }
    await client.query("COMMIT");
    return !!(archive.rowCount || legacy.rowCount);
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
    from: from?.toISOString() ?? null,
    groundPercent: ratio("ground", "groundN", 100),
    highContactPercent: ratio("highContact", "contactHeightN", 100),
    lowBoostPercent: ratio("lowBoost", "boostN", 100),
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

export async function analyticsIndexPending(pool: Pool, guild: string) {
  const { rows } = await pool.query(
    `SELECT EXISTS(SELECT 1 FROM norm_stats.analytics_archives a JOIN norm_stats.members m
    ON m.id=a.member_id WHERE m.guild_id=$1 AND m.link IS NOT NULL AND (NOT a.indexed OR NOT a.field_indexed))
    OR EXISTS(SELECT 1
    FROM norm_stats.analytics_legacy l JOIN norm_stats.members m ON m.id=l.member_id
    WHERE m.guild_id=$1 AND m.link IS NOT NULL
      AND (l.pending_from IS NOT NULL OR l.field_from IS NOT NULL)) AS pending`,
    [guild]
  );
  return rows[0].pending === true;
}

export async function readAnalyticsTelemetry(pool: Pool, guild: string) {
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
    WITH day AS (SELECT date_trunc('day',now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' AS today)
    SELECT m.discord_id,r.period,ARRAY[${sums}] AS values,min(b.first_at) AS first_at,max(b.last_at) AS last_at,
      count(DISTINCT b.capture) FILTER (
        WHERE b.first_at IS NOT NULL OR b.observations->'events'<>'{}'::jsonb)::int AS captures
    FROM norm_stats.analytics_minutes b JOIN norm_stats.members m ON b.member_id=m.id CROSS JOIN day
    CROSS JOIN (VALUES ('all',null::int),('week',6),('month',29),('quarter',89)) r(period,days)
    WHERE m.guild_id=$1 AND m.link IS NOT NULL AND b.minute<day.today+interval '1 day'
    AND (r.days IS NULL OR b.minute>=day.today-r.days*interval '1 day')
    GROUP BY m.discord_id,r.period`,
    [guild]
  );
  const result = new Map<string, Record<Period, AnalyticsStyle>>();
  const fields = await readAnalyticsFields(pool, guild);
  for (const row of rows) {
    const periods = result.get(row.discord_id) ?? {
      all: emptyAnalyticsStyle(),
      month: emptyAnalyticsStyle(),
      quarter: emptyAnalyticsStyle(),
      week: emptyAnalyticsStyle(),
    };
    periods[row.period] = style(row.values, row.captures, row.first_at, row.last_at);
    const field = fields.get(row.discord_id)?.[row.period];
    if (field) periods[row.period].field = field;
    result.set(row.discord_id, periods);
  }
  return result;
}
