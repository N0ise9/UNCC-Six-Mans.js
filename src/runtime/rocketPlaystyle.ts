import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gunzip } from "node:zlib";
import type { Pool } from "pg";
import { type CaptureEntry, object, validEntry } from "../services/companionProtocol";
import { readAnalyticsMechanics } from "./analyticsMechanics";
import { readPlayerContext } from "./analyticsPlayerContext";
import { readReplayTeammates } from "./analyticsReplayTeammates";

const unzip = promisify(gunzip);
const maxPacked = 2 * 1024 * 1024;
const maxInflated = 32 * 1024 * 1024;
const maxSeconds = 1800;
const counters = ["Touches", "Shots", "Goals", "Assists", "Saves", "Demos"] as const;
const flags = ["bBoosting", "bOnGround", "bOnWall", "bPowersliding", "bSupersonic"] as const;

type Fields = Record<string, unknown>;
type Frame = { seq: number; self: Fields };
type WindowSecond = { second: number; first: Frame; last: Frame };
type Measurement = { sum: number; samples: number };

function add(metrics: Map<string, Measurement>, key: string, value: number): void {
  const current = metrics.get(key) ?? { samples: 0, sum: 0 };
  current.samples++;
  current.sum += value;
  metrics.set(key, current);
}

function average(metrics: Map<string, Measurement>) {
  return Object.fromEntries(
    Array.from(metrics, ([key, { samples, sum }]) => [
      key,
      { average: Math.round((100 * sum) / samples) / 100, samples },
    ])
  );
}

function observedDuration(seconds: number): string {
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  const remainder = seconds % 60;
  const parts: string[] = [];
  if (hours) parts.push(`${hours} hour${hours === 1 ? "" : "s"}`);
  if (minutes) parts.push(`${minutes} minute${minutes === 1 ? "" : "s"}`);
  if (remainder || !parts.length) parts.push(`${remainder} second${remainder === 1 ? "" : "s"}`);
  return parts.join(" ");
}

// Keep one representative car state per observed second per recording so higher capture rates do not dominate.
// The first and last scoreboard in a second also let us measure changes without counting a late join's opening score.
export class RocketPlaystyleWindow {
  private readonly seconds = new Map<string, Map<number, WindowSecond>>();
  private readonly starts = new Set<string>();
  private readonly ends = new Map<string, boolean>();
  private readonly eventIds = new Set<string>();
  private readonly events = new Map<string, number>();
  private readonly touches = new Map<string, Measurement>();
  private readonly recordings = new Set<string>();
  private secondCount = 0;
  private earliest = Infinity;
  private latest = -Infinity;
  private truncated = false;

  observe(entry: CaptureEntry): void {
    const { capture, record, seq } = entry;
    if (typeof record.kind === "string" && record.kind.startsWith("replay")) return;
    this.recordings.add(capture);
    if (record.kind === "start") this.starts.add(capture);
    if (record.kind === "end") this.ends.set(capture, record.partial === true);
    if (record.kind === "sample" && object(record.self) && object(record.game)) {
      const self = record.self;
      if (
        record.game.bReplay === true ||
        record.game.bHasWinner === true ||
        self.bHasCar === false ||
        self.bDemolished === true
      )
        return;
      const at = Date.parse(String(record.utc));
      const second = Math.floor(at / 1000);
      if (!Number.isFinite(second)) return;
      const seconds = this.seconds.get(capture) ?? new Map<number, WindowSecond>();
      const existing = seconds.get(second);
      const frame = { self, seq };
      if (existing) {
        if (seq < existing.first.seq) existing.first = frame;
        if (seq > existing.last.seq) existing.last = frame;
      } else if (this.secondCount < maxSeconds) {
        seconds.set(second, { first: frame, last: frame, second });
        this.secondCount++;
        this.seconds.set(capture, seconds);
      } else {
        this.truncated = true;
        return;
      }
      this.earliest = Math.min(this.earliest, at);
      this.latest = Math.max(this.latest, at);
      return;
    }
    const kind = record.kind === "StatfeedEvent" ? record.stat : record.kind;
    if (
      typeof kind !== "string" ||
      (record.kind !== "StatfeedEvent" && kind !== "BallHit" && kind !== "BoostPickup" && kind !== "CrossbarHit")
    )
      return;
    const key = `${capture}:${seq}`;
    if (this.eventIds.has(key)) return;
    this.eventIds.add(key);
    this.events.set(kind, (this.events.get(kind) ?? 0) + 1);
    if (kind === "BallHit") {
      const speed = record.PostHitSpeed;
      // Live scalar speeds already arrive in km/h, as confirmed by contact displacement over time
      // and the car's 82.8 km/h speed cap. Replay physics vectors use a different representation.
      if (typeof speed === "number" && speed >= 0) add(this.touches, "postHitBallSpeedKmh", speed);
      if (object(record.Location) && typeof record.Location.Z === "number") {
        add(this.touches, "percentOfContactsAtOrAbove3Meters", record.Location.Z >= 300 ? 100 : 0);
      }
    }
  }

  summary(source: "recent uploads" | "recent legacy records", unreadableArchives = 0, partiallyReadArchives = 0) {
    const car = new Map<string, Measurement>();
    const flagsSeen = new Map<string, Measurement>();
    const changes = new Map<string, number>();
    for (const seconds of this.seconds.values()) {
      let previous: WindowSecond | undefined;
      for (const sample of [...seconds.values()].sort((a, b) => a.second - b.second)) {
        const self = sample.last.self;
        if (typeof self.Speed === "number" && self.Speed >= 0) add(car, "carSpeedKmh", self.Speed);
        if (typeof self.Boost === "number" && self.Boost >= 0 && self.Boost <= 100) {
          add(car, "boostAmountOutOf100", self.Boost);
          add(car, "percentOfSnapshotsWithBoostBelow25", self.Boost < 25 ? 100 : 0);
        }
        for (const flag of flags) {
          if (typeof self[flag] === "boolean") add(flagsSeen, flag.slice(1), self[flag] ? 1 : 0);
        }
        // Avoid attributing changes that occurred in missing sections of a recording.
        const base = previous?.second === sample.second - 1 ? previous.last : sample.first;
        if (sample.last.seq > base.seq) {
          for (const field of counters) {
            const before = base.self[field],
              after = self[field];
            if (typeof before === "number" && typeof after === "number" && after >= before && before >= 0) {
              changes.set(field, (changes.get(field) ?? 0) + after - before);
            }
          }
        }
        previous = sample;
      }
    }
    return {
      // The live exporter often omits false flags entirely. Missing is distinct from explicitly false.
      carFlags: Object.fromEntries(
        Array.from(flagsSeen, ([key, { samples, sum }]) => [
          key,
          {
            reportedFalse: samples - sum,
            reportedTrue: sum,
            unreported: this.secondCount - samples,
          },
        ])
      ),
      carSnapshots: average(car),
      contactObservations: average(this.touches),
      coverage: {
        firstSampleUtc: this.secondCount ? new Date(this.earliest).toISOString() : null,
        lastSampleUtc: this.secondCount ? new Date(this.latest).toISOString() : null,
        observedPlaytime: observedDuration(this.secondCount),
        partialEndsSeen: [...this.ends.values()].filter(Boolean).length,
        partiallyReadArchives,
        recordingsSeen: this.recordings.size,
        source,
        startAndFinishedEndSeen: [...this.ends].filter(([id, partial]) => !partial && this.starts.has(id)).length,
        truncatedAtSnapshotLimit: this.truncated,
        unreadableArchives,
      },
      measuredScoreboardIncreases: Object.fromEntries(changes),
      recordedPlayerEvents: Object.fromEntries(this.events),
    };
  }
}

async function readRecentPlaystyle(pool: Pool, guild: string, user: string) {
  const window = new RocketPlaystyleWindow();
  const archives = await pool.query<{ data: Buffer | null }>(
    `
    SELECT CASE WHEN octet_length(b.gzip) <= $3 THEN b.gzip END AS data
    FROM norm_stats.telemetry_batches b JOIN norm_stats.members m ON m.id=b.member_id
    WHERE m.guild_id=$1 AND m.discord_id=$2 AND m.link IS NOT NULL AND NOT b.replay_only
    ORDER BY b.received_at DESC,b.id DESC LIMIT 3`,
    [guild, user, maxPacked]
  );
  if (archives.rows.length) {
    let unreadable = 0,
      partial = 0;
    for (const { data } of archives.rows) {
      if (!data) {
        unreadable++;
        continue;
      }
      let offset = 0;
      try {
        const raw = await unzip(data, { maxOutputLength: maxInflated });
        if (!raw.length) throw new Error("Empty archived telemetry");
        let count = 0;
        while (offset < raw.length) {
          const end = raw.indexOf(10, offset);
          if (end <= offset || end - offset > 16384 || ++count > 50000) throw new Error("Invalid archived telemetry");
          const entry: unknown = JSON.parse(raw.toString("utf8", offset, end));
          if (!validEntry(entry)) throw new Error("Invalid archived telemetry");
          window.observe(entry);
          offset = end + 1;
          if (count % 256 === 0) await yieldToBot();
        }
      } catch {
        if (offset) partial++;
        else unreadable++;
      }
    }
    return window.summary("recent uploads", unreadable, partial);
  }

  const legacy = await pool.query<CaptureEntry>(
    `
    SELECT r.capture, r.seq, r.payload AS record FROM norm_stats.records r
    JOIN norm_stats.members m ON m.id=r.member_id WHERE m.guild_id=$1 AND m.discord_id=$2 AND m.link IS NOT NULL
      AND r.payload->>'kind' NOT IN ('replayPosition','replaySummary','replayMechanics','replayBoost','replayCoach')
    ORDER BY (r.payload->>'utc')::timestamptz DESC, r.capture, r.seq DESC LIMIT 2000`,
    [guild, user]
  );
  for (const entry of legacy.rows) if (validEntry(entry)) window.observe(entry);
  return window.summary("recent legacy records");
}

export async function readRocketPlaystyle(pool: Pool, guild: string, user: string) {
  const at = new Date().toISOString();
  const [live, mechanics, context, replayTeammates, pickups] = await Promise.all([
    readRecentPlaystyle(pool, guild, user),
    readAnalyticsMechanics(pool, guild, at, user),
    readPlayerContext(pool, guild, at, user),
    readReplayTeammates(pool, guild, at, user),
    pool.query<{ games: number; total: number | null }>(`
      SELECT count(*)::int AS games,sum(observed)::float8 AS total FROM (
        SELECT max((r.context->'boostPads'->>'pickups')::int) AS observed FROM norm_stats.replay_summaries r
        JOIN norm_stats.members m ON m.id=r.member_id
        WHERE m.guild_id=$1 AND m.discord_id=$2 AND m.link IS NOT NULL AND r.started_at<=$3::timestamptz
          AND r.context ? 'boostPads'
        GROUP BY coalesce(r.game_key,r.capture)
      ) per_game`, [guild, user, at]),
  ]);
  const measured = mechanics.get(user)?.all ?? {};
  const lifetimeReplayMechanics = Object.fromEntries(Object.entries(measured).map(([key, { count, games }]) =>
    [key, { count, measuredGames: games, perGame: Number((count / games).toPrecision(3)) }]));
  const { games, total } = pickups.rows[0];
  const positioning = context.get(user);
  return {
    ...live, lifetimeReplayBoostPickups: { measuredGames: games, observedPickups: total }, lifetimeReplayMechanics,
    positioning: { last30Days: positioning?.month ?? null, lifetime: positioning?.all ?? null },
    recentReplayTeammates: (replayTeammates.get(user) ?? []).map(
      ({at, averageTeammateDistanceM, counters, format, teammateSpacingSeconds, teammates}) =>
        ({at, averageTeammateDistanceM, counters, format, teammateSpacingSeconds, teammates})
    ),
  };
}

export type PlaystyleEvidence = Awaited<ReturnType<typeof readRocketPlaystyle>>;
