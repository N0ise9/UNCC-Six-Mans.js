import type { PoolClient } from "pg";
import { type CaptureEntry, object } from "../services/companionProtocol";
import { standardArenas } from "./analyticsField";
import { soccarSize } from "./walkthroughFormat";

export type XY = [number, number];
export type Side = 0 | 1;
export type CoachFrame = {
  seq: number;
  at: number;
  source: "live" | "replay";
  side?: Side;
  arena?: string;
  segment?: number;
  car?: XY;
  ball?: XY;
  carZ?: number;
  ballZ?: number;
  ballVelocity?: [number, number, number];
  ballSpin?: [number, number, number];
  boost?: number;
  clock?: number;
  ot?: boolean;
  format?: number;
  blue?: number;
  orange?: number;
  barrier?: true;
};
export type CoachEvent = {
  seq: number;
  at: number;
  kind: string;
  event?: string;
  stat?: string;
  side?: Side;
  xy?: XY;
  ms?: number;
  nextTeam?: Side;
  nextShotTeam?: Side;
  scored?: boolean;
  role?: string;
  pad?: string;
  boost?: number;
  clock?: number;
  ot?: boolean;
  sharedGame?: string;
  exactStart?: boolean;
  team?: Side;
};
type Observations = { frames: Record<string, CoachFrame>; events: Record<string, CoachEvent> };
export type CoachMinute = Observations & { capture: string; minute: string };
export const isSide = (n: unknown): n is Side => n === 0 || n === 1;
const numeric = (n: unknown, max: number): number | undefined =>
  typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= max ? n : undefined;
const boolean = (v: unknown) => (typeof v === "boolean" ? v : undefined);
const side = (v: unknown) => (isSide(v) ? v : undefined);
function xy(v: unknown): XY | undefined {
  if (
    !object(v) ||
    typeof v.X !== "number" ||
    typeof v.Y !== "number" ||
    !Number.isFinite(v.X) ||
    !Number.isFinite(v.Y) ||
    Math.abs(v.X) > 5000 ||
    Math.abs(v.Y) > 6000
  )
    return;
  return [Math.round(v.X), Math.round(v.Y)];
}
export function ballMotion(game: Record<string, unknown>, replay = false) {
  function vector(v: unknown, limit: number, scale: number): [number, number, number] | undefined {
    if (!object(v)) return;
    const { X: x, Y: y, Z: z } = v;
    if (typeof x !== "number" || typeof y !== "number" || typeof z !== "number" ||
      !(Math.hypot(x, y, z) <= limit)) return;
    return [Math.round(x * scale) / scale, Math.round(y * scale) / scale, Math.round(z * scale) / scale];
  }
  const ballVelocity = vector(game.BallVelocity, 6010, 1);
  // The replay reader preserves centiradians per second, including for
  // low spin. Select the unit by source, never by the vector magnitude.
  const spin = vector(game.BallAngularVelocity, replay ? 610 : 6.1, replay ? 1 : 100);
  const ballSpin: typeof spin = spin && replay ? [spin[0] / 100, spin[1] / 100, spin[2] / 100] : spin;
  return { ballSpin, ballVelocity };
}

function putFrame(target: Observations, slot: number, frame: CoachFrame) {
  const old = target.frames[slot];
  const enriched =
    old &&
    old.seq === frame.seq &&
    old.at === frame.at &&
    ((old.carZ === undefined && frame.carZ !== undefined) || (old.ballZ === undefined && frame.ballZ !== undefined) ||
      (!old.ballVelocity && frame.ballVelocity));
  const newest = !old || old.seq < frame.seq || enriched ? frame : old;
  if (old && (old.barrier || frame.barrier || frame.side !== old.side || frame.segment !== old.segment))
    newest.barrier = true;
  target.frames[slot] = newest;
}
const liveEvents = new Set([
  "start",
  "end",
  "GoalScored",
  "CountdownBegin",
  "RoundStarted",
  "MatchPaused",
  "MatchUnpaused",
  "BallHit",
  "BoostPickup",
  "Demolish",
]);
const playerStats = new Set(["FirstTouch", "Shot", "Save", "EpicSave", "Demolish", "Goal", "Assist"]);

export function collectCoach(minutes: Map<string, CoachMinute>, { capture, seq, record }: CaptureEntry) {
  const kind = String(record.kind),
    at = Date.parse(String(record.utc));
  let frame: CoachFrame | undefined, event: CoachEvent | undefined;
  if (kind === "replayPosition" || (kind === "sample" && object(record.game) && object(record.self))) {
    const replay = kind === "replayPosition",
      self = replay ? record : (record.self as Record<string, unknown>),
      game = replay ? record : (record.game as Record<string, unknown>);
    const arena = typeof game.Arena === "string" ? game.Arena : undefined;
    frame = {
      arena,
      at,
      blue: numeric(record.BlueCount, 8),
      boost: numeric(self.Boost, 100),
      clock: numeric(game.TimeSeconds, 21600),
      format: replay
        ? record.BlueCount === record.OrangeCount
          ? numeric(record.BlueCount, 8)
          : undefined
        : soccarSize(game.PlaylistId),
      orange: numeric(record.OrangeCount, 8),
      ot: boolean(game.bOvertime),
      segment: numeric(record.segment, 2147483647),
      seq,
      side: side(self.TeamNum),
      source: replay ? "replay" : "live",
    };
    if (game.bReplay !== true && game.bHasWinner !== true) {
      const car = object(self.Location) ? self.Location : self.Position;
      if (self.bHasCar !== false && self.bDemolished !== true && object(car)) {
        frame.car = xy(car);
        if (frame.car && typeof car.Z === "number") frame.carZ = Math.round(car.Z);
      }
      const ball = game.BallLocation;
      frame.ball = xy(ball);
      if (frame.ball && object(ball) && typeof ball.Z === "number") frame.ballZ = Math.round(ball.Z);
      if (frame.ball && frame.ballZ !== undefined) Object.assign(frame, ballMotion(game, replay));
    }
    if (
      !arena ||
      !standardArenas.has(arena.toLowerCase()) ||
      frame.side === undefined ||
      game.bReplay === true ||
      game.bHasWinner === true ||
      self.bHasCar === false ||
      self.bDemolished === true
    )
      frame.barrier = true;
  } else if (kind === "replayCoach") {
    event = {
      at,
      boost: numeric(record.boost, 100),
      clock: numeric(record.seconds, 21600),
      event: String(record.event),
      exactStart: boolean(record.exactStart),
      kind,
      ms: numeric(record.ms, 21600000),
      nextShotTeam: side(record.nextShotTeam),
      nextTeam: side(record.nextTeam),
      ot: boolean(record.overtime),
      pad: typeof record.pad === "string" ? record.pad : undefined,
      role: typeof record.role === "string" ? record.role : undefined,
      scored: boolean(record.scored),
      seq,
      sharedGame: typeof record.sharedGame === "string" ? record.sharedGame : undefined,
      side: side(record.TeamNum),
      xy: xy(record.Location),
    };
  } else if (liveEvents.has(kind) || (kind === "StatfeedEvent" && playerStats.has(String(record.stat)))) {
    event = {
      at,
      boost: numeric(record.BoostAmount, 100),
      kind,
      seq,
      stat: typeof record.stat === "string" ? record.stat : undefined,
      team: side(record.team),
      xy: xy(record.Location),
    };
  } else return;
  const minute = new Date(Math.floor(at / 60000) * 60000).toISOString(),
    key = capture + minute;
  let row = minutes.get(key);
  if (!row) {
    row = { capture, events: {}, frames: {}, minute };
    minutes.set(key, row);
  }
  // A replay retains four samples per second. Live capture uses one representative sample per second.
  if (frame)
    putFrame(row, frame.source === "replay" ? Math.floor(at / 250) % 240 : 4 * (Math.floor(at / 1000) % 60), frame);
  if (event) row.events[seq] = event;
}

// Merge by sequence so archives that overlap or arrive out of order remain idempotent.
export async function mergeCoachMinutes(client: PoolClient, member: string, minutes: Map<string, CoachMinute>) {
  const rows = [...minutes.values()];
  for (let i = 0; i < rows.length; i += 64) {
    const page = rows.slice(i, i + 64);
    const prior = await client.query<{ capture: string; minute: Date; observations: Observations }>(
      `
      SELECT m.capture,m.minute,m.observations FROM norm_stats.analytics_coach_minutes m
      JOIN jsonb_to_recordset($2::jsonb) AS k(capture uuid,minute timestamptz) USING(capture,minute)
      WHERE m.member_id=$1`,
      [member, JSON.stringify(page.map(({ capture, minute }) => ({ capture, minute })))]
    );
    const known = new Map(prior.rows.map((r) => [r.capture + r.minute.toISOString(), r.observations]));
    const merged = page.map((row) => {
      const observations = known.get(row.capture + row.minute) ?? { events: {}, frames: {} };
      for (const [k, f] of Object.entries(row.frames)) putFrame(observations, +k, f);
      Object.assign(observations.events, row.events);
      const times = [...Object.values(observations.frames), ...Object.values(observations.events)].map((v) => v.at);
      return {
        capture: row.capture,
        first_at: new Date(times.reduce((a, b) => Math.min(a, b), Infinity)),
        last_at: new Date(times.reduce((a, b) => Math.max(a, b), -Infinity)),
        minute: row.minute,
        observations,
      };
    });
    await client.query(
      `INSERT INTO norm_stats.analytics_coach_minutes(member_id,capture,minute,observations)
      SELECT $1,capture,minute,observations FROM jsonb_to_recordset($2::jsonb)
      AS r(capture uuid,minute timestamptz,observations jsonb)
      ON CONFLICT(member_id,capture,minute) DO UPDATE SET observations=excluded.observations`,
      [member, JSON.stringify(merged)]
    );
    await client.query(
      `INSERT INTO norm_stats.analytics_coach_captures AS c(member_id,capture,first_at,last_at)
      SELECT $1,capture,min(first_at),max(last_at) FROM jsonb_to_recordset($2::jsonb)
      AS r(capture uuid,first_at timestamptz,last_at timestamptz) GROUP BY capture
      ON CONFLICT(member_id,capture) DO UPDATE SET dirty=true,
      first_at=least(c.first_at,excluded.first_at),last_at=greatest(c.last_at,excluded.last_at)`,
      [member, JSON.stringify(merged.map(({ capture, first_at, last_at }) => ({ capture, first_at, last_at })))]
    );
  }
}
