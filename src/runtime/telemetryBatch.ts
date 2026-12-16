import { createHash } from "node:crypto";
import { setImmediate as yieldToBot } from "node:timers/promises";
import { promisify } from "node:util";
import { gzip as compress, gunzip } from "node:zlib";
import { object, validEntry } from "../services/companionProtocol";

const unzip = promisify(gunzip);
const zip = promisify(compress);
export const maxBatchBytes = 1048576;
const maxInflated = 32 * 1024 * 1024;

export interface CaptureSummary {
  capture: string;
  finished: boolean;
  finished_at?: string;
  game_key?: string;
  sample_at?: string;
  scoreboard?: Record<string, unknown>;
  seq: number;
}

// Validated UTC strings have fixed-width dates and up to seven fractional digits.
// Removing the trailing Z keeps shorter fractions in order without rounding to milliseconds.
export function earlierRecordedUtc(prior: string | undefined, at: string) {
  return !prior || at.slice(0, -1) < prior.slice(0, -1) ? at : prior;
}

export async function inspectTelemetryBatch(encoded: unknown) {
  if (
    typeof encoded !== "string" ||
    !encoded.length ||
    encoded.length > 4 * Math.ceil(maxBatchBytes / 3) ||
    encoded.length % 4 !== 0 ||
    !/^[A-Za-z0-9+/]+={0,2}$/.test(encoded)
  )
    throw new Error("Invalid batch encoding.");
  const gzip = Buffer.from(encoded, "base64");
  if (gzip.length > maxBatchBytes || gzip[0] !== 31 || gzip[1] !== 139) throw new Error("Invalid gzip batch.");
  const raw = await unzip(gzip, { maxOutputLength: maxInflated });
  const captures = new Map<string, CaptureSummary | null>();
  const replays = new Map<
    string,
    {
      capture: string;
      game_key?: string;
      started_at: string;
      scoreboard: Record<string, unknown>;
      context: Record<string, unknown>;
    }
  >();
  const validated: string[] = [];
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let offset = 0,
    count = 0;
  // Yield between blocks so a five-minute, 120 Hz capture cannot monopolize Discord's event loop.
  while (offset < raw.length) {
    const end = raw.indexOf(10, offset);
    if (end <= offset || end - offset > 16384 || ++count > 50000) throw new Error("Invalid telemetry batch.");
    const entry: unknown = JSON.parse(decoder.decode(raw.subarray(offset, end)));
    if (!validEntry(entry) || Object.keys(entry).length !== 3) throw new Error("Unexpected telemetry fields.");
    // Re-serialize validated values. Original bytes can contain duplicate keys hidden by a JSON parser.
    validated.push(JSON.stringify(entry));
    const { capture, record, seq } = entry;
    if (!captures.has(capture)) {
      if (captures.size >= 512) throw new Error("Too many captures in one batch.");
      captures.set(capture, null);
    }
    if (
      record.kind === "replaySummary" ||
      record.kind === "replayMechanics" ||
      record.kind === "replayBoost" ||
      (record.kind === "replayCoach" && record.event === "start")
    ) {
      const replay = replays.get(capture) ?? { capture, context: {}, scoreboard: {}, started_at: record.utc as string };
      if (replay.started_at !== record.utc || (replay.game_key && record.gameKey && replay.game_key !== record.gameKey))
        throw new Error("Conflicting replay identity.");
      if (typeof record.gameKey === "string") replay.game_key = record.gameKey;
      if (record.kind === "replayCoach") {
        if (Object.hasOwn(replay.context, "exactStart")) throw new Error("Duplicate replay coaching anchor.");
        replay.context.exactStart = record.exactStart;
        if (record.sharedGame) replay.context.sharedGame = record.sharedGame;
      } else if (record.kind === "replayBoost") {
        if (replay.context.boostPads) throw new Error("Duplicate replay boost pickups.");
        replay.context.boostPads = { arena: record.Arena, pads: record.pads, pickups: record.pickups };
      } else if (record.kind === "replayMechanics") {
        if (replay.context.mechanics) throw new Error("Duplicate replay mechanics.");
        replay.context.mechanics = record.counts;
      } else {
        if (Object.keys(replay.scoreboard).length) throw new Error("Duplicate replay scoreboard.");
        replay.scoreboard = record.self as Record<string, unknown>;
        Object.assign(replay.context, {
          arena: record.Arena,
          blue: record.BlueCount,
          durationMs: record.durationMs,
          orange: record.OrangeCount,
        });
      }
      replays.set(capture, replay);
    } else if (record.kind !== "replayPosition" && record.kind !== "replayCoach") {
      const summary = captures.get(capture) ?? { capture, finished: false, seq: -1 };
      captures.set(capture, summary);
      if (record.kind === "start" && typeof record.gameKey === "string") summary.game_key = record.gameKey;
      if (record.kind === "end" && record.partial === false) {
        summary.finished = true;
        summary.finished_at = earlierRecordedUtc(summary.finished_at, record.utc as string);
      }
      if (record.kind === "sample" && seq > summary.seq && object(record.self)) {
        summary.seq = seq;
        summary.sample_at = record.utc as string;
        summary.scoreboard = record.self;
      }
    }
    offset = end + 1;
    if (count % 256 === 0) await yieldToBot();
  }
  if (!count) throw new Error("Empty telemetry batch.");
  const archive = await zip(validated.join("\n") + "\n", { level: 3 });
  return {
    archive,
    captures: [...captures.values()].filter((item): item is CaptureSummary => item !== null),
    compressedBytes: gzip.length,
    count,
    hash: createHash("sha256").update(gzip).digest(),
    replays: [...replays.values()],
  };
}
