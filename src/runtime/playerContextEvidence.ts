import { promisify } from "node:util";
import { gunzip, gzip } from "node:zlib";
import type { PoolClient } from "pg";
import { object, type PlayerContext } from "../services/companionProtocol";

const compress = promisify(gzip), decompress = promisify(gunzip);
type Frame = Omit<PlayerContext, "gameKey" | "source">;
type Window = { game: string; capture: string; source: string; minute: number; frames: Frame[] };

export function collectEvidence(windows: Map<string, Window>, capture: string, record: PlayerContext) {
  // The protocol has already checked every nested field. Re-serialize parsed, allowlisted values:
  // retaining the original bytes could retain unknown data hidden behind duplicate JSON keys.
  const { gameKey, source, ...frame } = record;
  if (Buffer.byteLength(JSON.stringify(frame)) > 32768) throw new Error("Context frame exceeds the archive limit.");
  const game = (gameKey ?? capture).toLowerCase();
  const minute = Math.floor(frame.second / 60);
  const key = [game, capture.toLowerCase(), source, minute].join("/");
  let window = windows.get(key);
  if (!window) {
    if (windows.size >= 512) throw new Error("Too many context windows in one batch.");
    window = { capture: capture.toLowerCase(), frames: [], game, minute, source };
    windows.set(key, window);
  }
  window.frames.push(frame);
}

function measurementCount(value: unknown): number {
  if (Array.isArray(value)) return value.reduce((total, child) => total + measurementCount(child), 0);
  if (object(value)) return Object.values(value).reduce<number>((total, child) => total + measurementCount(child), 0);
  return 1;
}

const pack = (frames: Frame[]) => compress(JSON.stringify(frames.sort((a,b) => a.second-b.second)), { level: 4 });
export type EvidenceWindows = Map<string, Window>;

export async function storeEvidence(db: PoolClient, owner: string, windows: EvidenceWindows) {
  let changed = 0;
  // Use the same lock ordering across imports. A split batch or rescan can add seconds to an existing minute.
  for (const key of [...windows.keys()].sort()) {
    const w = windows.get(key)!;
    const bounds = [owner, w.game, w.capture, w.source, w.minute];
    const inserted = await db.query(`INSERT INTO norm_stats.player_context_evidence
      (member_id,game_key,capture,source,minute,observations,gzip) VALUES ($1,$2,$3,$4,$5,$6,$7)
      ON CONFLICT DO NOTHING`, [...bounds, w.frames.length, await pack(w.frames)]);
    if (inserted.rowCount) {
      changed += w.frames.length;
      continue;
    }
    const { rows } = await db.query<{ gzip: Buffer }>(`SELECT gzip FROM norm_stats.player_context_evidence
      WHERE member_id=$1 AND game_key=$2 AND capture=$3 AND source=$4 AND minute=$5 FOR UPDATE`, bounds);
    const raw = await decompress(rows[0].gzip, { maxOutputLength: 2097152 });
    const previous: Frame[] = JSON.parse(raw.toString("utf8"));
    const seconds = new Map(previous.map(f => [f.second, f]));
    let updates = 0;
    for (const frame of w.frames) {
      const prior = seconds.get(frame.second);
      // A newly decoded, richer sample may replace a sparse observation. Never infer identity across
      // two samples or splice observations from different instants into an invented car trajectory.
      const detail = prior ? measurementCount(frame) - measurementCount(prior) : 1;
      if (!prior || detail > 0 || (detail === 0 && Date.parse(frame.utc) > Date.parse(prior.utc))) {
        seconds.set(frame.second, frame);
        updates++;
      }
    }
    if (updates) {
      await db.query(`UPDATE norm_stats.player_context_evidence SET observations=$6,gzip=$7
        WHERE member_id=$1 AND game_key=$2 AND capture=$3 AND source=$4 AND minute=$5`,
      [...bounds, seconds.size, await pack([...seconds.values()])]);
      changed += updates;
    }
  }
  return changed;
}
