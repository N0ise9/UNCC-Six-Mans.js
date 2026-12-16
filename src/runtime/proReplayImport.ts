import { createHash } from "node:crypto";
import type { Pool } from "pg";
import type { ProRecord } from "./prepareTrainingReplay";
import type { TrainingSource } from "./walkthroughProReference";
export { isTrainingRejection, prepareProReplay } from "./prepareTrainingReplay";

type Database = Pick<Pool, "query">;
export type LabeledGame = ProRecord & { source: TrainingSource };

export class TrainingStorageLimit extends Error {}

// Reserve space for the next write, index pages and TOAST before the batch
// starts. Pause without acknowledging any input if sizes are unavailable.
export async function checkTrainingStorage(pool: Database, payloadBytes = 0) {
  const { rows: [sizes] } = await pool.query<{ db_bytes: number; library_bytes: number }>(`
    SELECT pg_database_size(current_database())::float8 AS db_bytes,
      pg_total_relation_size('norm_stats.pro_replay_training')::float8 AS library_bytes`);
  const reserve = 8 * 1024 ** 2 + 4 * payloadBytes;
  if (!sizes || !Number.isSafeInteger(sizes.db_bytes) || !Number.isSafeInteger(sizes.library_bytes) ||
    sizes.db_bytes + reserve >= 14 * 1024 ** 3 || sizes.library_bytes + reserve >= 2 * 1024 ** 3)
    throw new TrainingStorageLimit("Replay training paused to protect database space.");
}

// Include the physical relation so recreating or truncating a training library
// cannot leave a stale checkpoint claiming its files have already been saved.
export async function trainingCheckpointKey(pool: Database): Promise<string> {
  const { rows } = await pool.query(`SELECT current_database() AS db, inet_server_addr() AS host,
    inet_server_port() AS port, oid, relfilenode FROM pg_class
    WHERE oid='norm_stats.pro_replay_training'::regclass`);
  if (!rows[0]) throw new Error("Training table unavailable.");
  return createHash("sha256").update("training-v2/" + JSON.stringify(rows[0])).digest("hex");
}

// One atomic write per batch after a space check. Only a more specific label
// can change. A second perspective cannot replace the stored observations.
export async function saveProReplayBatch(pool: Database, records: LabeledGame[],
  enabled = () => true): Promise<boolean[]> {
  if (!records.length) return [];
  const selected = new Map<string, number>();
  const files = new Set<string>();
  records.forEach(({ gameKey, fileHash, source }, index) => {
    if (!["elite", "ssl", "pro"].includes(source)) throw new Error("Unknown training source.");
    const prior = selected.get(gameKey);
    if (prior !== undefined) {
      if (records[prior].source === "elite" && source !== "elite") selected.set(gameKey, index);
    } else if (!files.has(fileHash)) selected.set(gameKey, index);
    files.add(fileHash);
  });
  const batch = [...selected.values()].map(index => {
    const r = records[index];
    return {
      at: new Date(r.at), digest: r.fileHash, duration: r.duration, game: r.gameKey,
      motion: r.motion, observations: r.observations, size: r.size, source: r.source,
    };
  });
  const payload = JSON.stringify(batch);
  await checkTrainingStorage(pool, Buffer.byteLength(payload));
  if (!enabled()) throw new Error("Training disabled.");
  const result = await pool.query<{ game_key: string }>(`
    WITH incoming AS MATERIALIZED (
      SELECT * FROM jsonb_to_recordset($1::jsonb) AS rows(
        game text, digest text, source text, size smallint, at timestamptz, duration integer,
        observations jsonb, motion jsonb)
    ), added AS (
      INSERT INTO norm_stats.pro_replay_training
        (game_key,file_sha256,model_version,training_source,team_size,started_at,duration_ms,observations,motion)
      SELECT game,digest,2,source,size,at,duration,observations,motion FROM incoming ORDER BY game
      ON CONFLICT DO NOTHING RETURNING game_key
    ), promoted AS (
      UPDATE norm_stats.pro_replay_training t SET training_source=i.source FROM incoming i
      WHERE t.game_key=i.game AND t.training_source='elite' AND i.source IN ('ssl','pro')
        AND t.team_size=i.size AND t.model_version=2
      RETURNING t.game_key
    ) SELECT game_key FROM added UNION ALL SELECT game_key FROM promoted`, [payload]);
  const saved = new Set(result.rows.map(row => row.game_key));
  return records.map(({ gameKey }, i) => selected.get(gameKey) === i && saved.has(gameKey));
}

export async function saveProReplay(pool: Database, record: LabeledGame): Promise<boolean> {
  return (await saveProReplayBatch(pool, [record]))[0];
}
