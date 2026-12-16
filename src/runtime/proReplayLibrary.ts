import { createHash } from "node:crypto";
import type { Pool } from "pg";
import { proReference, type ProGame } from "./walkthroughProReference";
import { validRoleSize } from "./walkthroughRoles";

type Database = Pick<Pool, "query">;
type Snapshot = { games: Map<string, ProGame>; reference: ReturnType<typeof proReference> };
const cached = new WeakMap<Database, Map<number, Snapshot>>();

// Include recent play and a deterministic sample from the entire earlier
// library. The game keys are uniform SHA-256 hashes. The starting point rotates
// by reviewed month so older games remain eligible as the collection grows.
const recent = 24, sample = 144;
const read = `
  WITH sources(name) AS (VALUES ('ssl'),('elite'),('pro')),
  latest AS MATERIALIZED (
    SELECT s.name, r.game_key FROM sources s CROSS JOIN LATERAL (
      SELECT game_key FROM norm_stats.pro_replay_training
      WHERE team_size=$1 AND training_source=s.name AND model_version IN (1,2)
        AND started_at < $2 AND started_at + duration_ms * interval '1 millisecond' < $2
      ORDER BY started_at DESC, game_key LIMIT ${recent}
    ) r
  ), picked AS (
    SELECT game_key FROM latest
    UNION
    SELECT r.game_key FROM (SELECT DISTINCT name FROM latest) s CROSS JOIN LATERAL (
      (SELECT game_key FROM norm_stats.pro_replay_training
       WHERE team_size=$1 AND training_source=s.name AND model_version IN (1,2)
         AND game_key >= $3 AND started_at + duration_ms * interval '1 millisecond' < $2
       ORDER BY game_key LIMIT ${sample})
      UNION ALL
      (SELECT game_key FROM norm_stats.pro_replay_training
       WHERE team_size=$1 AND training_source=s.name AND model_version IN (1,2)
         AND game_key < $3 AND started_at + duration_ms * interval '1 millisecond' < $2
       ORDER BY game_key LIMIT ${sample})
      LIMIT ${sample}
    ) r
  )
  SELECT md5(game_key || training_source || t.xmin::text) AS token,
    (extract(epoch FROM started_at)*1000)::float8 AS at, duration_ms AS duration,
    team_size AS size, training_source AS source,
    CASE WHEN md5(game_key || training_source || t.xmin::text) = ANY($4::text[])
         THEN NULL ELSE observations END AS observations,
    CASE WHEN md5(game_key || training_source || t.xmin::text) = ANY($4::text[]) THEN NULL ELSE motion END AS motion
  FROM picked AS p(k) CROSS JOIN LATERAL (
    SELECT a.*, a.xmin FROM norm_stats.pro_replay_training a WHERE a.game_key=p.k LIMIT 1
  ) AS t
  ORDER BY started_at DESC, game_key`;

// Every review gets its own time cutoff. Only transfer summaries missing
// from the previous snapshot of this format, including newly promoted rows.
export async function readProReference(pool: Database, size: number | null, startedAt: number) {
  if (!validRoleSize(size) || !Number.isFinite(startedAt)) return;
  let formats = cached.get(pool);
  if (!formats) {
    const { rows } = await pool.query(`SELECT EXISTS (
      SELECT 1 FROM pg_attribute WHERE attrelid=to_regclass('norm_stats.pro_replay_training')
        AND attname='training_source' AND NOT attisdropped
        AND has_table_privilege(current_user,attrelid,'SELECT')
    ) AS available`);
    if (!rows[0]?.available) return;
    cached.set(pool, formats = new Map());
  }
  const current = formats.get(size);
  const date = new Date(startedAt);
  const anchor = createHash("sha256").update(date.toISOString().slice(0, 7)).digest("hex");
  const { rows } = await pool.query<ProGame & { token: string }>(read,
    [size, date, anchor, current ? [...current.games.keys()] : []]);
  if (!rows.length) {
    formats.delete(size);
    return;
  }
  if (current && rows.length === current.games.size && rows.every(row => current.games.has(row.token)))
    return current.reference;
  const games = new Map(rows.map(row => [row.token, current?.games.get(row.token) ?? row]));
  const reference = proReference([...games.values()], size, startedAt);
  formats.set(size, { games, reference });
  return reference;
}
