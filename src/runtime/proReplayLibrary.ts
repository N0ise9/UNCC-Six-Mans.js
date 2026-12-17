import { createHash } from "node:crypto";
import type { Pool } from "pg";
import { proReference, type ProGame } from "./walkthroughProReference";
import { validRoleSize } from "./walkthroughRoles";

type Database = Pick<Pool, "query">;
type Snapshot = { games: Map<string, ProGame>; reference: ReturnType<typeof proReference> };
const cached = new WeakMap<Database, Map<number, Snapshot>>();

// Match the reference reader's supported versions. The table has unique file
// and match keys. Rejections and duplicates never become additional rows.
const supportedVersions = "(1,2)";
export type TrainingFormat = {
  size: number; source: NonNullable<ProGame["source"]>;
  matches: number; durationMs: number; recent: number; latest: string;
};

async function available(pool: Database) {
  const { rows } = await pool.query(`SELECT EXISTS (
    SELECT 1 FROM pg_attribute WHERE attrelid=to_regclass('norm_stats.pro_replay_training')
      AND attname='training_source' AND NOT attisdropped
      AND has_table_privilege(current_user,attrelid,'SELECT')
  ) AS available`);
  return !!rows[0]?.available;
}

export async function trainingLibrary(pool: Database, generatedAt: string): Promise<TrainingFormat[] | undefined> {
  // Keep this optional for hosts without the training migrations. Only scalar
  // aggregates leave PostgreSQL, never filenames, game keys or player data.
  if (!await available(pool)) return;
  const result = await pool.query<TrainingFormat>(`
    SELECT team_size AS size, training_source AS source, count(*)::int AS matches,
      sum(duration_ms)::float8 AS "durationMs",
      count(*) FILTER (WHERE imported_at > $1::timestamptz - interval '168 hours')::int AS recent,
      to_char(max(imported_at) AT TIME ZONE 'UTC','YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS latest
    FROM norm_stats.pro_replay_training
    WHERE model_version IN ${supportedVersions} AND imported_at <= $1::timestamptz
      AND training_source IN ('ssl','elite','pro')
    GROUP BY team_size, training_source ORDER BY team_size, training_source`, [generatedAt]);
  return result.rows;
}

// An explicit request for one cohort, independent of the normal dashboard.
// Bound JSON expansion even when the library contains hundreds of thousands
// of games. Use game date (not import order) and split entire matches.
export async function trainingPatterns(pool: Database, size: number, source: string, acrossLibrary = false) {
  if (!validRoleSize(size) || !["ssl", "pro", "elite", "all"].includes(source) || !await available(pool)) return null;
  // SHA-256 order samples the full library without sorting by random() or
  // weighting the busiest source equally with a much smaller collection.
  const order = acrossLibrary ? "game_key" : "started_at DESC, game_key";
  const { rows } = await pool.query(`
    WITH sources(name) AS (VALUES ('pro'),('ssl'),('elite')),
    selected AS MATERIALIZED (
      SELECT r.* FROM sources s CROSS JOIN LATERAL (
        SELECT game_key, started_at, observations, motion, duration_ms
        FROM norm_stats.pro_replay_training
        WHERE team_size=$1 AND model_version IN ${supportedVersions} AND training_source=s.name
        ORDER BY ${order} LIMIT 200
      ) r WHERE $2='all' OR s.name=$2
      ORDER BY ${order} LIMIT 200
    ), games AS MATERIALIZED (
      SELECT *, ntile(2) OVER (ORDER BY started_at DESC,game_key) AS half FROM selected
    ), decisions AS (
      SELECT half, o->>'role' AS role, o->>'scenario' AS situation, o->>'choice' AS action,
        count(*) AS plays, count(DISTINCT game_key) AS matches,
        count(*) FILTER (WHERE o->>'outcome'='positive') AS positive,
        count(*) FILTER (WHERE o->>'outcome'='negative') AS negative,
        count(*) FILTER (WHERE o#>>'{followUp,outcome}' IN ('positive','negative','neutral')) AS followed,
        count(*) FILTER (WHERE o#>>'{followUp,outcome}'='positive') AS later,
        count(*) FILTER (WHERE o#>>'{state,5}'='1') AS covered
      FROM games CROSS JOIN LATERAL jsonb_array_elements(observations) AS obs(o)
      WHERE (($1=1 AND o->>'role'='solo') OR ($1>1 AND o->>'role' IN ('first','last'))
          OR ($1>=3 AND o->>'role'='support'))
        AND o->>'outcome' IN ('positive','neutral','negative')
        AND CASE WHEN jsonb_typeof(o->'state')='array' THEN jsonb_array_length(o->'state')=11 ELSE false END
        AND CASE WHEN jsonb_typeof(o->'t')='number'
          THEN (o->>'t')::numeric >= 0 AND (o->>'t')::numeric < duration_ms ELSE false END
        AND CASE o->>'scenario'
          WHEN 'onBall' THEN o->>'choice' IN ('keepClose','release')
          WHEN 'pressure' THEN o->>'choice' IN ('closeDown','hold')
          WHEN 'support' THEN $1 > 1 AND o->>'choice' IN ('push','cover')
          WHEN 'teammatePush' THEN $1 > 1 AND o->>'choice' IN ('push','cover')
          ELSE false END
      GROUP BY 1,2,3,4
    ), movements AS (
      -- MotionSample v1 packs the four directions into the two low bits.
      -- Bit 4 marks an opponent within 13.5 metres of the ball.
      SELECT half, (r->>0)::int % 4 AS direction, ((r->>0)::int & 16)<>0 AS pressure,
        sum((r->>1)::int) AS plays
      FROM games CROSS JOIN LATERAL jsonb_array_elements(
        CASE WHEN motion->>'version'='1' AND motion->>'size'=$1::text AND jsonb_typeof(motion->'rows')='array'
          THEN motion->'rows' ELSE '[]'::jsonb END) AS samples(r)
      WHERE CASE WHEN (r->>0) ~ '^[0-9]{1,4}$' AND (r->>1) ~ '^[1-9][0-9]{0,2}$'
        THEN (r->>0)::int < 7680 AND (r->>1)::int <= 384 ELSE false END
      GROUP BY 1,2,3
    )
    SELECT count(*)::int AS games, to_char(min(started_at) AT TIME ZONE 'UTC','YYYY-MM-DD') AS oldest,
      to_char(max(started_at) AT TIME ZONE 'UTC','YYYY-MM-DD') AS newest,
      coalesce((SELECT jsonb_agg(decisions) FROM decisions),'[]') AS decisions,
      coalesce((SELECT jsonb_agg(movements) FROM movements),'[]') AS movements FROM games`, [size, source]);
  return rows[0];
}

// Include recent play and a deterministic sample from the entire earlier
// library. The game keys are uniform SHA-256 hashes. The starting point rotates
// by reviewed month so older games remain eligible as the collection grows.
const recent = 24, sample = 144;
const read = `
  WITH sources(name) AS (VALUES ('ssl'),('elite'),('pro')),
  latest AS MATERIALIZED (
    SELECT s.name, r.game_key FROM sources s CROSS JOIN LATERAL (
      SELECT game_key FROM norm_stats.pro_replay_training
      WHERE team_size=$1 AND training_source=s.name AND model_version IN ${supportedVersions}
        AND started_at < $2 AND started_at + duration_ms * interval '1 millisecond' < $2
      ORDER BY started_at DESC, game_key LIMIT ${recent}
    ) r
  ), picked AS (
    SELECT game_key FROM latest
    UNION
    SELECT r.game_key FROM (SELECT DISTINCT name FROM latest) s CROSS JOIN LATERAL (
      (SELECT game_key FROM norm_stats.pro_replay_training
       WHERE team_size=$1 AND training_source=s.name AND model_version IN ${supportedVersions}
         AND game_key >= $3 AND started_at + duration_ms * interval '1 millisecond' < $2
       ORDER BY game_key LIMIT ${sample})
      UNION ALL
      (SELECT game_key FROM norm_stats.pro_replay_training
       WHERE team_size=$1 AND training_source=s.name AND model_version IN ${supportedVersions}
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
    if (!await available(pool)) return;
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
