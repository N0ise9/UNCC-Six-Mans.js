// Stream the anonymous replay library once. Checkpoints contain sufficient
// statistics, never a cache of games, trajectories or individual decisions.
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { parse } from "dotenv";
import { Client } from "pg";

const require = createRequire(import.meta.url);
require("tsx/cjs");
const { playerStatsDatabase } = require("../src/runtime/playerStatsDatabase.ts");
const { trainingCheckpointKey } = require("../src/runtime/proReplayImport.ts");
const where = `FROM norm_stats.pro_replay_training WHERE model_version IN (1,2)
  AND training_source IN ('pro','ssl','elite') AND team_size IN (1,2,3)`;
export const pairs = {
  onBall: ["keepClose", "release"], pressure: ["closeDown", "hold"],
  support: ["push", "cover"], teammatePush: ["push", "cover"],
};
const results = { negative: -1, neutral: 0, positive: 1 };
export const modes = [1, 2, 3];
// The same whole-match split applies to the replay prior and physical starts.
export const trainingGame = digest => /^[a-f0-9]{64}$/.test(digest) && parseInt(digest.slice(0, 8), 16) % 5 !== 0;
const split = () => ({ games: 0, decisions: 0, followups: 0, movements: 0, actions: {}, motion: {} });
export const emptyCorpus = () => Object.fromEntries(modes.map(n => [n, { train: split(), check: split() }]));

export function stateKey(o, size, duration) {
  const s = o?.state;
  if (!Array.isArray(s) || s.length !== 11 || !s.every(x => Number.isFinite(x) && Math.abs(x) <= 3) ||
      ![0, 1].includes(s[5]) || !Number.isInteger(o.t) || o.t < 0 || o.t >= duration ||
      !Object.hasOwn(results, o.outcome) || !Object.hasOwn(pairs, o.scenario) ||
      !pairs[o.scenario].includes(o.choice)) return;
  if (size === 1 ? o.role !== "solo" || !["onBall", "pressure"].includes(o.scenario)
    : !(o.role === "first" || o.role === "last" || (size === 3 && o.role === "support"))) return;
  // Mirror decisionState's pre-action units and practice/decisions.py.
  return [o.role, o.scenario, s[5], s[0] < -0.8 ? -1 : +(s[0] > 0.8),
    +(s[1] >= 1), +(s[3] <= 1.2), s[7] <= -0.3 ? -1 : +(s[7] >= 0.3), +(s[10] <= 0.3)].join("/");
}

function validMotion(motion, size) {
  if (motion?.version !== 1 || motion.size !== size || !Array.isArray(motion.rows) || motion.rows.length > 384)
    return false;
  let prev = -1, total = 0;
  for (const row of motion.rows) {
    if (!Array.isArray(row) || row.length !== 5 || !row.every(Number.isSafeInteger)) return false;
    const [code, n, x, y, sq] = row;
    total += n;
    if (code <= prev || code >= 7680 || n < 1 || total > 384 || sq < 0 || sq > 10000 * n || x*x+y*y > n*sq)
      return false;
    prev = code;
  }
  return true;
}

export function addGame(corpus, digest, size, duration, observations, motion) {
  if (!modes.includes(size) || !Number.isSafeInteger(duration) || duration <= 0 ||
      !/^[a-f0-9]{64}$/.test(digest)) return false;
  // A permanent whole-match split keeps teammates, both time horizons and
  // all perspectives on the same side as imports and source labels change.
  const bucket = corpus[size][trainingGame(digest) ? "train" : "check"];
  const votes = new Map();
  if (Array.isArray(observations)) for (const o of observations) {
    const state = stateKey(o, size, duration);
    if (!state) continue;
    const key = state + "/" + o.choice;
    const vote = votes.get(key) ?? [0, 0];
    let reward = results[o.outcome];
    const later = o.followUp;
    if (later && Object.hasOwn(results, later.outcome) && later.seconds > 0 && later.seconds <= 15) {
      reward = 0.7 * reward + 0.3 * results[later.outcome];
      bucket.followups++;
    }
    vote[0]++;
    vote[1] += reward;
    votes.set(key, vote);
    bucket.decisions++;
  }
  // One mean per choice, situation and game prevents a long overtime or
  // repeated touches in a single possession from dominating the evidence.
  for (const [key, [n, sum]] of votes) {
    const a = bucket.actions[key] ??= [0, 0, 0];
    a[0]++;
    a[1] += sum / n;
    a[2] += (sum / n) ** 2;
  }
  const moves = validMotion(motion, size) ? motion.rows : [];
  for (const [key, n, x, y, square] of moves) {
    const a = bucket.motion[key] ??= [0, 0, 0, 0];
    a[0] += n;
    a[1] += x;
    a[2] += y;
    a[3] += square;
    bucket.movements += n;
  }
  if (!votes.size && !moves.length) return false;
  bucket.games++;
  return true;
}

export function save(file, data) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const temp = file + "." + randomUUID() + ".new";
  try {
    fs.writeFileSync(temp, JSON.stringify(data), { flag: "wx", mode: 0o600 });
    fs.renameSync(temp, file);
  } finally {
    fs.rmSync(temp, { force: true });
  }
}

export function reader(home) {
  const env = parse(fs.readFileSync(path.join(home, ".env")));
  const ca = env.NORM_STATS_CA_FILE?.trim();
  const cfg = playerStatsDatabase(env.NORM_STATS_DATABASE_URL, ca && path.resolve(home, ca));
  return new Client({
    connectionString: cfg.url.href, ...(cfg.tls ? { ssl: { ca: cfg.tls.ca, rejectUnauthorized: true } } : {}),
    application_name: "norm_practice_readonly", options: "-c default_transaction_read_only=on",
    connectionTimeoutMillis: 8000, statement_timeout: 30000, query_timeout: 45000,
  });
}

export async function syncLibrary(db, file, report = console.log, stopped = () => false) {
  const id = await trainingCheckpointKey(db);
  if (stopped()) return;
  const saved = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : null;
  let state = saved?.version === 1 && saved.id === id ? saved : null;
  const prior = state?.since ?? "-infinity";
  // imported_at is immutable on relabels. Preserve microseconds across reads.
  // A late transaction or removal that changes a completed range triggers a rebuild.
  const { rows: [inventory] } = await db.query(`
    SELECT max(imported_at)::text AS newest, count(*)::int AS total,
      count(*) FILTER (WHERE imported_at <= $1::timestamptz)::int AS previous,
      max(started_at) AS latest ${where} AND imported_at < now() - interval '10 seconds'`, [prior]);
  if (state && state.base !== inventory.previous) state = null;
  state ??= { version: 1, id, corpus: emptyCorpus(), base: 0, since: "-infinity", scanned: 0, skipped: 0 };
  if (!state.through) {
    if (inventory.total === state.scanned && saved === state) return state;
    state.through = inventory.newest ?? "-infinity";
    state.target = inventory.total;
    state.latest = +inventory.latest;
    state.cursor = "";
  }
  report(`Replay library: ${state.scanned}/${state.target} scanned`);
  // A keyset cursor keeps reads bounded and avoids a long-running transaction.
  for (let i = 0; state.scanned < state.target; i++) {
    if (stopped()) {
      save(file, state);
      return;
    }
    const { rows } = await db.query({
      text: `SELECT game_key,team_size,duration_ms,observations,motion ${where}
        AND game_key > $1 AND imported_at > $2::timestamptz AND imported_at <= $3::timestamptz
        ORDER BY game_key LIMIT 512`,
      values: [state.cursor, state.since, state.through], rowMode: "array",
    });
    if (!rows.length || state.scanned + rows.length > state.target) {
      // A concurrently changed range cannot be published as complete.
      save(file, { version: 0 });
      throw Error("Replay library changed during scan.");
    }
    for (const row of rows) if (!addGame(state.corpus, ...row)) state.skipped++;
    state.cursor = rows.at(-1)[0];
    state.scanned += rows.length;
    if ((i + 1) % 12 === 0) {
      save(file, state);
      report(`Replay library: ${state.scanned}/${state.target} scanned`);
    }
  }
  state.base = state.scanned;
  state.since = state.through;
  delete state.through;
  delete state.cursor;
  save(file, state);
  report(`Replay library: ${state.scanned} scanned, ${state.skipped} without usable evidence`);
  return state;
}
